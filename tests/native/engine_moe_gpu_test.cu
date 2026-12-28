// GPU numerical consistency and CUDA Graph overwrite-coherence tests for q4::engine SM120 MoE kernels.
// Strictly allocates < 16 MiB VRAM (2 synthetic native FP8 E4M3 experts + FP32 scale_inv).
// Does NOT create a cuBLAS handle (cuBLAS workspace alone can exceed 16 MiB on Blackwell).
#include "engine/models/qwen4/moe.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace q4::engine;

constexpr size_t kVramCapBytes = 16ULL * 1024ULL * 1024ULL;
constexpr int kNumTestExperts = 2;

size_t g_alloc_bytes = 0;
size_t g_peak_bytes = 0;
int g_checks = 0;

void cuda_check(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FAIL [line %d] CUDA error (%s): %s\n",
                     line, expr, cudaGetErrorString(err));
        std::exit(1);
    }
}

#define CUDA_OK(expr) cuda_check((expr), #expr, __LINE__)

void require(bool cond, const char* msg, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) require((cond), #cond, __LINE__)

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    const float fa = bf16_to_f32_host(a);
    const float fb = bf16_to_f32_host(b);
    if (fa == 0.0f && fb == 0.0f) return 0;
    auto to_ord = [](uint16_t h) -> int32_t {
        return (h & 0x8000u) ? (0x8000 - static_cast<int32_t>(h & 0x7FFFu))
                             : (0x8000 + static_cast<int32_t>(h));
    };
    return std::abs(to_ord(a) - to_ord(b));
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    size_t bytes = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count), bytes(o.bytes) {
        o.ptr = nullptr;
        o.count = 0;
        o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.count = 0;
            o.bytes = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        reset();
        count = n;
        bytes = n * sizeof(T);
        if (bytes == 0) return;
        if (g_alloc_bytes + bytes >= kVramCapBytes) {
            std::fprintf(stderr, "FAIL: VRAM cap exceeded (%zu + %zu >= %zu)\n",
                         g_alloc_bytes, bytes, kVramCapBytes);
            std::exit(1);
        }
        CUDA_OK(cudaMalloc(&ptr, bytes));
        g_alloc_bytes += bytes;
        g_peak_bytes = std::max(g_peak_bytes, g_alloc_bytes);
    }

    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            g_alloc_bytes -= bytes;
        }
        count = 0;
        bytes = 0;
    }

    void upload(const std::vector<T>& h, cudaStream_t s = nullptr) {
        CHECK(h.size() == count);
        if (bytes > 0) {
            CUDA_OK(cudaMemcpyAsync(ptr, h.data(), bytes, cudaMemcpyHostToDevice, s));
        }
    }

    void upload_bytes(const void* src, size_t nbytes, cudaStream_t s = nullptr) {
        CHECK(nbytes <= bytes);
        if (nbytes > 0) {
            CUDA_OK(cudaMemcpyAsync(ptr, src, nbytes, cudaMemcpyHostToDevice, s));
        }
    }

    std::vector<T> download(cudaStream_t s = nullptr) const {
        std::vector<T> h(count);
        if (bytes > 0) {
            CUDA_OK(cudaMemcpyAsync(h.data(), ptr, bytes, cudaMemcpyDeviceToHost, s));
            CUDA_OK(cudaStreamSynchronize(s));
        }
        return h;
    }
};

struct RelErrStats {
    double rel_l2 = 0.0;
    float max_abs = 0.0f;
    int max_ulp = 0;
};

RelErrStats compare_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    CHECK(got.size() == ref.size());
    double err2 = 0.0, ref2 = 0.0;
    RelErrStats s{};
    for (size_t i = 0; i < got.size(); ++i) {
        const float g = bf16_to_f32_host(got[i]);
        const float r = bf16_to_f32_host(ref[i]);
        const float d = std::fabs(g - r);
        err2 += double(d) * double(d);
        ref2 += double(r) * double(r);
        s.max_abs = std::max(s.max_abs, d);
        s.max_ulp = std::max(s.max_ulp, bf16_ulp_diff(got[i], ref[i]));
    }
    s.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    return s;
}

RelErrStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    CHECK(got.size() == ref.size());
    double err2 = 0.0, ref2 = 0.0;
    RelErrStats s{};
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        err2 += double(d) * double(d);
        ref2 += double(ref[i]) * double(ref[i]);
        s.max_abs = std::max(s.max_abs, d);
    }
    s.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    return s;
}

// Fast exact CPU reference using 256-entry E4M3FN LUT and cached per-(token, expert)
// FP32 down projections. Keeps exact K-block order ((dot * a_scale) * w_scale) and
// exact rank-0..7 weighted reduction order while cutting runtime from ~82s to < 1s.
inline const std::array<float, 256>& e4m3_lut() {
    static const auto t = [] {
        std::array<float, 256> lut{};
        for (int i = 0; i < 256; ++i) lut[i] = e4m3fn_decode_host(static_cast<uint8_t>(i));
        return lut;
    }();
    return t;
}

void block_linear_fp8_fast_1row(const float* a_decoded, const float* a_scales, int k,
                                const float* w_decoded, const float* w_scales, int n,
                                float* out) {
    constexpr int B = MoeConfig::kBlockSize;
    const int k_blocks = k / B;
    for (int col = 0; col < n; ++col) {
        const float* w_row = w_decoded + size_t(col) * k;
        const float* ws_row = w_scales + size_t(col / B) * k_blocks;
        float acc = 0.0f;
        for (int g = 0; g < k_blocks; ++g) {
            const float* a_ptr = a_decoded + size_t(g) * B;
            const float* w_ptr = w_row + size_t(g) * B;
            float dot = 0.0f;
            for (int i = 0; i < B; ++i) {
                dot += a_ptr[i] * w_ptr[i];
            }
            acc += (dot * a_scales[g]) * ws_row[g];
        }
        out[col] = acc;
    }
}

struct TestExperts {
    std::vector<uint8_t> h_w13;
    std::vector<float> h_w13_s;
    std::vector<uint8_t> h_w2;
    std::vector<float> h_w2_s;
    std::vector<float> h_w13_f32;  // CPU-only pre-decoded native E4M3 weights (0 VRAM)
    std::vector<float> h_w2_f32;   // CPU-only pre-decoded native E4M3 weights (0 VRAM)
    DevBuf<uint8_t> d_w13;
    DevBuf<float> d_w13_s;
    DevBuf<uint8_t> d_w2;
    DevBuf<float> d_w2_s;
};

struct RoutedCpuCache {
    int m = 0;
    std::vector<float> down_te;  // [m, kNumTestExperts, K]
    std::vector<float> a2_s_te;  // [m, kNumTestExperts, IB]

    static RoutedCpuCache build(const TestExperts& ex,
                                const std::vector<uint8_t>& a1_q,
                                const std::vector<float>& a1_s,
                                int m) {
        constexpr int K = MoeConfig::kHiddenSize;
        constexpr int I = MoeConfig::kIntermediateSize;
        constexpr int GU = MoeConfig::kGateUpSize;
        constexpr int KB = MoeConfig::kHiddenBlocks;
        constexpr int IB = MoeConfig::kInterBlocks;
        const auto& lut = e4m3_lut();

        RoutedCpuCache c;
        c.m = m;
        c.down_te.resize(size_t(m) * kNumTestExperts * K);
        c.a2_s_te.resize(size_t(m) * kNumTestExperts * IB);

        std::vector<float> a1_d(K);
        std::vector<float> gu(GU);
        std::vector<uint8_t> a2_q(I);
        std::vector<float> a2_d(I);

        for (int t = 0; t < m; ++t) {
            for (int i = 0; i < K; ++i) a1_d[i] = lut[a1_q[size_t(t) * K + i]];
            const float* a1s_t = a1_s.data() + size_t(t) * KB;
            for (int e = 0; e < kNumTestExperts; ++e) {
                const float* w13_e = ex.h_w13_f32.data() + size_t(e) * MoeExpertSoaLayout::kW13ExpertBytes;
                const float* s13_e = ex.h_w13_s.data() + size_t(e) * MoeExpertSoaLayout::kW13ScaleExpertElems;
                const float* w2_e = ex.h_w2_f32.data() + size_t(e) * MoeExpertSoaLayout::kW2ExpertBytes;
                const float* s2_e = ex.h_w2_s.data() + size_t(e) * MoeExpertSoaLayout::kW2ScaleExpertElems;

                block_linear_fp8_fast_1row(a1_d.data(), a1s_t, K, w13_e, s13_e, GU, gu.data());
                float* a2s_dst = c.a2_s_te.data() + (size_t(t) * kNumTestExperts + e) * IB;
                silu_and_mul_quant_fp8_128_host(gu.data(), 1, I, a2_q.data(), a2s_dst, QuantMode::Fused);
                for (int i = 0; i < I; ++i) a2_d[i] = lut[a2_q[i]];
                float* down_dst = c.down_te.data() + (size_t(t) * kNumTestExperts + e) * K;
                block_linear_fp8_fast_1row(a2_d.data(), a2s_dst, I, w2_e, s2_e, K, down_dst);
            }
        }
        return c;
    }

    std::vector<uint16_t> combine(const std::vector<int32_t>& top_ids,
                                  const std::vector<float>& top_w,
                                  std::vector<float>* out_a2_s = nullptr) const {
        constexpr int K = MoeConfig::kHiddenSize;
        constexpr int IB = MoeConfig::kInterBlocks;
        constexpr int TopK = MoeConfig::kTopK;
        std::vector<uint16_t> routed_bf16(size_t(m) * K);
        if (out_a2_s) out_a2_s->resize(size_t(m) * TopK * IB);

        for (int t = 0; t < m; ++t) {
            std::vector<float> acc(K, 0.0f);
            for (int r = 0; r < TopK; ++r) {
                const int p = t * TopK + r;
                const int e = top_ids[p];
                CHECK(e >= 0 && e < kNumTestExperts);
                if (out_a2_s) {
                    const float* src_s = a2_s_te.data() + (size_t(t) * kNumTestExperts + e) * IB;
                    std::copy(src_s, src_s + IB, out_a2_s->data() + size_t(p) * IB);
                }
                const float* down_tok = down_te.data() + (size_t(t) * kNumTestExperts + e) * K;
                const float w = top_w[p];
                for (int c = 0; c < K; ++c) {
                    acc[c] += down_tok[c] * w;
                }
            }
            for (int c = 0; c < K; ++c) {
                routed_bf16[size_t(t) * K + c] = f32_to_bf16_rn_host(acc[c]);
            }
        }
        return routed_bf16;
    }
};

void test_router_topk_gpu(cudaStream_t stream) {
    constexpr int M = 16;
    constexpr int E = MoeConfig::kNumExperts;
    std::mt19937 rng(1001);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    std::vector<uint16_t> h_logits_bf16(M * E);
    std::vector<float> h_logits_f32(M * E);
    for (size_t i = 0; i < h_logits_bf16.size(); ++i) {
        h_logits_bf16[i] = f32_to_bf16_rn_host(dist(rng));
        h_logits_f32[i] = bf16_to_f32_host(h_logits_bf16[i]);
    }
    // Row 0: exact tie across 12 experts; lower IDs must win deterministically.
    for (int e = 0; e < E; ++e) {
        h_logits_bf16[e] = f32_to_bf16_rn_host(-10.0f);
        h_logits_f32[e] = bf16_to_f32_host(h_logits_bf16[e]);
    }
    for (int e : {5, 2, 100, 7, 1, 200, 3, 9, 4, 8, 6, 0}) {
        h_logits_bf16[e] = f32_to_bf16_rn_host(4.25f);
        h_logits_f32[e] = bf16_to_f32_host(h_logits_bf16[e]);
    }
    // Row 1: large shift for softmax stability.
    for (int e = 0; e < E; ++e) {
        h_logits_bf16[E + e] = f32_to_bf16_rn_host(1000.0f + float(e) * 0.5f);
        h_logits_f32[E + e] = bf16_to_f32_host(h_logits_bf16[E + e]);
    }
    // Row 2: exact tie between -0.0 (0x8000) and +0.0 (0x0000); lower IDs must win!
    for (int e = 0; e < E; ++e) {
        h_logits_bf16[2 * E + e] = f32_to_bf16_rn_host(-5.0f);
        h_logits_f32[2 * E + e] = bf16_to_f32_host(h_logits_bf16[2 * E + e]);
    }
    for (int e : {0, 4, 8, 12, 16, 20}) {
        h_logits_bf16[2 * E + e] = 0x8000u;  // -0.0
        h_logits_f32[2 * E + e] = -0.0f;
    }
    for (int e : {1, 5, 9, 13, 17, 21}) {
        h_logits_bf16[2 * E + e] = 0x0000u;  // +0.0
        h_logits_f32[2 * E + e] = 0.0f;
    }

    std::vector<int32_t> ref_ids(M * 8);
    std::vector<float> ref_w(M * 8), ref_m(M);
    router_topk_host(h_logits_f32.data(), M, ref_ids.data(), ref_w.data(), ref_m.data());

    DevBuf<uint16_t> d_logits(M * E);
    DevBuf<int32_t> d_ids(M * 8);
    DevBuf<float> d_w(M * 8), d_m(M);
    d_logits.upload(h_logits_bf16, stream);

    launch_moe_router_topk(reinterpret_cast<const __nv_bfloat16*>(d_logits.ptr),
                           M, d_ids.ptr, d_w.ptr, d_m.ptr, stream);
    const auto got_ids = d_ids.download(stream);
    const auto got_w = d_w.download(stream);
    const auto got_m = d_m.download(stream);

    CHECK(got_ids == ref_ids);
    const auto ws = compare_f32(got_w, ref_w);
    const auto ms = compare_f32(got_m, ref_m);
    CHECK(ws.max_abs < 2e-5f);
    CHECK(ms.max_abs < 1e-4f);

    // Also test margins == nullptr template specialization.
    CUDA_OK(cudaMemsetAsync(d_ids.ptr, 0xCC, d_ids.bytes, stream));
    CUDA_OK(cudaMemsetAsync(d_w.ptr, 0xCC, d_w.bytes, stream));
    launch_moe_router_topk(reinterpret_cast<const __nv_bfloat16*>(d_logits.ptr),
                           M, d_ids.ptr, d_w.ptr, nullptr, stream);
    CHECK(d_ids.download(stream) == ref_ids);
    CHECK(compare_f32(d_w.download(stream), ref_w).max_abs < 2e-5f);
    std::printf("  router_topk_gpu: PASS (exact IDs incl -0/+0 ties & no-margin, w_max_abs=%.3e, m_max_abs=%.3e)\n",
                ws.max_abs, ms.max_abs);
}

void test_quant_fp8_128_gpu(cudaStream_t stream) {
    constexpr int M = 8;
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int KB = K / MoeConfig::kBlockSize;
    std::mt19937 rng(1002);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    std::vector<uint16_t> h_x_bf16(M * K);
    std::vector<float> h_x_f32(M * K);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16_rn_host(dist(rng));
        h_x_f32[i] = bf16_to_f32_host(h_x_bf16[i]);
    }
    // Zero block & outlier block.
    std::fill(h_x_bf16.begin(), h_x_bf16.begin() + 128, uint16_t(0));
    std::fill(h_x_f32.begin(), h_x_f32.begin() + 128, 0.0f);
    h_x_bf16[128] = f32_to_bf16_rn_host(10000.0f);
    h_x_f32[128] = bf16_to_f32_host(h_x_bf16[128]);
    h_x_bf16[129] = f32_to_bf16_rn_host(-10000.0f);
    h_x_f32[129] = bf16_to_f32_host(h_x_bf16[129]);

    std::vector<uint8_t> ref_q(M * K);
    std::vector<float> ref_s(M * KB), ref_dq(M * K);
    quantize_fp8_128_host(h_x_f32.data(), M, K, ref_q.data(), ref_s.data(), QuantMode::Fused);
    dequantize_fp8_128_host(ref_q.data(), ref_s.data(), M, K, ref_dq.data());

    DevBuf<uint16_t> d_x(M * K + 8);  // +8 BF16 (+16B) for v4 fallback, +4 BF16 (+8B) for u2 fallback
    DevBuf<uint8_t> d_q(M * K + 16);
    DevBuf<float> d_s(M * KB);
    d_x.upload_bytes(h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), stream);
    launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                             M, K, d_q.ptr, d_s.ptr, stream);
    std::vector<uint8_t> got_q(M * K);
    CUDA_OK(cudaMemcpyAsync(got_q.data(), d_q.ptr, got_q.size(), cudaMemcpyDeviceToHost, stream));
    const auto got_s = d_s.download(stream);

    for (uint8_t code : got_q) CHECK((code & 0x7F) != 0x7F);
    const auto ss = compare_f32(got_s, ref_s);
    CHECK(ss.rel_l2 < 1e-6);
    std::vector<float> got_dq(M * K);
    dequantize_fp8_128_host(got_q.data(), got_s.data(), M, K, got_dq.data());
    const auto ds = compare_f32(got_dq, ref_dq);
    CHECK(ds.rel_l2 < 1e-3);

    // Exercise 16B-aligned-not-32B-aligned v4 fallback (+16B) and 8B-aligned u2 fallback (+8B).
    for (int byte_off : {16, 8}) {
        const int bf16_off = byte_off / 2;
        CUDA_OK(cudaMemcpyAsync(d_x.ptr + bf16_off, h_x_bf16.data(),
                                h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemsetAsync(d_q.ptr, 0x55, d_q.bytes, stream));
        CUDA_OK(cudaMemsetAsync(d_s.ptr, 0x55, d_s.bytes, stream));
        launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + bf16_off),
                                 M, K, d_q.ptr + byte_off, d_s.ptr, stream);
        std::vector<uint8_t> fb_q(M * K);
        CUDA_OK(cudaMemcpyAsync(fb_q.data(), d_q.ptr + byte_off, fb_q.size(), cudaMemcpyDeviceToHost, stream));
        const auto fb_s = d_s.download(stream);
        CHECK(fb_q == got_q);
        CHECK(compare_f32(fb_s, got_s).max_abs == 0.0f);
    }

    // Odd total_groups (m=1, k=128 -> total_groups=1; m=1, k=384 -> total_groups=3)
    // exercises partial-warp sub-warp masks in v8 (8-lane) and v4 (16-lane) under SM120 ITS.
    for (int k_odd : {128, 384}) {
        const int grps = k_odd / MoeConfig::kBlockSize;
        std::vector<uint8_t> oref_q(k_odd);
        std::vector<float> oref_s(grps);
        quantize_fp8_128_host(h_x_f32.data() + 256, 1, k_odd, oref_q.data(), oref_s.data(), QuantMode::Fused);
        std::vector<uint8_t> first_q;
        std::vector<float> first_s;
        for (int byte_off : {0, 16, 8}) {
            const int bf16_off = byte_off / 2;
            CUDA_OK(cudaMemcpyAsync(d_x.ptr + bf16_off, h_x_bf16.data() + 256,
                                    size_t(k_odd) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemsetAsync(d_q.ptr, 0x55, size_t(k_odd + 16), stream));
            CUDA_OK(cudaMemsetAsync(d_s.ptr, 0x55, size_t(grps) * sizeof(float), stream));
            launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + bf16_off),
                                     1, k_odd, d_q.ptr + byte_off, d_s.ptr, stream);
            std::vector<uint8_t> oq(k_odd);
            std::vector<float> os(grps);
            CUDA_OK(cudaMemcpyAsync(oq.data(), d_q.ptr + byte_off, k_odd, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(os.data(), d_s.ptr, size_t(grps) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(compare_f32(os, oref_s).rel_l2 < 1e-6);
            if (byte_off == 0) {
                first_q = oq;
                first_s = os;
            } else {
                CHECK(oq == first_q);
                CHECK(compare_f32(os, first_s).max_abs == 0.0f);
            }
        }
    }
    std::printf("  quant_fp8_128_gpu (v8 + v4 + u2 + odd total_groups): PASS (scale_rel_l2=%.3e, dequant_rel_l2=%.3e)\n",
                ss.rel_l2, ds.rel_l2);
}

void test_silu_and_shared_gate_gpu(cudaStream_t stream) {
    std::mt19937 rng(1003);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    // 1. silu_and_mul_bf16: 32B-aligned v8 + 16B-aligned v4 fallback + scalar fallback.
    {
        constexpr int M = 8, I = MoeConfig::kIntermediateSize;
        std::vector<uint16_t> h_gu(M * 2 * I);
        for (auto& v : h_gu) v = f32_to_bf16_rn_host(dist(rng));
        std::vector<uint16_t> ref(M * I);
        silu_and_mul_bf16_host(h_gu.data(), M, I, ref.data());
        DevBuf<uint16_t> d_gu(h_gu.size() + 8), d_out(ref.size() + 8);
        d_gu.upload_bytes(h_gu.data(), h_gu.size() * sizeof(uint16_t), stream);
        launch_moe_silu_and_mul_bf16(reinterpret_cast<const __nv_bfloat16*>(d_gu.ptr),
                                     M, I, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream);
        std::vector<uint16_t> got(ref.size());
        CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr, ref.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto st = compare_bf16(got, ref);
        CHECK(st.max_ulp <= 1);

        // Exercise 16B-aligned-not-32B-aligned v4 fallback (+8 BF16 = +16B) and scalar fallback (+1 BF16 = +2B).
        for (int off : {8, 1}) {
            CUDA_OK(cudaMemcpyAsync(d_gu.ptr + off, h_gu.data(), h_gu.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemsetAsync(d_out.ptr, 0x55, d_out.bytes, stream));
            launch_moe_silu_and_mul_bf16(reinterpret_cast<const __nv_bfloat16*>(d_gu.ptr + off),
                                         M, I, reinterpret_cast<__nv_bfloat16*>(d_out.ptr + off), stream);
            std::vector<uint16_t> fb(ref.size());
            CUDA_OK(cudaMemcpyAsync(fb.data(), d_out.ptr + off, ref.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(fb == got);
        }
        std::printf("  silu_and_mul_bf16_gpu (v8 + v4 + scalar fallback): PASS (max_ulp=%d, rel_l2=%.3e)\n",
                    st.max_ulp, st.rel_l2);
    }

    // 2. shared_gate_kernel (M = 1, 7, 8, 9, 37, 128): 32B-aligned v8 + 16B-aligned v4 fallback.
    constexpr int K = MoeConfig::kHiddenSize;
    std::vector<uint16_t> h_w(K);
    for (auto& v : h_w) v = f32_to_bf16_rn_host(dist(rng) * 0.1f);
    DevBuf<uint16_t> d_w(K + 8);  // +8 BF16 (+16B) allows testing 16B-aligned v4 fallback
    d_w.upload_bytes(h_w.data(), h_w.size() * sizeof(uint16_t), stream);

    for (int m : {1, 7, 8, 9, 37, 128}) {
        std::vector<uint16_t> h_x(size_t(m) * K);
        for (auto& v : h_x) v = f32_to_bf16_rn_host(dist(rng));
        std::vector<uint16_t> ref(m);
        for (int r = 0; r < m; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < K; ++c) {
                acc += bf16_to_f32_host(h_x[size_t(r) * K + c]) * bf16_to_f32_host(h_w[c]);
            }
            ref[r] = f32_to_bf16_rn_host(acc);
        }
        DevBuf<uint16_t> d_x(h_x.size() + 8), d_out(m);
        d_x.upload_bytes(h_x.data(), h_x.size() * sizeof(uint16_t), stream);
        launch_moe_shared_gate(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                               reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                               m, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream);
        const auto got = d_out.download(stream);
        CHECK(compare_bf16(got, ref).max_ulp <= 1);

        // Exercise 16B-aligned-not-32B-aligned v4 fallback (+16B offset = +8 BF16).
        if (m == 9 || m == 37) {
            CUDA_OK(cudaMemcpyAsync(d_x.ptr + 8, h_x.data(), h_x.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemsetAsync(d_out.ptr, 0x55, d_out.bytes, stream));
            launch_moe_shared_gate(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + 8),
                                   reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                                   m, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream);
            CHECK(compare_bf16(d_out.download(stream), ref).max_ulp <= 1);
        }
    }
    std::printf("  shared_gate_gpu (M=1,7,8,9,37,128; v8 + v4 fallback): PASS (max_ulp<=1)\n");
}

void test_unpermute_reduce_gpu(cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int TopK = MoeConfig::kTopK;
    std::mt19937 rng(1004);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (int m : {1, 8, 32, 65}) {
        const int total = m * TopK;
        std::vector<uint16_t> h_down(size_t(total) * K);
        std::vector<float> h_down_f32(size_t(total) * K);
        for (size_t i = 0; i < h_down.size(); ++i) {
            h_down[i] = f32_to_bf16_rn_host(dist(rng));
            h_down_f32[i] = bf16_to_f32_host(h_down[i]);
        }
        std::vector<int32_t> inv_map(total);
        std::iota(inv_map.begin(), inv_map.end(), 0);
        std::shuffle(inv_map.begin(), inv_map.end(), rng);
        std::vector<float> dummy_w(total, 1.0f);

        std::vector<uint16_t> ref(size_t(m) * K);
        weighted_unpermute_reduce_host(h_down_f32.data(), inv_map.data(), dummy_w.data(),
                                       m, K, /*pre_weighted=*/true, ref.data());

        DevBuf<uint16_t> d_down(h_down.size() + 8), d_out(ref.size() + 8);
        DevBuf<int32_t> d_inv(inv_map.size());
        d_down.upload_bytes(h_down.data(), h_down.size() * sizeof(uint16_t), stream);
        d_inv.upload(inv_map, stream);
        launch_moe_unpermute_reduce(reinterpret_cast<const __nv_bfloat16*>(d_down.ptr),
                                    d_inv.ptr, m,
                                    reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream);
        std::vector<uint16_t> got(ref.size());
        CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr, ref.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        CHECK(compare_bf16(got, ref).max_ulp == 0);  // bit-exact FP32 accumulation order!

        // Exercise 16B-aligned-not-32B-aligned v4 fallback (+16B offset = +8 BF16).
        if (m == 8 || m == 65) {
            CUDA_OK(cudaMemcpyAsync(d_down.ptr + 8, h_down.data(), h_down.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemsetAsync(d_out.ptr, 0x55, d_out.bytes, stream));
            launch_moe_unpermute_reduce(reinterpret_cast<const __nv_bfloat16*>(d_down.ptr + 8),
                                        d_inv.ptr, m,
                                        reinterpret_cast<__nv_bfloat16*>(d_out.ptr + 8), stream);
            CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr + 8, ref.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(compare_bf16(got, ref).max_ulp == 0);
        }
    }
    std::printf("  unpermute_reduce_gpu (M=1,8,32,65; v8 + v4 fallback): PASS (bit-exact 0 ULP)\n");
}

TestExperts make_test_experts(cudaStream_t stream) {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> w_dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> s_dist(0.02f, 0.2f);
    const auto& lut = e4m3_lut();

    TestExperts ex;
    ex.h_w13.resize(size_t(kNumTestExperts) * MoeExpertSoaLayout::kW13ExpertBytes);
    ex.h_w13_s.resize(size_t(kNumTestExperts) * MoeExpertSoaLayout::kW13ScaleExpertElems);
    ex.h_w2.resize(size_t(kNumTestExperts) * MoeExpertSoaLayout::kW2ExpertBytes);
    ex.h_w2_s.resize(size_t(kNumTestExperts) * MoeExpertSoaLayout::kW2ScaleExpertElems);
    ex.h_w13_f32.resize(ex.h_w13.size());
    ex.h_w2_f32.resize(ex.h_w2.size());

    for (size_t i = 0; i < ex.h_w13.size(); ++i) {
        ex.h_w13[i] = e4m3fn_encode_host(w_dist(rng));
        ex.h_w13_f32[i] = lut[ex.h_w13[i]];
    }
    for (auto& s : ex.h_w13_s) s = s_dist(rng);
    for (size_t i = 0; i < ex.h_w2.size(); ++i) {
        ex.h_w2[i] = e4m3fn_encode_host(w_dist(rng));
        ex.h_w2_f32[i] = lut[ex.h_w2[i]];
    }
    for (auto& s : ex.h_w2_s) s = s_dist(rng);

    ex.d_w13.alloc(ex.h_w13.size());
    ex.d_w13_s.alloc(ex.h_w13_s.size());
    ex.d_w2.alloc(ex.h_w2.size());
    ex.d_w2_s.alloc(ex.h_w2_s.size());
    ex.d_w13.upload(ex.h_w13, stream);
    ex.d_w13_s.upload(ex.h_w13_s, stream);
    ex.d_w2.upload(ex.h_w2, stream);
    ex.d_w2_s.upload(ex.h_w2_s, stream);
    return ex;
}

void test_decode_and_prefill_parity(const TestExperts& ex, cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int KB = MoeConfig::kHiddenBlocks;
    constexpr int IB = MoeConfig::kInterBlocks;
    constexpr int TopK = MoeConfig::kTopK;
    constexpr int kMaxM = 32;

    std::mt19937 rng(3030);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> w_dist(0.1f, 1.0f);

    const auto ws_layout = moe_workspace_plan(kMaxM, MoeConfig::kDefaultTileM);
    DevBuf<uint8_t> d_ws_mem(ws_layout.total_bytes);
    MoeWorkspace ws = MoeWorkspace::bind(d_ws_mem.ptr, ws_layout);
    DevBuf<uint16_t> d_out(size_t(kMaxM) * K);
    DevBuf<uint8_t> d_a1_q(size_t(kMaxM) * K);
    DevBuf<float> d_a1_s(size_t(kMaxM) * KB);
    DevBuf<int32_t> d_top_ids(size_t(kMaxM) * TopK);
    DevBuf<float> d_top_w(size_t(kMaxM) * TopK);

    // 1. Decode numerical match: M = 1, 2, 4, 8, 16 (covers M=1 Split-K=2 1024T + M=2..8 512T)
    for (int m : {1, 2, 4, 8, 16}) {
        std::vector<float> h_x(size_t(m) * K);
        for (auto& v : h_x) v = x_dist(rng);
        std::vector<uint8_t> h_a1_q(size_t(m) * K);
        std::vector<float> h_a1_s(size_t(m) * KB);
        quantize_fp8_128_host(h_x.data(), m, K, h_a1_q.data(), h_a1_s.data(), QuantMode::Fused);

        std::vector<int32_t> h_ids(size_t(m) * TopK);
        std::vector<float> h_w(size_t(m) * TopK);
        for (int t = 0; t < m; ++t) {
            float sum = 0.0f;
            for (int r = 0; r < TopK; ++r) {
                h_ids[t * TopK + r] = (t + r) & 1;  // exercises both experts 0 and 1
                h_w[t * TopK + r] = w_dist(rng);
                sum += h_w[t * TopK + r];
            }
            for (int r = 0; r < TopK; ++r) h_w[t * TopK + r] /= sum;
        }

        std::vector<float> ref_a2_s;
        const auto cache = RoutedCpuCache::build(ex, h_a1_q, h_a1_s, m);
        const auto ref_out = cache.combine(h_ids, h_w, &ref_a2_s);

        d_a1_q.upload_bytes(h_a1_q.data(), h_a1_q.size(), stream);
        d_a1_s.upload_bytes(h_a1_s.data(), h_a1_s.size() * sizeof(float), stream);
        d_top_ids.upload_bytes(h_ids.data(), h_ids.size() * sizeof(int32_t), stream);
        d_top_w.upload_bytes(h_w.data(), h_w.size() * sizeof(float), stream);
        CUDA_OK(cudaMemsetAsync(d_out.ptr, 0x55, size_t(m) * K * sizeof(uint16_t), stream));

        launch_moe_decode(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                          d_a1_q.ptr, d_a1_s.ptr, d_top_ids.ptr, d_top_w.ptr, m,
                          ws.a2_q, ws.a2_scales,
                          reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream);

        std::vector<uint16_t> got_out(size_t(m) * K);
        std::vector<float> got_a2_s(size_t(m) * TopK * IB);
        CUDA_OK(cudaMemcpyAsync(got_out.data(), d_out.ptr, got_out.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(got_a2_s.data(), ws.a2_scales, got_a2_s.size() * sizeof(float),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));

        const auto st_s = compare_f32(got_a2_s, ref_a2_s);
        const auto st_o = compare_bf16(got_out, ref_out);
        CHECK(st_s.rel_l2 < 1e-4);
        CHECK(st_o.rel_l2 < 1e-2);
        std::printf("  decode_gpu (M=%d): PASS (a2_s_rel=%.3e, out_rel=%.3e, max_ulp=%d)\n",
                    m, st_s.rel_l2, st_o.rel_l2, st_o.max_ulp);
    }

    // 2. Prefill tile16 / tile32 / tile64 numerical match across boundary tile counts!
    // M = 16 -> 128 assignments across experts 0 & 1.
    // Cases:
    //   e0=1  e1=127 -> tests count=1 (tile16/32/64), count=15 (tile16), count=31 (tile32), count=63 (tile64)
    //   e0=8  e1=120 -> tests half-tile upper boundary count=8 (tile16)
    //   e0=16 e1=112 -> tests count=16 (tile16/32/64)
    //   e0=33 e1=95  -> tests count=1 (tile32 pass1), count=33 (tile64 pass1), count=31 (tile64)
    //   e0=64 e1=64  -> tests full tile64, 2x full tile32, 4x full tile16
    constexpr int M = 16;
    std::vector<float> h_x(size_t(M) * K);
    for (auto& v : h_x) v = x_dist(rng);
    std::vector<uint8_t> h_a1_q(size_t(M) * K);
    std::vector<float> h_a1_s(size_t(M) * KB);
    quantize_fp8_128_host(h_x.data(), M, K, h_a1_q.data(), h_a1_s.data(), QuantMode::Fused);
    d_a1_q.upload_bytes(h_a1_q.data(), h_a1_q.size(), stream);
    d_a1_s.upload_bytes(h_a1_s.data(), h_a1_s.size() * sizeof(float), stream);

    const auto prefill_cache = RoutedCpuCache::build(ex, h_a1_q, h_a1_s, M);
    for (int e0_count : {1, 5, 8, 13, 16, 17, 32, 33, 64}) {
        std::vector<int32_t> h_ids(size_t(M) * TopK);
        std::vector<float> h_w(size_t(M) * TopK);
        for (int p = 0; p < M * TopK; ++p) h_ids[p] = (p < e0_count) ? 0 : 1;
        // Shuffle assignments so indirect token gather and unpermute_reduce are non-trivial.
        std::shuffle(h_ids.begin(), h_ids.end(), rng);
        for (int t = 0; t < M; ++t) {
            float sum = 0.0f;
            for (int r = 0; r < TopK; ++r) {
                h_w[t * TopK + r] = w_dist(rng);
                sum += h_w[t * TopK + r];
            }
            for (int r = 0; r < TopK; ++r) h_w[t * TopK + r] /= sum;
        }
        const auto ref_out = prefill_cache.combine(h_ids, h_w);

        d_top_ids.upload_bytes(h_ids.data(), h_ids.size() * sizeof(int32_t), stream);
        d_top_w.upload_bytes(h_w.data(), h_w.size() * sizeof(float), stream);

        std::vector<uint16_t> out_tile8;
        std::vector<uint16_t> out_tile32;
        for (int tile_m : {8, 16, 32, 64}) {
            CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xAA, d_out.bytes, stream));
            CUDA_OK(cudaMemsetAsync(ws.down_sorted, 0x77,
                                    size_t(M) * TopK * K * sizeof(uint16_t), stream));
            launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                               d_a1_q.ptr, d_a1_s.ptr, d_top_ids.ptr, d_top_w.ptr,
                               M, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                               stream, tile_m);
            std::vector<uint16_t> got(size_t(M) * K);
            CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr, got.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            const auto st = compare_bf16(got, ref_out);
            CHECK(st.rel_l2 < 1e-2);
            if (tile_m == 8) {
                out_tile8 = got;
            } else if (tile_m == 16) {
                // tile16 (FMA + noshuf / optional sequential Mode 1) vs tile8 (separate mul+add)
                // FP32 reassociation before E4M3 quant tolerance (same contract as tile32 vs tile8).
                const auto cross = compare_bf16(got, out_tile8);
                if (cross.rel_l2 >= 1e-4) {
                    std::fprintf(stderr, "tile16 vs tile8 e0=%d rel_l2=%.3e max_abs=%.3e max_ulp=%d\n",
                                 e0_count, cross.rel_l2, cross.max_abs, cross.max_ulp);
                }
                CHECK(cross.rel_l2 < 1e-4);
            } else if (tile_m == 32) {
                out_tile32 = got;
                // Sequential (tile32) vs Split-K=2 (tile8) FP32 reassociation tolerance.
                const auto cross = compare_bf16(got, out_tile8);
                CHECK(cross.rel_l2 < 1e-4);
            } else {
                // Both tile32 and tile64 use sequential FP32 reduction -> <= 1 ULP.
                const auto cross_seq = compare_bf16(got, out_tile32);
                CHECK(cross_seq.max_ulp <= 1);
                const auto cross = compare_bf16(got, out_tile8);
                CHECK(cross.rel_l2 < 1e-4);
            }
            if (e0_count == 33) {
                std::printf("  prefill_gpu tile%d (e0=%d,e1=%d): PASS (rel_l2=%.3e, max_ulp=%d)\n",
                            tile_m, e0_count, M * TopK - e0_count, st.rel_l2, st.max_ulp);
            }
        }
    }
    std::printf("  prefill_gpu boundary sweep {1,5,8,13,16,17,32,33,64} x tile{8,16,32,64}: PASS\n");

    // 2b. Small-M deduplicated verify numerical match: M = 4, 6, 12, 16 (auto tile8 + down_tile8 vs tile16).
    for (int m_small : {4, 6, 12, 16}) {
        std::vector<float> h_xs(size_t(m_small) * K);
        for (auto& v : h_xs) v = x_dist(rng);
        std::vector<uint8_t> h_a1_qs(size_t(m_small) * K);
        std::vector<float> h_a1_ss(size_t(m_small) * KB);
        quantize_fp8_128_host(h_xs.data(), m_small, K, h_a1_qs.data(), h_a1_ss.data(), QuantMode::Fused);

        std::vector<int32_t> h_ids(size_t(m_small) * TopK);
        std::vector<float> h_w(size_t(m_small) * TopK);
        for (int t = 0; t < m_small; ++t) {
            float sum = 0.0f;
            for (int r = 0; r < TopK; ++r) {
                // Non-uniform correlated skew across experts {0, 1} exercising count <= 8 and > 8 splits.
                h_ids[size_t(t) * TopK + r] = ((t * 5 + r) % 3 == 0) ? 0 : 1;
                h_w[size_t(t) * TopK + r] = w_dist(rng);
                sum += h_w[size_t(t) * TopK + r];
            }
            for (int r = 0; r < TopK; ++r) h_w[size_t(t) * TopK + r] /= sum;
        }
        const auto cache_s = RoutedCpuCache::build(ex, h_a1_qs, h_a1_ss, m_small);
        const auto ref_s = cache_s.combine(h_ids, h_w);

        d_a1_q.upload_bytes(h_a1_qs.data(), h_a1_qs.size(), stream);
        d_a1_s.upload_bytes(h_a1_ss.data(), h_a1_ss.size() * sizeof(float), stream);
        d_top_ids.upload_bytes(h_ids.data(), h_ids.size() * sizeof(int32_t), stream);
        d_top_w.upload_bytes(h_w.data(), h_w.size() * sizeof(float), stream);

        // Auto-selected deduplicated path (forced_tile_m = 0 -> tile8 for M <= 6).
        CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xBB, size_t(m_small) * K * sizeof(uint16_t), stream));
        launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                           d_a1_q.ptr, d_a1_s.ptr, d_top_ids.ptr, d_top_w.ptr,
                           m_small, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream, 0);
        std::vector<uint16_t> got_auto(size_t(m_small) * K);
        CUDA_OK(cudaMemcpyAsync(got_auto.data(), d_out.ptr, got_auto.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto st_auto = compare_bf16(got_auto, ref_s);
        CHECK(st_auto.rel_l2 < 1e-2);

        // Cross-check against tile16.
        CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xBB, size_t(m_small) * K * sizeof(uint16_t), stream));
        launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                           d_a1_q.ptr, d_a1_s.ptr, d_top_ids.ptr, d_top_w.ptr,
                           m_small, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream, 16);
        std::vector<uint16_t> got_t16(size_t(m_small) * K);
        CUDA_OK(cudaMemcpyAsync(got_t16.data(), d_out.ptr, got_t16.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto cross = compare_bf16(got_auto, got_t16);
        if (cross.rel_l2 >= 1e-4) {
            std::fprintf(stderr, "dedup_small_m M=%d rel_l2=%.3e max_abs=%.3e max_ulp=%d\n",
                         m_small, cross.rel_l2, cross.max_abs, cross.max_ulp);
        }
        CHECK(cross.rel_l2 < 1e-4);
        std::printf("  dedup_small_m_gpu (M=%d, auto tile8 vs tile16): PASS (rel_l2=%.3e, cross_rel=%.3e, cross_ulp=%d)\n",
                    m_small, st_auto.rel_l2, cross.rel_l2, cross.max_ulp);
    }

    // 3. M=34 (total=272 <= 512 -> fused 1-CTA bucket+permute) AND M=66 (total=528 > 512 ->
    //    count_experts/permute_tokens v8+v4+scalar) prefill numerical match across tile16 & tile32!
    for (int m_test : {34, 66}) {
        const auto ws_t_layout = moe_workspace_plan(m_test, MoeConfig::kDefaultTileM);
        DevBuf<uint8_t> d_ws_t_mem(ws_t_layout.total_bytes);
        MoeWorkspace ws_t = MoeWorkspace::bind(d_ws_t_mem.ptr, ws_t_layout);
        DevBuf<uint16_t> d_out_t(size_t(m_test) * K);
        DevBuf<uint8_t> d_a1_q_t(size_t(m_test) * K);
        DevBuf<float> d_a1_s_t(size_t(m_test) * KB);
        DevBuf<int32_t> d_ids_t(size_t(m_test) * TopK + 4);
        DevBuf<float> d_w_t(size_t(m_test) * TopK + 4);

        std::vector<float> h_x(size_t(m_test) * K);
        for (auto& v : h_x) v = x_dist(rng);
        std::vector<uint8_t> h_a1_q(size_t(m_test) * K);
        std::vector<float> h_a1_s(size_t(m_test) * KB);
        quantize_fp8_128_host(h_x.data(), m_test, K, h_a1_q.data(), h_a1_s.data(), QuantMode::Fused);

        std::vector<int32_t> h_ids(size_t(m_test) * TopK);
        std::vector<float> h_w(size_t(m_test) * TopK);
        // Skew expert 0 to 17 assignments (tests tile32 count=17 > 16!) and expert 1 to the rest.
        for (int p = 0; p < m_test * TopK; ++p) h_ids[p] = (p < 17) ? 0 : 1;
        std::shuffle(h_ids.begin(), h_ids.end(), rng);
        for (int t = 0; t < m_test; ++t) {
            float sum = 0.0f;
            for (int r = 0; r < TopK; ++r) {
                h_w[size_t(t) * TopK + r] = w_dist(rng);
                sum += h_w[size_t(t) * TopK + r];
            }
            for (int r = 0; r < TopK; ++r) h_w[size_t(t) * TopK + r] /= sum;
        }

        const auto cache_t = RoutedCpuCache::build(ex, h_a1_q, h_a1_s, m_test);
        const auto ref_t = cache_t.combine(h_ids, h_w);

        d_a1_q_t.upload_bytes(h_a1_q.data(), h_a1_q.size(), stream);
        d_a1_s_t.upload_bytes(h_a1_s.data(), h_a1_s.size() * sizeof(float), stream);

        std::vector<uint16_t> ref_t16;
        std::vector<uint16_t> ref_t32;
        for (int off : {0, 4, 1}) {  // 32B-aligned v8, 16B-aligned v4, 4B-aligned scalar
            CUDA_OK(cudaMemcpyAsync(d_ids_t.ptr + off, h_ids.data(), h_ids.size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_w_t.ptr + off, h_w.data(), h_w.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            for (int tile_m : {16, 32}) {
                CUDA_OK(cudaMemsetAsync(d_out_t.ptr, 0xCC, d_out_t.bytes, stream));
                CUDA_OK(cudaMemsetAsync(ws_t.expert_counts, 0xDD,
                                        size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
                launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                   d_a1_q_t.ptr, d_a1_s_t.ptr, d_ids_t.ptr + off, d_w_t.ptr + off,
                                   m_test, ws_t, reinterpret_cast<__nv_bfloat16*>(d_out_t.ptr), stream, tile_m);
                const auto got_t = d_out_t.download(stream);
                const auto st_t = compare_bf16(got_t, ref_t);
                CHECK(st_t.rel_l2 < 1e-2);
                if (tile_m == 16) {
                    if (off == 0) {
                        ref_t16 = got_t;
                    } else {
                        CHECK(compare_bf16(got_t, ref_t16).max_ulp <= 1);
                    }
                } else {
                    if (off == 0) {
                        ref_t32 = got_t;
                        const auto cross = compare_bf16(got_t, ref_t16);
                        CHECK(cross.rel_l2 < 1e-4);
                    } else {
                        CHECK(compare_bf16(got_t, ref_t32).max_ulp <= 1);
                    }
                }
            }
        }
        std::printf("  prefill_gpu M=%d (%s x tile16/tile32): PASS (aligned parity<=1 ULP)\n",
                    m_test, m_test <= 64 ? "fused_bucket<=512" : "count/permute v8+v4+scalar");
    }
}

void test_cuda_graph_overwrite_coherence(const TestExperts& ex, cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int E = MoeConfig::kNumExperts;
    constexpr int TopK = MoeConfig::kTopK;
    constexpr int kMaxM = 16;

    std::mt19937 rng(4040);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::normal_distribution<float> l_dist(0.0f, 2.0f);

    const auto ws_layout = moe_workspace_plan(kMaxM, MoeConfig::kDefaultTileM);
    DevBuf<uint8_t> d_ws_mem(ws_layout.total_bytes);
    MoeWorkspace ws = MoeWorkspace::bind(d_ws_mem.ptr, ws_layout);
    DevBuf<uint16_t> d_x(size_t(kMaxM) * K);
    DevBuf<uint16_t> d_logits(size_t(kMaxM) * E);
    DevBuf<uint16_t> d_out(size_t(kMaxM) * K);
    DevBuf<uint16_t> d_gate_w(K);
    DevBuf<uint16_t> d_gate_out(kMaxM);

    std::vector<uint16_t> h_gate_w(K);
    for (auto& v : h_gate_w) v = f32_to_bf16_rn_host(x_dist(rng) * 0.1f);
    d_gate_w.upload(h_gate_w, stream);

    struct InputSet {
        std::vector<uint16_t> x;
        std::vector<uint16_t> logits;
        std::vector<uint16_t> gate_ref;
    };
    auto make_inputs = [&](int m, int seed_offset) {
        std::mt19937 lrng(5000 + seed_offset);
        InputSet s;
        s.x.resize(size_t(m) * K);
        s.logits.resize(size_t(m) * E);
        s.gate_ref.resize(m);
        for (auto& v : s.x) v = f32_to_bf16_rn_host(x_dist(lrng));
        for (int t = 0; t < m; ++t) {
            for (int e = 0; e < E; ++e) {
                // Only experts 0 and 1 can win top-8? No: router_topk picks top-8 from 256!
                // Give experts 0..1 high logits ONLY? Wait: routed test needs top_ids in {0, 1}!
                // So for graph coherence on routed kernels, we pass top_ids directly.
                s.logits[t * E + e] = f32_to_bf16_rn_host(l_dist(lrng));
            }
            float acc = 0.0f;
            for (int c = 0; c < K; ++c) {
                acc += bf16_to_f32_host(s.x[size_t(t) * K + c]) * bf16_to_f32_host(h_gate_w[c]);
            }
            s.gate_ref[t] = f32_to_bf16_rn_host(acc);
        }
        return s;
    };

    // Capture & replay A -> B -> C -> A for decode (M=1, M=4, M=8), dedup small-M (M=12),
    // and tile16/32/64 (M=16).
    // mode encoding: -1=decode_M1, 0=decode_M4, -8=decode_M8, 12=dedup_M12, 16/32/64=tile{16,32,64}_M16.
    for (int mode : {-1, 0, -8, 12, 16, 32, 64}) {
        const int m = (mode == -1) ? 1 : (mode == 0) ? 4 : (mode == -8) ? 8 : (mode == 12) ? 12 : 16;
        InputSet sets[3] = {make_inputs(m, (mode + 10) * 10 + 0),
                            make_inputs(m, (mode + 10) * 10 + 1),
                            make_inputs(m, (mode + 10) * 10 + 2)};
        std::vector<int32_t> id_sets[3];
        std::vector<float> w_sets[3];
        std::vector<uint16_t> refs[3];
        std::uniform_real_distribution<float> w_dist(0.1f, 1.0f);
        for (int s = 0; s < 3; ++s) {
            id_sets[s].resize(size_t(m) * TopK);
            w_sets[s].resize(size_t(m) * TopK);
            for (int t = 0; t < m; ++t) {
                float sum = 0.0f;
                for (int r = 0; r < TopK; ++r) {
                    // Vary routing drastically between sets A, B, C!
                    id_sets[s][t * TopK + r] = (s == 0) ? ((t + r) & 1) : (s == 1 ? 0 : 1);
                    w_sets[s][t * TopK + r] = w_dist(rng);
                    sum += w_sets[s][t * TopK + r];
                }
                for (int r = 0; r < TopK; ++r) w_sets[s][t * TopK + r] /= sum;
            }
            // Compute exact CPU ref using quantized x from GPU-equivalent Fused quant.
            std::vector<float> x_f32(size_t(m) * K);
            for (size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = bf16_to_f32_host(sets[s].x[i]);
            std::vector<uint8_t> a1_q(size_t(m) * K);
            std::vector<float> a1_s(size_t(m) * MoeConfig::kHiddenBlocks);
            quantize_fp8_128_host(x_f32.data(), m, K, a1_q.data(), a1_s.data(), QuantMode::Fused);
            // Also download GPU a1_q / a1_s once to distinguish quant midpoint flips from GEMM error.
            d_x.upload_bytes(sets[s].x.data(), sets[s].x.size() * sizeof(uint16_t), stream);
            launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                     m, K, ws.a1_q, ws.a1_scales, stream);
            std::vector<uint8_t> g_a1_q(a1_q.size());
            std::vector<float> g_a1_s(a1_s.size());
            CUDA_OK(cudaMemcpyAsync(g_a1_q.data(), ws.a1_q, g_a1_q.size(), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(g_a1_s.data(), ws.a1_scales, g_a1_s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            int q_flips = 0;
            for (size_t i = 0; i < a1_q.size(); ++i) if (g_a1_q[i] != a1_q[i]) ++q_flips;
            if (q_flips > 0) {
                std::printf("    [info] mode=%d s=%d: GPU vs CPU quant midpoint flips=%d/%zu\n",
                            mode, s, q_flips, a1_q.size());
            }
            const auto g_cache = RoutedCpuCache::build(ex, g_a1_q, g_a1_s, m);
            refs[s] = g_cache.combine(id_sets[s], w_sets[s]);
        }

        // Warmup once to ensure stream is ready for capture.
        d_x.upload_bytes(sets[0].x.data(), sets[0].x.size() * sizeof(uint16_t), stream);
        d_logits.upload_bytes(sets[0].logits.data(), sets[0].logits.size() * sizeof(uint16_t), stream);
        CUDA_OK(cudaMemcpyAsync(ws.top_ids, id_sets[0].data(), id_sets[0].size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(ws.top_weights, w_sets[0].data(), w_sets[0].size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaStreamSynchronize(stream));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                 m, K, ws.a1_q, ws.a1_scales, stream);
        launch_moe_shared_gate(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                               reinterpret_cast<const __nv_bfloat16*>(d_gate_w.ptr),
                               m, reinterpret_cast<__nv_bfloat16*>(d_gate_out.ptr), stream);
        if (mode == -1 || mode == 0 || mode == -8) {
            launch_moe_decode(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                              ws.a1_q, ws.a1_scales, ws.top_ids, ws.top_weights, m,
                              ws.a2_q, ws.a2_scales,
                              reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream);
        } else {
            const int forced_tile = (mode == 12) ? 0 : mode;
            launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                               ws.a1_q, ws.a1_scales, ws.top_ids, ws.top_weights, m,
                               ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream, forced_tile);
        }
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay sequence: A, B, C, A, B, C, A (7 replays overwriting all mutable buffers).
        std::vector<uint16_t> first_a_out;
        std::vector<uint16_t> first_a_gate;
        for (int rep = 0; rep < 7; ++rep) {
            const int s = rep % 3;
            d_x.upload_bytes(sets[s].x.data(), sets[s].x.size() * sizeof(uint16_t), stream);
            CUDA_OK(cudaMemcpyAsync(ws.top_ids, id_sets[s].data(), id_sets[s].size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(ws.top_weights, w_sets[s].data(), w_sets[s].size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaGraphLaunch(exec, stream));

            std::vector<uint16_t> got_out(size_t(m) * K);
            std::vector<uint16_t> got_gate(m);
            CUDA_OK(cudaMemcpyAsync(got_out.data(), d_out.ptr, got_out.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(got_gate.data(), d_gate_out.ptr, got_gate.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));

            const auto st_o = compare_bf16(got_out, refs[s]);
            const auto st_g = compare_bf16(got_gate, sets[s].gate_ref);
            if (!(st_o.rel_l2 < 1e-2)) {
                std::fprintf(stderr, "DEBUG graph fail: mode=%d rep=%d s=%d rel_l2=%.6e max_abs=%.6e max_ulp=%d\n",
                             mode, rep, s, st_o.rel_l2, st_o.max_abs, st_o.max_ulp);
            }
            CHECK(st_o.rel_l2 < 1e-2);
            CHECK(st_g.max_ulp <= 1);
            if (rep == 0) {
                first_a_out = got_out;
                first_a_gate = got_gate;
            } else if (s == 0) {
                CHECK(got_out == first_a_out);    // bit-exact determinism across replays!
                CHECK(got_gate == first_a_gate);
            }
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::printf("  cuda_graph_coherence (%s): PASS (7x overwrite A->B->C bit-exact)\n",
                    mode == -1 ? "decode_M1" : (mode == 0 ? "decode_M4" : (mode == -8 ? "decode_M8" : (mode == 12 ? "dedup_tile8_M12" : (mode == 16 ? "tile16_M16" : (mode == 32 ? "tile32_M16" : "tile64_M16"))))));
    }

    // Also capture & replay router_topk with overwritten logits (checks CONST=0!).
    {
        InputSet sets[2] = {make_inputs(kMaxM, 900), make_inputs(kMaxM, 901)};
        std::vector<int32_t> ref_ids[2];
        std::vector<float> ref_w[2];
        for (int s = 0; s < 2; ++s) {
            std::vector<float> lf(sets[s].logits.size());
            for (size_t i = 0; i < lf.size(); ++i) lf[i] = bf16_to_f32_host(sets[s].logits[i]);
            ref_ids[s].resize(size_t(kMaxM) * TopK);
            ref_w[s].resize(size_t(kMaxM) * TopK);
            router_topk_host(lf.data(), kMaxM, ref_ids[s].data(), ref_w[s].data(), nullptr);
        }
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_router_topk(reinterpret_cast<const __nv_bfloat16*>(d_logits.ptr),
                               kMaxM, ws.top_ids, ws.top_weights, nullptr, stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 6; ++rep) {
            const int s = rep & 1;
            d_logits.upload(sets[s].logits, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            std::vector<int32_t> got_ids(size_t(kMaxM) * TopK);
            std::vector<float> got_w(size_t(kMaxM) * TopK);
            CUDA_OK(cudaMemcpyAsync(got_ids.data(), ws.top_ids, got_ids.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(got_w.data(), ws.top_weights, got_w.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(got_ids == ref_ids[s]);
            CHECK(compare_f32(got_w, ref_w[s]).max_abs < 2e-5f);
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
        std::printf("  cuda_graph_coherence (router_topk_M16): PASS (6x overwrite exact IDs)\n");
    }
}

void test_determinism_stress_50x(const TestExperts& ex, cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int E = MoeConfig::kNumExperts;
    constexpr int I = MoeConfig::kIntermediateSize;
    constexpr int TopK = MoeConfig::kTopK;
    constexpr int kMaxM = 64;
    constexpr int kIters = 50;

    std::mt19937 rng(7070);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> w_dist(0.05f, 1.0f);

    const auto ws_layout = moe_workspace_plan(kMaxM, MoeConfig::kDefaultTileM);
    DevBuf<uint8_t> d_ws_mem(ws_layout.total_bytes);
    MoeWorkspace ws = MoeWorkspace::bind(d_ws_mem.ptr, ws_layout);
    DevBuf<uint16_t> d_x(size_t(kMaxM) * K);
    DevBuf<uint16_t> d_logits(size_t(kMaxM) * E);
    DevBuf<uint16_t> d_gate_w(K);
    DevBuf<uint16_t> d_gate_out(kMaxM);
    DevBuf<uint16_t> d_out(size_t(kMaxM) * K);

    std::vector<uint16_t> h_gate_w(K);
    for (auto& v : h_gate_w) v = f32_to_bf16_rn_host(dist(rng) * 0.1f);
    d_gate_w.upload(h_gate_w, stream);

    // Note: cuBLAS handle creation can allocate >16 MiB workspace on Blackwell, so we
    // exercise every non-cuBLAS stage of moe_forward (router_topk, quant_fp8_128,
    // bucket+prefix_sum+permute+grouped_gate_up+grouped_down+unpermute_reduce,
    // silu_and_mul_bf16, shared_gate) with 0xDE scratch poisoning between runs.
    for (int m : {1, 8, 12, 16, 25, 34, 64}) {
        std::vector<uint16_t> h_x(size_t(m) * K);
        for (auto& v : h_x) v = f32_to_bf16_rn_host(dist(rng));
        std::vector<uint16_t> h_logits(size_t(m) * E);
        for (int t = 0; t < m; ++t) {
            for (int e = 0; e < E; ++e) {
                h_logits[size_t(t) * E + e] = f32_to_bf16_rn_host(dist(rng));
            }
            // Inject ties on row 0 and last row to stress deterministic tie-breaking.
            if (t == 0 || t == m - 1) {
                for (int e : {0, 3, 7, 11, 15, 19, 23, 27, 31, 35}) {
                    h_logits[size_t(t) * E + e] = f32_to_bf16_rn_host(5.0f);
                }
            }
        }
        std::vector<int32_t> h_ids(size_t(m) * TopK);
        std::vector<float> h_w(size_t(m) * TopK);
        for (int t = 0; t < m; ++t) {
            float sum = 0.0f;
            for (int r = 0; r < TopK; ++r) {
                h_ids[size_t(t) * TopK + r] = (t * 3 + r) & 1;  // experts {0, 1}
                h_w[size_t(t) * TopK + r] = w_dist(rng);
                sum += h_w[size_t(t) * TopK + r];
            }
            for (int r = 0; r < TopK; ++r) h_w[size_t(t) * TopK + r] /= sum;
        }
        std::vector<uint16_t> h_shared_up(size_t(m) * 2 * I);
        for (auto& v : h_shared_up) v = f32_to_bf16_rn_host(dist(rng));

        d_x.upload_bytes(h_x.data(), h_x.size() * sizeof(uint16_t), stream);
        d_logits.upload_bytes(h_logits.data(), h_logits.size() * sizeof(uint16_t), stream);
        CUDA_OK(cudaMemcpyAsync(ws.shared_up, h_shared_up.data(),
                                h_shared_up.size() * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream));

        std::vector<int32_t> ref_ids(size_t(m) * TopK);
        std::vector<float> ref_w(size_t(m) * TopK);
        std::vector<uint16_t> ref_out(size_t(m) * K);
        std::vector<uint16_t> ref_gate(m);
        std::vector<uint16_t> ref_act(size_t(m) * I);

        std::vector<int32_t> got_ids(size_t(m) * TopK);
        std::vector<float> got_w(size_t(m) * TopK);
        std::vector<uint16_t> got_out(size_t(m) * K);
        std::vector<uint16_t> got_gate(m);
        std::vector<uint16_t> got_act(size_t(m) * I);

        for (int it = 0; it < kIters; ++it) {
            // Poison scratch buffers to detect any uninitialized read!
            CUDA_OK(cudaMemsetAsync(ws.expert_counts, 0xDE,
                                    size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(ws.expert_cursors, 0xDE,
                                    size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(ws.a2_q, 0xDE,
                                    size_t(m) * TopK * I, stream));
            CUDA_OK(cudaMemsetAsync(ws.a2_scales, 0xDE,
                                    size_t(m) * TopK * MoeConfig::kInterBlocks * sizeof(float), stream));
            CUDA_OK(cudaMemsetAsync(ws.down_sorted, 0xDE,
                                    size_t(m) * TopK * K * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xDE,
                                    size_t(m) * K * sizeof(uint16_t), stream));

            launch_moe_router_topk(reinterpret_cast<const __nv_bfloat16*>(d_logits.ptr),
                                   m, ws.top_ids, ws.top_weights, nullptr, stream);
            CUDA_OK(cudaMemcpyAsync(got_ids.data(), ws.top_ids, got_ids.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(got_w.data(), ws.top_weights, got_w.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));

            // Upload valid {0, 1} routing ids/weights for routed GEMMs.
            CUDA_OK(cudaMemcpyAsync(ws.top_ids, h_ids.data(), h_ids.size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(ws.top_weights, h_w.data(), h_w.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));

            launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                     m, K, ws.a1_q, ws.a1_scales, stream);
            if (moe_choose_path(m) == MoePath::Decode) {
                launch_moe_decode(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                  ws.a1_q, ws.a1_scales, ws.top_ids, ws.top_weights, m,
                                  ws.a2_q, ws.a2_scales,
                                  reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream);
            } else {
                launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                   ws.a1_q, ws.a1_scales, ws.top_ids, ws.top_weights,
                                   m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream,
                                   (m <= MoeConfig::kSmallMTile8Threshold) ? 0 : (m >= 34 ? 32 : 16));
            }
            launch_moe_silu_and_mul_bf16(ws.shared_up, m, I, ws.shared_act, stream);
            launch_moe_shared_gate(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                   reinterpret_cast<const __nv_bfloat16*>(d_gate_w.ptr),
                                   m, reinterpret_cast<__nv_bfloat16*>(d_gate_out.ptr), stream);

            CUDA_OK(cudaMemcpyAsync(got_out.data(), d_out.ptr, got_out.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(got_gate.data(), d_gate_out.ptr, got_gate.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(got_act.data(), ws.shared_act, got_act.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));

            if (it == 0) {
                ref_ids = got_ids;
                ref_w = got_w;
                ref_out = got_out;
                ref_gate = got_gate;
                ref_act = got_act;
            } else {
                CHECK(got_ids == ref_ids);
                CHECK(got_w == ref_w);
                CHECK(got_out == ref_out);
                CHECK(got_gate == ref_gate);
                CHECK(got_act == ref_act);
            }
        }
        std::printf("  determinism_50x (M=%d, poisoned scratch): PASS (50/50 bit-exact)\n", m);
    }
}

void test_fused_dense_m1_64_gpu(cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;        // 2048
    constexpr int I = MoeConfig::kIntermediateSize;  // 512
    constexpr int GU = MoeConfig::kGateUpSize;       // 1024
    constexpr int E = MoeConfig::kNumExperts;        // 256
    constexpr int TopK = MoeConfig::kTopK;           // 8
    constexpr int kMaxM = 64;

    std::mt19937 rng(8888);
    std::normal_distribution<float> x_dist(0.0f, 0.75f);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);

    // Allocate synthetic BF16 weights (~7.3 MiB total, strictly < 16 MiB cap).
    std::vector<uint16_t> h_router(size_t(E) * K);
    std::vector<uint16_t> h_sgu(size_t(GU) * K);
    std::vector<uint16_t> h_sdown(size_t(K) * I);
    std::vector<uint16_t> h_sgate(K);
    for (auto& v : h_router) v = f32_to_bf16_rn_host(w_dist(rng));
    for (auto& v : h_sgu) v = f32_to_bf16_rn_host(w_dist(rng));
    for (auto& v : h_sdown) v = f32_to_bf16_rn_host(w_dist(rng));
    for (auto& v : h_sgate) v = f32_to_bf16_rn_host(w_dist(rng));

    // Pre-decode BF16 weights once for fast exact CPU FP32 reference.
    std::vector<float> f_router(h_router.size()), f_sgu(h_sgu.size()),
                       f_sdown(h_sdown.size()), f_sgate(h_sgate.size());
    for (size_t i = 0; i < h_router.size(); ++i) f_router[i] = bf16_to_f32_host(h_router[i]);
    for (size_t i = 0; i < h_sgu.size(); ++i) f_sgu[i] = bf16_to_f32_host(h_sgu[i]);
    for (size_t i = 0; i < h_sdown.size(); ++i) f_sdown[i] = bf16_to_f32_host(h_sdown[i]);
    for (size_t i = 0; i < h_sgate.size(); ++i) f_sgate[i] = bf16_to_f32_host(h_sgate[i]);

    // Give experts {0, 3, 7, 11, 15, 19, 23, 27, 31, 35} identical weight rows to stress
    // exact deterministic tie-breaking on fused router_topk!
    for (int e : {3, 7, 11, 15, 19, 23, 27, 31, 35}) {
        std::copy(h_router.begin(), h_router.begin() + K, h_router.begin() + size_t(e) * K);
        std::copy(f_router.begin(), f_router.begin() + K, f_router.begin() + size_t(e) * K);
    }

    DevBuf<uint16_t> d_router(h_router.size());
    DevBuf<uint16_t> d_sgu(h_sgu.size());
    DevBuf<uint16_t> d_sdown(h_sdown.size());
    DevBuf<uint16_t> d_sgate(h_sgate.size());
    d_router.upload(h_router, stream);
    d_sgu.upload(h_sgu, stream);
    d_sdown.upload(h_sdown, stream);
    d_sgate.upload(h_sgate, stream);

    DevBuf<uint16_t> d_x(size_t(kMaxM) * K);
    DevBuf<uint16_t> d_act(size_t(kMaxM) * I);
    DevBuf<uint16_t> d_shared(size_t(kMaxM) * K);
    DevBuf<uint16_t> d_gout(kMaxM);
    DevBuf<int32_t> d_ids(size_t(kMaxM) * TopK);
    DevBuf<float> d_w(size_t(kMaxM) * TopK);
    DevBuf<float> d_m(kMaxM);

    // 1. Numerical match across M = 1..64 (all boundary shapes: 1,2,3,4,5,7,8,9,12,15,16,17,24,32,33,48,64).
    for (int m : {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 32, 33, 48, 64}) {
        std::vector<uint16_t> h_x(size_t(m) * K);
        std::vector<float> f_x(size_t(m) * K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = f32_to_bf16_rn_host(x_dist(rng));
            f_x[i] = bf16_to_f32_host(h_x[i]);
        }
        // Make row 0 strongly align with the tied experts so the tie is in the top-8!
        for (int c = 0; c < K; ++c) {
            h_x[c] = h_router[c];
            f_x[c] = f_router[c];
        }
        d_x.upload_bytes(h_x.data(), h_x.size() * sizeof(uint16_t), stream);

        // 1a. Fused router_topk (record_margins = true & false).
        std::vector<float> ref_logits_f32(size_t(m) * E);
        for (int r = 0; r < m; ++r) {
            for (int e = 0; e < E; ++e) {
                float acc = 0.0f;
                const float* xr = f_x.data() + size_t(r) * K;
                const float* wr = f_router.data() + size_t(e) * K;
                for (int c = 0; c < K; ++c) acc += xr[c] * wr[c];
                ref_logits_f32[size_t(r) * E + e] = round_bf16_host(acc);
            }
        }
        std::vector<int32_t> ref_ids(size_t(m) * TopK);
        std::vector<float> ref_w(size_t(m) * TopK), ref_m(m);
        router_topk_host(ref_logits_f32.data(), m, ref_ids.data(), ref_w.data(), ref_m.data());

        for (bool rec_m : {false, true}) {
            CUDA_OK(cudaMemsetAsync(d_ids.ptr, 0xCC, size_t(m) * TopK * sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(d_w.ptr, 0xCC, size_t(m) * TopK * sizeof(float), stream));
            CUDA_OK(cudaMemsetAsync(d_m.ptr, 0xCC, size_t(m) * sizeof(float), stream));
            launch_moe_router_topk_fused(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                m, d_ids.ptr, d_w.ptr, rec_m ? d_m.ptr : nullptr, stream);
            std::vector<int32_t> got_ids(size_t(m) * TopK);
            std::vector<float> got_w(size_t(m) * TopK), got_m(m);
            CUDA_OK(cudaMemcpyAsync(got_ids.data(), d_ids.ptr, got_ids.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(got_w.data(), d_w.ptr, got_w.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, stream));
            if (rec_m) {
                CUDA_OK(cudaMemcpyAsync(got_m.data(), d_m.ptr, got_m.size() * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
            }
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(got_ids == ref_ids);
            const auto wst = compare_f32(got_w, ref_w);
            CHECK(wst.max_abs < 5e-3f && wst.rel_l2 < 1e-3);
            if (rec_m) {
                CHECK(compare_f32(got_m, ref_m).max_abs < 2e-2f);
                CHECK(got_m[0] == 0.0f);  // exact tie margin == 0
            }
        }

        // 1b. Fused shared_gate_up_silu_mul.
        std::vector<uint16_t> ref_gu_bf16(size_t(m) * GU);
        for (int r = 0; r < m; ++r) {
            const float* xr = f_x.data() + size_t(r) * K;
            for (int c = 0; c < GU; ++c) {
                const float* wr = f_sgu.data() + size_t(c) * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
                ref_gu_bf16[size_t(r) * GU + c] = f32_to_bf16_rn_host(acc);
            }
        }
        std::vector<uint16_t> ref_act(size_t(m) * I);
        silu_and_mul_bf16_host(ref_gu_bf16.data(), m, I, ref_act.data());

        CUDA_OK(cudaMemsetAsync(d_act.ptr, 0x55, size_t(m) * I * sizeof(uint16_t), stream));
        launch_moe_shared_gate_up_silu_mul(
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sgu.ptr),
            m, reinterpret_cast<__nv_bfloat16*>(d_act.ptr), stream);
        std::vector<uint16_t> got_act(size_t(m) * I);
        CUDA_OK(cudaMemcpyAsync(got_act.data(), d_act.ptr, got_act.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto st_act = compare_bf16(got_act, ref_act);
        CHECK(st_act.rel_l2 < 1e-3);
        for (size_t i = 0; i < got_act.size(); ++i) {
            const float r = bf16_to_f32_host(ref_act[i]);
            const float g = bf16_to_f32_host(got_act[i]);
            if (std::fabs(r) > 1e-2f) CHECK(bf16_ulp_diff(got_act[i], ref_act[i]) <= 3);
            else CHECK(std::fabs(g - r) < 2e-3f);
        }

        // 1c. Fused shared_down_and_gate (using GPU got_act as input for exact down numerical match).
        std::vector<float> f_act(size_t(m) * I);
        for (size_t i = 0; i < got_act.size(); ++i) f_act[i] = bf16_to_f32_host(got_act[i]);
        std::vector<uint16_t> ref_down(size_t(m) * K);
        std::vector<uint16_t> ref_gate(m);
        for (int r = 0; r < m; ++r) {
            const float* ar = f_act.data() + size_t(r) * I;
            for (int c = 0; c < K; ++c) {
                const float* wr = f_sdown.data() + size_t(c) * I;
                float acc = 0.0f;
                for (int k = 0; k < I; ++k) acc += ar[k] * wr[k];
                ref_down[size_t(r) * K + c] = f32_to_bf16_rn_host(acc);
            }
            const float* xr = f_x.data() + size_t(r) * K;
            float gacc = 0.0f;
            for (int k = 0; k < K; ++k) gacc += xr[k] * f_sgate[k];
            ref_gate[r] = f32_to_bf16_rn_host(gacc);
        }

        CUDA_OK(cudaMemsetAsync(d_shared.ptr, 0x55, size_t(m) * K * sizeof(uint16_t), stream));
        CUDA_OK(cudaMemsetAsync(d_gout.ptr, 0x55, size_t(m) * sizeof(uint16_t), stream));
        launch_moe_shared_down_and_gate(
            reinterpret_cast<const __nv_bfloat16*>(d_act.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sdown.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr),
            m,
            reinterpret_cast<__nv_bfloat16*>(d_shared.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_gout.ptr),
            stream);
        std::vector<uint16_t> got_down(size_t(m) * K), got_gate(m);
        CUDA_OK(cudaMemcpyAsync(got_down.data(), d_shared.ptr, got_down.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(got_gate.data(), d_gout.ptr, got_gate.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto st_dn = compare_bf16(got_down, ref_down);
        const auto st_gt = compare_bf16(got_gate, ref_gate);
        CHECK(st_dn.rel_l2 < 1e-4);
        for (size_t i = 0; i < got_down.size(); ++i) {
            const float r = bf16_to_f32_host(ref_down[i]);
            const float g = bf16_to_f32_host(got_down[i]);
            if (std::fabs(r) > 1e-3f) CHECK(bf16_ulp_diff(got_down[i], ref_down[i]) <= 1);
            else CHECK(std::fabs(g - r) < 5e-5f);
        }
        CHECK(st_gt.max_ulp <= 1);

        // 1d. Also test launch_moe_shared_expert(nullptr, ...) end-to-end (proves zero cuBLAS use at M<=64).
        if (m == 1 || m == 4 || m == 8 || m == 16 || m == 24 || m == 32 || m == 48 || m == 64) {
            const auto ws_l = moe_workspace_plan(kMaxM);
            DevBuf<uint8_t> d_ws_buf(ws_l.total_bytes);
            MoeWorkspace ws = MoeWorkspace::bind(d_ws_buf.ptr, ws_l);
            MoeLayerWeights mw{};
            mw.shared_gate_up = reinterpret_cast<const __nv_bfloat16*>(d_sgu.ptr);
            mw.shared_down = reinterpret_cast<const __nv_bfloat16*>(d_sdown.ptr);
            mw.shared_gate = reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr);
            CUDA_OK(cudaMemsetAsync(d_shared.ptr, 0xAA, size_t(m) * K * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_gout.ptr, 0xAA, size_t(m) * sizeof(uint16_t), stream));
            launch_moe_shared_expert(nullptr, reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                     m, mw, ws,
                                     reinterpret_cast<__nv_bfloat16*>(d_shared.ptr),
                                     reinterpret_cast<__nv_bfloat16*>(d_gout.ptr),
                                     stream);
            std::vector<uint16_t> se_down(size_t(m) * K), se_gate(m);
            CUDA_OK(cudaMemcpyAsync(se_down.data(), d_shared.ptr, se_down.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(se_gate.data(), d_gout.ptr, se_gate.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(se_down == got_down);
            CHECK(se_gate == got_gate);
        }
    }

    // 2. CUDA Graph capture & 7x overwrite coherence (A -> B -> C -> A) for all 3 fused kernels at M=1..64.
    for (int m : {1, 4, 8, 16, 24, 32, 48, 64}) {
        std::vector<uint16_t> x_sets[3];
        std::vector<int32_t> eager_ids[3];
        std::vector<uint16_t> eager_down[3], eager_gate[3];
        for (int s = 0; s < 3; ++s) {
            x_sets[s].resize(size_t(m) * K);
            for (auto& v : x_sets[s]) v = f32_to_bf16_rn_host(x_dist(rng));
            d_x.upload_bytes(x_sets[s].data(), x_sets[s].size() * sizeof(uint16_t), stream);
            launch_moe_router_topk_fused(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                         reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                                         m, d_ids.ptr, d_w.ptr, d_m.ptr, stream);
            launch_moe_shared_gate_up_silu_mul(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                               reinterpret_cast<const __nv_bfloat16*>(d_sgu.ptr),
                                               m, reinterpret_cast<__nv_bfloat16*>(d_act.ptr), stream);
            launch_moe_shared_down_and_gate(reinterpret_cast<const __nv_bfloat16*>(d_act.ptr),
                                            reinterpret_cast<const __nv_bfloat16*>(d_sdown.ptr),
                                            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                            reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr),
                                            m,
                                            reinterpret_cast<__nv_bfloat16*>(d_shared.ptr),
                                            reinterpret_cast<__nv_bfloat16*>(d_gout.ptr),
                                            stream);
            eager_ids[s].resize(size_t(m) * TopK);
            eager_down[s].resize(size_t(m) * K);
            eager_gate[s].resize(m);
            CUDA_OK(cudaMemcpyAsync(eager_ids[s].data(), d_ids.ptr, eager_ids[s].size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(eager_down[s].data(), d_shared.ptr, eager_down[s].size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(eager_gate[s].data(), d_gout.ptr, eager_gate[s].size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_router_topk_fused(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                     reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                                     m, d_ids.ptr, d_w.ptr, d_m.ptr, stream);
        launch_moe_shared_gate_up_silu_mul(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                           reinterpret_cast<const __nv_bfloat16*>(d_sgu.ptr),
                                           m, reinterpret_cast<__nv_bfloat16*>(d_act.ptr), stream);
        launch_moe_shared_down_and_gate(reinterpret_cast<const __nv_bfloat16*>(d_act.ptr),
                                        reinterpret_cast<const __nv_bfloat16*>(d_sdown.ptr),
                                        reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                        reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr),
                                        m,
                                        reinterpret_cast<__nv_bfloat16*>(d_shared.ptr),
                                        reinterpret_cast<__nv_bfloat16*>(d_gout.ptr),
                                        stream);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 7; ++rep) {
            const int s = rep % 3;
            d_x.upload_bytes(x_sets[s].data(), x_sets[s].size() * sizeof(uint16_t), stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            std::vector<int32_t> g_ids(size_t(m) * TopK);
            std::vector<uint16_t> g_down(size_t(m) * K), g_gate(m);
            CUDA_OK(cudaMemcpyAsync(g_ids.data(), d_ids.ptr, g_ids.size() * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(g_down.data(), d_shared.ptr, g_down.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(g_gate.data(), d_gout.ptr, g_gate.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(g_ids == eager_ids[s]);
            CHECK(g_down == eager_down[s]);
            CHECK(g_gate == eager_gate[s]);
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    std::printf("  fused_dense_m1_64_gpu (router_topk + shared_gu_silu + shared_down_gate, M=1..64, margins={F,T}, graph 7x): PASS\n");
}

// Compare each step of a verification batch with regular token-by-token decode launches of the same batch size.
// Keep the real 256-way router, but use separate synthetic IDs for the two
// resident FP8 experts so this test stays within the 16 MiB allocation limit.
void test_ar_parity(const TestExperts& ex, cudaStream_t stream, bool strict, bool batched = false) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int I = MoeConfig::kIntermediateSize;
    constexpr int R = MoeConfig::kTopK;
    constexpr int KB = MoeConfig::kHiddenBlocks;
    constexpr int IB = MoeConfig::kInterBlocks;
    const int M = batched ? 32 : 8;
    std::mt19937 rng(20261226);
    std::normal_distribution<float> normal;
    auto random_bf16 = [&](int count, float scale) {
        std::vector<uint16_t> h(count);
        for (auto& b : h) b = f32_to_bf16_rn_host(normal(rng) * scale);
        DevBuf<uint16_t> d(count);
        d.upload(h, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        return d;
    };
    auto bf = [](uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); };
    auto router = random_bf16(MoeConfig::kNumExperts * K, 0.05f);
    auto gu = random_bf16(2 * I * K, 0.05f);
    auto down = random_bf16(K * I, 0.05f);
    auto gate = random_bf16(K, 0.05f);
    MoeLayerWeights weights{};
    weights.router = bf(router.ptr);
    weights.shared_gate_up = bf(gu.ptr);
    weights.shared_down = bf(down.ptr);
    weights.shared_gate = bf(gate.ptr);
    const auto layout = moe_workspace_plan(M);
    DevBuf<uint8_t> scratch(layout.total_bytes);
    auto ws = MoeWorkspace::bind(scratch.ptr, layout);
    DevBuf<int32_t> ids(M * R);
    DevBuf<uint16_t> shared(M * K), gate_out(M), routed(M * K);
    bool ok = true;
    DevBuf<int32_t> counts(2);
    DevBuf<MoeDedupEntry> router_tiles(M * R);
    using Cases = std::vector<std::array<int, 2>>;
    const Cases cases = batched ? Cases{{2, 8}, {2, 9}, {2, 12}, {4, 16}, {4, 17},
                                       {4, 20}, {8, 24}, {8, 32}}
                                : Cases{{1, 2}, {1, 4}, {1, 8}};
    for (auto [batch, m] : cases) {
        std::array<size_t, 10> diff{};
        for (int trial = 0; trial < 8; ++trial) {
            // Pad only the regular decode reference so a ragged tail still runs at B.
            const int padded = ((m + batch - 1) / batch) * batch;
            auto x = random_bf16(padded * K, 1.0f);
            std::vector<int32_t> paths(padded * R, 1);
            // Include both the singleton and multi-row gate/up branches.
            for (int i = 0; i < 1 + trial % m; ++i) paths[i * R + (i + trial) % R] = 0;
            ids.upload_bytes(paths.data(), paths.size() * sizeof(int32_t), stream);
            auto run = [&](int rows) {
                const int poison = rows == batch ? 0xAA : 0x55;
                CUDA_OK(cudaMemsetAsync(scratch.ptr, poison, scratch.bytes, stream));
                CUDA_OK(cudaMemsetAsync(shared.ptr, poison, shared.bytes, stream));
                CUDA_OK(cudaMemsetAsync(gate_out.ptr, poison, gate_out.bytes, stream));
                CUDA_OK(cudaMemsetAsync(routed.ptr, poison, routed.bytes, stream));
                for (int t = 0; t < m; t += rows) {
                    auto* input = bf(x.ptr + t * K);
                    const int p = t * R;
                    launch_moe_router_2k_fused(
                        input, weights.router, rows, reinterpret_cast<float*>(ws.down_sorted),
                        ws.top_ids + p, ws.top_weights + p, nullptr, ws.a1_q + t * K,
                        ws.a1_scales + t * KB, stream, rows > 1 ? counts.ptr : nullptr,
                        rows > 1 ? router_tiles.ptr : nullptr);
                    auto row_ws = ws;
                    row_ws.a2_q += p * I;
                    row_ws.a2_scales += p * IB;
                    row_ws.shared_act += t * I;
                    launch_moe_decode_dedup(
                        ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                        ws.a1_q + t * K, ws.a1_scales + t * KB, ids.ptr + p, ws.top_weights + p,
                        rows, row_ws, bf(routed.ptr + t * K), stream, /*pre_deduped=*/false,
                        /*down_mode=*/0, /*ar_order=*/strict && !batched);
                    launch_moe_shared_expert(nullptr, input, rows, weights, row_ws,
                                             bf(shared.ptr + t * K), bf(gate_out.ptr + t), stream, batched && rows == m);
                }
            };
            run(batch);
            const auto ref = scratch.download(stream);
            const auto ref_shared = shared.download(stream);
            const auto ref_gate = gate_out.download(stream);
            const auto ref_routed = routed.download(stream);
            run(m);
            const auto got = scratch.download(stream);
            if (batched) {
                // The 2K router emits expert-sorted 16-row tables, while
                // the synthetic two-expert path above uses standalone dedup.
                const auto n = counts.download(stream);
                const auto tiles = router_tiles.download(stream);
                std::vector<int32_t> top(m * R);
                std::memcpy(top.data(), got.data() + layout.top_ids_off, top.size() * sizeof(int32_t));
                for (int first = 0; first < m; first += 16) {
                    std::vector<MoeDedupEntry> expected;
                    dedup_experts_m2_16_host(top.data() + first * R, std::min(16, m - first), expected);
                    std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
                        return (a.expert_and_count & 0xffffu) < (b.expert_and_count & 0xffffu);
                    });
                    CHECK(n[first / 16] == int(expected.size()));
                    CHECK(std::memcmp(tiles.data() + first * R, expected.data(),
                                      expected.size() * sizeof(MoeDedupEntry)) == 0);
                }
            }
            auto check_bits = [&](int field, const void* a, const void* b, int n, int bytes) {
                for (int i = 0; i < n; ++i) {
                    diff[field] += std::memcmp(static_cast<const uint8_t*>(a) + i * bytes,
                                               static_cast<const uint8_t*>(b) + i * bytes, bytes) != 0;
                }
            };
            auto check_ws = [&](int field, size_t off, int n, int bytes) {
                check_bits(field, ref.data() + off, got.data() + off, n, bytes);
            };
            check_ws(0, layout.top_ids_off, m * R, 4);
            check_ws(1, layout.top_weights_off, m * R, 4);
            check_ws(2, layout.a1_q_off, m * K, 1);
            check_ws(3, layout.a1_scales_off, m * KB, 4);
            check_ws(4, layout.shared_act_off, m * I, 2);
            check_bits(5, ref_shared.data(), shared.download(stream).data(), m * K, 2);
            check_bits(6, ref_gate.data(), gate_out.download(stream).data(), m, 2);
            check_ws(7, layout.a2_q_off, m * R * I, 1);
            check_ws(8, layout.a2_scales_off, m * R * IB, 4);
            check_bits(9, ref_routed.data(), routed.download(stream).data(), m * K, 2);
        }
        std::printf("  AR mismatches B=%d M=%d trials=8 ids=%zu weights=%zu a1=%zu a1_scales=%zu "
                    "shared_act=%zu shared=%zu gate=%zu a2=%zu a2_scales=%zu routed=%zu\n",
                    batch, m, diff[0], diff[1], diff[2], diff[3], diff[4], diff[5], diff[6], diff[7],
                    diff[8], diff[9]);
        ok &= std::all_of(diff.begin(), strict ? diff.end() : diff.begin() + 7,
                          [](size_t count) { return count == 0; });
    }
    CHECK(ok);
}

void test_decode_dedup_m2_16_gpu(const TestExperts& ex, cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int KB = MoeConfig::kHiddenBlocks;
    constexpr int IB = MoeConfig::kInterBlocks;
    constexpr int I = MoeConfig::kIntermediateSize;
    constexpr int TopK = MoeConfig::kTopK;
    constexpr int kMaxM = MoeConfig::kDecodeThreshold;

    std::mt19937 rng(9191);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> w_dist(0.1f, 1.0f);

    const auto ws_layout = moe_workspace_plan(kMaxM, MoeConfig::kDefaultTileM);
    DevBuf<uint8_t> d_ws_mem(ws_layout.total_bytes);
    MoeWorkspace ws = MoeWorkspace::bind(d_ws_mem.ptr, ws_layout);
    DevBuf<uint16_t> d_x(size_t(kMaxM) * K + 8);
    DevBuf<uint16_t> d_out(size_t(kMaxM) * K + 8);
    DevBuf<int32_t> d_top_ids(size_t(kMaxM) * TopK);
    DevBuf<float> d_top_w(size_t(kMaxM) * TopK);

    auto poison_dedup_scratch = [&](int m) {
        CUDA_OK(cudaMemsetAsync(ws.expert_counts, 0xDE,
                                size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
        CUDA_OK(cudaMemsetAsync(ws.expert_offsets, 0xDE,
                                size_t(MoeConfig::kNumExperts + 1) * sizeof(int32_t), stream));
        CUDA_OK(cudaMemsetAsync(ws.num_tiles, 0xDE, sizeof(int32_t), stream));
        CUDA_OK(cudaMemsetAsync(ws.a2_q, 0xDE, size_t(m) * TopK * I, stream));
        CUDA_OK(cudaMemsetAsync(ws.a2_scales, 0xDE, size_t(m) * TopK * IB * sizeof(float), stream));
        CUDA_OK(cudaMemsetAsync(ws.down_sorted, 0xDE, size_t(m) * TopK * K * sizeof(float), stream));
        CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xDE, size_t(m) * K * sizeof(uint16_t), stream));
    };

    // 1. Numerical match across ALL M in {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16} covering:
    //    - count == 1 fast path, count = 2..8, AND count = 9..16 (incl count == 16)
    //    - synthetic duplicate-expert-in-token splitting
    //    - down_mode = -1 (decode_down_reduce), 0 (auto), 1 (dedup_down + contiguous L2 reduce)
    //    - standalone dedup (pre_deduped=false) AND fused quant+dedup (pre_deduped=true)
    //    - exact MoeDedupEntry table comparison vs dedup_experts_m2_16_host
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16}) {
        std::vector<uint16_t> h_x_bf16(size_t(m) * K);
        for (size_t i = 0; i < h_x_bf16.size(); ++i) {
            h_x_bf16[i] = f32_to_bf16_rn_host(x_dist(rng));
        }
        d_x.upload_bytes(h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), stream);

        // Quantize once for this M to obtain exact GPU a1_q / a1_scales for CPU cache.
        std::vector<uint8_t> g_a1_q(size_t(m) * K);
        std::vector<float> g_a1_s(size_t(m) * KB);
        launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                 m, K, ws.a1_q, ws.a1_scales, stream);
        CUDA_OK(cudaMemcpyAsync(g_a1_q.data(), ws.a1_q, g_a1_q.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(g_a1_s.data(), ws.a1_scales, g_a1_s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        const auto cache = RoutedCpuCache::build(ex, g_a1_q, g_a1_s, m);

        // Build routing patterns:
        //   p0: all 1s except one 0 at total/2 (hits count==1, count==m-1, and count==m incl count==16)
        //   mixed (for m in {9, 12, 15, 16}): place expert 0 once per token for e0_count tokens
        //     at rotating k_slot (t & 7) to test exact count = {1, 5, 9, 16} across slots_lo & slots_hi.
        std::vector<int> e0_patterns = {-1};
        if (m == 9) e0_patterns = {-1, 1, 5, 9};
        else if (m == 12) e0_patterns = {-1, 5, 9, 12};
        else if (m == 15) e0_patterns = {-1, 9, 15};
        else if (m == 16) e0_patterns = {-1, 1, 5, 9, 16};

        for (int e0_count : e0_patterns) {
            std::vector<int32_t> h_ids(size_t(m) * TopK, 1);
            if (e0_count < 0) {
                h_ids[size_t(m) * TopK / 2] = 0;  // single occurrence -> count == 1 fast path
            } else {
                for (int t = 0; t < e0_count; ++t) {
                    h_ids[size_t(t) * TopK + (t & 7)] = 0;
                }
            }
            std::vector<float> h_w(size_t(m) * TopK);
            for (int t = 0; t < m; ++t) {
                float sum = 0.0f;
                for (int r = 0; r < TopK; ++r) {
                    h_w[size_t(t) * TopK + r] = w_dist(rng);
                    sum += h_w[size_t(t) * TopK + r];
                }
                for (int r = 0; r < TopK; ++r) h_w[size_t(t) * TopK + r] /= sum;
            }
            d_top_ids.upload_bytes(h_ids.data(), h_ids.size() * sizeof(int32_t), stream);
            d_top_w.upload_bytes(h_w.data(), h_w.size() * sizeof(float), stream);

            // Verify fused quant+dedup & exact MoeDedupEntry table (for m >= 2).
            if (m >= 2) {
                poison_dedup_scratch(m);
                launch_moe_quant_fp8_128_and_dedup(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr), m, d_top_ids.ptr, ws, stream);
                int32_t gpu_u = -1;
                CUDA_OK(cudaMemcpyAsync(&gpu_u, ws.num_tiles, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                std::vector<MoeDedupEntry> ref_ent;
                dedup_experts_m2_16_host(h_ids.data(), m, ref_ent);
                std::vector<MoeDedupEntry> gpu_ent(ref_ent.size());
                CUDA_OK(cudaMemcpyAsync(gpu_ent.data(), ws.expert_counts,
                                        gpu_ent.size() * sizeof(MoeDedupEntry), cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
                CHECK(gpu_u == int32_t(ref_ent.size()));
                for (size_t i = 0; i < ref_ent.size(); ++i) {
                    CHECK(gpu_ent[i].expert_and_count == ref_ent[i].expert_and_count);
                    CHECK(gpu_ent[i].tok_mask == ref_ent[i].tok_mask);
                    CHECK(gpu_ent[i].slots_lo == ref_ent[i].slots_lo);
                    CHECK(gpu_ent[i].slots_hi == ref_ent[i].slots_hi);
                }
            }

            std::vector<float> ref_a2_s;
            const auto ref_out = cache.combine(h_ids, h_w, &ref_a2_s);

            // Test all 3 down modes: 0 (auto, consumes pre-deduped table), -1 (decode_down_reduce), 1 (dedup_down + L2 reduce).
            std::vector<uint16_t> out_dm_neg1;
            std::vector<uint16_t> out_dm1;
            for (int dm : {0, -1, 1}) {
                const bool pre = (m >= 2 && dm == 0);
                if (!pre) {
                    CUDA_OK(cudaMemsetAsync(ws.expert_counts, 0xDE,
                                            size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
                    CUDA_OK(cudaMemsetAsync(ws.expert_offsets, 0xDE,
                                            size_t(MoeConfig::kNumExperts + 1) * sizeof(int32_t), stream));
                    CUDA_OK(cudaMemsetAsync(ws.num_tiles, 0xDE, sizeof(int32_t), stream));
                }
                CUDA_OK(cudaMemsetAsync(ws.a2_q, 0xDE, size_t(m) * TopK * I, stream));
                CUDA_OK(cudaMemsetAsync(ws.a2_scales, 0xDE, size_t(m) * TopK * IB * sizeof(float), stream));
                CUDA_OK(cudaMemsetAsync(ws.down_sorted, 0xDE, size_t(m) * TopK * K * sizeof(float), stream));
                CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xDE, size_t(m) * K * sizeof(uint16_t), stream));

                launch_moe_decode_dedup(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                        ws.a1_q, ws.a1_scales, d_top_ids.ptr, d_top_w.ptr,
                                        m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                                        stream, pre, dm);

                std::vector<uint16_t> got_out(size_t(m) * K);
                std::vector<float> got_a2_s(size_t(m) * TopK * IB);
                CUDA_OK(cudaMemcpyAsync(got_out.data(), d_out.ptr, got_out.size() * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(got_a2_s.data(), ws.a2_scales, got_a2_s.size() * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));

                const auto st_s = compare_f32(got_a2_s, ref_a2_s);
                const auto st_o = compare_bf16(got_out, ref_out);
                CHECK(st_s.rel_l2 < 1e-4);
                // All down_modes (including lossless FP32 dedup_down + reduce_v8/v4) are strict FP32;
                // a2_q midpoint quantization flips can shift isolated elements by a few BF16 ULPs
                // while keeping out_rel ~1e-6 and dm=1 vs dm=-1 0-ULP bit-exact below.
                CHECK(st_o.rel_l2 < 1e-4);
                if (dm == -1) out_dm_neg1 = got_out;
                if (dm == 1) out_dm1 = got_out;

                // Exercise non-16B-aligned v4 reduce fallback (+1 BF16 = +2B) at M = 4, 8, 16.
                if (e0_count < 0 && (m == 4 || m == 8 || m == 16) && dm == 1) {
                    CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xAA, d_out.bytes, stream));
                    launch_moe_decode_dedup(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                            ws.a1_q, ws.a1_scales, d_top_ids.ptr, d_top_w.ptr,
                                            m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr + 1),
                                            stream, /*pre_deduped=*/false, /*down_mode=*/1);
                    std::vector<uint16_t> got_v4(size_t(m) * K);
                    CUDA_OK(cudaMemcpyAsync(got_v4.data(), d_out.ptr + 1, got_v4.size() * sizeof(uint16_t),
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaStreamSynchronize(stream));
                    CHECK(got_v4 == got_out);  // bit-exact v4 vs v8 reduce!
                }
            }
            // Lossless FP32 dedup_down (dm=1) MUST be 0-ULP bit-exact to decode_down_reduce (dm=-1)!
            CHECK(out_dm1 == out_dm_neg1);
        }
    }
    std::printf("  decode_dedup_m2_16_gpu (M=1..16, count={1..16}, dm={-1,0,1}, v8+v4): PASS\n");

    // 2. CUDA Graph 7x overwrite coherence (A -> B -> C -> A) for M = {2, 4, 5, 8, 9, 12, 16} x dm = {0, 1}.
    for (int m : {2, 4, 5, 8, 9, 12, 16}) {
        for (int dm : {0, 1}) {
            std::vector<uint16_t> x_sets[3];
            std::vector<int32_t> id_sets[3];
            std::vector<float> w_sets[3];
            std::vector<uint16_t> refs[3];
            for (int s = 0; s < 3; ++s) {
                x_sets[s].resize(size_t(m) * K);
                for (auto& v : x_sets[s]) v = f32_to_bf16_rn_host(x_dist(rng));
                id_sets[s].resize(size_t(m) * TopK);
                w_sets[s].resize(size_t(m) * TopK);
                for (int t = 0; t < m; ++t) {
                    float sum = 0.0f;
                    for (int r = 0; r < TopK; ++r) {
                        // A: mixed {0,1} incl count==1, B: all 0 (count==M), C: all 1 (count==M)
                        id_sets[s][size_t(t) * TopK + r] = (s == 0) ? ((t == 0 && r == 0) ? 0 : 1)
                                                         : (s == 1 ? 0 : 1);
                        w_sets[s][size_t(t) * TopK + r] = w_dist(rng);
                        sum += w_sets[s][size_t(t) * TopK + r];
                    }
                    for (int r = 0; r < TopK; ++r) w_sets[s][size_t(t) * TopK + r] /= sum;
                }
                d_x.upload_bytes(x_sets[s].data(), x_sets[s].size() * sizeof(uint16_t), stream);
                launch_moe_quant_fp8_128(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                         m, K, ws.a1_q, ws.a1_scales, stream);
                std::vector<uint8_t> g_a1_q(size_t(m) * K);
                std::vector<float> g_a1_s(size_t(m) * KB);
                CUDA_OK(cudaMemcpyAsync(g_a1_q.data(), ws.a1_q, g_a1_q.size(), cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(g_a1_s.data(), ws.a1_scales, g_a1_s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
                refs[s] = RoutedCpuCache::build(ex, g_a1_q, g_a1_s, m).combine(id_sets[s], w_sets[s]);
            }

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch_moe_quant_fp8_128_and_dedup(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr), m, ws.top_ids, ws, stream);
            launch_moe_decode_dedup(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                    ws.a1_q, ws.a1_scales, ws.top_ids, ws.top_weights,
                                    m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                                    stream, /*pre_deduped=*/true, dm);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint16_t> first_a;
            for (int rep = 0; rep < 7; ++rep) {
                const int s = rep % 3;
                d_x.upload_bytes(x_sets[s].data(), x_sets[s].size() * sizeof(uint16_t), stream);
                CUDA_OK(cudaMemcpyAsync(ws.top_ids, id_sets[s].data(), id_sets[s].size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaMemcpyAsync(ws.top_weights, w_sets[s].data(), w_sets[s].size() * sizeof(float),
                                        cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaGraphLaunch(exec, stream));
                std::vector<uint16_t> got(size_t(m) * K);
                CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr, got.size() * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
                CHECK(compare_bf16(got, refs[s]).rel_l2 < 1e-2);
                if (rep == 0) first_a = got;
                else if (s == 0) CHECK(got == first_a);  // bit-exact across graph replays!
            }
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }
    std::printf("  cuda_graph_coherence (decode_dedup M={2,4,5,8,9,12,16} x dm={0,1}): PASS (7x overwrite bit-exact)\n");

    // 3. 50x Determinism stress test with 0xDE poisoned scratch for M = {2, 4, 6, 8, 9, 12, 16}.
    for (int m : {2, 4, 6, 8, 9, 12, 16}) {
        std::vector<uint16_t> h_x(size_t(m) * K);
        for (auto& v : h_x) v = f32_to_bf16_rn_host(x_dist(rng));
        std::vector<int32_t> h_ids(size_t(m) * TopK);
        std::vector<float> h_w(size_t(m) * TopK);
        for (int t = 0; t < m; ++t) {
            float sum = 0.0f;
            for (int r = 0; r < TopK; ++r) {
                h_ids[size_t(t) * TopK + r] = ((t * 3 + r) % 5 == 0) ? 0 : 1;
                h_w[size_t(t) * TopK + r] = w_dist(rng);
                sum += h_w[size_t(t) * TopK + r];
            }
            for (int r = 0; r < TopK; ++r) h_w[size_t(t) * TopK + r] /= sum;
        }
        d_x.upload_bytes(h_x.data(), h_x.size() * sizeof(uint16_t), stream);
        CUDA_OK(cudaMemcpyAsync(ws.top_ids, h_ids.data(), h_ids.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(ws.top_weights, h_w.data(), h_w.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream));

        std::vector<uint16_t> ref_out(size_t(m) * K), got_out(size_t(m) * K);
        for (int it = 0; it < 50; ++it) {
            poison_dedup_scratch(m);
            launch_moe_quant_fp8_128_and_dedup(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr), m, ws.top_ids, ws, stream);
            launch_moe_decode_dedup(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                    ws.a1_q, ws.a1_scales, ws.top_ids, ws.top_weights,
                                    m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                                    stream, /*pre_deduped=*/true, /*down_mode=*/1);
            CUDA_OK(cudaMemcpyAsync(got_out.data(), d_out.ptr, got_out.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            if (it == 0) ref_out = got_out;
            else CHECK(got_out == ref_out);
        }
    }
    std::printf("  determinism_50x (decode_dedup M={2,4,6,8,9,12,16}, poisoned scratch): PASS (50/50 bit-exact)\n");
}

void test_prefill_m17_32_tile16_gpu(const TestExperts& ex, cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int KB = MoeConfig::kHiddenBlocks;
    constexpr int IB = MoeConfig::kInterBlocks;
    constexpr int I = MoeConfig::kIntermediateSize;
    constexpr int TopK = MoeConfig::kTopK;
    constexpr int kMaxM = 32;

    std::mt19937 rng(9393);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> w_dist(0.1f, 1.0f);

    const auto ws_layout = moe_workspace_plan(kMaxM, MoeConfig::kDefaultTileM);
    DevBuf<uint8_t> d_ws_mem(ws_layout.total_bytes);
    MoeWorkspace ws = MoeWorkspace::bind(d_ws_mem.ptr, ws_layout);
    DevBuf<uint8_t> d_a1_q(size_t(kMaxM) * K);
    DevBuf<float> d_a1_s(size_t(kMaxM) * KB);
    DevBuf<int32_t> d_ids(size_t(kMaxM) * TopK + 4);
    DevBuf<float> d_w(size_t(kMaxM) * TopK + 4);
    DevBuf<uint16_t> d_out(size_t(kMaxM) * K);

    for (int m : {17, 20, 24, 32}) {
        CHECK(moe_choose_path(m) == MoePath::Prefill);
        std::vector<float> h_x(size_t(m) * K);
        for (auto& v : h_x) v = x_dist(rng);
        std::vector<uint8_t> h_a1_q(size_t(m) * K);
        std::vector<float> h_a1_s(size_t(m) * KB);
        quantize_fp8_128_host(h_x.data(), m, K, h_a1_q.data(), h_a1_s.data(), QuantMode::Fused);

        std::vector<int32_t> h_ids(size_t(m) * TopK);
        std::vector<float> h_w(size_t(m) * TopK);
        // Skew expert 0 to 17 assignments (tests tile16 full 16 + tail 1) and expert 1 to the rest.
        for (int p = 0; p < m * TopK; ++p) h_ids[p] = (p < 17) ? 0 : 1;
        std::shuffle(h_ids.begin(), h_ids.end(), rng);
        for (int t = 0; t < m; ++t) {
            float sum = 0.0f;
            for (int r = 0; r < TopK; ++r) {
                h_w[size_t(t) * TopK + r] = w_dist(rng);
                sum += h_w[size_t(t) * TopK + r];
            }
            for (int r = 0; r < TopK; ++r) h_w[size_t(t) * TopK + r] /= sum;
        }

        const auto cache = RoutedCpuCache::build(ex, h_a1_q, h_a1_s, m);
        const auto ref_out = cache.combine(h_ids, h_w);

        d_a1_q.upload_bytes(h_a1_q.data(), h_a1_q.size(), stream);
        d_a1_s.upload_bytes(h_a1_s.data(), h_a1_s.size() * sizeof(float), stream);

        // 1. Numerical match vs CPU reference + unaligned top_ids/top_weights fallback (off = 0, 4, 1).
        std::vector<uint16_t> aligned_out;
        for (int off : {0, 4, 1}) {
            CUDA_OK(cudaMemcpyAsync(d_ids.ptr + off, h_ids.data(), h_ids.size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_w.ptr + off, h_w.data(), h_w.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            for (int forced_tile : {0, 16}) {
                if (off != 0 && forced_tile != 0) continue;
                CUDA_OK(cudaMemsetAsync(ws.expert_counts, 0xDE,
                                        size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
                CUDA_OK(cudaMemsetAsync(ws.expert_offsets, 0xDE,
                                        size_t(MoeConfig::kNumExperts + 1) * sizeof(int32_t), stream));
                CUDA_OK(cudaMemsetAsync(ws.expert_cursors, 0xDE,
                                        size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
                CUDA_OK(cudaMemsetAsync(ws.num_tiles, 0xDE, sizeof(int32_t), stream));
                CUDA_OK(cudaMemsetAsync(ws.down_sorted, 0xDE,
                                        size_t(m) * TopK * K * sizeof(uint16_t), stream));
                CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xDE, size_t(m) * K * sizeof(uint16_t), stream));

                launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                                   d_a1_q.ptr, d_a1_s.ptr, d_ids.ptr + off, d_w.ptr + off,
                                   m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                                   stream, forced_tile);
                std::vector<uint16_t> got(size_t(m) * K);
                CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr, got.size() * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
                const auto st = compare_bf16(got, ref_out);
                CHECK(st.rel_l2 < 1e-2);
                if (off == 0 && forced_tile == 0) {
                    aligned_out = got;
                } else {
                    CHECK(compare_bf16(got, aligned_out).max_ulp <= 1);
                }
            }
        }

        // 2. CUDA Graph 7x overwrite coherence (A -> B -> C -> A).
        std::vector<int32_t> id_sets[3];
        std::vector<float> w_sets[3];
        std::vector<uint16_t> refs[3];
        for (int s = 0; s < 3; ++s) {
            id_sets[s].resize(size_t(m) * TopK);
            w_sets[s].resize(size_t(m) * TopK);
            for (int p = 0; p < m * TopK; ++p) {
                id_sets[s][p] = (s == 0) ? ((p < 17) ? 0 : 1) : (s == 1 ? 0 : 1);
            }
            if (s == 0) std::shuffle(id_sets[s].begin(), id_sets[s].end(), rng);
            for (int t = 0; t < m; ++t) {
                float sum = 0.0f;
                for (int r = 0; r < TopK; ++r) {
                    w_sets[s][size_t(t) * TopK + r] = w_dist(rng);
                    sum += w_sets[s][size_t(t) * TopK + r];
                }
                for (int r = 0; r < TopK; ++r) w_sets[s][size_t(t) * TopK + r] /= sum;
            }
            refs[s] = cache.combine(id_sets[s], w_sets[s]);
        }
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                           d_a1_q.ptr, d_a1_s.ptr, ws.top_ids, ws.top_weights,
                           m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream, 0);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        std::vector<uint16_t> first_a;
        for (int rep = 0; rep < 7; ++rep) {
            const int s = rep % 3;
            CUDA_OK(cudaMemcpyAsync(ws.top_ids, id_sets[s].data(), id_sets[s].size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(ws.top_weights, w_sets[s].data(), w_sets[s].size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaGraphLaunch(exec, stream));
            std::vector<uint16_t> got(size_t(m) * K);
            CUDA_OK(cudaMemcpyAsync(got.data(), d_out.ptr, got.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(compare_bf16(got, refs[s]).rel_l2 < 1e-2);
            if (rep == 0) first_a = got;
            else if (s == 0) CHECK(got == first_a);
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));

        // 3. 50x Determinism stress test with poisoned scratch.
        CUDA_OK(cudaMemcpyAsync(ws.top_ids, h_ids.data(), h_ids.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(ws.top_weights, h_w.data(), h_w.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream));
        std::vector<uint16_t> det_ref(size_t(m) * K), det_got(size_t(m) * K);
        for (int it = 0; it < 50; ++it) {
            CUDA_OK(cudaMemsetAsync(ws.expert_counts, 0xDE,
                                    size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(ws.expert_offsets, 0xDE,
                                    size_t(MoeConfig::kNumExperts + 1) * sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(ws.expert_cursors, 0xDE,
                                    size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(ws.num_tiles, 0xDE, sizeof(int32_t), stream));
            CUDA_OK(cudaMemsetAsync(ws.a2_q, 0xDE, size_t(m) * TopK * I, stream));
            CUDA_OK(cudaMemsetAsync(ws.a2_scales, 0xDE, size_t(m) * TopK * IB * sizeof(float), stream));
            CUDA_OK(cudaMemsetAsync(ws.down_sorted, 0xDE,
                                    size_t(m) * TopK * K * sizeof(uint16_t), stream));
            CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xDE, size_t(m) * K * sizeof(uint16_t), stream));

            launch_moe_prefill(ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
                               d_a1_q.ptr, d_a1_s.ptr, ws.top_ids, ws.top_weights,
                               m, ws, reinterpret_cast<__nv_bfloat16*>(d_out.ptr), stream, 0);
            CUDA_OK(cudaMemcpyAsync(det_got.data(), d_out.ptr, det_got.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            if (it == 0) det_ref = det_got;
            else CHECK(det_got == det_ref);
        }
    }
    std::printf("  prefill_m17_32_tile16_gpu (M={17,20,24,32}, parity, unaligned v4/scalar, graph 7x, det 50x): PASS\n");
}

// Tile16's full MMA visits k = 0, 40, 68 in order, leaving 448^2 - 448^2 + 2^-12.
// The singleton and half-tile MMAs visit 0, 68, 40, losing 2^-12 to FP32 rounding.
// Give every token this cancellation so even an arbitrary atomic permutation
// must expose a mismatch if the tail switches to the small-tile arithmetic.
void test_prefill_tile16_tail_order(cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int I = MoeConfig::kIntermediateSize;
    constexpr int R = MoeConfig::kTopK;
    constexpr int M = 72;
    constexpr int tile = 16;
    const auto one = e4m3fn_encode_host(1.0f);
    const auto big = e4m3fn_encode_host(448.0f);
    const auto tiny = e4m3fn_encode_host(1.0f / 64.0f);
    std::vector<uint8_t> w13(2 * MoeExpertSoaLayout::kW13ExpertBytes);
    std::vector<uint8_t> w2(2 * MoeExpertSoaLayout::kW2ExpertBytes);
    std::vector<float> s13(2 * MoeExpertSoaLayout::kW13ScaleExpertElems, 1.0f);
    std::vector<float> s2(2 * MoeExpertSoaLayout::kW2ScaleExpertElems, 1.0f);

    // SiLU rounds to the gate (32 or 64). Column 0 cancels in down after an
    // identity up projection. Column 1 cancels in up in a separate FP8 block.
    for (int i : {0, 40, 68, 128}) w13[i * K + 1] = e4m3fn_encode_host(32.0f);
    for (int i : {0, 40, 68}) w13[(I + i) * K + i] = one;
    auto* up = w13.data() + (I + 128) * K;
    up[0] = w2[0] = big;
    up[40] = w2[40] = e4m3fn_encode_host(-448.0f);
    up[68] = w2[68] = tiny;
    w2[I + 128] = one;
    DevBuf<uint8_t> d_w13(w13.size()), d_w2(w2.size());
    DevBuf<float> d_s13(s13.size()), d_s2(s2.size());
    d_w13.upload(w13, stream);
    d_w2.upload(w2, stream);
    d_s13.upload(s13, stream);
    d_s2.upload(s2, stream);

    std::vector<uint8_t> x(M * K);
    std::vector<float> sx(M * MoeConfig::kHiddenBlocks, 1.0f);
    std::vector<int32_t> ids(M * R, 1);
    std::vector<float> weights(M * R);
    std::vector<uint16_t> expected(M * K);
    for (int t = 0; t < M; ++t) {
        const float gate_input = 1.0f + float(t % 2);
        x[t * K] = x[t * K + 40] = big;
        x[t * K + 1] = e4m3fn_encode_host(gate_input);
        x[t * K + 68] = tiny;
        // One path per token to expert 0. Expert 1 contributes only zeros.
        const int p = t * R + t % R;
        ids[p] = 0;
        weights[p] = float(t + 1) / 128.0f;
        weights[t * R + (t + 1) % R] = 1.0f - weights[p];
        const float value = weights[p] * (32.0f * gate_input) * 0x1p-12f;
        expected[t * K] = expected[t * K + 1] = f32_to_bf16_rn_host(value);
    }
    const auto layout = moe_workspace_plan(M, tile);
    DevBuf<uint8_t> scratch(layout.total_bytes);
    auto ws = MoeWorkspace::bind(scratch.ptr, layout);
    DevBuf<uint16_t> out(M * K);
    CUDA_OK(cudaMemcpyAsync(ws.a1_q, x.data(), x.size(), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(ws.a1_scales, sx.data(), sx.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(ws.top_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(ws.top_weights, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    for (int m : {16, 17, 18, 24, 34, 65, 72}) {
        CUDA_OK(cudaMemsetAsync(out.ptr, 0xCC, out.bytes, stream));
        launch_moe_prefill(d_w13.ptr, d_s13.ptr, d_w2.ptr, d_s2.ptr,
                           ws.a1_q, ws.a1_scales, ws.top_ids, ws.top_weights, m, ws,
                           reinterpret_cast<__nv_bfloat16*>(out.ptr), stream, tile);
        const auto got = out.download(stream);
        const auto diff = std::mismatch(got.begin(), got.begin() + m * K, expected.begin());
        if (diff.first != got.begin() + m * K) {
            const int i = int(diff.first - got.begin());
            std::fprintf(stderr, "tile16 M=%d token=%d col=%d got=%04x expected=%04x\n",
                         m, i / K, i % K, unsigned(got[i]), unsigned(expected[i]));
        }
        CHECK(diff.first == got.begin() + m * K);
    }
    std::printf("  prefill_tile16_tail_order (M={16,17,18,24,34,65,72}): PASS (bit-exact)\n");
}

void test_router_topk_and_quant_fused_gpu(cudaStream_t stream) {
    constexpr int K = MoeConfig::kHiddenSize;      // 2048
    constexpr int KB = MoeConfig::kHiddenBlocks;   // 16
    constexpr int E = MoeConfig::kNumExperts;      // 256
    constexpr int TopK = MoeConfig::kTopK;         // 8
    constexpr int kMaxM = 64;

    std::mt19937 rng(9292);
    std::normal_distribution<float> x_dist(0.0f, 1.25f);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);

    std::vector<uint16_t> h_router(size_t(E) * K);
    for (auto& v : h_router) v = f32_to_bf16_rn_host(w_dist(rng));
    // Create exact ties across 10 experts to test deterministic tie-breaking + >8 dedup chunks.
    for (int e : {3, 7, 11, 15, 19, 23, 27, 31, 35}) {
        std::copy(h_router.begin(), h_router.begin() + K, h_router.begin() + size_t(e) * K);
    }

    DevBuf<uint16_t> d_router(h_router.size());
    d_router.upload(h_router, stream);

    DevBuf<uint16_t> d_x(size_t(kMaxM) * K);
    DevBuf<int32_t> d_ref_ids(size_t(kMaxM) * TopK), d_got_ids(size_t(kMaxM) * TopK);
    DevBuf<float> d_ref_w(size_t(kMaxM) * TopK), d_got_w(size_t(kMaxM) * TopK);
    DevBuf<float> d_ref_m(kMaxM), d_got_m(kMaxM);
    DevBuf<uint8_t> d_ref_q(size_t(kMaxM) * K), d_got_q(size_t(kMaxM) * K);
    DevBuf<float> d_ref_s(size_t(kMaxM) * KB), d_got_s(size_t(kMaxM) * KB);
    DevBuf<int32_t> d_num_tiles(1);
    DevBuf<MoeDedupEntry> d_entries(size_t(kMaxM) * TopK);

    // 1. Bit-exact match across M = 1..16 (dedup={F,T}) and M = {17, 24, 32, 48, 64} (dedup=F) x margins={F,T}.
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 32, 48, 64}) {
        std::vector<uint16_t> h_x(size_t(m) * K);
        for (auto& v : h_x) v = f32_to_bf16_rn_host(x_dist(rng));
        // Align rows 0 and (m-1) with tied experts to exercise tie-breaking + multi-token dedup.
        for (int c = 0; c < K; ++c) {
            h_x[c] = h_router[c];
            h_x[size_t(m - 1) * K + c] = h_router[c];
        }
        // Inject a zero 128-block and a large outlier block to stress FP8 quant clamping.
        std::fill(h_x.begin() + 128, h_x.begin() + 256, uint16_t(0));
        h_x[256] = f32_to_bf16_rn_host(8000.0f);
        h_x[257] = f32_to_bf16_rn_host(-8000.0f);
        d_x.upload_bytes(h_x.data(), h_x.size() * sizeof(uint16_t), stream);

        launch_moe_router_topk_fused(
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
            m, d_ref_ids.ptr, d_ref_w.ptr, d_ref_m.ptr, stream);
        launch_moe_quant_fp8_128(
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            m, K, d_ref_q.ptr, d_ref_s.ptr, stream);

        std::vector<int32_t> ref_ids(size_t(m) * TopK);
        std::vector<float> ref_w(size_t(m) * TopK), ref_m(m);
        std::vector<uint8_t> ref_q(size_t(m) * K);
        std::vector<float> ref_s(size_t(m) * KB);
        CUDA_OK(cudaMemcpyAsync(ref_ids.data(), d_ref_ids.ptr, ref_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(ref_w.data(), d_ref_w.ptr, ref_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(ref_m.data(), d_ref_m.ptr, ref_m.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(ref_q.data(), d_ref_q.ptr, ref_q.size(), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(ref_s.data(), d_ref_s.ptr, ref_s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<MoeDedupEntry> ref_ent;
        if (m <= MoeConfig::kDecodeThreshold) {
            dedup_experts_m2_16_host(ref_ids.data(), m, ref_ent);
        }

        for (bool rec_m : {false, true}) {
            for (bool emit_d : {false, true}) {
                if (emit_d && m > MoeConfig::kDecodeThreshold) continue;
                CUDA_OK(cudaMemsetAsync(d_got_ids.ptr, 0xDE, size_t(m) * TopK * sizeof(int32_t), stream));
                CUDA_OK(cudaMemsetAsync(d_got_w.ptr, 0xDE, size_t(m) * TopK * sizeof(float), stream));
                CUDA_OK(cudaMemsetAsync(d_got_m.ptr, 0xDE, size_t(m) * sizeof(float), stream));
                CUDA_OK(cudaMemsetAsync(d_got_q.ptr, 0xDE, size_t(m) * K, stream));
                CUDA_OK(cudaMemsetAsync(d_got_s.ptr, 0xDE, size_t(m) * KB * sizeof(float), stream));
                CUDA_OK(cudaMemsetAsync(d_num_tiles.ptr, 0xDE, sizeof(int32_t), stream));
                CUDA_OK(cudaMemsetAsync(d_entries.ptr, 0xDE, d_entries.bytes, stream));

                launch_moe_router_topk_and_quant_fused(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                    m, d_got_ids.ptr, d_got_w.ptr,
                    rec_m ? d_got_m.ptr : nullptr,
                    d_got_q.ptr, d_got_s.ptr, stream,
                    emit_d ? d_num_tiles.ptr : nullptr,
                    emit_d ? d_entries.ptr : nullptr);

                std::vector<int32_t> got_ids(size_t(m) * TopK);
                std::vector<float> got_w(size_t(m) * TopK), got_m(m);
                std::vector<uint8_t> got_q(size_t(m) * K);
                std::vector<float> got_s(size_t(m) * KB);
                CUDA_OK(cudaMemcpyAsync(got_ids.data(), d_got_ids.ptr, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(got_w.data(), d_got_w.ptr, got_w.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                if (rec_m) {
                    CUDA_OK(cudaMemcpyAsync(got_m.data(), d_got_m.ptr, got_m.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                CUDA_OK(cudaMemcpyAsync(got_q.data(), d_got_q.ptr, got_q.size(), cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaMemcpyAsync(got_s.data(), d_got_s.ptr, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                int32_t got_u = -1;
                std::vector<MoeDedupEntry> got_ent(ref_ent.size());
                if (emit_d) {
                    CUDA_OK(cudaMemcpyAsync(&got_u, d_num_tiles.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(got_ent.data(), d_entries.ptr, got_ent.size() * sizeof(MoeDedupEntry), cudaMemcpyDeviceToHost, stream));
                }
                CUDA_OK(cudaStreamSynchronize(stream));

                CHECK(got_ids == ref_ids);
                CHECK(got_w == ref_w);
                if (rec_m) CHECK(got_m == ref_m);
                CHECK(got_q == ref_q);
                CHECK(got_s == ref_s);
                if (emit_d) {
                    CHECK(got_u == int32_t(ref_ent.size()));
                    for (size_t i = 0; i < ref_ent.size(); ++i) {
                        CHECK(got_ent[i].expert_and_count == ref_ent[i].expert_and_count);
                        CHECK(got_ent[i].tok_mask == ref_ent[i].tok_mask);
                        CHECK(got_ent[i].slots_lo == ref_ent[i].slots_lo);
                        CHECK(got_ent[i].slots_hi == ref_ent[i].slots_hi);
                    }
                }
            }
        }
    }

    // 2. CUDA Graph 7x overwrite coherence (A -> B -> C -> A) for M = {1, 2, 4, 5, 8, 9, 12, 16, 17, 32, 64}.
    for (int m : {1, 2, 4, 5, 8, 9, 12, 16, 17, 32, 64}) {
        const bool emit_d = (m >= 2 && m <= MoeConfig::kDecodeThreshold);
        std::vector<uint16_t> x_sets[3];
        std::vector<int32_t> eager_ids[3];
        std::vector<uint8_t> eager_q[3];
        std::vector<float> eager_s[3];
        int32_t eager_u[3] = {};
        for (int s = 0; s < 3; ++s) {
            x_sets[s].resize(size_t(m) * K);
            for (auto& v : x_sets[s]) v = f32_to_bf16_rn_host(x_dist(rng));
            d_x.upload_bytes(x_sets[s].data(), x_sets[s].size() * sizeof(uint16_t), stream);
            launch_moe_router_topk_and_quant_fused(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                m, d_ref_ids.ptr, d_ref_w.ptr, d_ref_m.ptr,
                d_ref_q.ptr, d_ref_s.ptr, stream,
                emit_d ? d_num_tiles.ptr : nullptr,
                emit_d ? d_entries.ptr : nullptr);
            eager_ids[s].resize(size_t(m) * TopK);
            eager_q[s].resize(size_t(m) * K);
            eager_s[s].resize(size_t(m) * KB);
            CUDA_OK(cudaMemcpyAsync(eager_ids[s].data(), d_ref_ids.ptr, eager_ids[s].size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(eager_q[s].data(), d_ref_q.ptr, eager_q[s].size(), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(eager_s[s].data(), d_ref_s.ptr, eager_s[s].size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            if (emit_d) CUDA_OK(cudaMemcpyAsync(&eager_u[s], d_num_tiles.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_router_topk_and_quant_fused(
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
            m, d_got_ids.ptr, d_got_w.ptr, d_got_m.ptr,
            d_got_q.ptr, d_got_s.ptr, stream,
            emit_d ? d_num_tiles.ptr : nullptr,
            emit_d ? d_entries.ptr : nullptr);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 7; ++rep) {
            const int s = rep % 3;
            d_x.upload_bytes(x_sets[s].data(), x_sets[s].size() * sizeof(uint16_t), stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            std::vector<int32_t> g_ids(size_t(m) * TopK);
            std::vector<uint8_t> g_q(size_t(m) * K);
            std::vector<float> g_s(size_t(m) * KB);
            int32_t g_u = -1;
            CUDA_OK(cudaMemcpyAsync(g_ids.data(), d_got_ids.ptr, g_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(g_q.data(), d_got_q.ptr, g_q.size(), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(g_s.data(), d_got_s.ptr, g_s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            if (emit_d) CUDA_OK(cudaMemcpyAsync(&g_u, d_num_tiles.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(g_ids == eager_ids[s]);
            CHECK(g_q == eager_q[s]);
            CHECK(g_s == eager_s[s]);
            if (emit_d) CHECK(g_u == eager_u[s]);
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    std::printf("  router_topk_and_quant_fused_gpu (M=1..16 dedup={F,T}, M=17..64, margins={F,T}, graph 7x): PASS (bit-exact)\n");
}

void test_router_2k_fused_gpu(const TestExperts& ex, cudaStream_t stream) {
    constexpr int E = MoeConfig::kNumExperts;
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int TopK = MoeConfig::kTopK;
    constexpr int KB = K / MoeConfig::kBlockSize;
    constexpr int kMaxM = 64;

    std::mt19937 rng(20260711);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<uint16_t> h_router(size_t(E) * K);
    for (auto& v : h_router) v = f32_to_bf16_rn_host(dist(rng));
    DevBuf<uint16_t> d_router(h_router.size());
    d_router.upload_bytes(h_router.data(), h_router.size() * sizeof(uint16_t), stream);

    DevBuf<uint16_t> d_x(size_t(kMaxM) * K);
    DevBuf<float> d_partial(4u * 64u * E);
    DevBuf<int32_t> d_ref_ids(size_t(kMaxM) * TopK);
    DevBuf<float> d_ref_w(size_t(kMaxM) * TopK);
    DevBuf<float> d_ref_m(kMaxM);
    DevBuf<uint8_t> d_ref_q(size_t(kMaxM) * K);
    DevBuf<float> d_ref_s(size_t(kMaxM) * KB);
    DevBuf<int32_t> d_ref_u(2);
    DevBuf<MoeDedupEntry> d_ref_ent(2 * 16 * TopK);

    DevBuf<int32_t> d_got_ids(size_t(kMaxM) * TopK);
    DevBuf<float> d_got_w(size_t(kMaxM) * TopK);
    DevBuf<float> d_got_m(kMaxM);
    DevBuf<uint8_t> d_got_q(size_t(kMaxM) * K);
    DevBuf<float> d_got_s(size_t(kMaxM) * KB);
    DevBuf<int32_t> d_got_u(2);
    DevBuf<MoeDedupEntry> d_got_ent(2 * 16 * TopK);

    for (int m : {1, 2, 4, 8, 9, 12, 16, 17, 24, 32, 64}) {
        std::vector<uint16_t> h_x(size_t(m) * K);
        for (auto& v : h_x) v = f32_to_bf16_rn_host(dist(rng));
        d_x.upload_bytes(h_x.data(), h_x.size() * sizeof(uint16_t), stream);

        for (bool use_margins : {false, true}) {
            const int max_dedup = (m >= 2 && m <= 16) ? 1 : 0;
            for (int do_dedup = 0; do_dedup <= max_dedup; ++do_dedup) {
                const bool emit_d = (do_dedup != 0);
                launch_moe_router_topk_and_quant_fused(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                    m, d_ref_ids.ptr, d_ref_w.ptr,
                    use_margins ? d_ref_m.ptr : nullptr,
                    d_ref_q.ptr, d_ref_s.ptr, stream,
                    emit_d ? d_ref_u.ptr : nullptr,
                    emit_d ? d_ref_ent.ptr : nullptr);

                for (bool pdl_wait : {false, true}) {
                    CUDA_OK(cudaMemsetAsync(d_got_ids.ptr, 0xFF, size_t(m) * TopK * sizeof(int32_t), stream));
                    CUDA_OK(cudaMemsetAsync(d_got_q.ptr, 0x55, size_t(m) * K, stream));
                    launch_moe_router_2k_fused(
                        reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                        reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                        m, d_partial.ptr, d_got_ids.ptr, d_got_w.ptr,
                        use_margins ? d_got_m.ptr : nullptr,
                        d_got_q.ptr, d_got_s.ptr, stream,
                        emit_d ? d_got_u.ptr : nullptr,
                        emit_d ? d_got_ent.ptr : nullptr,
                        pdl_wait);

                    std::vector<int32_t> r_ids(size_t(m) * TopK), g_ids(size_t(m) * TopK);
                    std::vector<float> r_w(size_t(m) * TopK), g_w(size_t(m) * TopK);
                    std::vector<float> r_m(m, 0.0f), g_m(m, 0.0f);
                    std::vector<uint8_t> r_q(size_t(m) * K), g_q(size_t(m) * K);
                    std::vector<float> r_s(size_t(m) * KB), g_s(size_t(m) * KB);
                    int32_t r_u = 0, g_u = 0;
                    CUDA_OK(cudaMemcpyAsync(r_ids.data(), d_ref_ids.ptr, r_ids.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(g_ids.data(), d_got_ids.ptr, g_ids.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(r_w.data(), d_ref_w.ptr, r_w.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(g_w.data(), d_got_w.ptr, g_w.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(r_q.data(), d_ref_q.ptr, r_q.size(), cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(g_q.data(), d_got_q.ptr, g_q.size(), cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(r_s.data(), d_ref_s.ptr, r_s.size() * 4, cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaMemcpyAsync(g_s.data(), d_got_s.ptr, g_s.size() * 4, cudaMemcpyDeviceToHost, stream));
                    if (use_margins) {
                        CUDA_OK(cudaMemcpyAsync(r_m.data(), d_ref_m.ptr, m * 4, cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(g_m.data(), d_got_m.ptr, m * 4, cudaMemcpyDeviceToHost, stream));
                    }
                    if (emit_d) {
                        CUDA_OK(cudaMemcpyAsync(&r_u, d_ref_u.ptr, 4, cudaMemcpyDeviceToHost, stream));
                        CUDA_OK(cudaMemcpyAsync(&g_u, d_got_u.ptr, 4, cudaMemcpyDeviceToHost, stream));
                    }
                    CUDA_OK(cudaStreamSynchronize(stream));
                    CHECK(g_ids == r_ids);
                    CHECK(g_q == r_q);
                    CHECK(g_s == r_s);
                    for (size_t i = 0; i < r_w.size(); ++i) CHECK(std::fabs(g_w[i] - r_w[i]) < 1e-6f);
                    if (use_margins) {
                        for (int i = 0; i < m; ++i) CHECK(std::fabs(g_m[i] - r_m[i]) < 1e-6f);
                    }
                    if (emit_d) {
                        CHECK(g_u == r_u);
                    }
                }
            }
        }
    }

    // Use independent input slices and disjoint outputs, but recycle the same
    // split-K workspace without an intervening operation or an input wait.
    std::vector<uint16_t> batch(size_t(kMaxM) * K);
    for (auto& v : batch) v = f32_to_bf16_rn_host(dist(rng));
    d_x.upload(batch, stream);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_x.ptr);
    const auto* router = reinterpret_cast<const __nv_bfloat16*>(d_router.ptr);
    launch_moe_router_2k_fused(x, router, kMaxM, d_partial.ptr, d_ref_ids.ptr, d_ref_w.ptr,
                               d_ref_m.ptr, d_ref_q.ptr, d_ref_s.ptr, stream);
    const auto ref_ids = d_ref_ids.download(stream);
    const auto ref_weights = d_ref_w.download(stream);
    const auto ref_margins = d_ref_m.download(stream);
    for (int rows : {8, 16, 32}) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int t = 0; t < kMaxM; t += rows) {
            launch_moe_router_2k_fused(x + t * K, router, rows, d_partial.ptr,
                                       d_got_ids.ptr + t * TopK, d_got_w.ptr + t * TopK,
                                       d_got_m.ptr + t, d_got_q.ptr + t * K,
                                       d_got_s.ptr + t * KB, stream, nullptr, nullptr, false);
        }
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 7; ++rep) {
            CUDA_OK(cudaGraphLaunch(exec, stream));
            CHECK(d_got_ids.download(stream) == ref_ids);
            CHECK(d_got_w.download(stream) == ref_weights);
            CHECK(d_got_m.download(stream) == ref_margins);
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    // CUDA Graph 7x overwrite coherence for M = {1, 8, 16, 32}
    for (int m : {1, 8, 16, 32}) {
        const bool emit_d = (m >= 2 && m <= 16);
        std::vector<std::vector<uint16_t>> h_xs(3, std::vector<uint16_t>(size_t(m) * K));
        std::vector<std::vector<int32_t>> eager_ids(3, std::vector<int32_t>(size_t(m) * TopK));
        std::vector<std::vector<uint8_t>> eager_q(3, std::vector<uint8_t>(size_t(m) * K));
        std::vector<int32_t> eager_u(3, 0);
        for (int s = 0; s < 3; ++s) {
            for (auto& v : h_xs[s]) v = f32_to_bf16_rn_host(dist(rng));
            d_x.upload_bytes(h_xs[s].data(), h_xs[s].size() * 2, stream);
            launch_moe_router_2k_fused(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
                m, d_partial.ptr, d_got_ids.ptr, d_got_w.ptr, d_got_m.ptr,
                d_got_q.ptr, d_got_s.ptr, stream,
                emit_d ? d_got_u.ptr : nullptr,
                emit_d ? d_got_ent.ptr : nullptr, false);
            CUDA_OK(cudaMemcpyAsync(eager_ids[s].data(), d_got_ids.ptr, eager_ids[s].size() * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(eager_q[s].data(), d_got_q.ptr, eager_q[s].size(), cudaMemcpyDeviceToHost, stream));
            if (emit_d) CUDA_OK(cudaMemcpyAsync(&eager_u[s], d_got_u.ptr, 4, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_moe_router_2k_fused(
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
            m, d_partial.ptr, d_got_ids.ptr, d_got_w.ptr, d_got_m.ptr,
            d_got_q.ptr, d_got_s.ptr, stream,
            emit_d ? d_got_u.ptr : nullptr,
            emit_d ? d_got_ent.ptr : nullptr, false);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        const int seq[7] = {0, 1, 2, 0, 2, 1, 0};
        for (int s : seq) {
            d_x.upload_bytes(h_xs[s].data(), h_xs[s].size() * 2, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            std::vector<int32_t> g_ids(size_t(m) * TopK);
            std::vector<uint8_t> g_q(size_t(m) * K);
            int32_t g_u = -1;
            CUDA_OK(cudaMemcpyAsync(g_ids.data(), d_got_ids.ptr, g_ids.size() * 4, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(g_q.data(), d_got_q.ptr, g_q.size(), cudaMemcpyDeviceToHost, stream));
            if (emit_d) CUDA_OK(cudaMemcpyAsync(&g_u, d_got_u.ptr, 4, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            CHECK(g_ids == eager_ids[s]);
            CHECK(g_q == eager_q[s]);
            if (emit_d) CHECK(g_u == eager_u[s]);
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }
    // All 256 tied, eight winners in one lane, and a tie across ranks 8 and 9.
    // At M=25 the second tile also writes its first high-word slot.
    std::fill(h_router.begin(), h_router.end(), uint16_t{0});
    for (int e = 0; e < E; ++e) {
        // Input coordinate 3+t selects disjoint groups, filling 128 entries per tile.
        h_router[e * K + 3 + e / TopK] = f32_to_bf16_rn_host(1.0f);
        if (e % 32 == 31) h_router[e * K + 1] = f32_to_bf16_rn_host(1.0f);
        if (e >= 247) h_router[e * K + 2] = f32_to_bf16_rn_host(1.0f);
    }
    d_router.upload(h_router, stream);
    std::vector<uint16_t> one_hot(size_t(kMaxM) * K, 0);
    for (int m : {7, 9, 17, 25, 32}) {
        const bool disjoint = m == 17 || m == 32;
        std::fill(one_hot.begin(), one_hot.end(), uint16_t{0});
        for (int t = 0; t < m; ++t) {
            one_hot[t * K + (disjoint ? 3 + t : t % 3)] = f32_to_bf16_rn_host(1.0f);
        }
        d_x.upload(one_hot, stream);
        CUDA_OK(cudaMemsetAsync(d_got_u.ptr, 0xff, d_got_u.bytes, stream));
        CUDA_OK(cudaMemsetAsync(d_got_ent.ptr, 0xff, d_got_ent.bytes, stream));
        launch_moe_router_2k_fused(
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_router.ptr),
            m, d_partial.ptr, d_got_ids.ptr, d_got_w.ptr, d_got_m.ptr, d_got_q.ptr, d_got_s.ptr,
            stream, d_got_u.ptr, d_got_ent.ptr);
        const auto ids = d_got_ids.download(stream);
        const auto weights = d_got_w.download(stream);
        const auto margins = d_got_m.download(stream);
        const auto counts = d_got_u.download(stream);
        const auto entries = d_got_ent.download(stream);
        for (int t = 0; t < m; ++t) {
            CHECK(margins[t] == (disjoint || t % 3 == 1 ? 1.0f : 0.0f));
            for (int k = 0; k < TopK; ++k) {
                const int expected = disjoint ? t * TopK + k :
                                     (t % 3 == 0) ? k : (t % 3 == 1) ? 31 + 32 * k : 247 + k;
                CHECK(ids[t * TopK + k] == expected);
                CHECK(weights[t * TopK + k] == 0.125f);
            }
        }
        if (m <= 16) CHECK(counts[1] == -1);
        for (size_t i = size_t(m) * TopK; i < entries.size(); ++i) {
            CHECK(entries[i].expert_and_count == 0xffffffffu);
        }
        for (int first = 0; first < m; first += 16) {
            std::vector<MoeDedupEntry> expected;
            dedup_experts_m2_16_host(ids.data() + first * TopK, std::min(16, m - first), expected);
            std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
                return (a.expert_and_count & 0xffffu) < (b.expert_and_count & 0xffffu);
            });
            CHECK(counts[first / 16] == int(expected.size()));
            CHECK(std::memcmp(entries.data() + first * TopK, expected.data(),
                              expected.size() * sizeof(MoeDedupEntry)) == 0);
        }
    }
    // Rotate ranks across rows so packed slots vary even for a single hot group.
    for (int t = 0; t < 16; ++t) {
        for (int k = 0; k < TopK; ++k) {
            h_router[(t / 8 * TopK + (t + k) % TopK) * K + 40 + t] =
                f32_to_bf16_rn_host(1.0f - k * 0.125f);
        }
    }
    d_router.upload(h_router, stream);
    // One spare row separates A2 and its scales even at M=32. Put the aligned
    // BF16 output after the workspace and guard all four outputs on both sides.
    const auto layout = moe_workspace_plan(33);
    DevBuf<uint8_t> scratch(layout.total_bytes + 32 * K * sizeof(uint16_t) + 256);
    auto run_dedup = [&](int m, MoeDedupLayout mode) {
        const bool merged = mode == MoeDedupLayout::Merged;
        auto& d_ids = merged ? d_got_ids : d_ref_ids;
        auto& d_entries = merged ? d_got_ent : d_ref_ent;
        auto& d_counts = merged ? d_got_u : d_ref_u;
        auto ids = d_ids.download(stream);
        auto entries = d_entries.download(stream);
        const auto counts = d_counts.download(stream);

        // Share two physical experts across all 256 logical experts only after
        // routing. Re-deduplicating the remapped IDs would collapse valid slots.
        for (int p = 0; p < m * TopK; ++p) ids[p] %= kNumTestExperts;
        for (int tile = 0; tile < (merged ? 1 : 2); ++tile) {
            const int first = tile * 16 * TopK;
            CHECK(counts[tile] > 0 && counts[tile] <= (merged ? m : std::min(16, m - 16 * tile)) * TopK);
            for (int i = 0; i < counts[tile]; ++i) {
                auto& word = entries[first + i].expert_and_count;
                CHECK((word & 0xffffu) < E);
                word = (word & 0xffff0000u) | ((word & 0xffffu) % kNumTestExperts);
            }
        }
        d_ids.upload(ids, stream);
        d_entries.upload(entries, stream);
        auto ws = MoeWorkspace::bind(scratch.ptr, layout);
        ws.router_scores = reinterpret_cast<__nv_bfloat16*>(d_entries.ptr);
        ws.num_tiles = d_counts.ptr;
        auto* out = reinterpret_cast<__nv_bfloat16*>(scratch.ptr + layout.total_bytes);
        const uint8_t poison = merged ? 0x55 : 0xaa;
        CUDA_OK(cudaMemsetAsync(scratch.ptr, poison, scratch.bytes, stream));
        launch_moe_decode_dedup(
            ex.d_w13.ptr, ex.d_w13_s.ptr, ex.d_w2.ptr, ex.d_w2_s.ptr,
            merged ? d_got_q.ptr : d_ref_q.ptr, merged ? d_got_s.ptr : d_ref_s.ptr,
            d_ids.ptr, merged ? d_got_w.ptr : d_ref_w.ptr, m, ws, out, stream,
            /*pre_deduped=*/true, /*down_mode=*/1, /*ar_order=*/false, mode);
        auto result = scratch.download(stream);
        size_t end = 0;
        auto check_gap = [&](size_t start, size_t size) {
            CHECK(end < start && start + size <= result.size());
            CHECK(std::all_of(result.begin() + end, result.begin() + start,
                              [poison](uint8_t v) { return v == poison; }));
            std::fill(result.begin() + end, result.begin() + start, 0);
            end = start + size;
        };
        const size_t paths = size_t(m) * TopK;
        check_gap(layout.a2_q_off, paths * MoeConfig::kIntermediateSize);
        check_gap(layout.a2_scales_off, paths * MoeConfig::kInterBlocks * sizeof(float));
        check_gap(layout.down_sorted_off, paths * K * sizeof(float));
        check_gap(layout.total_bytes, size_t(m) * K * sizeof(uint16_t));
        check_gap(result.size(), 0);
        return result;
    };

    enum class Pattern { Interleaved, Hot, Tied, Disjoint };
    for (int m : {17, 20, 24, 28, 32}) {
        for (auto pattern : {Pattern::Interleaved, Pattern::Hot, Pattern::Tied, Pattern::Disjoint}) {
            std::fill(one_hot.begin(), one_hot.end(), uint16_t{0});
            for (int t = 0; t < m; ++t) {
                const int col = pattern == Pattern::Tied ? 0 :
                                pattern == Pattern::Disjoint ? 3 + t :
                                40 + (pattern == Pattern::Hot ? 0 : (t % 2) * 8) + t % 8;
                one_hot[t * K + col] = f32_to_bf16_rn_host(1.0f);
                // These coordinates have zero router weights. Distinguish every
                // token in the expert projections without changing its Top-8.
                for (int j = 64; j < K; ++j) one_hot[t * K + j] = f32_to_bf16_rn_host(dist(rng));
            }
            d_x.upload(one_hot, stream);
            launch_moe_router_2k_fused(x, router, m, d_partial.ptr, d_ref_ids.ptr, d_ref_w.ptr,
                                       d_ref_m.ptr, d_ref_q.ptr, d_ref_s.ptr, stream,
                                       d_ref_u.ptr, d_ref_ent.ptr, false, MoeDedupLayout::PerTile);
            CUDA_OK(cudaMemsetAsync(d_got_u.ptr, 0xff, d_got_u.bytes, stream));
            CUDA_OK(cudaMemsetAsync(d_got_ent.ptr, 0xff, d_got_ent.bytes, stream));
            launch_moe_router_2k_fused(x, router, m, d_partial.ptr, d_got_ids.ptr, d_got_w.ptr,
                                       d_got_m.ptr, d_got_q.ptr, d_got_s.ptr, stream,
                                       d_got_u.ptr, d_got_ent.ptr, false, MoeDedupLayout::Merged);
            const auto ids = d_got_ids.download(stream);
            const auto weights = d_got_w.download(stream);
            const auto margins = d_got_m.download(stream);
            const auto counts = d_got_u.download(stream);
            const auto entries = d_got_ent.download(stream);
            CHECK(std::memcmp(ids.data(), d_ref_ids.download(stream).data(), m * TopK * sizeof(int32_t)) == 0);
            CHECK(std::memcmp(weights.data(), d_ref_w.download(stream).data(), m * TopK * sizeof(float)) == 0);
            CHECK(std::memcmp(margins.data(), d_ref_m.download(stream).data(), m * sizeof(float)) == 0);
            CHECK(counts[1] == -1);
            CHECK(counts[0] >= TopK && counts[0] <= m * TopK);

            std::array<std::vector<int>, E> paths;
            for (int t = 0; t < m; ++t) {
                for (int k = 0; k < TopK; ++k) {
                    const int e = pattern == Pattern::Tied ? k :
                                  pattern == Pattern::Disjoint ? t * TopK + k :
                                  (pattern == Pattern::Hot ? 0 : (t % 2) * TopK) + (t + k) % TopK;
                    CHECK(ids[t * TopK + k] == e);
                    paths[e].push_back(t * TopK + k);
                }
            }
            int dest = 0;
            for (int e = 0; e < E; ++e) {
                const bool split = paths[e].size() > 16;
                for (int half = 0; half <= int(split); ++half) {
                    uint32_t mask = 0, n = 0;
                    uint64_t slots = 0;
                    for (int path : paths[e]) {
                        const int t = path / TopK;
                        if (split && t / 16 != half) continue;
                        mask |= 1u << t;
                        slots |= uint64_t(path % TopK) << (4 * n++);
                    }
                    if (!n) continue;
                    const MoeDedupEntry expected{uint32_t(e) | (n << 16), mask,
                                                 uint32_t(slots), uint32_t(slots >> 32)};
                    CHECK(dest < counts[0]);
                    CHECK(std::memcmp(&entries[dest], &expected, sizeof(expected)) == 0);
                    ++dest;
                }
            }
            CHECK(dest == counts[0]);
            for (size_t i = dest; i < entries.size(); ++i) {
                CHECK(entries[i].expert_and_count == 0xffffffffu);
            }
            const auto reference = run_dedup(m, MoeDedupLayout::PerTile);
            CHECK(run_dedup(m, MoeDedupLayout::Merged) == reference);
        }
    }
    std::printf("  router_2k_fused_gpu (M=1..64, margins={F,T}, dedup={F,T}, pdl_wait={F,T}, graph 7x): PASS (bit-exact)\n");
}

}  // namespace

int main(int argc, char** argv) {
    const auto t0 = std::chrono::steady_clock::now();
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const char* ar_order = std::getenv("Q4_MOE_AR_ORDER");
    const bool strict = ar_order && ar_order[0] == '1';
    const bool batched = argc == 2 && std::string(argv[1]) == "--batch-ar-parity";
    if (batched || (argc == 2 && std::string(argv[1]) == "--ar-parity")) {
        test_ar_parity(make_test_experts(stream), stream, strict || batched, batched);
        CUDA_OK(cudaStreamDestroy(stream));
        CHECK(g_alloc_bytes == 0);
        return 0;
    }

    test_router_topk_gpu(stream);
    test_quant_fp8_128_gpu(stream);
    test_silu_and_shared_gate_gpu(stream);
    test_unpermute_reduce_gpu(stream);
    test_fused_dense_m1_64_gpu(stream);
    test_router_topk_and_quant_fused_gpu(stream);
    test_prefill_tile16_tail_order(stream);
    {
        TestExperts ex = make_test_experts(stream);
        test_router_2k_fused_gpu(ex, stream);
        test_ar_parity(ex, stream, true);
        test_ar_parity(ex, stream, true, true);
        test_decode_and_prefill_parity(ex, stream);
        test_decode_dedup_m2_16_gpu(ex, stream);
        test_prefill_m17_32_tile16_gpu(ex, stream);
        test_cuda_graph_overwrite_coherence(ex, stream);
        test_determinism_stress_50x(ex, stream);
    }
    CUDA_OK(cudaStreamDestroy(stream));
    CHECK(g_alloc_bytes == 0);
    CHECK(g_peak_bytes < kVramCapBytes);
    const double elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("engine_moe_gpu_test: PASS (%d checks, peak_vram=%.2f MiB < 16.00 MiB, time=%.2fs)\n",
                g_checks, double(g_peak_bytes) / (1024.0 * 1024.0), elapsed_s);
    return 0;
}
