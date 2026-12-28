// GPU correctness tests and SM120 bandwidth/compute microbenchmarks for paged_gqa_attn.
// Covers: RMSNorm, Fused PostNorm+Residual+PreNorm, QKV+Gate Prep (LocalSwaBf16,
// GlobalPagedBf16, GlobalPagedNvfp4), FlashAttention Prefill, Split-K FlashDecoding
// & Multi-Token DFlash2-16 Verify, overlapped kernel launch (PDL) chaining, and DFlash2-16 bidirectional-block attn.

#include "engine/ops/paged_gqa_attn.hpp"
#include "engine/ops/nvfp4_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace q4::engine;

namespace {

int g_failures = 0;
constexpr float kAttnScale = kGqaMuseAttnScale;       // 3.87 / sqrt(128) (verified Muse)
constexpr float kDFlashAttnScale = 0.08838834764831845f; // 1 / sqrt(128) (DFlash2)

void cuda_check(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        std::cerr << "[FAIL] CUDA error at line " << line << " (" << expr
                  << "): " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

#define CUDA_OK(expr) cuda_check((expr), #expr, __LINE__)

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) : count(n) {
        if (n > 0) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) cudaFree(ptr);
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void zero(cudaStream_t s = nullptr) {
        if (count > 0) CUDA_OK(cudaMemsetAsync(ptr, 0, count * sizeof(T), s));
    }
    void upload(const std::vector<T>& h, cudaStream_t s = nullptr) {
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice, s));
        }
    }
    std::vector<T> download(cudaStream_t s = nullptr) const {
        std::vector<T> h(count);
        if (count > 0) {
            CUDA_OK(cudaMemcpyAsync(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s));
            CUDA_OK(cudaStreamSynchronize(s));
        }
        return h;
    }
    __nv_bfloat16* bf16() const {
        return reinterpret_cast<__nv_bfloat16*>(ptr);
    }
};

struct ParityStats {
    float max_abs = 0.0f;
    double cosine = 0.0;
    size_t nan_count = 0;
};

ParityStats compute_stats(const std::vector<float>& got, const std::vector<float>& ref) {
    ParityStats st{};
    if (got.size() != ref.size() || got.empty()) {
        st.max_abs = std::numeric_limits<float>::infinity();
        return st;
    }
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++st.nan_count;
            continue;
        }
        const float d = std::fabs(got[i] - ref[i]);
        if (d > st.max_abs) st.max_abs = d;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        na += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        nb += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double denom = std::sqrt(na * nb);
    st.cosine = (denom > 0.0) ? (dot / denom) : (st.max_abs == 0.0f ? 1.0 : 0.0);
    return st;
}

std::vector<uint16_t> f32_to_bf16_vec(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = gqa_f32_to_bf16_bits(v[i]);
    return out;
}

std::vector<float> bf16_to_f32_vec(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = gqa_bf16_bits_to_f32(v[i]);
    return out;
}

std::vector<float> make_rand_bf16_f32(size_t n, std::mt19937& rng, float stddev = 0.5f) {
    std::normal_distribution<float> dist(0.0f, stddev);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = gqa_bf16_round(dist(rng));
    return out;
}

void check_parity(const std::vector<uint16_t>& got_bf16,
                  const std::vector<float>& ref_f32,
                  const std::string& tag,
                  float max_abs_tol,
                  double min_cos) {
    const auto got = bf16_to_f32_vec(got_bf16);
    const ParityStats st = compute_stats(got, ref_f32);
    const bool ok = (st.nan_count == 0) && (st.max_abs <= max_abs_tol) && (st.cosine >= min_cos);
    if (!ok) {
        std::cerr << "[FAIL] " << tag << " nan=" << st.nan_count
                  << " max_abs=" << st.max_abs << " (tol=" << max_abs_tol << ")"
                  << " cos=" << std::setprecision(7) << st.cosine << " (min=" << min_cos << ")\n";
        ++g_failures;
    }
}

void check_bf16_bit_exact(const std::vector<uint16_t>& a,
                          const std::vector<uint16_t>& b,
                          const std::string& tag) {
    expect(a.size() == b.size(), tag + ": size mismatch");
    size_t diffs = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (a[i] != b[i]) {
            if (diffs < 4) {
                std::cerr << "  [" << tag << "] idx=" << i
                          << " a=0x" << std::hex << a[i] << " b=0x" << b[i] << std::dec << "\n";
            }
            ++diffs;
        }
    }
    expect(diffs == 0, tag + ": " + std::to_string(diffs) + " bit differences");
}

template <typename Fn>
float bench_us(Fn&& fn, cudaStream_t stream, int warmup = 10, int iters = 50) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    CUDA_OK(cudaEventCreate(&ev_start));
    CUDA_OK(cudaEventCreate(&ev_stop));
    CUDA_OK(cudaEventRecord(ev_start, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_OK(cudaEventRecord(ev_stop, stream));
    CUDA_OK(cudaEventSynchronize(ev_stop));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
    CUDA_OK(cudaEventDestroy(ev_start));
    CUDA_OK(cudaEventDestroy(ev_stop));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

// ============================================================================
// 1. RMSNorm & Fused Post-Norm + Residual + Pre-Norm
// ============================================================================
void test_rmsnorm_and_fusion(cudaStream_t stream) {
    std::cout << "[1/6] RMSNorm & Fused PostNorm+Residual+PreNorm...\n";
    std::mt19937 rng(101u);

    for (int H : {128, kGqaMuseHiddenSize}) {
        for (int M : {1, 7, 32}) {
            const auto hx = make_rand_bf16_f32(static_cast<size_t>(M * H), rng, 1.0f);
            const auto hw = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.3f);
            DevBuf<uint16_t> d_x(hx.size()), d_w(hw.size()), d_out(hx.size());
            d_x.upload(f32_to_bf16_vec(hx), stream);
            d_w.upload(f32_to_bf16_vec(hw), stream);

            for (bool uo : {false, true}) {
                for (bool pdl : {false, true}) {
                    std::vector<float> ref(hx.size());
                    gqa_rmsnorm_cpu(hx.data(), hw.data(), ref.data(), M, H, kGqaMuseRmsNormEps, uo);

                    GqaRmsNormParams p{};
                    p.x = d_x.bf16();
                    p.weight = d_w.bf16();
                    p.out = d_out.bf16();
                    p.num_tokens = M;
                    p.hidden_size = H;
                    p.eps = kGqaMuseRmsNormEps;
                    p.add_unit_offset = uo;
                    p.pdl_wait = pdl;
                    p.pdl_trigger = pdl;
                    launch_gqa_rmsnorm(p, stream);
                    check_parity(
                        d_out.download(stream), ref,
                        "rmsnorm H=" + std::to_string(H) + " M=" + std::to_string(M) +
                            " uo=" + std::to_string(uo) + " pdl=" + std::to_string(pdl),
                        2e-2f, 0.9999);
                }
            }
        }
    }

    // Fused PostNorm + Residual + PreNorm (H=6656, M=1,16,64)
    const int H = kGqaMuseHiddenSize;
    for (int M : {1, 16, 64}) {
        const auto hx0 = make_rand_bf16_f32(static_cast<size_t>(M * H), rng, 0.7f);
        const auto hy = make_rand_bf16_f32(static_cast<size_t>(M * H), rng, 1.5f);
        const auto hwp = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.25f);
        const auto hwr = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.25f);

        DevBuf<uint16_t> d_x(hx0.size()), d_y(hy.size()), d_wp(hwp.size()), d_wr(hwr.size());
        DevBuf<uint16_t> d_norm(hx0.size());
        d_y.upload(f32_to_bf16_vec(hy), stream);
        d_wp.upload(f32_to_bf16_vec(hwp), stream);
        d_wr.upload(f32_to_bf16_vec(hwr), stream);

        for (bool with_norm : {false, true}) {
            for (bool pdl : {false, true}) {
                d_x.upload(f32_to_bf16_vec(hx0), stream);
                d_norm.zero(stream);

                std::vector<float> ref_x = hx0;
                std::vector<float> ref_norm(hx0.size(), 0.0f);
                gqa_fused_post_norm_residual_pre_norm_cpu(
                    ref_x.data(), hy.data(), hwp.data(), hwr.data(),
                    with_norm ? ref_norm.data() : nullptr,
                    M, H, kGqaMusePostNormEps, kGqaMuseRmsNormEps,
                    false, true, true);

                GqaFusedNormResidualParams p{};
                p.x_inout = d_x.bf16();
                p.y_in = d_y.bf16();
                p.w_post = d_wp.bf16();
                p.w_pre = d_wr.bf16();
                p.norm_out = with_norm ? d_norm.bf16() : nullptr;
                p.num_tokens = M;
                p.hidden_size = H;
                p.post_eps = kGqaMusePostNormEps;
                p.pre_eps = kGqaMuseRmsNormEps;
                p.post_unit_offset = false;
                p.pre_unit_offset = true;
                p.pdl_wait = pdl;
                p.pdl_trigger = pdl;
                launch_gqa_fused_norm_residual(p, stream);

                const std::string tag = "fused M=" + std::to_string(M) +
                                        " norm=" + std::to_string(with_norm) +
                                        " pdl=" + std::to_string(pdl);
                check_parity(d_x.download(stream), ref_x, tag + " x_inout", 2e-2f, 0.9999);
                if (with_norm) {
                    check_parity(d_norm.download(stream), ref_norm, tag + " norm_out", 2e-2f, 0.9999);
                }
            }
        }
    }

    // Fused norm + residual + NVFP4 conversion: launch_gqa_fused_norm_residual_to_nvfp4 bit-exact vs 2-kernel path
    for (int H : {6656, 4112}) {
        const std::vector<int> ms = (H == 6656) ? std::vector<int>{1, 16, 33, 129} : std::vector<int>{7};
        const auto h_wp = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.25f);
        const auto h_wr = make_rand_bf16_f32(static_cast<size_t>(H), rng, 0.25f);
        DevBuf<uint16_t> d_wp(static_cast<size_t>(H)), d_wr(static_cast<size_t>(H));
        d_wp.upload(f32_to_bf16_vec(h_wp), stream);
        d_wr.upload(f32_to_bf16_vec(h_wr), stream);

        for (int M : ms) {
            const auto h_x = make_rand_bf16_f32(static_cast<size_t>(M) * H, rng, 1.0f);
            const auto h_y = make_rand_bf16_f32(static_cast<size_t>(M) * H, rng, 0.5f);
            const auto h_x_bits = f32_to_bf16_vec(h_x);
            const auto h_y_bits = f32_to_bf16_vec(h_y);
            const float static_s2 = 0.0025f;
            const size_t fp4_bytes = static_cast<size_t>(M) * (H / 2);
            const size_t sf_sw_bytes = nvfp4_swizzled_sf_size(M, H);
            const size_t sf_lin_bytes = static_cast<size_t>(M) * (H / 16);

            DevBuf<uint16_t> d_x_ref(h_x_bits.size()), d_x_got(h_x_bits.size());
            DevBuf<uint16_t> d_y(h_y_bits.size()), d_norm_ref(h_x_bits.size());
            DevBuf<uint8_t> d_fp4_ref(fp4_bytes), d_fp4_got(fp4_bytes);
            DevBuf<uint8_t> d_sf_ref(sf_sw_bytes), d_sf_got(sf_sw_bytes);
            DevBuf<float> d_s2_ref(static_cast<size_t>(M)), d_s2_got(static_cast<size_t>(M));
            d_y.upload(h_y_bits, stream);

            for (Nvfp4ActScaleMode mode : {Nvfp4ActScaleMode::StaticPerTensor,
                                           Nvfp4ActScaleMode::DynamicPerToken}) {
                // 2-kernel production reference (swizzled SF)
                d_x_ref.upload(h_x_bits, stream);
                d_norm_ref.zero(stream);
                d_fp4_ref.zero(stream);
                CUDA_OK(cudaMemsetAsync(d_sf_ref.ptr, 0xA5, sf_sw_bytes, stream));
                d_s2_ref.zero(stream);

                GqaFusedNormResidualParams p{};
                p.x_inout = d_x_ref.bf16();
                p.y_in = d_y.bf16();
                p.w_post = d_wp.bf16();
                p.w_pre = d_wr.bf16();
                p.norm_out = d_norm_ref.bf16();
                p.num_tokens = M;
                p.hidden_size = H;
                p.post_eps = kGqaMusePostNormEps;
                p.pre_eps = kGqaMuseRmsNormEps;
                p.post_unit_offset = true;
                p.pre_unit_offset = true;
                launch_gqa_fused_norm_residual(p, stream);
                quantize_bf16_to_nvfp4_swizzled(
                    d_norm_ref.bf16(), d_fp4_ref.ptr, d_sf_ref.ptr,
                    d_s2_ref.ptr, M, H, static_s2, mode, stream);

                // Fused swizzled SF check (including padded M-tail zero verification)
                d_x_got.upload(h_x_bits, stream);
                d_fp4_got.zero(stream);
                CUDA_OK(cudaMemsetAsync(d_sf_got.ptr, 0xA5, sf_sw_bytes, stream));
                d_s2_got.zero(stream);
                p.x_inout = d_x_got.bf16();
                p.norm_out = nullptr;
                launch_gqa_fused_norm_residual_to_nvfp4(
                    p, d_fp4_got.ptr, d_sf_got.ptr,
                    (mode == Nvfp4ActScaleMode::DynamicPerToken) ? d_s2_got.ptr : nullptr,
                    static_s2, nullptr, mode, /*swizzled_sf=*/true, stream);

                const std::string tag = "norm_to_nvfp4 H=" + std::to_string(H) +
                                        " M=" + std::to_string(M) +
                                        " dyn=" + std::to_string(mode == Nvfp4ActScaleMode::DynamicPerToken);
                check_bf16_bit_exact(d_x_got.download(stream), d_x_ref.download(stream), tag + " x_sw");
                const auto fp4_r = d_fp4_ref.download(stream);
                const auto fp4_g = d_fp4_got.download(stream);
                const auto sf_r = d_sf_ref.download(stream);
                const auto sf_g = d_sf_got.download(stream);
                expect(fp4_g == fp4_r, tag + " fp4_sw byte mismatch");
                expect(sf_g == sf_r, tag + " sf_sw byte mismatch");
                if (mode == Nvfp4ActScaleMode::DynamicPerToken) {
                    const auto s2_r = d_s2_ref.download(stream);
                    const auto s2_g = d_s2_got.download(stream);
                    expect(s2_g == s2_r, tag + " row_s2_sw mismatch");
                }

                // Fused linear SF check (FP4 matches swizzled, linear SF matches unswizzled sf_r)
                d_x_got.upload(h_x_bits, stream);
                d_fp4_got.zero(stream);
                CUDA_OK(cudaMemsetAsync(d_sf_got.ptr, 0xA5, sf_lin_bytes, stream));
                launch_gqa_fused_norm_residual_to_nvfp4(
                    p, d_fp4_got.ptr, d_sf_got.ptr,
                    (mode == Nvfp4ActScaleMode::DynamicPerToken) ? d_s2_got.ptr : nullptr,
                    static_s2, nullptr, mode, /*swizzled_sf=*/false, stream);
                expect(d_fp4_got.download(stream) == fp4_r, tag + " fp4_lin byte mismatch");
                const auto sf_lin_g = d_sf_got.download(stream);
                const size_t k_blocks = static_cast<size_t>(H / 16);
                const size_t k_blocks_pad = (k_blocks + 3u) & ~3u;
                size_t sf_lin_diffs = 0;
                for (int r = 0; r < M; ++r) {
                    for (size_t kb = 0; kb < k_blocks; ++kb) {
                        const uint8_t want = sf_r[nvfp4_swizzled_sf_offset(
                            static_cast<size_t>(r), kb, k_blocks_pad)];
                        if (sf_lin_g[static_cast<size_t>(r) * k_blocks + kb] != want) {
                            ++sf_lin_diffs;
                        }
                    }
                }
                expect(sf_lin_diffs == 0, tag + " sf_lin diffs=" + std::to_string(sf_lin_diffs));
            }
        }
    }
}

// ============================================================================
// 2. Fused QKV+Gate Prep & KV Write (All 3 KV Modes)
// ============================================================================
void test_qkv_prep(cudaStream_t stream) {
    std::cout << "[2/6] Fused QKV+Gate Prep & KV Write...\n";
    std::mt19937 rng(202u);
    const int Q = kGqaMuseNumQHeads;
    const int KV = kGqaMuseNumKVHeads;
    const int D = kGqaMuseHeadDim;
    const int row_stride = kGqaMuseQkvGateWidth; // 8704

    // 2a. LocalSwaBf16: HalfSplit & Interleaved, wrap-around & 1M-ctx positions, RmsNorm & L2Norm,
    //     weightless & weighted. Each token maps to a distinct (slot, pos % 2048) entry.
    {
        const std::vector<int32_t> h_pos = {0, 2047, 2048, 2049, 4097, 1048575};
        const std::vector<int32_t> h_slots = {1, 0, 2, 0, 1, 2};
        const int M = static_cast<int>(h_pos.size());
        const int max_slots = 3;
        const int num_layers = 2;
        const int layer_idx = 1;

        const auto h_qkv = make_rand_bf16_f32(static_cast<size_t>(M * row_stride), rng, 0.8f);
        const auto h_qw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.3f);
        const auto h_kw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.3f);

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_q_out(static_cast<size_t>(M * Q * D));
        DevBuf<uint16_t> d_qw(D), d_kw(D);
        DevBuf<int32_t> d_pos(M), d_slots(M);
        d_qkv.upload(f32_to_bf16_vec(h_qkv), stream);
        d_qw.upload(f32_to_bf16_vec(h_qw), stream);
        d_kw.upload(f32_to_bf16_vec(h_kw), stream);
        d_pos.upload(h_pos, stream);
        d_slots.upload(h_slots, stream);

        const size_t pool_elems = static_cast<size_t>(max_slots) * num_layers * 2u *
                                  kGqaMuseSlidingWindow * KV * D;
        DevBuf<uint16_t> d_swa(pool_elems);

        for (GqaQkNormKind nk : {GqaQkNormKind::RmsNorm, GqaQkNormKind::L2Norm}) {
            for (GqaRopeLayout rl : {GqaRopeLayout::HalfSplit, GqaRopeLayout::Interleaved}) {
                for (bool weighted : {false, true}) {
                    d_swa.zero(stream);
                    d_q_out.zero(stream);
                    SwaRingKvView swa = SwaRingKvView::make_combined(
                        d_swa.ptr, num_layers, layer_idx, kGqaMuseSlidingWindow, KV, D);

                    GqaQkvPrepParams p{};
                    p.qkv_in = d_qkv.bf16();
                    p.q_out = d_q_out.bf16();
                    p.q_norm_weight = weighted ? d_qw.bf16() : nullptr;
                    p.k_norm_weight = weighted ? d_kw.bf16() : nullptr;
                    p.positions = d_pos.ptr;
                    p.slot_ids = d_slots.ptr;
                    p.num_tokens = M;
                    p.qkv_row_stride = row_stride;
                    p.num_q_heads = Q;
                    p.num_kv_heads = KV;
                    p.head_dim = D;
                    p.qk_norm_kind = nk;
                    p.qk_norm_eps = kGqaMuseRmsNormEps;
                    p.q_post_norm_scale = (nk == GqaQkNormKind::L2Norm) ? kGqaMuseQkScaleFactor : 1.0f;
                    p.k_post_norm_scale = (nk == GqaQkNormKind::L2Norm) ? kGqaMuseQkScaleFactor : 1.0f;
                    p.apply_rope = true;
                    p.rope_theta = kGqaMuseRopeTheta;
                    p.rope_layout = rl;
                    p.kv_mode = GqaKvMode::LocalSwaBf16;
                    p.swa_kv = swa;
                    launch_gqa_qkv_prep(p, stream);

                    const auto got_q = d_q_out.download(stream);
                    const auto got_swa = d_swa.download(stream);

                    std::vector<float> ref_q(static_cast<size_t>(M * Q * D));
                    for (int t = 0; t < M; ++t) {
                        const float* row = h_qkv.data() + static_cast<size_t>(t * row_stride);
                        for (int qh = 0; qh < Q; ++qh) {
                            float* dst = ref_q.data() + static_cast<size_t>((t * Q + qh) * D);
                            std::copy_n(row + qh * D, D, dst);
                            gqa_apply_qk_norm_rope_head_cpu(
                                dst, D, nk, kGqaMuseRmsNormEps,
                                weighted ? h_qw.data() : nullptr, false,
                                p.q_post_norm_scale, true, h_pos[static_cast<size_t>(t)],
                                kGqaMuseRopeTheta, rl);
                        }
                    }
                    const std::string tag = "qkv_swa nk=" + std::to_string(static_cast<int>(nk)) +
                                            " rl=" + std::to_string(static_cast<int>(rl)) +
                                            " w=" + std::to_string(weighted);
                    check_parity(got_q, ref_q, tag + " Q", 3e-2f, 0.9998);

                    // Verify written K and V at ring slots (pos % 2048).
                    // Note: tokens 0,1,2,3,4 write unique (slot, pos % 2048) pairs!
                    //   t=0 (s=1,p=0)->(1,0); t=1 (s=0,p=2047)->(0,2047);
                    //   t=2 (s=1,p=2048)->(1,0) OVERWRITES t=0!
                    //   t=3 (s=0,p=2049)->(0,1); t=4 (s=1,p=4097)->(1,1).
                    for (int t = 1; t < M; ++t) {
                        const int slot = h_slots[static_cast<size_t>(t)];
                        const int rp = h_pos[static_cast<size_t>(t)] % kGqaMuseSlidingWindow;
                        const float* row = h_qkv.data() + static_cast<size_t>(t * row_stride);
                        const int64_t half_elems =
                            static_cast<int64_t>(kGqaMuseSlidingWindow) * KV * D;
                        for (int kvh = 0; kvh < KV; ++kvh) {
                            const int64_t off =
                                static_cast<int64_t>(slot) * swa.slot_stride_elems +
                                static_cast<int64_t>(layer_idx) * swa.layer_stride_elems +
                                static_cast<int64_t>(rp) * swa.token_stride_elems +
                                static_cast<int64_t>(kvh) * swa.head_stride_elems;
                            std::vector<float> ref_k(D);
                            std::copy_n(row + kGqaMuseQWidth + kvh * D, D, ref_k.data());
                            gqa_apply_qk_norm_rope_head_cpu(
                                ref_k.data(), D, nk, kGqaMuseRmsNormEps,
                                weighted ? h_kw.data() : nullptr, false,
                                p.k_post_norm_scale, true, h_pos[static_cast<size_t>(t)],
                                kGqaMuseRopeTheta, rl);
                            std::vector<float> ref_v(D);
                            std::copy_n(row + kGqaMuseQWidth + kGqaMuseKVWidth + kvh * D, D, ref_v.data());

                            std::vector<uint16_t> got_k(got_swa.begin() + off,
                                                        got_swa.begin() + off + D);
                            std::vector<uint16_t> got_v(got_swa.begin() + half_elems + off,
                                                        got_swa.begin() + half_elems + off + D);
                            check_parity(got_k, ref_k, tag + " K t=" + std::to_string(t), 3e-2f, 0.9998);
                            check_parity(got_v, ref_v, tag + " V t=" + std::to_string(t), 0.0f, 0.999999);
                        }
                    }
                }
            }
        }
    }

    // 2b. GlobalPagedBf16: NoPE (apply_rope=false), shuffled page_table across 255/256/257/513
    {
        const std::vector<int32_t> h_pos = {255, 256, 257, 513};
        const std::vector<int32_t> h_slots = {1, 0, 1, 0};
        const int M = static_cast<int>(h_pos.size());
        const int max_pages_per_seq = 4;
        const int num_phys_pages = 8;
        const int num_global_layers = 2;
        const int layer_idx = 1;
        // Shuffled page table [slot=0: 6,1,4,2], [slot=1: 5,0,7,3]
        const std::vector<int32_t> h_pt = {6, 1, 4, 2, 5, 0, 7, 3};

        const auto h_qkv = make_rand_bf16_f32(static_cast<size_t>(M * row_stride), rng, 0.8f);
        const auto h_qw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.3f);
        const auto h_kw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.3f);

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_q_out(static_cast<size_t>(M * Q * D));
        DevBuf<uint16_t> d_qw(D), d_kw(D);
        DevBuf<int32_t> d_pos(M), d_slots(M), d_pt(h_pt.size());
        d_qkv.upload(f32_to_bf16_vec(h_qkv), stream);
        d_qw.upload(f32_to_bf16_vec(h_qw), stream);
        d_kw.upload(f32_to_bf16_vec(h_kw), stream);
        d_pos.upload(h_pos, stream);
        d_slots.upload(h_slots, stream);
        d_pt.upload(h_pt, stream);

        const size_t pool_elems = static_cast<size_t>(num_phys_pages) * num_global_layers * 2u *
                                  kGqaMuseDefaultPageTokens * KV * D;
        DevBuf<uint16_t> d_kv(pool_elems);
        d_kv.zero(stream);

        PagedBf16KvView pkv = PagedBf16KvView::make_combined(
            d_kv.ptr, d_pt.ptr, max_pages_per_seq, num_global_layers, layer_idx);

        GqaQkvPrepParams p{};
        p.qkv_in = d_qkv.bf16();
        p.q_out = d_q_out.bf16();
        p.q_norm_weight = d_qw.bf16();
        p.k_norm_weight = d_kw.bf16();
        p.positions = d_pos.ptr;
        p.slot_ids = d_slots.ptr;
        p.num_tokens = M;
        p.qkv_row_stride = row_stride;
        p.qk_norm_kind = GqaQkNormKind::RmsNorm;
        p.qk_norm_eps = kGqaMuseRmsNormEps;
        p.apply_rope = false;
        p.kv_mode = GqaKvMode::GlobalPagedBf16;
        p.paged_bf16_kv = pkv;
        launch_gqa_qkv_prep(p, stream);

        const auto got_q = d_q_out.download(stream);
        const auto got_kv = d_kv.download(stream);
        const int64_t half_elems = static_cast<int64_t>(kGqaMuseDefaultPageTokens) * KV * D;

        std::vector<float> ref_q(static_cast<size_t>(M * Q * D));
        for (int t = 0; t < M; ++t) {
            const float* row = h_qkv.data() + static_cast<size_t>(t * row_stride);
            for (int qh = 0; qh < Q; ++qh) {
                float* dst = ref_q.data() + static_cast<size_t>((t * Q + qh) * D);
                std::copy_n(row + qh * D, D, dst);
                gqa_apply_qk_norm_rope_head_cpu(
                    dst, D, GqaQkNormKind::RmsNorm, kGqaMuseRmsNormEps, h_qw.data(), false, 1.0f,
                    false, h_pos[static_cast<size_t>(t)], kGqaMuseRopeTheta, GqaRopeLayout::HalfSplit);
            }
            const int slot = h_slots[static_cast<size_t>(t)];
            const int pos = h_pos[static_cast<size_t>(t)];
            const int lp = pos / kGqaMuseDefaultPageTokens;
            const int po = pos % kGqaMuseDefaultPageTokens;
            const int pp = h_pt[static_cast<size_t>(slot * max_pages_per_seq + lp)];
            for (int kvh = 0; kvh < KV; ++kvh) {
                const int64_t off =
                    static_cast<int64_t>(pp) * pkv.page_stride_elems +
                    static_cast<int64_t>(layer_idx) * pkv.layer_stride_elems +
                    static_cast<int64_t>(po) * pkv.token_stride_elems +
                    static_cast<int64_t>(kvh) * pkv.head_stride_elems;
                std::vector<float> ref_k(D), ref_v(D);
                std::copy_n(row + kGqaMuseQWidth + kvh * D, D, ref_k.data());
                std::copy_n(row + kGqaMuseQWidth + kGqaMuseKVWidth + kvh * D, D, ref_v.data());
                gqa_apply_qk_norm_rope_head_cpu(
                    ref_k.data(), D, GqaQkNormKind::RmsNorm, kGqaMuseRmsNormEps, h_kw.data(), false,
                    1.0f, false, pos, kGqaMuseRopeTheta, GqaRopeLayout::HalfSplit);
                std::vector<uint16_t> got_k(got_kv.begin() + off, got_kv.begin() + off + D);
                std::vector<uint16_t> got_v(got_kv.begin() + half_elems + off,
                                            got_kv.begin() + half_elems + off + D);
                check_parity(got_k, ref_k, "qkv_global_bf16 K t=" + std::to_string(t), 2e-2f, 0.9998);
                check_parity(got_v, ref_v, "qkv_global_bf16 V t=" + std::to_string(t), 0.0f, 0.999999);
            }
        }
        check_parity(got_q, ref_q, "qkv_global_bf16 Q", 2e-2f, 0.9998);
    }

    // 2c. GlobalPagedNvfp4: NoPE, shuffled page_table, verify bit-exact V packing & K match
    {
        const std::vector<int32_t> h_pos = {255, 256, 257, 513};
        const std::vector<int32_t> h_slots = {1, 0, 1, 0};
        const int M = static_cast<int>(h_pos.size());
        const int max_pages_per_seq = 4;
        const int num_phys_pages = 8;
        const int num_global_layers = 2;
        const int layer_idx = 0;
        const std::vector<int32_t> h_pt = {4, 7, 1, 3, 2, 5, 0, 6};

        const auto h_qkv = make_rand_bf16_f32(static_cast<size_t>(M * row_stride), rng, 1.0f);
        const auto h_qw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.3f);
        const auto h_kw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.3f);

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_q_out(static_cast<size_t>(M * Q * D));
        DevBuf<uint16_t> d_qw(D), d_kw(D);
        DevBuf<int32_t> d_pos(M), d_slots(M), d_pt(h_pt.size());
        d_qkv.upload(f32_to_bf16_vec(h_qkv), stream);
        d_qw.upload(f32_to_bf16_vec(h_qw), stream);
        d_kw.upload(f32_to_bf16_vec(h_kw), stream);
        d_pos.upload(h_pos, stream);
        d_slots.upload(h_slots, stream);
        d_pt.upload(h_pt, stream);

        const size_t pool_bytes = static_cast<size_t>(num_phys_pages) *
                                  PagedNvfp4KvView::bytes_per_page(num_global_layers);
        DevBuf<uint8_t> d_nvfp4(pool_bytes);
        d_nvfp4.zero(stream);

        PagedNvfp4KvView nkv = PagedNvfp4KvView::make_default(
            d_nvfp4.ptr, d_pt.ptr, max_pages_per_seq, num_global_layers, layer_idx);

        GqaQkvPrepParams p{};
        p.qkv_in = d_qkv.bf16();
        p.q_out = d_q_out.bf16();
        p.q_norm_weight = d_qw.bf16();
        p.k_norm_weight = d_kw.bf16();
        p.positions = d_pos.ptr;
        p.slot_ids = d_slots.ptr;
        p.num_tokens = M;
        p.qkv_row_stride = row_stride;
        p.qk_norm_kind = GqaQkNormKind::L2Norm;
        p.qk_norm_eps = kGqaMuseRmsNormEps;
        p.q_post_norm_scale = kGqaMuseQkScaleFactor;
        p.k_post_norm_scale = kGqaMuseQkScaleFactor;
        p.apply_rope = false;
        p.kv_mode = GqaKvMode::GlobalPagedNvfp4;
        p.paged_nvfp4_kv = nkv;
        launch_gqa_qkv_prep(p, stream);

        const auto got_nv = d_nvfp4.download(stream);
        for (int t = 0; t < M; ++t) {
            const float* row = h_qkv.data() + static_cast<size_t>(t * row_stride);
            const int slot = h_slots[static_cast<size_t>(t)];
            const int pos = h_pos[static_cast<size_t>(t)];
            const int lp = pos / kGqaMuseDefaultPageTokens;
            const int po = pos % kGqaMuseDefaultPageTokens;
            const int pp = h_pt[static_cast<size_t>(slot * max_pages_per_seq + lp)];
            for (int kvh = 0; kvh < KV; ++kvh) {
                const int64_t off =
                    static_cast<int64_t>(pp) * nkv.page_stride_bytes +
                    static_cast<int64_t>(layer_idx) * nkv.layer_stride_bytes +
                    static_cast<int64_t>(po) * nkv.token_stride_bytes +
                    static_cast<int64_t>(kvh) * nkv.head_stride_bytes;
                const uint8_t* entry = got_nv.data() + off;

                // V is unnormalized -> packed bytes MUST match gqa_nvfp4_pack_head_cpu bit-for-bit!
                std::vector<float> ref_v(D);
                std::copy_n(row + kGqaMuseQWidth + kGqaMuseKVWidth + kvh * D, D, ref_v.data());
                std::array<uint8_t, 64> exp_vd{};
                std::array<uint8_t, 8> exp_vs{};
                gqa_nvfp4_pack_head_cpu(ref_v.data(), exp_vd.data(), exp_vs.data());
                expect(std::memcmp(entry + kGqaNvfp4VDataOffset, exp_vd.data(), 64) == 0,
                       "qkv_nvfp4 V data bit-exact t=" + std::to_string(t) +
                           " kvh=" + std::to_string(kvh));
                expect(std::memcmp(entry + kGqaNvfp4VScaleOffset, exp_vs.data(), 8) == 0,
                       "qkv_nvfp4 V scale bit-exact t=" + std::to_string(t) +
                           " kvh=" + std::to_string(kvh));

                // K is L2-normalized -> check unpacked values match CPU packed reference
                std::vector<float> ref_k(D);
                std::copy_n(row + kGqaMuseQWidth + kvh * D, D, ref_k.data());
                gqa_apply_qk_norm_rope_head_cpu(
                    ref_k.data(), D, GqaQkNormKind::L2Norm, kGqaMuseRmsNormEps, h_kw.data(), false,
                    kGqaMuseQkScaleFactor, false, pos, kGqaMuseRopeTheta, GqaRopeLayout::HalfSplit);
                std::array<uint8_t, 64> exp_kd{};
                std::array<uint8_t, 8> exp_ks{};
                gqa_nvfp4_pack_head_cpu(ref_k.data(), exp_kd.data(), exp_ks.data());
                std::vector<float> ref_k_unp(D), got_k_unp(D);
                gqa_nvfp4_unpack_head_cpu(exp_kd.data(), exp_ks.data(), ref_k_unp.data());
                gqa_nvfp4_unpack_head_cpu(
                    entry + kGqaNvfp4KDataOffset, entry + kGqaNvfp4KScaleOffset, got_k_unp.data());
                const ParityStats st = compute_stats(got_k_unp, ref_k_unp);
                expect(st.nan_count == 0 && st.cosine > 0.9999 && st.max_abs < 0.05f,
                       "qkv_nvfp4 K unpacked parity t=" + std::to_string(t) +
                           " cos=" + std::to_string(st.cosine) +
                           " max_abs=" + std::to_string(st.max_abs));
            }
        }
    }
}

// ============================================================================
// Helper: Build exact CPU reference KV arrays for a sequence from host pools
// ============================================================================
void populate_kv_swa_host(std::vector<uint16_t>& pool,
                          const SwaRingKvView& swa,
                          int slot,
                          int kv_len,
                          const std::vector<float>& k_seq,
                          const std::vector<float>& v_seq) {
    const int64_t half_elems = static_cast<int64_t>(swa.window_size) * swa.num_kv_heads * swa.head_dim;
    const int start = std::max(0, kv_len - swa.window_size);
    for (int pos = start; pos < kv_len; ++pos) {
        const int rp = pos % swa.window_size;
        for (int kvh = 0; kvh < swa.num_kv_heads; ++kvh) {
            const int64_t off =
                static_cast<int64_t>(slot) * swa.slot_stride_elems +
                static_cast<int64_t>(swa.layer_idx) * swa.layer_stride_elems +
                static_cast<int64_t>(rp) * swa.token_stride_elems +
                static_cast<int64_t>(kvh) * swa.head_stride_elems;
            const size_t src_off = static_cast<size_t>((pos * swa.num_kv_heads + kvh) * swa.head_dim);
            for (int d = 0; d < swa.head_dim; ++d) {
                pool[static_cast<size_t>(off + d)] = gqa_f32_to_bf16_bits(k_seq[src_off + d]);
                pool[static_cast<size_t>(half_elems + off + d)] =
                    gqa_f32_to_bf16_bits(v_seq[src_off + d]);
            }
        }
    }
}

void populate_kv_paged_bf16_host(std::vector<uint16_t>& pool,
                                 const PagedBf16KvView& pkv,
                                 const std::vector<int32_t>& h_pt,
                                 int slot,
                                 int kv_len,
                                 const std::vector<float>& k_seq,
                                 const std::vector<float>& v_seq) {
    const int64_t half_elems = static_cast<int64_t>(pkv.page_tokens) * pkv.num_kv_heads * pkv.head_dim;
    for (int pos = 0; pos < kv_len; ++pos) {
        const int lp = pos / pkv.page_tokens;
        const int po = pos % pkv.page_tokens;
        const int pp = h_pt[static_cast<size_t>(slot * pkv.max_pages_per_seq + lp)];
        for (int kvh = 0; kvh < pkv.num_kv_heads; ++kvh) {
            const int64_t off =
                static_cast<int64_t>(pp) * pkv.page_stride_elems +
                static_cast<int64_t>(pkv.layer_idx) * pkv.layer_stride_elems +
                static_cast<int64_t>(po) * pkv.token_stride_elems +
                static_cast<int64_t>(kvh) * pkv.head_stride_elems;
            const size_t src_off = static_cast<size_t>((pos * pkv.num_kv_heads + kvh) * pkv.head_dim);
            for (int d = 0; d < pkv.head_dim; ++d) {
                pool[static_cast<size_t>(off + d)] = gqa_f32_to_bf16_bits(k_seq[src_off + d]);
                pool[static_cast<size_t>(half_elems + off + d)] =
                    gqa_f32_to_bf16_bits(v_seq[src_off + d]);
            }
        }
    }
}

void populate_kv_paged_nvfp4_host(std::vector<uint8_t>& pool,
                                  const PagedNvfp4KvView& nkv,
                                  const std::vector<int32_t>& h_pt,
                                  int slot,
                                  int kv_len,
                                  const std::vector<float>& k_seq,
                                  const std::vector<float>& v_seq,
                                  std::vector<float>& k_unpacked_out,
                                  std::vector<float>& v_unpacked_out) {
    k_unpacked_out.resize(k_seq.size());
    v_unpacked_out.resize(v_seq.size());
    for (int pos = 0; pos < kv_len; ++pos) {
        const int lp = pos / nkv.page_tokens;
        const int po = pos % nkv.page_tokens;
        const int pp = h_pt[static_cast<size_t>(slot * nkv.max_pages_per_seq + lp)];
        for (int kvh = 0; kvh < nkv.num_kv_heads; ++kvh) {
            const int64_t off =
                static_cast<int64_t>(pp) * nkv.page_stride_bytes +
                static_cast<int64_t>(nkv.layer_idx) * nkv.layer_stride_bytes +
                static_cast<int64_t>(po) * nkv.token_stride_bytes +
                static_cast<int64_t>(kvh) * nkv.head_stride_bytes;
            uint8_t* entry = pool.data() + off;
            const size_t src_off = static_cast<size_t>((pos * nkv.num_kv_heads + kvh) * nkv.head_dim);
            gqa_nvfp4_pack_head_cpu(
                k_seq.data() + src_off,
                entry + kGqaNvfp4KDataOffset,
                entry + kGqaNvfp4KScaleOffset);
            gqa_nvfp4_pack_head_cpu(
                v_seq.data() + src_off,
                entry + kGqaNvfp4VDataOffset,
                entry + kGqaNvfp4VScaleOffset);
            gqa_nvfp4_unpack_head_cpu(
                entry + kGqaNvfp4KDataOffset,
                entry + kGqaNvfp4KScaleOffset,
                k_unpacked_out.data() + src_off);
            gqa_nvfp4_unpack_head_cpu(
                entry + kGqaNvfp4VDataOffset,
                entry + kGqaNvfp4VScaleOffset,
                v_unpacked_out.data() + src_off);
        }
    }
}

std::vector<int32_t> make_shuffled_page_table(int max_slots, int max_pages_per_seq, std::mt19937& rng) {
    const int total = max_slots * max_pages_per_seq;
    std::vector<int32_t> pt(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) pt[static_cast<size_t>(i)] = i;
    std::shuffle(pt.begin(), pt.end(), rng);
    return pt;
}

// ============================================================================
// 3. FlashAttention Prefill (Ragged Multi-Seq, All 3 KV Modes, Gates, GQA 4:1)
// ============================================================================
void test_prefill(cudaStream_t stream) {
    std::cout << "[3/6] FlashAttention Prefill...\n";
    std::mt19937 rng(303u);
    const int Q = kGqaMuseNumQHeads;
    const int KV = kGqaMuseNumKVHeads;
    const int D = kGqaMuseHeadDim;

    // Ragged batch of 3 sequences (including wrap-around kv_len=2100 for seq 2!)
    const std::vector<int32_t> q_lens = {17, 129, 300};
    const std::vector<int32_t> kv_lens = {17, 300, 2100};
    const std::vector<int32_t> slots = {2, 0, 1};
    const int num_seqs = static_cast<int>(q_lens.size());
    std::vector<int32_t> cu_q(static_cast<size_t>(num_seqs + 1), 0);
    int max_q_len = 0;
    for (int s = 0; s < num_seqs; ++s) {
        cu_q[static_cast<size_t>(s + 1)] = cu_q[static_cast<size_t>(s)] + q_lens[static_cast<size_t>(s)];
        max_q_len = std::max(max_q_len, q_lens[static_cast<size_t>(s)]);
    }
    const int total_q = cu_q.back();

    const auto h_q = make_rand_bf16_f32(static_cast<size_t>(total_q * Q * D), rng, 0.5f);
    // Strided fused [total_q, 8704] buffer to verify gate_row_stride handling.
    const auto h_qkv_gate = make_rand_bf16_f32(static_cast<size_t>(total_q * kGqaMuseQkvGateWidth), rng, 1.0f);

    std::vector<std::vector<float>> h_k(static_cast<size_t>(num_seqs));
    std::vector<std::vector<float>> h_v(static_cast<size_t>(num_seqs));
    for (int s = 0; s < num_seqs; ++s) {
        const size_t n = static_cast<size_t>(kv_lens[static_cast<size_t>(s)] * KV * D);
        h_k[static_cast<size_t>(s)] = make_rand_bf16_f32(n, rng, 0.6f);
        h_v[static_cast<size_t>(s)] = make_rand_bf16_f32(n, rng, 0.6f);
    }

    DevBuf<uint16_t> d_q(h_q.size()), d_qkv_gate(h_qkv_gate.size()), d_out(h_q.size());
    DevBuf<int32_t> d_cu(cu_q.size()), d_slots(slots.size()), d_kvl(kv_lens.size());
    d_q.upload(f32_to_bf16_vec(h_q), stream);
    d_qkv_gate.upload(f32_to_bf16_vec(h_qkv_gate), stream);
    d_cu.upload(cu_q, stream);
    d_slots.upload(slots, stream);
    d_kvl.upload(kv_lens, stream);

    const int max_slots = 3;
    const int max_pages_per_seq = 10; // covers 2100 <= 2560
    const int total_phys_pages = max_slots * max_pages_per_seq;
    const auto h_pt = make_shuffled_page_table(max_slots, max_pages_per_seq, rng);
    DevBuf<int32_t> d_pt(h_pt.size());
    d_pt.upload(h_pt, stream);

    // Prepare all 3 KV pools on host and upload.
    // For multi-token prefill (max_q_len=300) with SWA-2048, physical ring capacity must be
    // >= sliding_window + max_q_len - 1 (4096 pow2) so writing new tokens never overwrites
    // earlier tokens still inside the first query token's 2048-token sliding window.
    const int prefill_ring_cap = 4096;
    std::vector<uint16_t> h_swa(static_cast<size_t>(max_slots) * 2u * prefill_ring_cap * KV * D, 0);
    SwaRingKvView swa_view = SwaRingKvView::make_combined(nullptr, 1, 0, prefill_ring_cap, KV, D);
    for (int s = 0; s < num_seqs; ++s) {
        populate_kv_swa_host(h_swa, swa_view, slots[static_cast<size_t>(s)],
                             kv_lens[static_cast<size_t>(s)],
                             h_k[static_cast<size_t>(s)], h_v[static_cast<size_t>(s)]);
    }
    DevBuf<uint16_t> d_swa(h_swa.size());
    d_swa.upload(h_swa, stream);
    swa_view = SwaRingKvView::make_combined(d_swa.ptr, 1, 0, prefill_ring_cap, KV, D);

    std::vector<uint16_t> h_pg_bf16(
        static_cast<size_t>(total_phys_pages) * 2u * kGqaMuseDefaultPageTokens * KV * D, 0);
    PagedBf16KvView pbf16_view = PagedBf16KvView::make_combined(
        nullptr, nullptr, max_pages_per_seq, 1, 0);
    for (int s = 0; s < num_seqs; ++s) {
        populate_kv_paged_bf16_host(h_pg_bf16, pbf16_view, h_pt, slots[static_cast<size_t>(s)],
                                    kv_lens[static_cast<size_t>(s)],
                                    h_k[static_cast<size_t>(s)], h_v[static_cast<size_t>(s)]);
    }
    DevBuf<uint16_t> d_pg_bf16(h_pg_bf16.size());
    d_pg_bf16.upload(h_pg_bf16, stream);
    pbf16_view = PagedBf16KvView::make_combined(
        d_pg_bf16.ptr, d_pt.ptr, max_pages_per_seq, 1, 0);

    std::vector<uint8_t> h_pg_nv(
        static_cast<size_t>(total_phys_pages) * PagedNvfp4KvView::bytes_per_page(1), 0);
    PagedNvfp4KvView pnv_view = PagedNvfp4KvView::make_default(
        nullptr, nullptr, max_pages_per_seq, 1, 0);
    std::vector<std::vector<float>> h_k_unp(static_cast<size_t>(num_seqs));
    std::vector<std::vector<float>> h_v_unp(static_cast<size_t>(num_seqs));
    for (int s = 0; s < num_seqs; ++s) {
        populate_kv_paged_nvfp4_host(
            h_pg_nv, pnv_view, h_pt, slots[static_cast<size_t>(s)],
            kv_lens[static_cast<size_t>(s)],
            h_k[static_cast<size_t>(s)], h_v[static_cast<size_t>(s)],
            h_k_unp[static_cast<size_t>(s)], h_v_unp[static_cast<size_t>(s)]);
    }
    DevBuf<uint8_t> d_pg_nv(h_pg_nv.size());
    d_pg_nv.upload(h_pg_nv, stream);
    pnv_view = PagedNvfp4KvView::make_default(d_pg_nv.ptr, d_pt.ptr, max_pages_per_seq, 1, 0);

    const std::array<GqaKvMode, 3> modes = {
        GqaKvMode::LocalSwaBf16, GqaKvMode::GlobalPagedBf16, GqaKvMode::GlobalPagedNvfp4
    };
    const std::array<GqaGateActivation, 3> gates = {
        GqaGateActivation::None, GqaGateActivation::Sigmoid, GqaGateActivation::SiLU
    };

    for (GqaKvMode mode : modes) {
        const int sw = (mode == GqaKvMode::LocalSwaBf16) ? kGqaMuseSlidingWindow : 0;
        for (GqaGateActivation gact : gates) {
            d_out.zero(stream);
            GqaPrefillParams p{};
            p.q = d_q.bf16();
            p.gate = (gact == GqaGateActivation::None)
                ? nullptr
                : (d_qkv_gate.bf16() + kGqaMuseGateOffsetInQkv);
            p.out = d_out.bf16();
            p.cu_q_seqlens = d_cu.ptr;
            p.seq_slot_ids = d_slots.ptr;
            p.seq_kv_lens = d_kvl.ptr;
            p.num_seqs = num_seqs;
            p.max_q_len = total_q; // Muse dispatch uses the packed prefill token count.
            p.gate_row_stride = kGqaMuseQkvGateWidth;
            p.num_q_heads = Q;
            p.num_kv_heads = KV;
            p.head_dim = D;
            p.attn_scale = kAttnScale;
            p.sliding_window = sw;
            p.gate_act = gact;
            p.kv_mode = mode;
            p.swa_kv = swa_view;
            p.paged_bf16_kv = pbf16_view;
            p.paged_nvfp4_kv = pnv_view;
            launch_gqa_prefill(p, stream);

            const auto got = d_out.download(stream);
            std::vector<float> ref(h_q.size(), 0.0f);
            for (int s = 0; s < num_seqs; ++s) {
                const int qb = cu_q[static_cast<size_t>(s)];
                const int ql = q_lens[static_cast<size_t>(s)];
                const int kvl = kv_lens[static_cast<size_t>(s)];
                std::vector<float> g_compact(static_cast<size_t>(ql * Q * D));
                if (gact != GqaGateActivation::None) {
                    for (int qi = 0; qi < ql; ++qi) {
                        const float* src_g = h_qkv_gate.data() +
                                             static_cast<size_t>((qb + qi) * kGqaMuseQkvGateWidth +
                                                                 kGqaMuseGateOffsetInQkv);
                        std::copy_n(src_g, Q * D, g_compact.data() + static_cast<size_t>(qi * Q * D));
                    }
                }
                const auto& kr = (mode == GqaKvMode::GlobalPagedNvfp4)
                    ? h_k_unp[static_cast<size_t>(s)]
                    : h_k[static_cast<size_t>(s)];
                const auto& vr = (mode == GqaKvMode::GlobalPagedNvfp4)
                    ? h_v_unp[static_cast<size_t>(s)]
                    : h_v[static_cast<size_t>(s)];
                gqa_attention_seq_cpu(
                    h_q.data() + static_cast<size_t>(qb * Q * D),
                    kr.data(), vr.data(),
                    (gact == GqaGateActivation::None) ? nullptr : g_compact.data(),
                    ref.data() + static_cast<size_t>(qb * Q * D),
                    ql, kvl, Q, KV, D, kAttnScale, sw, gact, true);
            }
            const std::string tag = "prefill mode=" + std::to_string(static_cast<int>(mode)) +
                                    " gate=" + std::to_string(static_cast<int>(gact));
            check_parity(got, ref, tag, 2e-2f, 0.9995);
            auto check_compact = [&](GqaPrefillParams compact,
                                     const std::vector<uint16_t>& baseline,
                                     const std::string& label) {
                compact.grid_max_q_len = max_q_len;
                CUDA_OK(cudaMemsetAsync(d_out.ptr, 0xff, d_out.count * sizeof(uint16_t), stream));
                if (compact.workspace) {
                    CUDA_OK(cudaMemsetAsync(compact.workspace, 0xff, compact.workspace_bytes, stream));
                }
                launch_gqa_prefill(compact, stream);
                expect(d_out.download(stream) == baseline, label + " compact grid bitwise parity");
            };
            check_compact(p, got, tag);

            // Split-KV prefill check (nsplit=4 on Global BF16 & NVFP4)
            if (mode != GqaKvMode::LocalSwaBf16) {
                // Cross both 8-warp dispatch thresholds with a loose host bound.
                GqaPrefillParams wide = p;
                wide.max_q_len = 1024;
                launch_gqa_prefill(wide, stream);
                check_compact(wide, d_out.download(stream), tag + " 8w");

                const size_t split_ws_bytes =
                    gqa_prefill_splitk_workspace_bytes(num_seqs * total_q, KV, 4);
                DevBuf<uint8_t> d_split_ws(split_ws_bytes);
                d_out.zero(stream);
                p.workspace = d_split_ws.ptr;
                p.workspace_bytes = split_ws_bytes;
                p.max_kv_len_hint = 32768; // exercises Split-KV segment + merge path
                launch_gqa_prefill(p, stream);
                const auto split = d_out.download(stream);
                check_parity(split, ref, tag + " splitkv", 2e-2f, 0.9995);
                check_compact(p, split, tag + " splitkv");
            }
        }
    }

    // General GQA 4:1 fallback test (Q=32, KV=8, D=128)
    {
        const int gQ = 32, gKV = 8, gD = 128;
        const int ql = 45, kvl = 100;
        const auto gq = make_rand_bf16_f32(static_cast<size_t>(ql * gQ * gD), rng, 0.5f);
        const auto gk = make_rand_bf16_f32(static_cast<size_t>(kvl * gKV * gD), rng, 0.5f);
        const auto gv = make_rand_bf16_f32(static_cast<size_t>(kvl * gKV * gD), rng, 0.5f);
        std::vector<uint16_t> gswa(static_cast<size_t>(2u) * kGqaMuseSlidingWindow * gKV * gD, 0);
        SwaRingKvView gv_view = SwaRingKvView::make_combined(nullptr, 1, 0, kGqaMuseSlidingWindow, gKV, gD);
        populate_kv_swa_host(gswa, gv_view, 0, kvl, gk, gv);

        DevBuf<uint16_t> dg_q(gq.size()), dg_out(gq.size()), dg_swa(gswa.size());
        DevBuf<int32_t> dg_cu(2), dg_sl(1), dg_kvl(1);
        dg_q.upload(f32_to_bf16_vec(gq), stream);
        dg_swa.upload(gswa, stream);
        dg_cu.upload({0, ql}, stream);
        dg_sl.upload({0}, stream);
        dg_kvl.upload({kvl}, stream);

        GqaPrefillParams p{};
        p.q = dg_q.bf16();
        p.out = dg_out.bf16();
        p.cu_q_seqlens = dg_cu.ptr;
        p.seq_slot_ids = dg_sl.ptr;
        p.seq_kv_lens = dg_kvl.ptr;
        p.num_seqs = 1;
        p.max_q_len = ql;
        p.num_q_heads = gQ;
        p.num_kv_heads = gKV;
        p.head_dim = gD;
        p.attn_scale = kAttnScale;
        p.sliding_window = kGqaMuseSlidingWindow;
        p.kv_mode = GqaKvMode::LocalSwaBf16;
        p.swa_kv = SwaRingKvView::make_combined(dg_swa.ptr, 1, 0, kGqaMuseSlidingWindow, gKV, gD);
        launch_gqa_prefill(p, stream);

        std::vector<float> ref(gq.size());
        gqa_attention_seq_cpu(gq.data(), gk.data(), gv.data(), nullptr, ref.data(),
                              ql, kvl, gQ, gKV, gD, kAttnScale, kGqaMuseSlidingWindow,
                              GqaGateActivation::None, true);
        check_parity(dg_out.download(stream), ref, "prefill general Q=32 KV=8", 2e-2f, 0.9995);
    }
}

// ============================================================================
// 4. Split-K FlashDecoding, DFlash2-16 Multi-Token Verify & overlapped launch (PDL) chaining
// ============================================================================
void test_decode_and_verify(cudaStream_t stream) {
    std::cout << "[4/6] Split-K FlashDecoding, Verify & PDL Chaining...\n";
    std::mt19937 rng(404u);
    const int Q = kGqaMuseNumQHeads;
    const int KV = kGqaMuseNumKVHeads;
    const int D = kGqaMuseHeadDim;
    const int max_split_k = 64;

    const size_t ws_bytes = gqa_decode_workspace_bytes(64, Q, D, max_split_k);
    DevBuf<uint8_t> d_ws(ws_bytes);

    auto run_case = [&](GqaKvMode mode,
                        int B,
                        int K,
                        const std::vector<int32_t>& kv_lens,
                        GqaGateActivation gact,
                        const std::string& label) {
        const int M = B * K;
        const int sw = (mode == GqaKvMode::LocalSwaBf16) ? kGqaMuseSlidingWindow : 0;
        std::vector<int32_t> slots(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) slots[static_cast<size_t>(b)] = (B - 1) - b; // reversed slots

        const auto h_q = make_rand_bf16_f32(static_cast<size_t>(M * Q * D), rng, 0.5f);
        const auto h_gate_full =
            make_rand_bf16_f32(static_cast<size_t>(M * kGqaMuseQkvGateWidth), rng, 1.0f);

        int max_kvl = 0;
        std::vector<std::vector<float>> h_k(static_cast<size_t>(B)), h_v(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            max_kvl = std::max(max_kvl, kv_lens[static_cast<size_t>(b)]);
            const size_t n = static_cast<size_t>(kv_lens[static_cast<size_t>(b)] * KV * D);
            h_k[static_cast<size_t>(b)] = make_rand_bf16_f32(n, rng, 0.6f);
            h_v[static_cast<size_t>(b)] = make_rand_bf16_f32(n, rng, 0.6f);
        }

        DevBuf<uint16_t> d_q(h_q.size()), d_gate(h_gate_full.size());
        DevBuf<uint16_t> d_out_sk(h_q.size()), d_out_nosk(h_q.size());
        DevBuf<int32_t> d_slots(slots.size()), d_kvl(kv_lens.size());
        d_q.upload(f32_to_bf16_vec(h_q), stream);
        d_gate.upload(f32_to_bf16_vec(h_gate_full), stream);
        d_slots.upload(slots, stream);
        d_kvl.upload(kv_lens, stream);

        const int max_pages_per_seq = (max_kvl + kGqaMuseDefaultPageTokens - 1) / kGqaMuseDefaultPageTokens;
        const int total_phys_pages = std::max(1, B * max_pages_per_seq);
        const auto h_pt = make_shuffled_page_table(B, max_pages_per_seq, rng);
        DevBuf<int32_t> d_pt(h_pt.size());
        d_pt.upload(h_pt, stream);

        std::vector<std::vector<float>> h_k_unp(static_cast<size_t>(B));
        std::vector<std::vector<float>> h_v_unp(static_cast<size_t>(B));

        DevBuf<uint16_t> d_swa, d_pbf16;
        DevBuf<uint8_t> d_pnv;
        SwaRingKvView swa_view{};
        PagedBf16KvView pbf16_view{};
        PagedNvfp4KvView pnv_view{};

        if (mode == GqaKvMode::LocalSwaBf16) {
            // For K=1 AR decode, ring_cap == 2048 is exact; for K>1 multi-token verify,
            // physical ring capacity must be >= sliding_window + K - 1 (4096 pow2).
            const int ring_cap = (K == 1) ? kGqaMuseSlidingWindow : 4096;
            std::vector<uint16_t> h_swa(
                static_cast<size_t>(B) * 2u * ring_cap * KV * D, 0);
            swa_view = SwaRingKvView::make_combined(nullptr, 1, 0, ring_cap, KV, D);
            for (int b = 0; b < B; ++b) {
                populate_kv_swa_host(h_swa, swa_view, slots[static_cast<size_t>(b)],
                                     kv_lens[static_cast<size_t>(b)],
                                     h_k[static_cast<size_t>(b)], h_v[static_cast<size_t>(b)]);
            }
            d_swa = DevBuf<uint16_t>(h_swa.size());
            d_swa.upload(h_swa, stream);
            swa_view = SwaRingKvView::make_combined(d_swa.ptr, 1, 0, ring_cap, KV, D);
        } else if (mode == GqaKvMode::GlobalPagedBf16) {
            std::vector<uint16_t> h_pg(
                static_cast<size_t>(total_phys_pages) * 2u * kGqaMuseDefaultPageTokens * KV * D, 0);
            pbf16_view = PagedBf16KvView::make_combined(
                nullptr, nullptr, max_pages_per_seq, 1, 0);
            for (int b = 0; b < B; ++b) {
                populate_kv_paged_bf16_host(h_pg, pbf16_view, h_pt, slots[static_cast<size_t>(b)],
                                            kv_lens[static_cast<size_t>(b)],
                                            h_k[static_cast<size_t>(b)], h_v[static_cast<size_t>(b)]);
            }
            d_pbf16 = DevBuf<uint16_t>(h_pg.size());
            d_pbf16.upload(h_pg, stream);
            pbf16_view = PagedBf16KvView::make_combined(
                d_pbf16.ptr, d_pt.ptr, max_pages_per_seq, 1, 0);
        } else {
            std::vector<uint8_t> h_pg(
                static_cast<size_t>(total_phys_pages) * PagedNvfp4KvView::bytes_per_page(1), 0);
            pnv_view = PagedNvfp4KvView::make_default(
                nullptr, nullptr, max_pages_per_seq, 1, 0);
            for (int b = 0; b < B; ++b) {
                populate_kv_paged_nvfp4_host(
                    h_pg, pnv_view, h_pt, slots[static_cast<size_t>(b)],
                    kv_lens[static_cast<size_t>(b)],
                    h_k[static_cast<size_t>(b)], h_v[static_cast<size_t>(b)],
                    h_k_unp[static_cast<size_t>(b)], h_v_unp[static_cast<size_t>(b)]);
            }
            d_pnv = DevBuf<uint8_t>(h_pg.size());
            d_pnv.upload(h_pg, stream);
            pnv_view = PagedNvfp4KvView::make_default(
                d_pnv.ptr, d_pt.ptr, max_pages_per_seq, 1, 0);
        }

        // Split-K run
        GqaDecodeParams p{};
        p.q = d_q.bf16();
        p.gate = (gact == GqaGateActivation::None)
            ? nullptr
            : (d_gate.bf16() + kGqaMuseGateOffsetInQkv);
        p.out = d_out_sk.bf16();
        p.slot_ids = d_slots.ptr;
        p.kv_lens = d_kvl.ptr;
        p.workspace = d_ws.ptr;
        p.workspace_bytes = ws_bytes;
        p.batch_size = B;
        p.tokens_per_seq = K;
        p.max_kv_len_hint = max_kvl;
        p.max_split_k = max_split_k;
        p.gate_row_stride = kGqaMuseQkvGateWidth;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.attn_scale = kAttnScale;
        p.sliding_window = sw;
        p.gate_act = gact;
        p.kv_mode = mode;
        p.swa_kv = swa_view;
        p.paged_bf16_kv = pbf16_view;
        p.paged_nvfp4_kv = pnv_view;
        launch_gqa_decode(p, stream);
        const auto got_sk = d_out_sk.download(stream);

        // split_k == 1 (null workspace) check
        p.out = d_out_nosk.bf16();
        p.workspace = nullptr;
        p.workspace_bytes = 0;
        launch_gqa_decode(p, stream);
        const auto got_nosk = d_out_nosk.download(stream);

        std::vector<float> ref(h_q.size(), 0.0f);
        for (int b = 0; b < B; ++b) {
            const int qb = b * K;
            std::vector<float> g_compact(static_cast<size_t>(K * Q * D));
            if (gact != GqaGateActivation::None) {
                for (int ki = 0; ki < K; ++ki) {
                    const float* sg = h_gate_full.data() +
                                      static_cast<size_t>((qb + ki) * kGqaMuseQkvGateWidth +
                                                          kGqaMuseGateOffsetInQkv);
                    std::copy_n(sg, Q * D, g_compact.data() + static_cast<size_t>(ki * Q * D));
                }
            }
            const auto& kr = (mode == GqaKvMode::GlobalPagedNvfp4)
                ? h_k_unp[static_cast<size_t>(b)]
                : h_k[static_cast<size_t>(b)];
            const auto& vr = (mode == GqaKvMode::GlobalPagedNvfp4)
                ? h_v_unp[static_cast<size_t>(b)]
                : h_v[static_cast<size_t>(b)];
            gqa_attention_seq_cpu(
                h_q.data() + static_cast<size_t>(qb * Q * D),
                kr.data(), vr.data(),
                (gact == GqaGateActivation::None) ? nullptr : g_compact.data(),
                ref.data() + static_cast<size_t>(qb * Q * D),
                K, kv_lens[static_cast<size_t>(b)], Q, KV, D, kAttnScale, sw, gact, true);
        }

        check_parity(got_sk, ref, label + " splitk", 2e-2f, 0.9995);
        check_parity(got_nosk, ref, label + " nosplit", 2e-2f, 0.9995);
        check_parity(got_sk, bf16_to_f32_vec(got_nosk), label + " splitk_vs_nosplit", 1e-2f, 0.9999);
    };

    // AR Decode (K=1)
    for (int kvl : {1, 63, 2048, 3500}) {
        run_case(GqaKvMode::LocalSwaBf16, 1, 1, {kvl}, GqaGateActivation::None,
                 "dec_swa_B1_kv" + std::to_string(kvl));
    }
    run_case(GqaKvMode::LocalSwaBf16, 4, 1, {1, 63, 2048, 3500}, GqaGateActivation::Sigmoid,
             "dec_swa_B4_sig");
    run_case(GqaKvMode::LocalSwaBf16, 16, 1,
             {1, 17, 63, 128, 256, 512, 1024, 1500, 2047, 2048, 2049, 2200, 2500, 2900, 3200, 3500},
             GqaGateActivation::SiLU, "dec_swa_B16_silu");

    for (GqaKvMode m : {GqaKvMode::GlobalPagedBf16, GqaKvMode::GlobalPagedNvfp4}) {
        const std::string ms = (m == GqaKvMode::GlobalPagedBf16) ? "bf16" : "nvfp4";
        for (int kvl : {1, 257, 2050}) {
            run_case(m, 1, 1, {kvl}, GqaGateActivation::None,
                     "dec_" + ms + "_B1_kv" + std::to_string(kvl));
        }
        run_case(m, 4, 1, {1, 255, 257, 2050}, GqaGateActivation::Sigmoid,
                 "dec_" + ms + "_B4_sig");
        run_case(m, 16, 1,
                 {1, 16, 64, 128, 255, 256, 257, 400, 512, 700, 1024, 1300, 1600, 1800, 2000, 2050},
                 GqaGateActivation::SiLU, "dec_" + ms + "_B16_silu");
    }

    // DFlash2-16 Multi-Token Speculative Verify (K=16, plus partial-Kt K=3, K=15 tail warps)
    for (GqaKvMode m : {GqaKvMode::LocalSwaBf16, GqaKvMode::GlobalPagedBf16, GqaKvMode::GlobalPagedNvfp4}) {
        const std::string ms = (m == GqaKvMode::LocalSwaBf16) ? "swa"
                             : (m == GqaKvMode::GlobalPagedBf16) ? "bf16" : "nvfp4";
        run_case(m, 1, 16, {2050}, GqaGateActivation::Sigmoid, "verify_" + ms + "_B1_K16_sig");
        run_case(m, 4, 16, {16, 257, 2048, 2600}, GqaGateActivation::SiLU, "verify_" + ms + "_B4_K16_silu");
        run_case(m, 2, 3, {5, 513}, GqaGateActivation::Sigmoid, "verify_" + ms + "_B2_K3_sig");
        run_case(m, 1, 15, {1025}, GqaGateActivation::None, "verify_" + ms + "_B1_K15_none");
    }

    // NVFP4 high-Split-K (128+ splits -> combine25<8,24>) & extreme Q (>16384 BF16 fallback)
    {
        run_case(GqaKvMode::GlobalPagedNvfp4, 1, 1, {9000}, GqaGateActivation::Sigmoid,
                 "dec_nvfp4_B1_kv9000_highsk");

        // Extreme Q magnitude (>16384 -> forces BF16 MMA fallback in w25_stage_q)
        const int B = 1, K = 4, kvl = 512;
        const int M = B * K;
        auto h_q = make_rand_bf16_f32(static_cast<size_t>(M * Q * D), rng, 0.5f);
        h_q[0] = gqa_bf16_round(20000.0f); // > 16384 -> triggers BF16 fallback
        const auto h_k = make_rand_bf16_f32(static_cast<size_t>(kvl * KV * D), rng, 0.01f);
        const auto h_v = make_rand_bf16_f32(static_cast<size_t>(kvl * KV * D), rng, 0.5f);
        const int n_pages = (kvl + kGqaMuseDefaultPageTokens - 1) / kGqaMuseDefaultPageTokens;
        const auto h_pt = make_shuffled_page_table(B, n_pages, rng);
        std::vector<uint8_t> h_pg(
            static_cast<size_t>(n_pages) * PagedNvfp4KvView::bytes_per_page(1), 0);
        std::vector<float> h_ku, h_vu;
        auto pnv_host = PagedNvfp4KvView::make_default(nullptr, nullptr, n_pages, 1, 0);
        populate_kv_paged_nvfp4_host(h_pg, pnv_host, h_pt, 0, kvl, h_k, h_v, h_ku, h_vu);

        DevBuf<uint16_t> d_q(h_q.size()), d_out(h_q.size());
        DevBuf<int32_t> d_sl(1), d_kl(1), d_pt(h_pt.size());
        DevBuf<uint8_t> d_pg(h_pg.size());
        d_q.upload(f32_to_bf16_vec(h_q), stream);
        d_sl.upload({0}, stream);
        d_kl.upload({kvl}, stream);
        d_pt.upload(h_pt, stream);
        d_pg.upload(h_pg, stream);

        GqaDecodeParams p{};
        p.q = d_q.bf16();
        p.out = d_out.bf16();
        p.slot_ids = d_sl.ptr;
        p.kv_lens = d_kl.ptr;
        p.workspace = d_ws.ptr;
        p.workspace_bytes = ws_bytes;
        p.batch_size = B;
        p.tokens_per_seq = K;
        p.max_kv_len_hint = kvl;
        p.max_split_k = max_split_k;
        p.attn_scale = kAttnScale;
        p.sliding_window = 0;
        p.kv_mode = GqaKvMode::GlobalPagedNvfp4;
        p.paged_nvfp4_kv = PagedNvfp4KvView::make_default(d_pg.ptr, d_pt.ptr, n_pages, 1, 0);
        launch_gqa_decode(p, stream);

        std::vector<float> ref(h_q.size(), 0.0f);
        gqa_attention_seq_cpu(h_q.data(), h_ku.data(), h_vu.data(), nullptr, ref.data(),
                              K, kvl, Q, KV, D, kAttnScale, 0, GqaGateActivation::None, true);
        check_parity(d_out.download(stream), ref, "verify_nvfp4_extreme_q_bf16_fallback", 3e-2f, 0.999);
    }

    // Overlapped kernel launch (PDL) chaining: qkv_prep(pdl_trigger=true) -> decode(pdl_wait=true, pdl_trigger=true)
    {
        const int B = 4;
        const int kvl = 512;
        const int max_pages_per_seq = 4;
        const auto h_qkv = make_rand_bf16_f32(static_cast<size_t>(B * kGqaMuseQkvGateWidth), rng, 0.8f);
        const auto h_qw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.25f);
        const auto h_kw = make_rand_bf16_f32(static_cast<size_t>(D), rng, 0.25f);
        const std::vector<int32_t> h_slots = {0, 1, 2, 3};
        const std::vector<int32_t> h_pos = {kvl - 1, kvl - 1, kvl - 1, kvl - 1};
        const std::vector<int32_t> h_kvl = {kvl, kvl, kvl, kvl};
        const auto h_pt = make_shuffled_page_table(B, max_pages_per_seq, rng);

        DevBuf<uint16_t> d_qkv(h_qkv.size()), d_q(static_cast<size_t>(B * Q * D));
        DevBuf<uint16_t> d_qw(D), d_kw(D);
        DevBuf<uint16_t> d_out_nopdl(static_cast<size_t>(B * Q * D));
        DevBuf<uint16_t> d_out_pdl(static_cast<size_t>(B * Q * D));
        DevBuf<int32_t> d_slots(B), d_pos(B), d_kvl(B), d_pt(h_pt.size());
        DevBuf<uint8_t> d_kv_nopdl(
            static_cast<size_t>(B * max_pages_per_seq) * PagedNvfp4KvView::bytes_per_page(1));
        DevBuf<uint8_t> d_kv_pdl(d_kv_nopdl.count);

        d_qkv.upload(f32_to_bf16_vec(h_qkv), stream);
        d_qw.upload(f32_to_bf16_vec(h_qw), stream);
        d_kw.upload(f32_to_bf16_vec(h_kw), stream);
        d_slots.upload(h_slots, stream);
        d_pos.upload(h_pos, stream);
        d_kvl.upload(h_kvl, stream);
        d_pt.upload(h_pt, stream);

        auto run_chain = [&](DevBuf<uint8_t>& d_kv, DevBuf<uint16_t>& d_out, bool use_pdl) {
            d_kv.zero(stream);
            d_q.zero(stream);
            d_out.zero(stream);
            PagedNvfp4KvView nkv = PagedNvfp4KvView::make_default(
                d_kv.ptr, d_pt.ptr, max_pages_per_seq, 1, 0);

            GqaQkvPrepParams pp{};
            pp.qkv_in = d_qkv.bf16();
            pp.q_out = d_q.bf16();
            pp.q_norm_weight = d_qw.bf16();
            pp.k_norm_weight = d_kw.bf16();
            pp.positions = d_pos.ptr;
            pp.slot_ids = d_slots.ptr;
            pp.num_tokens = B;
            pp.qkv_row_stride = kGqaMuseQkvGateWidth;
            pp.qk_norm_kind = GqaQkNormKind::RmsNorm;
            pp.apply_rope = false;
            pp.kv_mode = GqaKvMode::GlobalPagedNvfp4;
            pp.paged_nvfp4_kv = nkv;
            pp.pdl_trigger = use_pdl;
            launch_gqa_qkv_prep(pp, stream);

            GqaDecodeParams dp{};
            dp.q = d_q.bf16();
            dp.gate = d_qkv.bf16() + kGqaMuseGateOffsetInQkv;
            dp.out = d_out.bf16();
            dp.slot_ids = d_slots.ptr;
            dp.kv_lens = d_kvl.ptr;
            dp.workspace = d_ws.ptr;
            dp.workspace_bytes = ws_bytes;
            dp.batch_size = B;
            dp.tokens_per_seq = 1;
            dp.max_kv_len_hint = kvl;
            dp.max_split_k = max_split_k;
            dp.gate_row_stride = kGqaMuseQkvGateWidth;
            dp.attn_scale = kAttnScale;
            dp.sliding_window = 0;
            dp.gate_act = GqaGateActivation::Sigmoid;
            dp.kv_mode = GqaKvMode::GlobalPagedNvfp4;
            dp.paged_nvfp4_kv = nkv;
            dp.pdl_wait = use_pdl;
            dp.pdl_trigger = use_pdl;
            launch_gqa_decode(dp, stream);
            return d_out.download(stream);
        };

        const auto out_nopdl = run_chain(d_kv_nopdl, d_out_nopdl, false);
        const auto out_pdl = run_chain(d_kv_pdl, d_out_pdl, true);
        check_bf16_bit_exact(out_pdl, out_nopdl, "pdl_chain_qkv_to_decode");
    }
}

// ============================================================================
// 5. DFlash2-16 Bidirectional-Block + Causal-Context SWA-2048 Attention
// ============================================================================
// Exact per-query-token CPU reference for DFlash2-16 bidirectional-block + causal-context SWA.
// Query ki in [0, K) at q_pos = ctx_len + ki attends to:
//   1. Context k_pos in [max(0, q_pos - (sliding_window - 1)), ctx_len - 1]
//   2. ALL K draft block tokens kj in [0, K) unconditionally.
void dflash2_attn_seq_cpu(const float* q,
                          const float* ctx_k,
                          const float* ctx_v,
                          const float* blk_k,
                          const float* blk_v,
                          float* out,
                          int ctx_len,
                          int block_size,
                          int num_q_heads,
                          int num_kv_heads,
                          int head_dim,
                          float attn_scale,
                          int sliding_window) {
    const int gqa_group = num_q_heads / num_kv_heads;
    std::vector<float> scores(static_cast<size_t>(ctx_len + block_size));
    for (int ki = 0; ki < block_size; ++ki) {
        const int q_pos = ctx_len + ki;
        const int ctx_start = (sliding_window > 0)
            ? std::max(0, q_pos - (sliding_window - 1))
            : 0;
        const int total_k = (ctx_len - ctx_start) + block_size;
        for (int qh = 0; qh < num_q_heads; ++qh) {
            const int kvh = qh / gqa_group;
            const float* q_ptr = q + static_cast<size_t>((ki * num_q_heads + qh) * head_dim);
            float max_s = -std::numeric_limits<float>::infinity();
            int idx = 0;
            for (int kp = ctx_start; kp < ctx_len; ++kp, ++idx) {
                const float* k_ptr = ctx_k + static_cast<size_t>((kp * num_kv_heads + kvh) * head_dim);
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_ptr[d] * k_ptr[d];
                const float s = dot * attn_scale;
                scores[static_cast<size_t>(idx)] = s;
                if (s > max_s) max_s = s;
            }
            for (int kj = 0; kj < block_size; ++kj, ++idx) {
                const float* k_ptr = blk_k + static_cast<size_t>((kj * num_kv_heads + kvh) * head_dim);
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_ptr[d] * k_ptr[d];
                const float s = dot * attn_scale;
                scores[static_cast<size_t>(idx)] = s;
                if (s > max_s) max_s = s;
            }
            double sum_exp = 0.0;
            for (int i = 0; i < total_k; ++i) {
                const float p = std::exp(scores[static_cast<size_t>(i)] - max_s);
                scores[static_cast<size_t>(i)] = p;
                sum_exp += static_cast<double>(p);
            }
            const float inv_sum = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
            float* o_ptr = out + static_cast<size_t>((ki * num_q_heads + qh) * head_dim);
            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                int vidx = 0;
                for (int kp = ctx_start; kp < ctx_len; ++kp, ++vidx) {
                    const float* v_ptr =
                        ctx_v + static_cast<size_t>((kp * num_kv_heads + kvh) * head_dim);
                    acc += static_cast<double>(scores[static_cast<size_t>(vidx)]) *
                           static_cast<double>(v_ptr[d]);
                }
                for (int kj = 0; kj < block_size; ++kj, ++vidx) {
                    const float* v_ptr =
                        blk_v + static_cast<size_t>((kj * num_kv_heads + kvh) * head_dim);
                    acc += static_cast<double>(scores[static_cast<size_t>(vidx)]) *
                           static_cast<double>(v_ptr[d]);
                }
                o_ptr[d] = static_cast<float>(acc) * inv_sum;
            }
        }
    }
}

void test_dflash2_attn(cudaStream_t stream) {
    std::cout << "[5/6] DFlash2-16 Bidirectional-Block + Causal-Context Attn...\n";
    std::mt19937 rng(505u);
    const int Q = kGqaMuseDFlashNumQHeads;
    const int KV = kGqaMuseDFlashNumKVHeads;
    const int D = kGqaMuseDFlashHeadDim;
    const int K = kGqaMuseDFlashBlockSize;
    const int W = kGqaMuseDFlashSlidingWindow;
    const int max_split_k = 16;

    const size_t ws_bytes = gqa_decode_workspace_bytes(64, Q, D, max_split_k);
    DevBuf<uint8_t> d_ws(ws_bytes);

    auto run_df = [&](int B, const std::vector<int32_t>& ctx_lens, const std::string& label) {
        std::vector<int32_t> slots(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) slots[static_cast<size_t>(b)] = (B - 1) - b;

        const auto h_q = make_rand_bf16_f32(static_cast<size_t>(B * K * Q * D), rng, 0.5f);
        const auto h_kb = make_rand_bf16_f32(static_cast<size_t>(B * K * KV * D), rng, 0.5f);
        const auto h_vb = make_rand_bf16_f32(static_cast<size_t>(B * K * KV * D), rng, 0.5f);

        std::vector<uint16_t> h_ctx(static_cast<size_t>(B) * 2u * W * KV * D, 0);
        SwaRingKvView ctx_view = SwaRingKvView::make_combined(nullptr, 1, 0, W, KV, D);

        std::vector<std::vector<float>> all_ctx_k(static_cast<size_t>(B));
        std::vector<std::vector<float>> all_ctx_v(static_cast<size_t>(B));
        int max_ctx = 0;
        for (int b = 0; b < B; ++b) {
            const int cl = ctx_lens[static_cast<size_t>(b)];
            max_ctx = std::max(max_ctx, cl);
            all_ctx_k[static_cast<size_t>(b)] =
                make_rand_bf16_f32(static_cast<size_t>(cl * KV * D), rng, 0.5f);
            all_ctx_v[static_cast<size_t>(b)] =
                make_rand_bf16_f32(static_cast<size_t>(cl * KV * D), rng, 0.5f);
            populate_kv_swa_host(h_ctx, ctx_view, slots[static_cast<size_t>(b)], cl,
                                 all_ctx_k[static_cast<size_t>(b)],
                                 all_ctx_v[static_cast<size_t>(b)]);
        }

        std::vector<float> ref(h_q.size(), 0.0f);
        for (int b = 0; b < B; ++b) {
            const int cl = ctx_lens[static_cast<size_t>(b)];
            dflash2_attn_seq_cpu(
                h_q.data() + static_cast<size_t>(b * K * Q * D),
                all_ctx_k[static_cast<size_t>(b)].data(),
                all_ctx_v[static_cast<size_t>(b)].data(),
                h_kb.data() + static_cast<size_t>(b * K * KV * D),
                h_vb.data() + static_cast<size_t>(b * K * KV * D),
                ref.data() + static_cast<size_t>(b * K * Q * D),
                cl, K, Q, KV, D, kDFlashAttnScale, W);
        }

        DevBuf<uint16_t> d_q(h_q.size()), d_kb(h_kb.size()), d_vb(h_vb.size());
        DevBuf<uint16_t> d_out(h_q.size()), d_ctx(h_ctx.size());
        DevBuf<int32_t> d_slots(slots.size()), d_cl(ctx_lens.size());
        d_q.upload(f32_to_bf16_vec(h_q), stream);
        d_kb.upload(f32_to_bf16_vec(h_kb), stream);
        d_vb.upload(f32_to_bf16_vec(h_vb), stream);
        d_ctx.upload(h_ctx, stream);
        d_slots.upload(slots, stream);
        d_cl.upload(ctx_lens, stream);

        ctx_view = SwaRingKvView::make_combined(d_ctx.ptr, 1, 0, W, KV, D);

        for (bool use_ws : {false, true}) {
            d_out.zero(stream);
            DFlash2GqaAttnParams p{};
            p.q = d_q.bf16();
            p.k_block = d_kb.bf16();
            p.v_block = d_vb.bf16();
            p.out = d_out.bf16();
            p.slot_ids = d_slots.ptr;
            p.ctx_lens = d_cl.ptr;
            p.workspace = use_ws ? d_ws.ptr : nullptr;
            p.workspace_bytes = use_ws ? ws_bytes : 0;
            p.ctx_kv = ctx_view;
            p.batch_size = B;
            p.block_size = K;
            p.num_q_heads = Q;
            p.num_kv_heads = KV;
            p.head_dim = D;
            p.attn_scale = kDFlashAttnScale;
            p.sliding_window = W;
            p.max_ctx_len_hint = max_ctx;
            p.max_split_k = max_split_k;
            launch_dflash2_gqa_attn(p, stream);
            check_parity(d_out.download(stream), ref,
                         label + (use_ws ? " ws" : " nows"), 2e-2f, 0.9995);
        }
    };

    for (int cl : {0, 37, 2032, 3000}) {
        run_df(1, {cl}, "dflash2_B1_ctx" + std::to_string(cl));
    }
    run_df(4, {0, 37, 2032, 3000}, "dflash2_B4_mixed");
}

// ============================================================================
// 6. SM120 Bandwidth & Compute Microbenchmarks
// ============================================================================
void run_benchmarks(cudaStream_t stream) {
    std::cout << "\n[6/6] SM120 Roofline Microbenchmarks:\n";
    std::cout << "  " << std::left << std::setw(42) << "Kernel / Shape"
              << std::right << std::setw(10) << "Time(us)"
              << std::setw(12) << "DRAM(GB/s)" << "\n";
    std::cout << "  " << std::string(64, '-') << "\n";
    auto print_row = [](const std::string& name, float us, double bytes) {
        const double gbps = (us > 0.0f) ? (bytes / (static_cast<double>(us) * 1.0e3)) : 0.0;
        std::cout << "  " << std::left << std::setw(42) << name
                  << std::right << std::fixed << std::setprecision(2) << std::setw(10) << us
                  << std::setprecision(1) << std::setw(12) << gbps << "\n";
    };

    // 6a. Fused PostNorm+Res+PreNorm (M=1, 8, 32, H=6656)
    {
        const int H = kGqaMuseHiddenSize;
        for (int M : {1, 8, 32}) {
            DevBuf<uint16_t> d_x(static_cast<size_t>(M * H)), d_y(static_cast<size_t>(M * H));
            DevBuf<uint16_t> d_wp(H), d_wr(H), d_norm(static_cast<size_t>(M * H));
            d_x.zero(stream);
            d_y.zero(stream);
            d_wp.zero(stream);
            d_wr.zero(stream);
            GqaFusedNormResidualParams p{};
            p.x_inout = d_x.bf16();
            p.y_in = d_y.bf16();
            p.w_post = d_wp.bf16();
            p.w_pre = d_wr.bf16();
            p.norm_out = d_norm.bf16();
            p.num_tokens = M;
            p.hidden_size = H;
            const float us = bench_us([&]() { launch_gqa_fused_norm_residual(p, stream); }, stream);
            // Reads: x, y, w_post, w_pre. Writes: x, norm_out.
            const double bytes = static_cast<double>(4LL * M * H + 2LL * H) * 2.0;
            print_row("FusedNormRes M=" + std::to_string(M) + " H=6656", us, bytes);
        }
    }

    // 6b. QKV+Gate Prep (M=1, 16, 1024, 4096, Local SWA & Global NVFP4)
    {
        const int Q = kGqaMuseNumQHeads, KV = kGqaMuseNumKVHeads, D = kGqaMuseHeadDim;
        const int max_m = 4096;
        DevBuf<uint16_t> d_qkv(static_cast<size_t>(max_m) * kGqaMuseQkvGateWidth);
        DevBuf<uint16_t> d_q(static_cast<size_t>(max_m) * Q * D);
        DevBuf<int32_t> d_pos(max_m), d_slots(max_m), d_pt(32);
        std::vector<int32_t> hp(max_m), hs(max_m, 0), hpt(32);
        for (int i = 0; i < max_m; ++i) {
            hp[static_cast<size_t>(i)] = i;
            hs[static_cast<size_t>(i)] = i / kGqaMuseSlidingWindow;
        }
        for (int i = 0; i < 32; ++i) hpt[static_cast<size_t>(i)] = i;
        d_qkv.zero(stream);
        d_pos.upload(hp, stream);
        d_slots.upload(hs, stream);
        d_pt.upload(hpt, stream);

        DevBuf<uint16_t> d_swa(2u * 2u * kGqaMuseSlidingWindow * KV * D);
        DevBuf<uint8_t> d_nv(32u * PagedNvfp4KvView::bytes_per_page(1));

        for (int M : {1, 16, 1024, 4096}) {
            GqaQkvPrepParams p{};
            p.qkv_in = d_qkv.bf16();
            p.q_out = d_q.bf16();
            p.positions = d_pos.ptr;
            p.slot_ids = d_slots.ptr;
            p.num_tokens = M;
            p.qkv_row_stride = kGqaMuseQkvGateWidth;
            p.apply_rope = true;
            p.kv_mode = GqaKvMode::LocalSwaBf16;
            p.swa_kv = SwaRingKvView::make_combined(d_swa.ptr, 1, 0, kGqaMuseSlidingWindow, KV, D);
            const float us_swa = bench_us([&]() { launch_gqa_qkv_prep(p, stream); }, stream);
            const double bytes_swa = static_cast<double>(M) * (4608 + 4096 + 512) * 2.0;
            print_row("QkvPrep LocalSWA M=" + std::to_string(M), us_swa, bytes_swa);

            p.apply_rope = false;
            p.kv_mode = GqaKvMode::GlobalPagedNvfp4;
            p.paged_nvfp4_kv = PagedNvfp4KvView::make_default(d_nv.ptr, d_pt.ptr, 16, 1, 0);
            const float us_nv = bench_us([&]() { launch_gqa_qkv_prep(p, stream); }, stream);
            const double bytes_nv = static_cast<double>(M) * ((4608 + 4096) * 2.0 + 2.0 * 144.0);
            print_row("QkvPrep GlobalNVFP4 M=" + std::to_string(M), us_nv, bytes_nv);
        }
    }

    // 6c. Decode B=1,K=1 & Verify B=1,K=16 (SWA@2048, Global BF16 vs NVFP4 @32768 & 131072)
    {
        const int Q = kGqaMuseNumQHeads, KV = kGqaMuseNumKVHeads, D = kGqaMuseHeadDim;
        const int max_split_k = 64;
        const size_t ws_bytes = gqa_decode_workspace_bytes(64, Q, D, max_split_k);
        DevBuf<uint8_t> d_ws(ws_bytes);
        DevBuf<uint16_t> d_q(64u * Q * D), d_out(64u * Q * D);
        DevBuf<uint16_t> d_gate(64u * kGqaMuseQkvGateWidth);
        DevBuf<int32_t> d_slots(4), d_kvl(4);
        d_q.zero(stream);
        d_gate.zero(stream);
        d_slots.upload({0, 0, 0, 0}, stream);

        const int kv128 = 131072;
        const int kv32 = 32768;
        const int n_pages = kv128 / kGqaMuseDefaultPageTokens; // 512
        std::vector<int32_t> h_pt(static_cast<size_t>(n_pages));
        for (int i = 0; i < n_pages; ++i) h_pt[static_cast<size_t>(i)] = i;
        DevBuf<int32_t> d_pt(h_pt.size());
        d_pt.upload(h_pt, stream);

        DevBuf<uint16_t> d_swa(2u * 4096u * KV * D);
        DevBuf<uint16_t> d_pg_bf16(static_cast<size_t>(n_pages) * 2u * kGqaMuseDefaultPageTokens * KV * D);
        DevBuf<uint8_t> d_pg_nv(static_cast<size_t>(n_pages) * PagedNvfp4KvView::bytes_per_page(1));
        d_swa.zero(stream);
        d_pg_bf16.zero(stream);
        d_pg_nv.zero(stream);

        float us_bf16_k1 = 0.0f, us_nv_k1 = 0.0f;
        float us_bf16_k16 = 0.0f, us_nv_k16 = 0.0f;
        for (int K : {1, 16}) {
            d_kvl.upload({2048, 2048, 2048, 2048}, stream);
            GqaDecodeParams p{};
            p.q = d_q.bf16();
            p.gate = d_gate.bf16() + kGqaMuseGateOffsetInQkv;
            p.out = d_out.bf16();
            p.slot_ids = d_slots.ptr;
            p.kv_lens = d_kvl.ptr;
            p.workspace = d_ws.ptr;
            p.workspace_bytes = ws_bytes;
            p.batch_size = 1;
            p.tokens_per_seq = K;
            p.max_kv_len_hint = 2048;
            p.max_split_k = max_split_k;
            p.gate_row_stride = kGqaMuseQkvGateWidth;
            p.attn_scale = kAttnScale;
            p.sliding_window = kGqaMuseSlidingWindow;
            p.gate_act = GqaGateActivation::Sigmoid;
            p.kv_mode = GqaKvMode::LocalSwaBf16;
            p.swa_kv = SwaRingKvView::make_combined(
                d_swa.ptr, 1, 0, (K == 1) ? kGqaMuseSlidingWindow : 4096, KV, D);
            const float us_swa = bench_us([&]() { launch_gqa_decode(p, stream); }, stream);
            print_row("Decode SWA-BF16 B=1 K=" + std::to_string(K) + " kv=2048",
                      us_swa, 2048.0 * 2.0 * KV * D * 2.0);

            for (int kv_n : {kv32, kv128}) {
                d_kvl.upload({kv_n, kv_n, kv_n, kv_n}, stream);
                p.max_kv_len_hint = kv_n;
                p.sliding_window = 0;
                p.kv_mode = GqaKvMode::GlobalPagedBf16;
                p.paged_bf16_kv = PagedBf16KvView::make_combined(
                    d_pg_bf16.ptr, d_pt.ptr, n_pages, 1, 0);
                const float us_bf = bench_us([&]() { launch_gqa_decode(p, stream); }, stream);
                print_row("Decode Global-BF16 B=1 K=" + std::to_string(K) + " kv=" + std::to_string(kv_n),
                          us_bf, static_cast<double>(kv_n) * 2.0 * KV * D * 2.0);

                p.kv_mode = GqaKvMode::GlobalPagedNvfp4;
                p.paged_nvfp4_kv = PagedNvfp4KvView::make_default(
                    d_pg_nv.ptr, d_pt.ptr, n_pages, 1, 0);
                const float us_nv = bench_us([&]() { launch_gqa_decode(p, stream); }, stream);
                print_row("Decode Global-NVFP4 B=1 K=" + std::to_string(K) + " kv=" + std::to_string(kv_n),
                          us_nv, static_cast<double>(kv_n) * KV * kGqaNvfp4EntryBytes);
                if (kv_n == kv32) {
                    if (K == 1) {
                        us_bf16_k1 = us_bf;
                        us_nv_k1 = us_nv;
                    } else {
                        us_bf16_k16 = us_bf;
                        us_nv_k16 = us_nv;
                    }
                }
            }
        }
        std::cout << "  -> NVFP4 speedup @ kv=32768: K=1 " << std::fixed << std::setprecision(2)
                  << (us_nv_k1 > 0.0f ? (us_bf16_k1 / us_nv_k1) : 0.0f) << "x, K=16 "
                  << (us_nv_k16 > 0.0f ? (us_bf16_k16 / us_nv_k16) : 0.0f) << "x\n";
    }

    // 6d. Prefill L=4096 (SWA BF16, Global BF16, Global NVFP4)
    {
        const int L = 4096, Q = kGqaMuseNumQHeads, KV = kGqaMuseNumKVHeads, D = kGqaMuseHeadDim;
        const int n_pages = L / kGqaMuseDefaultPageTokens;
        DevBuf<uint16_t> d_q(static_cast<size_t>(L) * Q * D), d_out(static_cast<size_t>(L) * Q * D);
        DevBuf<int32_t> d_cu(2), d_sl(1), d_kvl(1), d_pt(n_pages);
        std::vector<int32_t> h_pt(static_cast<size_t>(n_pages));
        for (int i = 0; i < n_pages; ++i) h_pt[static_cast<size_t>(i)] = i;
        d_q.zero(stream);
        d_cu.upload({0, L}, stream);
        d_sl.upload({0}, stream);
        d_kvl.upload({L}, stream);
        d_pt.upload(h_pt, stream);

        DevBuf<uint16_t> d_swa(2u * kGqaMuseSlidingWindow * KV * D);
        DevBuf<uint16_t> d_pg_bf16(static_cast<size_t>(n_pages) * 2u * kGqaMuseDefaultPageTokens * KV * D);
        DevBuf<uint8_t> d_pg_nv(static_cast<size_t>(n_pages) * PagedNvfp4KvView::bytes_per_page(1));
        d_swa.zero(stream);
        d_pg_bf16.zero(stream);
        d_pg_nv.zero(stream);

        GqaPrefillParams p{};
        p.q = d_q.bf16();
        p.out = d_out.bf16();
        p.cu_q_seqlens = d_cu.ptr;
        p.seq_slot_ids = d_sl.ptr;
        p.seq_kv_lens = d_kvl.ptr;
        p.num_seqs = 1;
        p.max_q_len = L;
        p.attn_scale = kAttnScale;

        p.sliding_window = kGqaMuseSlidingWindow;
        p.kv_mode = GqaKvMode::LocalSwaBf16;
        p.swa_kv = SwaRingKvView::make_combined(d_swa.ptr, 1, 0, kGqaMuseSlidingWindow, KV, D);
        const float us_swa = bench_us([&]() { launch_gqa_prefill(p, stream); }, stream, 5, 20);
        print_row("Prefill SWA-BF16 L=4096", us_swa, 0.0);

        p.sliding_window = 0;
        p.kv_mode = GqaKvMode::GlobalPagedBf16;
        p.paged_bf16_kv = PagedBf16KvView::make_combined(d_pg_bf16.ptr, d_pt.ptr, n_pages, 1, 0);
        const float us_bf = bench_us([&]() { launch_gqa_prefill(p, stream); }, stream, 5, 20);
        print_row("Prefill Global-BF16 L=4096", us_bf, 0.0);

        p.kv_mode = GqaKvMode::GlobalPagedNvfp4;
        p.paged_nvfp4_kv = PagedNvfp4KvView::make_default(d_pg_nv.ptr, d_pt.ptr, n_pages, 1, 0);
        const float us_nv = bench_us([&]() { launch_gqa_prefill(p, stream); }, stream, 5, 20);
        print_row("Prefill Global-NVFP4 L=4096", us_nv, 0.0);

        // Same 4096 packed rows and kernel, changing only the per-sequence grid.
        for (int batch : {4, 16}) {
            const int len = L / batch;
            std::vector<int32_t> offsets(batch + 1, 0), slots(batch), lengths(batch, len);
            for (int i = 0; i < batch; ++i) {
                offsets[i + 1] = (i + 1) * len;
                slots[i] = i;
            }
            DevBuf<int32_t> cu(offsets.size()), sl(slots.size()), kv(lengths.size());
            cu.upload(offsets, stream);
            sl.upload(slots, stream);
            kv.upload(lengths, stream);
            DevBuf<uint16_t> ring(static_cast<size_t>(batch) * 2u * 4096u * KV * D);
            ring.zero(stream);
            GqaPrefillParams multi = p;
            multi.num_seqs = batch;
            multi.cu_q_seqlens = cu.ptr;
            multi.seq_slot_ids = sl.ptr;
            multi.seq_kv_lens = kv.ptr;
            multi.swa_kv = SwaRingKvView::make_combined(ring.ptr, 1, 0, 4096, KV, D);
            multi.paged_bf16_kv = PagedBf16KvView::make_combined(
                d_pg_bf16.ptr, d_pt.ptr, n_pages / batch, 1, 0);
            multi.paged_nvfp4_kv = PagedNvfp4KvView::make_default(
                d_pg_nv.ptr, d_pt.ptr, n_pages / batch, 1, 0);
            for (GqaKvMode mode : {GqaKvMode::LocalSwaBf16, GqaKvMode::GlobalPagedBf16,
                                  GqaKvMode::GlobalPagedNvfp4}) {
                multi.kv_mode = mode;
                multi.sliding_window = mode == GqaKvMode::LocalSwaBf16 ? kGqaMuseSlidingWindow : 0;
                const std::string name = mode == GqaKvMode::LocalSwaBf16 ? "SWA" :
                                        mode == GqaKvMode::GlobalPagedBf16 ? "BF16" : "NVFP4";
                const std::string label = "Prefill " + name + " B=" + std::to_string(batch) +
                                          " Q=" + std::to_string(len);
                std::array<float, 5> packed{}, compact{};
                for (int round = 0; round < 5; ++round) {
                    for (int turn = 0; turn < 2; ++turn) {
                        const bool tight = (round + turn) % 2 != 0;
                        multi.grid_max_q_len = tight ? len : 0;
                        (tight ? compact : packed)[round] = bench_us(
                            [&]() { launch_gqa_prefill(multi, stream); }, stream, 3, 16);
                    }
                }
                std::sort(packed.begin(), packed.end());
                std::sort(compact.begin(), compact.end());
                print_row(label + " packed", packed[2], 0.0);
                print_row(label + " compact", compact[2], 0.0);
            }
        }

        // 128K+512 Incremental Prefix Cache (zero-ws Br=8 vs 64 MiB Split-KV)
        const int p128_q = 512, p128_kv = 131072 + 512;
        const int p128_pages = (p128_kv + kGqaMuseDefaultPageTokens - 1) / kGqaMuseDefaultPageTokens;
        DevBuf<int32_t> d_pt128(static_cast<size_t>(p128_pages));
        std::vector<int32_t> h_pt128(static_cast<size_t>(p128_pages));
        for (int i = 0; i < p128_pages; ++i) h_pt128[static_cast<size_t>(i)] = i;
        d_pt128.upload(h_pt128, stream);
        d_cu.upload({0, p128_q}, stream);
        d_kvl.upload({p128_kv}, stream);
        DevBuf<uint16_t> d_pg128_bf(
            static_cast<size_t>(p128_pages) * 2u * kGqaMuseDefaultPageTokens * KV * D);
        DevBuf<uint8_t> d_pg128_nv(
            static_cast<size_t>(p128_pages) * PagedNvfp4KvView::bytes_per_page(1));
        d_pg128_bf.zero(stream);
        d_pg128_nv.zero(stream);
        const size_t ws64 = size_t{64} << 20;
        DevBuf<uint8_t> d_ws64(ws64);

        GqaPrefillParams p128{};
        p128.q = d_q.bf16();
        p128.out = d_out.bf16();
        p128.cu_q_seqlens = d_cu.ptr;
        p128.seq_slot_ids = d_sl.ptr;
        p128.seq_kv_lens = d_kvl.ptr;
        p128.num_seqs = 1;
        p128.max_q_len = p128_q;
        p128.attn_scale = kAttnScale;
        p128.sliding_window = 0;
        p128.kv_mode = GqaKvMode::GlobalPagedBf16;
        p128.paged_bf16_kv = PagedBf16KvView::make_combined(
            d_pg128_bf.ptr, d_pt128.ptr, p128_pages, 1, 0);
        const float us_128_bf = bench_us([&]() { launch_gqa_prefill(p128, stream); }, stream, 2, 6);
        print_row("Prefill Global-BF16 128K+512 (no-ws)", us_128_bf, 0.0);

        p128.workspace = d_ws64.ptr;
        p128.workspace_bytes = ws64;
        p128.max_kv_len_hint = p128_kv;
        const float us_128_bf_sk = bench_us([&]() { launch_gqa_prefill(p128, stream); }, stream, 2, 6);
        print_row("Prefill Global-BF16 128K+512 (64M SK)", us_128_bf_sk, 0.0);

        p128.kv_mode = GqaKvMode::GlobalPagedNvfp4;
        p128.paged_nvfp4_kv = PagedNvfp4KvView::make_default(
            d_pg128_nv.ptr, d_pt128.ptr, p128_pages, 1, 0);
        const float us_128_nv_sk = bench_us([&]() { launch_gqa_prefill(p128, stream); }, stream, 2, 6);
        print_row("Prefill Global-NVFP4 128K+512 (64M SK)", us_128_nv_sk, 0.0);
    }

    // 6e. DFlash2-16 Draft Attn (B=1, K=16, ctx=2048)
    {
        const int Q = kGqaMuseDFlashNumQHeads, KV = kGqaMuseDFlashNumKVHeads;
        const int D = kGqaMuseDFlashHeadDim, K = kGqaMuseDFlashBlockSize;
        DevBuf<uint16_t> d_q(K * Q * D), d_kb(K * KV * D), d_vb(K * KV * D), d_out(K * Q * D);
        DevBuf<uint16_t> d_ctx(2u * kGqaMuseDFlashSlidingWindow * KV * D);
        DevBuf<int32_t> d_slots(1), d_cl(1);
        d_q.zero(stream);
        d_kb.zero(stream);
        d_vb.zero(stream);
        d_ctx.zero(stream);
        d_slots.upload({0}, stream);
        d_cl.upload({2032}, stream);

        const size_t df_ws_bytes = gqa_decode_workspace_bytes(K, Q, D, 16);
        DevBuf<uint8_t> d_df_ws(df_ws_bytes);
        DFlash2GqaAttnParams p{};
        p.q = d_q.bf16();
        p.k_block = d_kb.bf16();
        p.v_block = d_vb.bf16();
        p.out = d_out.bf16();
        p.slot_ids = d_slots.ptr;
        p.ctx_lens = d_cl.ptr;
        p.workspace = d_df_ws.ptr;
        p.workspace_bytes = df_ws_bytes;
        p.ctx_kv = SwaRingKvView::make_combined(d_ctx.ptr, 1, 0, kGqaMuseDFlashSlidingWindow, KV, D);
        p.batch_size = 1;
        p.block_size = K;
        p.num_q_heads = Q;
        p.num_kv_heads = KV;
        p.head_dim = D;
        p.attn_scale = kDFlashAttnScale;
        p.sliding_window = kGqaMuseDFlashSlidingWindow;
        p.max_ctx_len_hint = 2032;
        p.max_split_k = 16;
        const float us = bench_us([&]() { launch_dflash2_gqa_attn(p, stream); }, stream);
        print_row("DFlash2-16 DraftAttn B=1 K=16 ctx=2032",
                  us, 2048.0 * 2.0 * KV * D * 2.0);
    }
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "[engine_gqa_gpu_test] Device: " << prop.name
              << " (SM " << prop.major << "." << prop.minor
              << ", " << prop.multiProcessorCount << " SMs)\n";

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    test_rmsnorm_and_fusion(stream);
    test_qkv_prep(stream);
    test_prefill(stream);
    test_decode_and_verify(stream);
    test_dflash2_attn(stream);
    run_benchmarks(stream);

    CUDA_OK(cudaStreamDestroy(stream));

    if (g_failures != 0) {
        std::cerr << "\n[engine_gqa_gpu_test] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "\n[engine_gqa_gpu_test] ALL TESTS PASSED.\n";
    return 0;
}
