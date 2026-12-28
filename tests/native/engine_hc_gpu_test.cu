// GPU bit-exact / differential unit tests for HC/PLE vectorized kernels.
// Full-vocabulary LM head checks allocate approximately 1 GiB of device weights.

#include "engine/ops/gemm.hpp"
#include "engine/models/qwen4/hc.hpp"
#include "engine/ops/sampler.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace q4::engine {
struct MtpVerifyDeviceOutput {
    int32_t drafted = 0;
    int32_t accepted = 0;
    int32_t rejected = 0;
    int32_t needs_rollback = 0;
    int32_t emitted_token = 0;
    int32_t committed_tokens[6]{};
};
static_assert(sizeof(MtpVerifyDeviceOutput) == 44, "MtpVerifyDeviceOutput ABI size mismatch");
}  // namespace q4::engine

using namespace q4::engine;

namespace {

int g_failures = 0;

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

int bf16_ulp_diff(uint16_t a, uint16_t b) {
    const float fa = bf16_bits_to_f32(a);
    const float fb = bf16_bits_to_f32(b);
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
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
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
};

void check_bf16_match(const std::vector<uint16_t>& got,
                      const std::vector<uint16_t>& ref,
                      const std::string& tag,
                      int max_allowed_ulp = 1,
                      float max_allowed_abs = 2e-2f) {
    expect(got.size() == ref.size(), tag + ": size mismatch");
    int max_ulp = 0;
    int mismatch_cnt = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            const int u = bf16_ulp_diff(got[i], ref[i]);
            const float d = std::fabs(bf16_bits_to_f32(got[i]) - bf16_bits_to_f32(ref[i]));
            max_ulp = std::max(max_ulp, u);
            max_abs = std::max(max_abs, d);
            if (u > max_allowed_ulp && d > max_allowed_abs) {
                if (mismatch_cnt < 5) {
                    std::cerr << "  [" << tag << "] idx=" << i
                              << " got=" << bf16_bits_to_f32(got[i]) << " (0x" << std::hex << got[i]
                              << ") ref=" << bf16_bits_to_f32(ref[i]) << " (0x" << ref[i]
                              << std::dec << ") ulp=" << u << " abs=" << d << "\n";
                }
                ++mismatch_cnt;
            }
        }
    }
    expect(mismatch_cnt == 0,
           tag + ": " + std::to_string(mismatch_cnt) + " elements exceeded tol (max_ulp=" +
               std::to_string(max_ulp) + ", max_abs=" + std::to_string(max_abs) + ")");
}

void test_hc_combine_norm_gpu(cudaStream_t stream) {
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.7f);
    auto gen = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng));
        return v;
    };

    const int H = kHcHiddenSize;  // 2048
    const int S = kHcCount;       // 4
    const int D = kHcDim;         // 8192

    // Cover 1stream (M=1,4,6,16,32,64), 2stream_v8 (M=65), and 4stream_v8 prefill (M=260,512, <16 MiB).
    for (int M : {1, 4, 6, 16, 32, 64, 65}) {
        for (bool has_shared : {false, true}) {
            for (bool has_inj : {false, true}) {
                for (bool weight_shared : {false, true}) {
                    for (bool packed_inj_stride : {false, true}) {
                        if (!has_inj && packed_inj_stride) continue;
                        const int stride_inj = packed_inj_stride ? kHcPackedRows : S;
                        const int inj_offset = packed_inj_stride ? kHcLowRank : 0;

                        const auto res = gen(static_cast<size_t>(M) * D);
                        const auto routed = gen(static_cast<size_t>(M) * H);
                        const auto shared = has_shared ? gen(static_cast<size_t>(M) * H)
                                                       : std::vector<uint16_t>{};
                        const auto sgate = has_shared ? gen(static_cast<size_t>(M))
                                                      : std::vector<uint16_t>{};
                        const auto inj_compact = has_inj ? gen(static_cast<size_t>(M) * S)
                                                         : std::vector<uint16_t>{};
                        std::vector<uint16_t> inj_buf;
                        if (has_inj) {
                            inj_buf.assign(static_cast<size_t>(M) * stride_inj, 0);
                            for (int r = 0; r < M; ++r) {
                                for (int s = 0; s < S; ++s) {
                                    inj_buf[static_cast<size_t>(r) * stride_inj + inj_offset + s] =
                                        inj_compact[static_cast<size_t>(r) * S + s];
                                }
                            }
                        }
                        const auto w = gen(weight_shared ? H : D);

                        std::vector<uint16_t> ref_res(static_cast<size_t>(M) * D);
                        std::vector<uint16_t> ref_norm(static_cast<size_t>(M) * D);
                        hc_combine_norm_cpu(res, routed, shared, sgate, inj_compact, w,
                                            ref_res, ref_norm, M, H, S, kRmsNormEps);

                        DevBuf<uint16_t> d_res(res.size()), d_routed(routed.size()),
                            d_shared(shared.size()), d_sgate(sgate.size()), d_inj(inj_buf.size()),
                            d_w(w.size()), d_out_res(ref_res.size()), d_out_norm(ref_norm.size());
                        d_res.upload(res, stream);
                        d_routed.upload(routed, stream);
                        if (has_shared) {
                            d_shared.upload(shared, stream);
                            d_sgate.upload(sgate, stream);
                        }
                        if (has_inj) d_inj.upload(inj_buf, stream);
                        d_w.upload(w, stream);

                        launch_hc_combine_norm(
                            reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                            has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_shared.ptr) : nullptr,
                            has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr) : nullptr,
                            has_inj ? reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + inj_offset) : nullptr,
                            reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                            reinterpret_cast<__nv_bfloat16*>(d_out_res.ptr),
                            reinterpret_cast<__nv_bfloat16*>(d_out_norm.ptr),
                            M, D, H, has_shared ? H : 0, stride_inj, D, D, H, S,
                            weight_shared, kRmsNormEps, stream);
                        CUDA_OK(cudaGetLastError());

                        const auto got_res = d_out_res.download(stream);
                        const auto got_norm = d_out_norm.download(stream);
                        const std::string tag =
                            "hc_combine_norm M=" + std::to_string(M) +
                            " sh=" + std::to_string(has_shared) +
                            " inj=" + std::to_string(has_inj) +
                            " ws=" + std::to_string(weight_shared) +
                            " si=" + std::to_string(stride_inj);
                        check_bf16_match(got_res, ref_res, tag + " res", 1, 1e-3f);
                        check_bf16_match(got_norm, ref_norm, tag + " norm", 2, 1e-3f);
                    }
                }
            }
        }
    }
    // 4stream streaming prefill path (M=260 > 256), staying strictly < 14 MiB VRAM:
    // - sh=0 out-of-place: 3*260*16 KiB + 260*4 KiB = 13.2 MiB
    // - sh=1 in-place out_res==res: 2*260*16 KiB + 2*260*4 KiB = 10.2 MiB
    {
        const int M = 260;
        for (bool has_shared : {false, true}) {
            for (bool has_inj : {false, true}) {
                for (bool weight_shared : {false, true}) {
                    const int stride_inj = kHcPackedRows;
                    const int inj_offset = kHcLowRank;
                    const auto res = gen(static_cast<size_t>(M) * D);
                    const auto routed = gen(static_cast<size_t>(M) * H);
                    const auto shared = has_shared ? gen(static_cast<size_t>(M) * H)
                                                   : std::vector<uint16_t>{};
                    const auto sgate = has_shared ? gen(static_cast<size_t>(M))
                                                  : std::vector<uint16_t>{};
                    const auto inj_compact = has_inj ? gen(static_cast<size_t>(M) * S)
                                                     : std::vector<uint16_t>{};
                    std::vector<uint16_t> inj_buf;
                    if (has_inj) {
                        inj_buf.assign(static_cast<size_t>(M) * stride_inj, 0);
                        for (int r = 0; r < M; ++r) {
                            for (int s = 0; s < S; ++s) {
                                inj_buf[static_cast<size_t>(r) * stride_inj + inj_offset + s] =
                                    inj_compact[static_cast<size_t>(r) * S + s];
                            }
                        }
                    }
                    const auto w = gen(weight_shared ? H : D);

                    std::vector<uint16_t> ref_res(static_cast<size_t>(M) * D);
                    std::vector<uint16_t> ref_norm(static_cast<size_t>(M) * D);
                    hc_combine_norm_cpu(res, routed, shared, sgate, inj_compact, w,
                                        ref_res, ref_norm, M, H, S, kRmsNormEps);

                    DevBuf<uint16_t> d_res(res.size()), d_routed(routed.size()),
                        d_shared(shared.size()), d_sgate(sgate.size()), d_inj(inj_buf.size()),
                        d_w(w.size()), d_out_res(has_shared ? 0 : ref_res.size()),
                        d_out_norm(ref_norm.size());
                    uint16_t* out_res_ptr = has_shared ? d_res.ptr : d_out_res.ptr;
                    d_res.upload(res, stream);
                    d_routed.upload(routed, stream);
                    if (has_shared) {
                        d_shared.upload(shared, stream);
                        d_sgate.upload(sgate, stream);
                    }
                    if (has_inj) d_inj.upload(inj_buf, stream);
                    d_w.upload(w, stream);

                    launch_hc_combine_norm(
                        reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                        reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                        has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_shared.ptr) : nullptr,
                        has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr) : nullptr,
                        has_inj ? reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + inj_offset) : nullptr,
                        reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                        reinterpret_cast<__nv_bfloat16*>(out_res_ptr),
                        reinterpret_cast<__nv_bfloat16*>(d_out_norm.ptr),
                        M, D, H, has_shared ? H : 0, stride_inj, D, D, H, S,
                        weight_shared, kRmsNormEps, stream);
                    CUDA_OK(cudaGetLastError());

                    const auto got_res = has_shared ? d_res.download(stream) : d_out_res.download(stream);
                    const auto got_norm = d_out_norm.download(stream);
                    const std::string tag =
                        "hc_combine_norm_4s M=260 sh=" + std::to_string(has_shared) +
                        " inj=" + std::to_string(has_inj) +
                        " ws=" + std::to_string(weight_shared);
                    check_bf16_match(got_res, ref_res, tag + " res", 1, 1e-3f);
                    check_bf16_match(got_norm, ref_norm, tag + " norm", 2, 1e-3f);
                }
            }
        }
    }
    // 4stream_v8 prefill M=512 (out_res=out_norm=d_res in-place -> 12.0 MiB < 16 MiB, race-free).
    {
        const int M = 512;
        for (bool has_shared : {false, true}) {
            for (bool weight_shared : {false, true}) {
                const auto res = gen(static_cast<size_t>(M) * D);
                const auto routed = gen(static_cast<size_t>(M) * H);
                const auto shared = has_shared ? gen(static_cast<size_t>(M) * H)
                                               : std::vector<uint16_t>{};
                const auto sgate = has_shared ? gen(static_cast<size_t>(M))
                                              : std::vector<uint16_t>{};
                const auto inj = gen(static_cast<size_t>(M) * S);
                const auto w = gen(weight_shared ? H : D);

                std::vector<uint16_t> ref_res(static_cast<size_t>(M) * D);
                std::vector<uint16_t> ref_norm(static_cast<size_t>(M) * D);
                hc_combine_norm_cpu(res, routed, shared, sgate, inj, w,
                                    ref_res, ref_norm, M, H, S, kRmsNormEps);

                DevBuf<uint16_t> d_res(res.size()), d_routed(routed.size()),
                    d_shared(shared.size()), d_sgate(sgate.size()), d_inj(inj.size()), d_w(w.size());
                d_res.upload(res, stream);
                d_routed.upload(routed, stream);
                if (has_shared) {
                    d_shared.upload(shared, stream);
                    d_sgate.upload(sgate, stream);
                }
                d_inj.upload(inj, stream);
                d_w.upload(w, stream);

                launch_hc_combine_norm(
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                    has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_shared.ptr) : nullptr,
                    has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr) : nullptr,
                    reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_res.ptr),
                    M, D, H, has_shared ? H : 0, S, D, D, H, S,
                    weight_shared, kRmsNormEps, stream);
                CUDA_OK(cudaGetLastError());

                const std::string tag =
                    "hc_combine_norm_4s_v8 M=512 sh=" + std::to_string(has_shared) +
                    " ws=" + std::to_string(weight_shared);
                check_bf16_match(d_res.download(stream), ref_norm, tag + " norm", 2, 1e-3f);
            }
        }
    }
    // 16B-aligned (non-32B) v4 fallback checks for 2stream (M=65) and 4stream (M=260).
    for (int M : {65, 260}) {
        const auto res = gen(static_cast<size_t>(M) * D);
        const auto routed = gen(static_cast<size_t>(M) * H);
        const auto shared = gen(static_cast<size_t>(M) * H);
        const auto sgate = gen(static_cast<size_t>(M));
        const auto inj = gen(static_cast<size_t>(M) * S);
        const auto w = gen(D);
        std::vector<uint16_t> ref_res(static_cast<size_t>(M) * D);
        std::vector<uint16_t> ref_norm(static_cast<size_t>(M) * D);
        hc_combine_norm_cpu(res, routed, shared, sgate, inj, w,
                            ref_res, ref_norm, M, H, S, kRmsNormEps);
        // Offset by 8 BF16 (16 bytes) so pointers are 16B-aligned but NOT 32B-aligned!
        constexpr size_t kOff = 8;
        std::vector<uint16_t> res_p(res.size() + kOff, 0);
        std::copy(res.begin(), res.end(), res_p.begin() + kOff);
        DevBuf<uint16_t> d_res(res_p.size()), d_routed(routed.size()), d_shared(shared.size()),
            d_sgate(sgate.size()), d_inj(inj.size()), d_w(w.size()), d_norm(ref_norm.size() + kOff);
        d_res.upload(res_p, stream);
        d_routed.upload(routed, stream);
        d_shared.upload(shared, stream);
        d_sgate.upload(sgate, stream);
        d_inj.upload(inj, stream);
        d_w.upload(w, stream);
        launch_hc_combine_norm(
            reinterpret_cast<const __nv_bfloat16*>(d_res.ptr + kOff),
            reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_shared.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_res.ptr + kOff),
            reinterpret_cast<__nv_bfloat16*>(d_norm.ptr + kOff),
            M, D, H, H, S, D, D, H, S, false, kRmsNormEps, stream);
        CUDA_OK(cudaGetLastError());
        auto got_res_p = d_res.download(stream);
        auto got_norm_p = d_norm.download(stream);
        std::vector<uint16_t> got_res(got_res_p.begin() + kOff, got_res_p.end());
        std::vector<uint16_t> got_norm(got_norm_p.begin() + kOff, got_norm_p.end());
        const std::string tag = "hc_combine_norm_v4_fallback M=" + std::to_string(M);
        check_bf16_match(got_res, ref_res, tag + " res", 1, 1e-3f);
        check_bf16_match(got_norm, ref_norm, tag + " norm", 2, 1e-3f);
    }
    std::cout << "[PASS] gpu_hc_combine_norm (M=1,4,6,16,32,64,65,260,512 + v4 16B fallback)\n";
}

void test_hc_silu_gate_mix_ple_gpu(cudaStream_t stream) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    auto gen = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng));
        return v;
    };

    // 1. launch_hc_silu: out-of-place (stride_x=272, stride_y=256) and in-place (x==y, stride=256).
    // Covers vec2 (M <= 512) and vec256 (M = 600 > 512).
    for (int M : {1, 3, 4, 6, 17, 32, 64, 512, 600}) {
        const auto x_compact = gen(static_cast<size_t>(M) * kHcLowRank);
        std::vector<uint16_t> ref(static_cast<size_t>(M) * kHcLowRank);
        hc_silu_cpu(x_compact, ref, M, kHcLowRank, kHcCount);

        std::vector<uint16_t> x_pad(static_cast<size_t>(M) * kHcPackedRows, 0x3F80);
        for (int r = 0; r < M; ++r) {
            std::copy_n(x_compact.data() + static_cast<size_t>(r) * kHcLowRank,
                        kHcLowRank,
                        x_pad.data() + static_cast<size_t>(r) * kHcPackedRows);
        }
        DevBuf<uint16_t> d_x(x_pad.size()), d_y(ref.size());
        d_x.upload(x_pad, stream);
        launch_hc_silu(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                       reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                       M, kHcPackedRows, kHcLowRank, kHcLowRank, kHcCount, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_y.download(stream), ref,
                         "hc_silu oop M=" + std::to_string(M), 1, 1e-3f);

        DevBuf<uint16_t> d_ip(x_compact.size());
        d_ip.upload(x_compact, stream);
        launch_hc_silu(reinterpret_cast<const __nv_bfloat16*>(d_ip.ptr),
                       reinterpret_cast<__nv_bfloat16*>(d_ip.ptr),
                       M, kHcLowRank, kHcLowRank, kHcLowRank, kHcCount, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_ip.download(stream), ref,
                         "hc_silu inplace M=" + std::to_string(M), 1, 1e-3f);
    }
    std::cout << "[PASS] gpu_hc_silu (M=1,3,4,6,17,32,64,512,600 oop+inplace)\n";

    // 2. launch_hc_gate_mix: M=1,4,6,8,16 (vec2 s16), M=32,64,256 (vec2 s8), M=260 (v8, ~9.1 MiB).
    for (int M : {1, 4, 6, 8, 16, 32, 64, 256, 260}) {
        const auto x = gen(static_cast<size_t>(M) * kHcDim);
        const auto g = gen(static_cast<size_t>(M) * kHcDim);
        std::vector<uint16_t> ref(static_cast<size_t>(M) * kHcHiddenSize);
        hc_gate_mix_cpu(x, g, ref, M, kHcHiddenSize, kHcCount);

        DevBuf<uint16_t> d_x(x.size()), d_g(g.size()), d_y(ref.size());
        d_x.upload(x, stream);
        d_g.upload(g, stream);
        launch_hc_gate_mix(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                           reinterpret_cast<const __nv_bfloat16*>(d_g.ptr),
                           reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                           M, kHcDim, kHcDim, kHcHiddenSize, kHcHiddenSize, kHcCount, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_y.download(stream), ref,
                         "hc_gate_mix M=" + std::to_string(M), 1, 1e-3f);
    }
    // M=512 gate_mix v8 check in 10.02 MiB VRAM: single (512+1)-row buffer so x[r] and gate[r]=buf[r+1] are distinct.
    {
        const int M = 512;
        const auto buf = gen(static_cast<size_t>(M + 1) * kHcDim);
        std::vector<uint16_t> x(buf.begin(), buf.begin() + static_cast<size_t>(M) * kHcDim);
        std::vector<uint16_t> g(buf.begin() + kHcDim, buf.end());
        std::vector<uint16_t> ref(static_cast<size_t>(M) * kHcHiddenSize);
        hc_gate_mix_cpu(x, g, ref, M, kHcHiddenSize, kHcCount);
        DevBuf<uint16_t> d_buf(buf.size()), d_y(ref.size());
        d_buf.upload(buf, stream);
        launch_hc_gate_mix(reinterpret_cast<const __nv_bfloat16*>(d_buf.ptr),
                           reinterpret_cast<const __nv_bfloat16*>(d_buf.ptr + kHcDim),
                           reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                           M, kHcDim, kHcDim, kHcHiddenSize, kHcHiddenSize, kHcCount, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_y.download(stream), ref, "hc_gate_mix_v8 M=512", 1, 1e-3f);
    }
    // 16B-aligned (non-32B) v4 fallback check for hc_gate_mix at M=260.
    {
        const int M = 260;
        constexpr size_t kOff = 8;
        const auto x = gen(static_cast<size_t>(M) * kHcDim);
        const auto g = gen(static_cast<size_t>(M) * kHcDim);
        std::vector<uint16_t> ref(static_cast<size_t>(M) * kHcHiddenSize);
        hc_gate_mix_cpu(x, g, ref, M, kHcHiddenSize, kHcCount);
        std::vector<uint16_t> xp(x.size() + kOff, 0);
        std::copy(x.begin(), x.end(), xp.begin() + kOff);
        DevBuf<uint16_t> d_x(xp.size()), d_g(g.size()), d_y(ref.size());
        d_x.upload(xp, stream);
        d_g.upload(g, stream);
        launch_hc_gate_mix(reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + kOff),
                           reinterpret_cast<const __nv_bfloat16*>(d_g.ptr),
                           reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                           M, kHcDim, kHcDim, kHcHiddenSize, kHcHiddenSize, kHcCount, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_y.download(stream), ref, "hc_gate_mix_v4_fallback M=260", 1, 1e-3f);
    }
    std::cout << "[PASS] gpu_hc_gate_mix (M=1,4,6,8,16,32,64,256,260,512 + v4 16B fallback)\n";

    // 3. launch_ple_fp8_dequant_scale: cover all finite FP8 byte patterns across M=1,4,32,512 (v8),
    //    plus 16B-aligned (non-32B) v4 fallback and unaligned scalar fallback.
    for (int M : {1, 4, 32, 512}) {
        const int W = 2048;
        const size_t total = static_cast<size_t>(M) * W;
        std::vector<uint8_t> raw(total);
        for (size_t i = 0; i < total; ++i) {
            uint8_t b = static_cast<uint8_t>(i & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;
            raw[i] = b;
        }
        const std::vector<uint16_t> scale = {f32_to_bf16_bits(0.125f)};
        std::vector<uint16_t> ref(total);
        const float sf = bf16_bits_to_f32(scale[0]);
        for (size_t i = 0; i < total; ++i) {
            const float v = round_bf16_f32(fp8_e4m3fn_to_f32(raw[i]));
            ref[i] = f32_to_bf16_bits(v * sf);
        }
        DevBuf<uint8_t> d_raw(total);
        DevBuf<uint16_t> d_scale(1), d_out(total);
        d_raw.upload(raw, stream);
        d_scale.upload(scale, stream);
        launch_ple_fp8_dequant_scale(d_raw.ptr,
                                     reinterpret_cast<const __nv_bfloat16*>(d_scale.ptr),
                                     reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                                     M, W, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_out.download(stream), ref,
                         "ple_fp8_dequant_scale_v8 M=" + std::to_string(M), 0, 0.0f);
    }
    // 16B-aligned (non-32B) v4 fallback and unaligned scalar fallback for ple_fp8_dequant_scale.
    {
        const int M = 4, W = 256;
        const size_t total = static_cast<size_t>(M) * W;
        std::vector<uint8_t> raw(total + 16, 0);
        for (size_t i = 0; i < total; ++i) {
            uint8_t b = static_cast<uint8_t>(i & 0xFFu);
            if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;
            raw[i + 16] = b;
        }
        const std::vector<uint16_t> scale = {f32_to_bf16_bits(0.375f)};
        std::vector<uint16_t> ref(total);
        const float sf = bf16_bits_to_f32(scale[0]);
        for (size_t i = 0; i < total; ++i) {
            ref[i] = f32_to_bf16_bits(round_bf16_f32(fp8_e4m3fn_to_f32(raw[i + 16])) * sf);
        }
        DevBuf<uint8_t> d_raw(raw.size());
        DevBuf<uint16_t> d_scale(1), d_out(total + 8);
        d_raw.upload(raw, stream);
        d_scale.upload(scale, stream);
        // out offset by 8 BF16 (16B-aligned, non-32B) -> v4 fallback
        launch_ple_fp8_dequant_scale(d_raw.ptr + 16,
                                     reinterpret_cast<const __nv_bfloat16*>(d_scale.ptr),
                                     reinterpret_cast<__nv_bfloat16*>(d_out.ptr + 8),
                                     M, W, stream);
        CUDA_OK(cudaGetLastError());
        auto got_p = d_out.download(stream);
        std::vector<uint16_t> got_v4(got_p.begin() + 8, got_p.end());
        check_bf16_match(got_v4, ref, "ple_fp8_dequant_scale_v4_fallback", 0, 0.0f);

        // Odd width (W=255) -> scalar fallback
        const size_t odd_total = static_cast<size_t>(M) * 255;
        std::vector<uint16_t> ref_odd(ref.begin(), ref.begin() + odd_total);
        DevBuf<uint16_t> d_out_odd(odd_total);
        launch_ple_fp8_dequant_scale(d_raw.ptr + 16,
                                     reinterpret_cast<const __nv_bfloat16*>(d_scale.ptr),
                                     reinterpret_cast<__nv_bfloat16*>(d_out_odd.ptr),
                                     M, 255, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_out_odd.download(stream), ref_odd,
                         "ple_fp8_dequant_scale_scalar_fallback", 0, 0.0f);
    }
    std::cout << "[PASS] gpu_ple_fp8_dequant_scale (bit-exact v8+v4+scalar across all finite E4M3FN bytes)\n";
}

void test_ple_gate_and_conv_gpu(cudaStream_t stream) {
    std::mt19937 rng(202621);
    std::normal_distribution<float> dist(0.0f, 0.6f);
    auto gen = [&](size_t n, float shift = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    // 1. launch_ple_gate: v8 (32B-aligned, M=1,2,4,6,8,16,32,192 < 13 MiB) + v4 16B fallback + 20x graph.
    {
        const int H = kPleValueDim;  // 2048
        const int S = kHcCount;      // 4
        const int D = kPleChannels;  // 8192
        const int KV = D + H;        // 10240 (matches engine.cu)
        const auto nk = gen(D);
        const auto nq = gen(D);
        const auto nc = gen(D);
        DevBuf<uint16_t> d_nk(D), d_nq(D), d_nc(D);
        d_nk.upload(nk, stream);
        d_nq.upload(nq, stream);
        d_nc.upload(nc, stream);

        for (int M : {1, 2, 4, 6, 8, 16, 32, 192}) {
            const auto kv = gen(static_cast<size_t>(M) * KV);
            const auto hid = gen(static_cast<size_t>(M) * D);
            // Compact key/value for CPU reference.
            std::vector<uint16_t> key_c(static_cast<size_t>(M) * D);
            std::vector<uint16_t> val_c(static_cast<size_t>(M) * H);
            for (int t = 0; t < M; ++t) {
                std::copy_n(kv.data() + static_cast<size_t>(t) * KV, D,
                            key_c.data() + static_cast<size_t>(t) * D);
                std::copy_n(kv.data() + static_cast<size_t>(t) * KV + D, H,
                            val_c.data() + static_cast<size_t>(t) * H);
            }
            std::vector<uint16_t> ref_gated(static_cast<size_t>(M) * D);
            std::vector<uint16_t> ref_normed(static_cast<size_t>(M) * D);
            ple_gate_cpu(key_c, val_c, hid, nk, nq, nc, ref_gated, ref_normed, M, H, S, kRmsNormEps);

            DevBuf<uint16_t> d_kv(kv.size()), d_hid(hid.size()),
                d_gated(ref_gated.size()), d_normed(ref_normed.size());
            d_kv.upload(kv, stream);
            d_hid.upload(hid, stream);

            launch_ple_gate(reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr + D),
                            reinterpret_cast<const __nv_bfloat16*>(d_hid.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_nk.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_nq.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_nc.ptr),
                            reinterpret_cast<__nv_bfloat16*>(d_gated.ptr),
                            reinterpret_cast<__nv_bfloat16*>(d_normed.ptr),
                            M, KV, KV, H, S, kRmsNormEps, stream);
            CUDA_OK(cudaGetLastError());

            const std::string tag = "ple_gate_v8 M=" + std::to_string(M);
            check_bf16_match(d_gated.download(stream), ref_gated, tag + " gated", 2, 2e-3f);
            check_bf16_match(d_normed.download(stream), ref_normed, tag + " normed", 2, 2e-3f);
        }

        // 16B-aligned (non-32B) v4 fallback check for ple_gate (offset by 8 BF16).
        {
            const int M = 4;
            constexpr size_t kOff = 8;
            const auto key = gen(static_cast<size_t>(M) * D);
            const auto val = gen(static_cast<size_t>(M) * H);
            const auto hid = gen(static_cast<size_t>(M) * D);
            std::vector<uint16_t> ref_g(static_cast<size_t>(M) * D), ref_n(static_cast<size_t>(M) * D);
            ple_gate_cpu(key, val, hid, nk, nq, nc, ref_g, ref_n, M, H, S, kRmsNormEps);

            std::vector<uint16_t> key_p(key.size() + kOff, 0);
            std::copy(key.begin(), key.end(), key_p.begin() + kOff);
            DevBuf<uint16_t> d_key(key_p.size()), d_val(val.size()), d_hid(hid.size()),
                d_g(ref_g.size() + kOff), d_n(ref_n.size() + kOff);
            d_key.upload(key_p, stream);
            d_val.upload(val, stream);
            d_hid.upload(hid, stream);

            launch_ple_gate(reinterpret_cast<const __nv_bfloat16*>(d_key.ptr + kOff),
                            reinterpret_cast<const __nv_bfloat16*>(d_val.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_hid.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_nk.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_nq.ptr),
                            reinterpret_cast<const __nv_bfloat16*>(d_nc.ptr),
                            reinterpret_cast<__nv_bfloat16*>(d_g.ptr + kOff),
                            reinterpret_cast<__nv_bfloat16*>(d_n.ptr + kOff),
                            M, D, H, H, S, kRmsNormEps, stream);
            CUDA_OK(cudaGetLastError());
            auto gp = d_g.download(stream), np = d_n.download(stream);
            check_bf16_match(std::vector<uint16_t>(gp.begin() + kOff, gp.end()), ref_g,
                             "ple_gate_v4_fallback gated", 2, 2e-3f);
            check_bf16_match(std::vector<uint16_t>(np.begin() + kOff, np.end()), ref_n,
                             "ple_gate_v4_fallback normed", 2, 2e-3f);
        }

        // 20x alternating overwrite CUDA Graph check for ple_gate (M=8).
        {
            const int M = 8;
            const auto kv_a = gen(static_cast<size_t>(M) * KV, +0.8f);
            const auto kv_b = gen(static_cast<size_t>(M) * KV, -0.8f);
            const auto hid_a = gen(static_cast<size_t>(M) * D, -0.5f);
            const auto hid_b = gen(static_cast<size_t>(M) * D, +0.5f);
            DevBuf<uint16_t> d_kv(kv_a.size()), d_hid(hid_a.size()),
                d_g(static_cast<size_t>(M) * D), d_n(static_cast<size_t>(M) * D);
            auto launch = [&]() {
                launch_ple_gate(reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr + D),
                                reinterpret_cast<const __nv_bfloat16*>(d_hid.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_nk.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_nq.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_nc.ptr),
                                reinterpret_cast<__nv_bfloat16*>(d_g.ptr),
                                reinterpret_cast<__nv_bfloat16*>(d_n.ptr),
                                M, KV, KV, H, S, kRmsNormEps, stream);
            };
            d_kv.upload(kv_a, stream); d_hid.upload(hid_a, stream); launch();
            const auto ref_ga = d_g.download(stream), ref_na = d_n.download(stream);
            d_kv.upload(kv_b, stream); d_hid.upload(hid_b, stream); launch();
            const auto ref_gb = d_g.download(stream), ref_nb = d_n.download(stream);
            expect(ref_na != ref_nb, "ple_gate graph: patterns must differ");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch();
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            int bad = 0;
            for (int iter = 0; iter < 20; ++iter) {
                const bool is_a = (iter & 1) == 0;
                d_kv.upload(is_a ? kv_a : kv_b, stream);
                d_hid.upload(is_a ? hid_a : hid_b, stream);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                if (d_g.download(stream) != (is_a ? ref_ga : ref_gb) ||
                    d_n.download(stream) != (is_a ? ref_na : ref_nb)) {
                    ++bad;
                }
            }
            expect(bad == 0, "ple_gate 20x overwrite graph mismatches=" + std::to_string(bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
        std::cout << "[PASS] gpu_ple_gate (M=1,2,4,6,8,16,32,192 v8 + v4 16B fallback + 20x graph)\n";
    }

    // 2. launch_ple_dilated_conv_decode: v4 (B=1,2,4,6,8,16,32), v8 (B=36, ~6.8 MiB),
    //    has_init=false/true/null, null_state_id, outer_residual=null/non-null,
    //    multi-step verify-snap chain + 20x CUDA Graph determinism.
    {
        const int C = kPleChannels;    // 8192
        const int K = kPleKernelSize;  // 4
        const int D = kPleDilation;    // 3
        const int SL = kPleHistoryLen; // 9
        const auto w = gen(static_cast<size_t>(C) * K);
        DevBuf<uint16_t> d_w(w.size());
        d_w.upload(w, stream);

        for (int B : {1, 4, 8, 32, 36}) {
            for (bool has_outer : {true, false}) {
                const int num_slots = B + 2;
                const auto x = gen(static_cast<size_t>(B) * C);
                auto st_ref = gen(static_cast<size_t>(num_slots) * SL * C);
                const auto st_init = st_ref;
                auto g_ref = gen(static_cast<size_t>(B) * C);
                const auto g_init = g_ref;
                const auto o = has_outer ? gen(static_cast<size_t>(B) * C) : std::vector<uint16_t>{};

                std::vector<int32_t> sids(B);
                std::vector<uint8_t> hi(B);
                for (int r = 0; r < B; ++r) {
                    sids[r] = (B >= 4 && r == B - 1) ? -1 : (B - 1 - r + 1);
                    hi[r] = static_cast<uint8_t>((r % 3) != 0 ? 1 : 0);
                }

                // CPU reference per request.
                for (int r = 0; r < B; ++r) {
                    if (sids[r] == -1) {
                        std::fill_n(g_ref.data() + static_cast<size_t>(r) * C, C, uint16_t{0});
                        continue;
                    }
                    std::span<const uint16_t> x_s(x.data() + static_cast<size_t>(r) * C, C);
                    std::span<uint16_t> st_s(st_ref.data() + static_cast<size_t>(sids[r]) * SL * C,
                                             static_cast<size_t>(SL) * C);
                    std::span<uint16_t> g_s(g_ref.data() + static_cast<size_t>(r) * C, C);
                    std::span<const uint16_t> o_s = has_outer
                        ? std::span<const uint16_t>(o.data() + static_cast<size_t>(r) * C, C)
                        : std::span<const uint16_t>{};
                    ple_dilated_conv_cpu(x_s, w, st_s, g_s, o_s, 1, hi[r] != 0, C, K, D);
                }

                DevBuf<uint16_t> d_x(x.size()), d_st(st_init.size()),
                    d_g(g_init.size()), d_o(o.size());
                DevBuf<int32_t> d_sid(B);
                DevBuf<uint8_t> d_hi(B);
                d_x.upload(x, stream);
                d_st.upload(st_init, stream);
                d_g.upload(g_init, stream);
                if (has_outer) d_o.upload(o, stream);
                d_sid.upload(sids, stream);
                d_hi.upload(hi, stream);

                launch_ple_dilated_conv_decode(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_st.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_g.ptr),
                    has_outer ? reinterpret_cast<const __nv_bfloat16*>(d_o.ptr) : nullptr,
                    d_sid.ptr, d_hi.ptr, B,
                    static_cast<int64_t>(SL) * C, C, 1, C, K, D, -1, stream);
                CUDA_OK(cudaGetLastError());

                const std::string tag = "ple_conv_decode B=" + std::to_string(B) +
                                        " outer=" + std::to_string(has_outer);
                check_bf16_match(d_g.download(stream), g_ref, tag + " out", 1, 1e-3f);
                expect(d_st.download(stream) == st_ref, tag + " state must be bit-exact");
            }
        }

        // 4-step verify-snapshot chaining + 20x CUDA Graph determinism (B=4, < 4 MiB).
        {
            const int B = 4, kSteps = 4;
            const auto x_all = gen(static_cast<size_t>(kSteps) * B * C);
            const auto g_init = gen(static_cast<size_t>(kSteps) * B * C);
            const auto o_all = gen(static_cast<size_t>(kSteps) * B * C);
            const auto st0 = gen(static_cast<size_t>(B) * SL * C);
            std::vector<int32_t> sids = {0, 1, 2, 3};
            std::vector<uint8_t> hi = {1, 0, 1, 1};

            // CPU multi-step reference.
            auto st_ref = st0;
            auto g_ref = g_init;
            for (int t = 0; t < kSteps; ++t) {
                for (int r = 0; r < B; ++r) {
                    const size_t off = (static_cast<size_t>(t) * B + r) * C;
                    ple_dilated_conv_cpu(
                        std::span<const uint16_t>(x_all.data() + off, C),
                        w,
                        std::span<uint16_t>(st_ref.data() + static_cast<size_t>(r) * SL * C, SL * C),
                        std::span<uint16_t>(g_ref.data() + off, C),
                        std::span<const uint16_t>(o_all.data() + off, C),
                        1, (t == 0) ? (hi[r] != 0) : true, C, K, D);
                }
            }

            DevBuf<uint16_t> d_x(x_all.size()), d_g(g_init.size()),
                d_o(o_all.size()), d_st(st0.size());
            DevBuf<int32_t> d_sid(B);
            DevBuf<uint8_t> d_hi(B);
            d_x.upload(x_all, stream);
            d_o.upload(o_all, stream);
            d_sid.upload(sids, stream);
            d_hi.upload(hi, stream);

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int t = 0; t < kSteps; ++t) {
                const size_t off = static_cast<size_t>(t) * B * C;
                launch_ple_dilated_conv_decode(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + off),
                    reinterpret_cast<__nv_bfloat16*>(d_st.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_g.ptr + off),
                    reinterpret_cast<const __nv_bfloat16*>(d_o.ptr + off),
                    d_sid.ptr, (t == 0) ? d_hi.ptr : nullptr, B,
                    static_cast<int64_t>(SL) * C, C, 1, C, K, D, -1, stream);
            }
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<uint16_t> first_g, first_st;
            int det_bad = 0;
            for (int iter = 0; iter < 20; ++iter) {
                d_st.upload(st0, stream);
                d_g.upload(g_init, stream);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                const auto got_g = d_g.download(stream);
                const auto got_st = d_st.download(stream);
                if (iter == 0) {
                    first_g = got_g;
                    first_st = got_st;
                    check_bf16_match(got_g, g_ref, "ple_conv_decode_4step_graph out", 1, 1e-3f);
                    expect(got_st == st_ref, "ple_conv_decode_4step_graph state must be bit-exact");
                } else if (got_g != first_g || got_st != first_st) {
                    ++det_bad;
                }
            }
            expect(det_bad == 0, "ple_conv_decode_4step_graph determinism mismatches=" + std::to_string(det_bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
        std::cout << "[PASS] gpu_ple_dilated_conv_decode (B=1,4,8,32 v4 + B=36 v8 + 4-step verify graph)\n";
    }

    // 3. launch_ple_dilated_conv_prefill (fwd + writeback):
    //    - T_TILE=3 (M<=96), T_TILE=6 (M<=300), T_TILE=12 (M=320 / kHasOuter=false),
    //      T_TILE=48 (M=1040, C=512 -> 3.2 MiB < 16 MiB!) + wb_v8 (num_reqs=10)
    //    - Multi-request with empty req, short reqs (1,4,9), null_state_id, mixed has_init,
    //      padding tokens (total_tokens > qsl[num_reqs]), 16B v4 fallback, and 20x graph determinism.
    {
        const int K = kPleKernelSize;  // 4
        const int D = kPleDilation;    // 3
        const int SL = kPleHistoryLen; // 9

        auto run_prefill_case = [&](const std::string& tag,
                                    int C,
                                    const std::vector<int>& req_lens,
                                    int pad_tokens,
                                    bool has_outer,
                                    size_t ptr_elem_off) {
            const int R = static_cast<int>(req_lens.size());
            std::vector<int32_t> qsl(R + 1, 0);
            for (int r = 0; r < R; ++r) qsl[r + 1] = qsl[r] + req_lens[r];
            const int real_tokens = qsl[R];
            const int total_tokens = real_tokens + pad_tokens;

            const auto w = gen(static_cast<size_t>(C) * K);
            const auto x = gen(static_cast<size_t>(total_tokens) * C);
            const auto g_init = gen(static_cast<size_t>(total_tokens) * C);
            const auto o = has_outer ? gen(static_cast<size_t>(total_tokens) * C)
                                     : std::vector<uint16_t>{};
            const int num_slots = R + 1;
            const auto st_init = gen(static_cast<size_t>(num_slots) * SL * C);

            std::vector<int32_t> sids(R);
            std::vector<uint8_t> hi(R);
            for (int r = 0; r < R; ++r) {
                sids[r] = (R >= 4 && r == R - 2) ? -1 : r;
                hi[r] = static_cast<uint8_t>((r & 1) == 0 ? 1 : 0);
            }

            auto st_ref = st_init;
            auto g_ref = g_init;
            for (int r = 0; r < R; ++r) {
                const int q0 = qsl[r], qlen = qsl[r + 1] - q0;
                if (qlen <= 0) continue;
                if (sids[r] == -1) {
                    std::fill_n(g_ref.data() + static_cast<size_t>(q0) * C,
                                static_cast<size_t>(qlen) * C, uint16_t{0});
                    continue;
                }
                ple_dilated_conv_cpu(
                    std::span<const uint16_t>(x.data() + static_cast<size_t>(q0) * C,
                                              static_cast<size_t>(qlen) * C),
                    w,
                    std::span<uint16_t>(st_ref.data() + static_cast<size_t>(sids[r]) * SL * C,
                                        static_cast<size_t>(SL) * C),
                    std::span<uint16_t>(g_ref.data() + static_cast<size_t>(q0) * C,
                                        static_cast<size_t>(qlen) * C),
                    has_outer ? std::span<const uint16_t>(o.data() + static_cast<size_t>(q0) * C,
                                                          static_cast<size_t>(qlen) * C)
                              : std::span<const uint16_t>{},
                    qlen, hi[r] != 0, C, K, D);
            }

            std::vector<uint16_t> x_p(x.size() + ptr_elem_off, 0);
            std::vector<uint16_t> g_p(g_init.size() + ptr_elem_off, 0);
            std::copy(x.begin(), x.end(), x_p.begin() + ptr_elem_off);
            std::copy(g_init.begin(), g_init.end(), g_p.begin() + ptr_elem_off);

            DevBuf<uint16_t> d_w(w.size()), d_x(x_p.size()), d_g(g_p.size()),
                d_o(o.size()), d_st(st_init.size());
            DevBuf<int32_t> d_sid(R), d_qsl(R + 1);
            DevBuf<uint8_t> d_hi(R);
            d_w.upload(w, stream);
            d_x.upload(x_p, stream);
            d_g.upload(g_p, stream);
            if (has_outer) d_o.upload(o, stream);
            d_st.upload(st_init, stream);
            d_sid.upload(sids, stream);
            d_qsl.upload(qsl, stream);
            d_hi.upload(hi, stream);

            launch_ple_dilated_conv_prefill(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + ptr_elem_off),
                reinterpret_cast<__nv_bfloat16*>(d_st.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_g.ptr + ptr_elem_off),
                has_outer ? reinterpret_cast<const __nv_bfloat16*>(d_o.ptr) : nullptr,
                d_sid.ptr, d_qsl.ptr, d_hi.ptr,
                total_tokens, R, static_cast<int64_t>(SL) * C, C, 1, C, K, D, -1, stream);
            CUDA_OK(cudaGetLastError());

            auto gp_got = d_g.download(stream);
            std::vector<uint16_t> g_got(gp_got.begin() + ptr_elem_off, gp_got.end());
            check_bf16_match(g_got, g_ref, tag + " out", 1, 1e-3f);
            expect(d_st.download(stream) == st_ref, tag + " state must be bit-exact");
        };

        // C=8192 cases (< 13 MiB VRAM each):
        run_prefill_case("prefill_T3_R1_M1", 8192, {1}, 0, true, 0);
        run_prefill_case("prefill_T3_R1_M9", 8192, {9}, 0, true, 0);
        run_prefill_case("prefill_T3_R5_mixed", 8192, {0, 1, 4, 15, 20}, 8, true, 0);
        run_prefill_case("prefill_T6_R1_M256", 8192, {256}, 0, true, 0);
        run_prefill_case("prefill_T6_R5_M240_pad16", 8192, {7, 0, 63, 19, 151}, 16, true, 0);
        run_prefill_case("prefill_T12_no_outer_M200", 8192, {9, 191}, 0, false, 0);
        // 16B-aligned (non-32B) v4 fallback (ptr_elem_off=8 BF16 = 16B):
        run_prefill_case("prefill_v4_16B_fallback", 8192, {5, 37, 0, 88}, 4, true, 8);
        // C=512 (32B-aligned) to cover T_TILE=12 (M=400), T_TILE=48 (M=1040), and wb_v8 (R=10) in ~3 MiB VRAM!
        run_prefill_case("prefill_T12_C512_M400", 512, {13, 187, 0, 200}, 5, true, 0);
        run_prefill_case("prefill_T48_wbv8_C512_M1040_R10", 512,
                         {1, 4, 9, 0, 47, 48, 49, 130, 250, 502}, 11, true, 0);

        // 20x alternating overwrite CUDA Graph determinism check for prefill (R=4, M=128, C=8192 -> 7.0 MiB).
        {
            const int C = 8192, M = 128, R = 4;
            const std::vector<int32_t> qsl = {0, 11, 45, 45, 128};
            const std::vector<int32_t> sids = {0, 1, 2, 3};
            const std::vector<uint8_t> hi = {1, 0, 1, 1};
            const auto w = gen(static_cast<size_t>(C) * K);
            const auto xa = gen(static_cast<size_t>(M) * C, +0.4f);
            const auto xb = gen(static_cast<size_t>(M) * C, -0.4f);
            const auto ga = gen(static_cast<size_t>(M) * C, -0.3f);
            const auto gb = gen(static_cast<size_t>(M) * C, +0.3f);
            const auto oa = gen(static_cast<size_t>(M) * C, +0.2f);
            const auto ob = gen(static_cast<size_t>(M) * C, -0.2f);
            const auto sta = gen(static_cast<size_t>(R) * SL * C, +0.1f);
            const auto stb = gen(static_cast<size_t>(R) * SL * C, -0.1f);

            DevBuf<uint16_t> d_w(w.size()), d_x(xa.size()), d_g(ga.size()),
                d_o(oa.size()), d_st(sta.size());
            DevBuf<int32_t> d_sid(R), d_qsl(R + 1);
            DevBuf<uint8_t> d_hi(R);
            d_w.upload(w, stream);
            d_sid.upload(sids, stream);
            d_qsl.upload(qsl, stream);
            d_hi.upload(hi, stream);

            auto launch = [&]() {
                launch_ple_dilated_conv_prefill(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_st.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_g.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_o.ptr),
                    d_sid.ptr, d_qsl.ptr, d_hi.ptr,
                    M, R, static_cast<int64_t>(SL) * C, C, 1, C, K, D, -1, stream);
            };
            auto upload_pat = [&](bool is_a) {
                d_x.upload(is_a ? xa : xb, stream);
                d_g.upload(is_a ? ga : gb, stream);
                d_o.upload(is_a ? oa : ob, stream);
                d_st.upload(is_a ? sta : stb, stream);
            };

            upload_pat(true); launch();
            const auto ref_ga = d_g.download(stream), ref_sta = d_st.download(stream);
            upload_pat(false); launch();
            const auto ref_gb = d_g.download(stream), ref_stb = d_st.download(stream);
            expect(ref_ga != ref_gb && ref_sta != ref_stb, "ple_prefill graph: patterns must differ");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch();
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            int bad = 0;
            for (int iter = 0; iter < 20; ++iter) {
                const bool is_a = (iter & 1) == 0;
                upload_pat(is_a);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                if (d_g.download(stream) != (is_a ? ref_ga : ref_gb) ||
                    d_st.download(stream) != (is_a ? ref_sta : ref_stb)) {
                    ++bad;
                }
            }
            expect(bad == 0, "ple_prefill 20x overwrite graph mismatches=" + std::to_string(bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
        std::cout << "[PASS] gpu_ple_dilated_conv_prefill (T3/T6/T12/T48 v8 + wb_v4/v8 + v4 16B fallback + 20x graph)\n";
    }
}

void test_hc_overwrite_coherence_and_sigmoid_edges_gpu(cudaStream_t stream) {
    const int H = kHcHiddenSize;  // 2048
    const int S = kHcCount;       // 4
    const int D = kHcDim;         // 8192

    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.9f);
    auto gen = [&](size_t n, float shift) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    // 1. 20x alternating overwrite CUDA Graph check for all tiers:
    //    M=1,4,6,32 (1stream + gate_mix vec2 s16/s8), M=72 (2stream_v8 + gate_mix vec2 s8),
    //    M=260 (4stream_v8 + gate_mix_v8, out_res aliased ~10.3 MiB < 16 MiB),
    //    M=512 (4stream_v8 + gate_mix_v8, in-place out_res=out_norm=d_res ~14.0 MiB < 16 MiB).
    for (int Mc : {1, 4, 6, 32, 72, 260, 512}) {
        const bool alias_res = (Mc > 72);
        const bool alias_norm = (Mc > 260);
        for (bool weight_shared : {false, true}) {
            const auto res_a = gen(static_cast<size_t>(Mc) * D, +1.0f);
            const auto res_b = gen(static_cast<size_t>(Mc) * D, -1.0f);
            const auto routed_a = gen(static_cast<size_t>(Mc) * H, +0.5f);
            const auto routed_b = gen(static_cast<size_t>(Mc) * H, -0.5f);
            const auto shared_a = gen(static_cast<size_t>(Mc) * H, -0.7f);
            const auto shared_b = gen(static_cast<size_t>(Mc) * H, +0.7f);
            const auto sgate_a = gen(static_cast<size_t>(Mc), +2.0f);
            const auto sgate_b = gen(static_cast<size_t>(Mc), -2.0f);
            const auto inj_a = gen(static_cast<size_t>(Mc) * S, +3.0f);
            const auto inj_b = gen(static_cast<size_t>(Mc) * S, -3.0f);
            const auto w = gen(weight_shared ? H : D, 0.0f);

            DevBuf<uint16_t> d_res(res_a.size()), d_routed(routed_a.size()),
                d_shared(shared_a.size()), d_sgate(sgate_a.size()), d_inj(inj_a.size()),
                d_w(w.size()), d_out_res(alias_res ? 0 : res_a.size()),
                d_out_norm(alias_norm ? 0 : res_a.size()),
                d_mix_out(routed_a.size());
            uint16_t* out_res_ptr = alias_res ? d_res.ptr : d_out_res.ptr;
            uint16_t* out_norm_ptr = alias_norm ? d_res.ptr : d_out_norm.ptr;
            d_w.upload(w, stream);

            auto launch_pair = [&]() {
                launch_hc_combine_norm(
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_shared.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                    reinterpret_cast<__nv_bfloat16*>(out_res_ptr),
                    reinterpret_cast<__nv_bfloat16*>(out_norm_ptr),
                    Mc, D, H, H, S, D, D, H, S, weight_shared, kRmsNormEps, stream);
                launch_hc_gate_mix(
                    reinterpret_cast<const __nv_bfloat16*>(out_res_ptr),
                    reinterpret_cast<const __nv_bfloat16*>(out_norm_ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_mix_out.ptr),
                    Mc, D, D, H, H, S, stream);
            };

            auto upload_pat = [&](bool is_a) {
                d_res.upload(is_a ? res_a : res_b, stream);
                d_routed.upload(is_a ? routed_a : routed_b, stream);
                d_shared.upload(is_a ? shared_a : shared_b, stream);
                d_sgate.upload(is_a ? sgate_a : sgate_b, stream);
                d_inj.upload(is_a ? inj_a : inj_b, stream);
            };

            upload_pat(true);
            launch_pair();
            const auto ref_res_a = alias_res ? d_res.download(stream) : d_out_res.download(stream);
            const auto ref_norm_a = alias_norm ? ref_res_a : d_out_norm.download(stream);
            const auto ref_mix_a = d_mix_out.download(stream);

            upload_pat(false);
            launch_pair();
            const auto ref_res_b = alias_res ? d_res.download(stream) : d_out_res.download(stream);
            const auto ref_norm_b = alias_norm ? ref_res_b : d_out_norm.download(stream);
            const auto ref_mix_b = d_mix_out.download(stream);
            expect(ref_mix_a != ref_mix_b, "hc overwrite graph: patterns must differ");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch_pair();
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            int bad = 0;
            for (int iter = 0; iter < 20; ++iter) {
                const bool is_a = (iter & 1) == 0;
                upload_pat(is_a);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                const auto got_res = alias_res ? d_res.download(stream) : d_out_res.download(stream);
                const auto got_norm = alias_norm ? got_res : d_out_norm.download(stream);
                if (got_res != (is_a ? ref_res_a : ref_res_b) ||
                    got_norm != (is_a ? ref_norm_a : ref_norm_b) ||
                    d_mix_out.download(stream) != (is_a ? ref_mix_a : ref_mix_b)) {
                    ++bad;
                }
            }
            expect(bad == 0,
                   "hc overwrite graph M=" + std::to_string(Mc) +
                       " ws=" + std::to_string(weight_shared) +
                       ": expected 0 mismatches across 20 alternating overwrites, got " +
                       std::to_string(bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }

    // 2. Branchless sigmoid edge values (0, -0, +-1, +-20, +-100, +-inf) in hc_gate_mix:
    //    M=8 (vec2 dev_sigmoid) and M=260 (vec8 prefill tanh.approx.f32 dev_sigmoid_fast, ~9.1 MiB < 16 MiB).
    const std::vector<float> edges = {0.0f, -0.0f, 1.0f, -1.0f, 20.0f, -20.0f, 100.0f, -100.0f,
                                      INFINITY, -INFINITY};
    for (int Me : {8, 260}) {
        std::vector<uint16_t> x_edge(static_cast<size_t>(Me) * D, f32_to_bf16_bits(2.0f));
        std::vector<uint16_t> g_edge(static_cast<size_t>(Me) * D);
        for (size_t i = 0; i < g_edge.size(); ++i) {
            g_edge[i] = f32_to_bf16_bits(edges[i % edges.size()]);
        }
        std::vector<uint16_t> ref_edge(static_cast<size_t>(Me) * H);
        hc_gate_mix_cpu(x_edge, g_edge, ref_edge, Me, H, S);
        DevBuf<uint16_t> dx(x_edge.size()), dg(g_edge.size()), dy(ref_edge.size());
        dx.upload(x_edge, stream);
        dg.upload(g_edge, stream);
        launch_hc_gate_mix(reinterpret_cast<const __nv_bfloat16*>(dx.ptr),
                           reinterpret_cast<const __nv_bfloat16*>(dg.ptr),
                           reinterpret_cast<__nv_bfloat16*>(dy.ptr),
                           Me, D, D, H, H, S, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(dy.download(stream), ref_edge,
                         "hc_gate_mix sigmoid edges M=" + std::to_string(Me), 1, 1e-3f);
    }
    // 3. Also cover unaligned injection pointer fallback (2-byte offset -> 2stream) at M=260 (<12 MiB).
    {
        const int M = 260;
        const int stride_inj = S;
        const auto res = gen(static_cast<size_t>(M) * D, 0.2f);
        const auto routed = gen(static_cast<size_t>(M) * H, -0.3f);
        const auto inj_compact = gen(static_cast<size_t>(M) * S, 1.0f);
        std::vector<uint16_t> inj_pad(inj_compact.size() + 1, 0);
        std::copy(inj_compact.begin(), inj_compact.end(), inj_pad.begin() + 1);
        const auto w = gen(D, 0.0f);
        std::vector<uint16_t> ref_res(static_cast<size_t>(M) * D);
        std::vector<uint16_t> ref_norm(static_cast<size_t>(M) * D);
        hc_combine_norm_cpu(res, routed, {}, {}, inj_compact, w, ref_res, ref_norm, M, H, S, kRmsNormEps);
        DevBuf<uint16_t> d_res(res.size()), d_routed(routed.size()), d_inj(inj_pad.size()),
            d_w(w.size()), d_norm(ref_norm.size());
        d_res.upload(res, stream);
        d_routed.upload(routed, stream);
        d_inj.upload(inj_pad, stream);
        d_w.upload(w, stream);
        launch_hc_combine_norm(
            reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
            nullptr, nullptr,
            reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + 1), // deliberately 2B-aligned
            reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_res.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_norm.ptr),
            M, D, H, 0, stride_inj, D, D, H, S, false, kRmsNormEps, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_res.download(stream), ref_res, "hc_combine_norm unaligned inj M=260 res", 1, 1e-3f);
        check_bf16_match(d_norm.download(stream), ref_norm, "hc_combine_norm unaligned inj M=260 norm", 2, 1e-3f);
    }
    std::cout << "[PASS] gpu_hc_overwrite_coherence_and_sigmoid_edges (20x graph + M=8,260 +-inf edges + unaligned inj)\n";
}

void test_hc_silu_up_gate_mix_fused_gpu(cudaStream_t stream) {
    const int H = kHcHiddenSize;  // 2048
    const int S = kHcCount;       // 4
    const int D = kHcDim;         // 8192
    const int R = kHcLowRank;     // 256

    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "[FAIL] cublasCreate/SetStream failed\n";
        ++g_failures;
        return;
    }

    std::mt19937 rng(20261224);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto gen = [&](size_t n, float shift = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    const auto up_w = gen(static_cast<size_t>(D) * R);
    DevBuf<uint16_t> d_up_w(up_w.size());
    d_up_w.upload(up_w, stream);

    constexpr size_t kWsBytes = size_t{4} << 20;
    DevBuf<uint8_t> d_ws(kWsBytes);

    // 1. Exact CPU/pipeline match across M = 1..64 for BOTH stride_packed=272 (attn_hc/mlp_hc)
    //    and stride_packed=256 (final_mixer) against separate GPU pipeline + CPU reference.
    for (int stride_packed : {kHcPackedRows, kHcLowRank}) {
        for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 32, 48, 64}) {
            const auto packed = gen(static_cast<size_t>(M) * stride_packed);
            const auto hc_norm = gen(static_cast<size_t>(M) * D);

            DevBuf<uint16_t> d_packed(packed.size()), d_norm(hc_norm.size()),
                d_low(static_cast<size_t>(M) * R), d_up(static_cast<size_t>(M) * D),
                d_out_sep(static_cast<size_t>(M) * H), d_out_fused(static_cast<size_t>(M) * H);
            d_packed.upload(packed, stream);
            d_norm.upload(hc_norm, stream);

            // Separate GPU pipeline: launch_hc_silu + gemm_bf16 + launch_hc_gate_mix
            launch_hc_silu(reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
                           reinterpret_cast<__nv_bfloat16*>(d_low.ptr),
                           M, stride_packed, R, R, S, stream);
            gemm_bf16(blas,
                      reinterpret_cast<const __nv_bfloat16*>(d_low.ptr),
                      reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
                      reinterpret_cast<__nv_bfloat16*>(d_up.ptr),
                      M, D, R, d_ws.ptr, kWsBytes, stream, kSm120DefaultSms);
            launch_hc_gate_mix(reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
                               reinterpret_cast<const __nv_bfloat16*>(d_up.ptr),
                               reinterpret_cast<__nv_bfloat16*>(d_out_sep.ptr),
                               M, D, D, H, H, S, stream);

            // Fused kernel (exercise overlapped kernel launch [PDL] on M=17,32,48,64 as well as M<=16)
            launch_hc_silu_up_gate_mix_fused_pdl(
                reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_out_fused.ptr),
                M, stride_packed, D, H, H, S, R, stream,
                /*pdl_wait=*/(M == 17 || M == 48), /*pdl_trigger=*/true);
            CUDA_OK(cudaGetLastError());

            const auto got_sep = d_out_sep.download(stream);
            const auto got_fused = d_out_fused.download(stream);
            const std::string tag = "hc_silu_up_gate_mix_fused M=" + std::to_string(M) +
                                    " sp=" + std::to_string(stride_packed);
            check_bf16_match(got_fused, got_sep, tag + " vs_gpu_sep", 1, 1e-3f);

            // Also cross-check against exact CPU reference on representative M values.
            if (M == 1 || M == 2 || M == 4 || M == 8 || M == 12 || M == 16 ||
                M == 17 || M == 32 || M == 48 || M == 64) {
                std::vector<uint16_t> packed_compact(static_cast<size_t>(M) * R);
                for (int r = 0; r < M; ++r) {
                    std::copy_n(packed.data() + static_cast<size_t>(r) * stride_packed,
                                R, packed_compact.data() + static_cast<size_t>(r) * R);
                }
                std::vector<uint16_t> cpu_low(static_cast<size_t>(M) * R);
                std::vector<uint16_t> cpu_up(static_cast<size_t>(M) * D);
                std::vector<uint16_t> cpu_out(static_cast<size_t>(M) * H);
                hc_silu_cpu(packed_compact, cpu_low, M, R, S);
                gemm_bf16_cpu(cpu_low, up_w, cpu_up, M, D, R);
                hc_gate_mix_cpu(hc_norm, cpu_up, cpu_out, M, H, S);
                check_bf16_match(got_fused, cpu_out, tag + " vs_cpu", 1, 1e-3f);
            }
        }
    }

    // 2. Non-contiguous stride_norm/stride_out + 16B-aligned (non-32B) hc_packed fallback
    //    + generic fallback (M=17 and odd stride_packed=260).
    {
        // 2a. Padded stride_norm=8208, stride_out=2064, 16B-aligned (offset +8 BF16) hc_packed, M=6.
        const int M = 6;
        const int sp = 264; // 8-aligned (16B), NOT 16-aligned (32B)
        const int sn = D + 16;
        const int so = H + 16;
        constexpr size_t kOff = 8; // +16 bytes -> 16B-aligned, non-32B
        const auto packed_c = gen(static_cast<size_t>(M) * R);
        const auto norm_c = gen(static_cast<size_t>(M) * D);

        std::vector<uint16_t> packed_pad(static_cast<size_t>(M) * sp + kOff, 0x3F80);
        std::vector<uint16_t> norm_pad(static_cast<size_t>(M) * sn, 0x3F80);
        for (int r = 0; r < M; ++r) {
            std::copy_n(packed_c.data() + static_cast<size_t>(r) * R,
                        R, packed_pad.data() + kOff + static_cast<size_t>(r) * sp);
            std::copy_n(norm_c.data() + static_cast<size_t>(r) * D,
                        D, norm_pad.data() + static_cast<size_t>(r) * sn);
        }
        std::vector<uint16_t> cpu_low(static_cast<size_t>(M) * R);
        std::vector<uint16_t> cpu_up(static_cast<size_t>(M) * D);
        std::vector<uint16_t> cpu_out(static_cast<size_t>(M) * H);
        hc_silu_cpu(packed_c, cpu_low, M, R, S);
        gemm_bf16_cpu(cpu_low, up_w, cpu_up, M, D, R);
        hc_gate_mix_cpu(norm_c, cpu_up, cpu_out, M, H, S);

        DevBuf<uint16_t> d_p(packed_pad.size()), d_n(norm_pad.size()),
            d_o(static_cast<size_t>(M) * so);
        d_p.upload(packed_pad, stream);
        d_n.upload(norm_pad, stream);
        launch_hc_silu_up_gate_mix_fused(
            reinterpret_cast<const __nv_bfloat16*>(d_p.ptr + kOff),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_n.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_o.ptr),
            M, sp, sn, so, H, S, R, stream);
        CUDA_OK(cudaGetLastError());
        const auto got_pad = d_o.download(stream);
        std::vector<uint16_t> got_c(static_cast<size_t>(M) * H);
        for (int r = 0; r < M; ++r) {
            std::copy_n(got_pad.data() + static_cast<size_t>(r) * so,
                        H, got_c.data() + static_cast<size_t>(r) * H);
        }
        check_bf16_match(got_c, cpu_out, "hc_silu_up_gate_mix_fused 16B_strided M=6", 1, 1e-3f);
    }
    {
        // 2b. Generic fallback: M=17, stride_packed=260 (non-8-multiple).
        const int M = 17, sp = 260;
        const auto packed_c = gen(static_cast<size_t>(M) * R);
        const auto norm_c = gen(static_cast<size_t>(M) * D);
        std::vector<uint16_t> packed_pad(static_cast<size_t>(M) * sp, 0x3F80);
        for (int r = 0; r < M; ++r) {
            std::copy_n(packed_c.data() + static_cast<size_t>(r) * R,
                        R, packed_pad.data() + static_cast<size_t>(r) * sp);
        }
        DevBuf<uint16_t> d_p(packed_pad.size()), d_n(norm_c.size()),
            d_low(static_cast<size_t>(M) * R), d_up(static_cast<size_t>(M) * D),
            d_out_sep(static_cast<size_t>(M) * H), d_out_fused(static_cast<size_t>(M) * H);
        d_p.upload(packed_pad, stream);
        d_n.upload(norm_c, stream);

        launch_hc_silu(reinterpret_cast<const __nv_bfloat16*>(d_p.ptr),
                       reinterpret_cast<__nv_bfloat16*>(d_low.ptr),
                       M, sp, R, R, S, stream);
        gemm_bf16(blas,
                  reinterpret_cast<const __nv_bfloat16*>(d_low.ptr),
                  reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
                  reinterpret_cast<__nv_bfloat16*>(d_up.ptr),
                  M, D, R, d_ws.ptr, kWsBytes, stream, kSm120DefaultSms);
        launch_hc_gate_mix(reinterpret_cast<const __nv_bfloat16*>(d_n.ptr),
                           reinterpret_cast<const __nv_bfloat16*>(d_up.ptr),
                           reinterpret_cast<__nv_bfloat16*>(d_out_sep.ptr),
                           M, D, D, H, H, S, stream);

        launch_hc_silu_up_gate_mix_fused(
            reinterpret_cast<const __nv_bfloat16*>(d_p.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_n.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_fused.ptr),
            M, sp, D, H, H, S, R, stream);
        CUDA_OK(cudaGetLastError());
        check_bf16_match(d_out_fused.download(stream), d_out_sep.download(stream),
                         "hc_silu_up_gate_mix_fused generic_fallback M=17", 1, 1e-3f);
    }

    // 3. 20x alternating overwrite CUDA Graph coherence & determinism across M=1,4,8,16,32,64.
    for (int M : {1, 4, 8, 16, 32, 64}) {
        const auto p_a = gen(static_cast<size_t>(M) * kHcPackedRows, +0.6f);
        const auto p_b = gen(static_cast<size_t>(M) * kHcPackedRows, -0.6f);
        const auto n_a = gen(static_cast<size_t>(M) * D, -0.4f);
        const auto n_b = gen(static_cast<size_t>(M) * D, +0.4f);

        DevBuf<uint16_t> d_p(p_a.size()), d_n(n_a.size()), d_o(static_cast<size_t>(M) * H);
        auto launch = [&]() {
            launch_hc_silu_up_gate_mix_fused(
                reinterpret_cast<const __nv_bfloat16*>(d_p.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_n.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_o.ptr),
                M, kHcPackedRows, D, H, H, S, R, stream);
        };
        d_p.upload(p_a, stream); d_n.upload(n_a, stream); launch();
        const auto ref_a = d_o.download(stream);
        d_p.upload(p_b, stream); d_n.upload(n_b, stream); launch();
        const auto ref_b = d_o.download(stream);
        expect(ref_a != ref_b, "fused_up_gate_mix graph: patterns must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_p.upload(is_a ? p_a : p_b, stream);
            d_n.upload(is_a ? n_a : n_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? ref_a : ref_b)) {
                ++bad;
            }
        }
        expect(bad == 0, "fused_up_gate_mix 20x overwrite graph M=" + std::to_string(M) +
                             " mismatches=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    cublasDestroy(blas);
    std::cout << "[PASS] gpu_hc_silu_up_gate_mix_fused (M=1..64 sp=272/256 vs GPU+CPU + strided/16B/generic + 20x graph)\n";
}

void test_hc_silu_up_gate_mix_fused_aux_capture_gpu(cudaStream_t stream) {
    const int H = kHcHiddenSize;  // 2048
    const int S = kHcCount;       // 4
    const int D = kHcDim;         // 8192
    const int R = kHcLowRank;     // 256
    constexpr int kNumSlots = 5;
    constexpr int kAuxStride = kNumSlots * kHcHiddenSize; // 10240
    constexpr uint16_t kSentinel = 0x5A5Au;

    std::mt19937 rng(20261225);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto gen = [&](size_t n, float shift = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    const auto up_w = gen(static_cast<size_t>(D) * R);
    DevBuf<uint16_t> d_up_w(up_w.size());
    d_up_w.upload(up_w, stream);

    auto verify_aux_buffer = [&](const std::vector<uint16_t>& got_out,
                                 const std::vector<uint16_t>& ref_out,
                                 const std::vector<uint16_t>& got_aux,
                                 int M,
                                 int aux_stride,
                                 int col_offset,
                                 int out_stride,
                                 const std::string& tag) {
        expect(got_out == ref_out, tag + ": out must be bit-identical to aux==nullptr run");
        int slice_mm = 0;
        int sentinel_mm = 0;
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < aux_stride; ++c) {
                const uint16_t v = got_aux[static_cast<size_t>(r) * aux_stride + c];
                if (c >= col_offset && c < col_offset + H) {
                    const uint16_t expected =
                        ref_out[static_cast<size_t>(r) * out_stride + (c - col_offset)];
                    if (v != expected) {
                        ++slice_mm;
                    }
                } else {
                    if (v != kSentinel) {
                        ++sentinel_mm;
                    }
                }
            }
        }
        expect(slice_mm == 0,
               tag + ": captured slice mismatches=" + std::to_string(slice_mm));
        expect(sentinel_mm == 0,
               tag + ": sentinel outside slice corrupted=" + std::to_string(sentinel_mm));
    };

    // 1. Fast TC paths across M in {1, 2, 4, 8, 16, 24, 32, 48, 64} and all 5 DFlash aux slots (0..4).
    for (int M : {1, 2, 4, 8, 16, 24, 32, 48, 64}) {
        const auto packed = gen(static_cast<size_t>(M) * kHcPackedRows);
        const auto hc_norm = gen(static_cast<size_t>(M) * D);

        DevBuf<uint16_t> d_packed(packed.size()), d_norm(hc_norm.size()),
            d_out_ref(static_cast<size_t>(M) * H), d_out_aux(static_cast<size_t>(M) * H),
            d_aux(static_cast<size_t>(M) * kAuxStride);
        d_packed.upload(packed, stream);
        d_norm.upload(hc_norm, stream);

        // Baseline run with aux_capture_out == nullptr.
        launch_hc_silu_up_gate_mix_fused_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.ptr),
            M, kHcPackedRows, D, H, H, S, R, stream,
            /*pdl_wait=*/true, /*pdl_trigger=*/true,
            /*aux_capture_out=*/nullptr, /*aux_capture_stride=*/0);
        CUDA_OK(cudaGetLastError());
        const auto ref_out = d_out_ref.download(stream);

        const std::vector<uint16_t> sentinel_buf(static_cast<size_t>(M) * kAuxStride, kSentinel);
        for (int slot = 0; slot < kNumSlots; ++slot) {
            d_aux.upload(sentinel_buf, stream);
            const bool pdl_wait = (slot & 1) != 0;
            const bool pdl_trigger = (slot & 2) == 0;
            launch_hc_silu_up_gate_mix_fused_pdl(
                reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_out_aux.ptr),
                M, kHcPackedRows, D, H, H, S, R, stream,
                pdl_wait, pdl_trigger,
                reinterpret_cast<__nv_bfloat16*>(d_aux.ptr + static_cast<size_t>(slot) * H),
                kAuxStride);
            CUDA_OK(cudaGetLastError());
            const auto got_out = d_out_aux.download(stream);
            const auto got_aux = d_aux.download(stream);
            verify_aux_buffer(got_out, ref_out, got_aux, M, kAuxStride, slot * H, H,
                              "hc_fused_aux_capture M=" + std::to_string(M) +
                                  " slot=" + std::to_string(slot));
        }
    }

    // 2. Default aux_capture_stride <= 0 -> inherits stride_out (tested with padded stride_out = H + 16).
    {
        const int M = 8;
        const int so = H + 16;
        const auto packed = gen(static_cast<size_t>(M) * kHcPackedRows);
        const auto hc_norm = gen(static_cast<size_t>(M) * D);
        const std::vector<uint16_t> sentinel_out(static_cast<size_t>(M) * so, kSentinel);

        DevBuf<uint16_t> d_packed(packed.size()), d_norm(hc_norm.size()),
            d_out_ref(sentinel_out.size()), d_out_aux(sentinel_out.size()),
            d_aux(sentinel_out.size());
        d_packed.upload(packed, stream);
        d_norm.upload(hc_norm, stream);
        d_out_ref.upload(sentinel_out, stream);
        d_out_aux.upload(sentinel_out, stream);
        d_aux.upload(sentinel_out, stream);

        launch_hc_silu_up_gate_mix_fused_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.ptr),
            M, kHcPackedRows, D, so, H, S, R, stream,
            /*pdl_wait=*/false, /*pdl_trigger=*/true);
        launch_hc_silu_up_gate_mix_fused_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_aux.ptr),
            M, kHcPackedRows, D, so, H, S, R, stream,
            /*pdl_wait=*/false, /*pdl_trigger=*/true,
            reinterpret_cast<__nv_bfloat16*>(d_aux.ptr),
            /*aux_capture_stride=*/0);
        CUDA_OK(cudaGetLastError());
        verify_aux_buffer(d_out_aux.download(stream), d_out_ref.download(stream),
                          d_aux.download(stream), M, so, 0, so,
                          "hc_fused_aux_capture default_stride M=8");
    }

    // 3. Generic fallback with aux_capture_out != nullptr:
    //    3a. Non-8-multiple stride_packed=260 at M=17, slot=2, aux_capture_stride=10240.
    //    3b. Odd aux_capture_stride=10241 at M=8, slot=4 (triggers fast_align fallback).
    {
        const int M = 17, sp = 260, slot = 2;
        const auto packed = gen(static_cast<size_t>(M) * sp);
        const auto hc_norm = gen(static_cast<size_t>(M) * D);
        const std::vector<uint16_t> sentinel_buf(static_cast<size_t>(M) * kAuxStride, kSentinel);

        DevBuf<uint16_t> d_packed(packed.size()), d_norm(hc_norm.size()),
            d_out_ref(static_cast<size_t>(M) * H), d_out_aux(static_cast<size_t>(M) * H),
            d_aux(sentinel_buf.size());
        d_packed.upload(packed, stream);
        d_norm.upload(hc_norm, stream);
        d_aux.upload(sentinel_buf, stream);

        launch_hc_silu_up_gate_mix_fused_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.ptr),
            M, sp, D, H, H, S, R, stream, true, true);
        launch_hc_silu_up_gate_mix_fused_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_aux.ptr),
            M, sp, D, H, H, S, R, stream, true, true,
            reinterpret_cast<__nv_bfloat16*>(d_aux.ptr + static_cast<size_t>(slot) * H),
            kAuxStride);
        CUDA_OK(cudaGetLastError());
        verify_aux_buffer(d_out_aux.download(stream), d_out_ref.download(stream),
                          d_aux.download(stream), M, kAuxStride, slot * H, H,
                          "hc_fused_aux_capture generic_sp260 M=17 slot=2");
    }
    {
        const int M = 8, slot = 4, odd_aux_stride = kAuxStride + 1;
        const auto packed = gen(static_cast<size_t>(M) * kHcPackedRows);
        const auto hc_norm = gen(static_cast<size_t>(M) * D);
        const std::vector<uint16_t> sentinel_buf(static_cast<size_t>(M) * odd_aux_stride, kSentinel);

        DevBuf<uint16_t> d_packed(packed.size()), d_norm(hc_norm.size()),
            d_out_ref(static_cast<size_t>(M) * H), d_out_aux(static_cast<size_t>(M) * H),
            d_aux(sentinel_buf.size());
        d_packed.upload(packed, stream);
        d_norm.upload(hc_norm, stream);
        d_aux.upload(sentinel_buf, stream);

        // Compare against generic path reference by using non-fast-align stride_out? No:
        // Compare against aux==nullptr TC run (must match within 1 ULP, and captured slice
        // must be 100% bit-identical to got_out from the same generic launch).
        launch_hc_silu_up_gate_mix_fused_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_ref.ptr),
            M, kHcPackedRows, D, H, H, S, R, stream, true, true);
        launch_hc_silu_up_gate_mix_fused_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_norm.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_out_aux.ptr),
            M, kHcPackedRows, D, H, H, S, R, stream, true, true,
            reinterpret_cast<__nv_bfloat16*>(d_aux.ptr + static_cast<size_t>(slot) * H),
            odd_aux_stride);
        CUDA_OK(cudaGetLastError());
        const auto ref_tc = d_out_ref.download(stream);
        const auto got_out = d_out_aux.download(stream);
        const auto got_aux = d_aux.download(stream);
        check_bf16_match(got_out, ref_tc, "hc_fused_aux_capture odd_stride_generic vs_tc M=8", 1, 1e-3f);
        verify_aux_buffer(got_out, got_out, got_aux, M, odd_aux_stride, slot * H, H,
                          "hc_fused_aux_capture odd_stride_generic M=8 slot=4");
    }

    // 4. 10x alternating overwrite CUDA Graph determinism with aux capture (M=8 and M=48).
    for (int M : {8, 48}) {
        const int slot = 3;
        const auto p_a = gen(static_cast<size_t>(M) * kHcPackedRows, +0.5f);
        const auto p_b = gen(static_cast<size_t>(M) * kHcPackedRows, -0.5f);
        const auto n_a = gen(static_cast<size_t>(M) * D, -0.3f);
        const auto n_b = gen(static_cast<size_t>(M) * D, +0.3f);
        const std::vector<uint16_t> sentinel_buf(static_cast<size_t>(M) * kAuxStride, kSentinel);

        DevBuf<uint16_t> d_p(p_a.size()), d_n(n_a.size()),
            d_o(static_cast<size_t>(M) * H), d_aux(sentinel_buf.size());
        auto launch = [&]() {
            launch_hc_silu_up_gate_mix_fused_pdl(
                reinterpret_cast<const __nv_bfloat16*>(d_p.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_up_w.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_n.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_o.ptr),
                M, kHcPackedRows, D, H, H, S, R, stream,
                /*pdl_wait=*/true, /*pdl_trigger=*/true,
                reinterpret_cast<__nv_bfloat16*>(d_aux.ptr + static_cast<size_t>(slot) * H),
                kAuxStride);
        };
        d_aux.upload(sentinel_buf, stream);
        d_p.upload(p_a, stream); d_n.upload(n_a, stream); launch();
        const auto ref_oa = d_o.download(stream);
        const auto ref_aa = d_aux.download(stream);
        d_aux.upload(sentinel_buf, stream);
        d_p.upload(p_b, stream); d_n.upload(n_b, stream); launch();
        const auto ref_ob = d_o.download(stream);
        const auto ref_ab = d_aux.download(stream);
        expect(ref_oa != ref_ob, "hc_fused_aux_capture graph: patterns must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_p.upload(is_a ? p_a : p_b, stream);
            d_n.upload(is_a ? n_a : n_b, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_o.download(stream) != (is_a ? ref_oa : ref_ob) ||
                d_aux.download(stream) != (is_a ? ref_aa : ref_ab)) {
                ++bad;
            }
        }
        expect(bad == 0, "hc_fused_aux_capture 10x graph M=" + std::to_string(M) +
                             " mismatches=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    std::cout << "[PASS] gpu_hc_silu_up_gate_mix_fused_aux_capture (M=1..64 slots=0..4 + default_stride + generic + 10x graph)\n";
}

void test_lm_head_fused_gpu(cudaStream_t stream) {
    std::mt19937 rng(20261226);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    auto gen = [&](size_t n, float shift = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    // Odd N = 2051 exercises partial-tile tail masking; K = 2048 matches Qwen4 hidden size.
    constexpr int kN = 2051;
    constexpr int kK = 2048;
    auto h_w = gen(static_cast<size_t>(kN) * kK);
    // Inject exact 3-way ties across weight rows {17, 513, 1999} to verify lower-ID tie-breaking.
    std::copy_n(h_w.data() + static_cast<size_t>(17) * kK, kK,
                h_w.data() + static_cast<size_t>(513) * kK);
    std::copy_n(h_w.data() + static_cast<size_t>(17) * kK, kK,
                h_w.data() + static_cast<size_t>(1999) * kK);

    DevBuf<uint16_t> d_w(h_w.size());
    d_w.upload(h_w, stream);

    // 1. launch_lm_head_greedy_argmax_batched at M = 8, 16, 17, 32, 48, 64 (TC + overlapped second kernel [PDL]).
    for (int M : {8, 16, 17, 32, 48, 64}) {
        const auto h_x = gen(static_cast<size_t>(M) * kK);
        std::vector<int32_t> cpu_ids(static_cast<size_t>(M), -1);
        lm_head_greedy_argmax_batched_cpu(h_x, h_w, cpu_ids, M, kN, kK);

        const auto plan = plan_lm_head_argmax(kN, kK, kSm120DefaultSms, M);
        DevBuf<uint16_t> d_x(h_x.size());
        DevBuf<int32_t> d_ids(static_cast<size_t>(M));
        DevBuf<uint8_t> d_ws(plan.total_workspace_bytes);
        d_x.upload(h_x, stream);

        launch_lm_head_greedy_argmax_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
            d_ids.ptr, d_ws.ptr, plan.total_workspace_bytes,
            M, kN, kK, stream, kSm120DefaultSms);
        CUDA_OK(cudaGetLastError());
        const auto got_ids = d_ids.download(stream);
        int mm = 0;
        for (int r = 0; r < M; ++r) {
            if (got_ids[r] != cpu_ids[r]) ++mm;
        }
        expect(mm == 0,
               "lm_head_greedy_argmax_batched M=" + std::to_string(M) +
                   " mismatches=" + std::to_string(mm));
    }

    // 2. Unaligned K=24 v4 fallback for launch_lm_head_greedy_argmax_batched at M=32.
    {
        constexpr int M = 32, kSmallN = 129, kOddK = 24;
        const auto h_xs = gen(static_cast<size_t>(M) * kOddK);
        const auto h_ws = gen(static_cast<size_t>(kSmallN) * kOddK);
        std::vector<int32_t> cpu_ids(M, -1);
        lm_head_greedy_argmax_batched_cpu(h_xs, h_ws, cpu_ids, M, kSmallN, kOddK);
        const auto plan = plan_lm_head_argmax(kSmallN, kOddK, kSm120DefaultSms, M);
        DevBuf<uint16_t> d_xs(h_xs.size()), d_ws_mat(h_ws.size());
        DevBuf<int32_t> d_ids(M);
        DevBuf<uint8_t> d_ws(plan.total_workspace_bytes);
        d_xs.upload(h_xs, stream);
        d_ws_mat.upload(h_ws, stream);
        launch_lm_head_greedy_argmax_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_xs.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_ws_mat.ptr),
            d_ids.ptr, d_ws.ptr, plan.total_workspace_bytes,
            M, kSmallN, kOddK, stream, kSm120DefaultSms);
        CUDA_OK(cudaGetLastError());
        expect(d_ids.download(stream) == cpu_ids,
               "lm_head_greedy_argmax_batched v4 fallback M=32 K=24 mismatch");
    }

    // 3. launch_lm_head_topk_bf16_batched at M = 1, 8, 16, 17, 24, 32 with top_k = 1, 20, 64 (TC + overlapped second kernel [PDL]).
    for (int M : {1, 8, 16, 17, 24, 32}) {
        const auto h_x = gen(static_cast<size_t>(M) * kK);
        DevBuf<uint16_t> d_x(h_x.size());
        d_x.upload(h_x, stream);
        for (int top_k : {1, 20, 64}) {
            std::vector<float> cpu_vals(static_cast<size_t>(M) * top_k, 0.0f);
            std::vector<int32_t> cpu_ids(static_cast<size_t>(M) * top_k, -1);
            lm_head_topk_bf16_batched_cpu(h_x, h_w, cpu_vals, cpu_ids, M, kN, kK, top_k);

            const auto plan = plan_lm_head_topk(kN, kK, top_k, M, kSm120DefaultSms);
            DevBuf<float> d_vals(static_cast<size_t>(M) * top_k);
            DevBuf<int32_t> d_ids(static_cast<size_t>(M) * top_k);
            DevBuf<uint8_t> d_ws(plan.total_workspace_bytes);

            launch_lm_head_topk_bf16_batched(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                d_vals.ptr, d_ids.ptr, d_ws.ptr, plan.total_workspace_bytes,
                M, kN, kK, top_k, stream, kSm120DefaultSms);
            CUDA_OK(cudaGetLastError());
            const auto got_vals = d_vals.download(stream);
            const auto got_ids = d_ids.download(stream);
            // Verify strict descending (val, -id) order, distinct in-vocab IDs, and exact
            // <= 1 BF16 ULP match vs CPU scalar sum (K=2048 MMA tree order can sit across a
            // 0.5-ULP BF16 rounding midpoint on ~1/2000 entries vs sequential CPU sum).
            int mm = 0;
            for (int r = 0; r < M; ++r) {
                for (int j = 0; j < top_k; ++j) {
                    const float gv = got_vals[static_cast<size_t>(r) * top_k + j];
                    const int32_t gi = got_ids[static_cast<size_t>(r) * top_k + j];
                    if (gi < 0 || gi >= kN) {
                        ++mm;
                        continue;
                    }
                    if (j > 0) {
                        const float pv = got_vals[static_cast<size_t>(r) * top_k + j - 1];
                        const int32_t pi = got_ids[static_cast<size_t>(r) * top_k + j - 1];
                        if (!(pv > gv || (pv == gv && pi < gi))) ++mm;
                    }
                    // Recompute exact CPU BF16-rounded logit for this token ID and check <= 1 ULP.
                    float acc = 0.0f;
                    for (int kk = 0; kk < kK; ++kk) {
                        acc += bf16_bits_to_f32(h_x[static_cast<size_t>(r) * kK + kk]) *
                               bf16_bits_to_f32(h_w[static_cast<size_t>(gi) * kK + kk]);
                    }
                    const uint16_t got_b = f32_to_bf16_bits(gv);
                    const uint16_t ref_b = f32_to_bf16_bits(acc);
                    if (bf16_ulp_diff(got_b, ref_b) > 1) {
                        ++mm;
                    }
                }
                // Check every CPU top-k entry is either present or within 1 BF16 ULP of cutoff.
                const uint16_t cutoff_b = f32_to_bf16_bits(
                    got_vals[static_cast<size_t>(r) * top_k + (top_k - 1)]);
                for (int j = 0; j < top_k; ++j) {
                    const int32_t ci = cpu_ids[static_cast<size_t>(r) * top_k + j];
                    const uint16_t cv_b = f32_to_bf16_bits(
                        cpu_vals[static_cast<size_t>(r) * top_k + j]);
                    bool found = false;
                    for (int q = 0; q < top_k; ++q) {
                        if (got_ids[static_cast<size_t>(r) * top_k + q] == ci) {
                            found = true;
                            break;
                        }
                    }
                    if (!found && bf16_ulp_diff(cv_b, cutoff_b) > 1) {
                        ++mm;
                    }
                }
            }
            expect(mm == 0,
                   "lm_head_topk_bf16_batched M=" + std::to_string(M) +
                       " top_k=" + std::to_string(top_k) +
                       " mismatches=" + std::to_string(mm));

            // For M > 16, cross-check 0-ULP BIT-EXACT match against two M<=16 TC calls
            // (rows 0..15 and rows 16..M-1), proving lm_head_topk_tc_stage1_wide_kernel produces
            // identical MMA values, sorting, and tie-breaking to lm_head_topk_tc_stage1_kernel<16>!
            if (M > 16) {
                for (int slice = 0; slice < 2; ++slice) {
                    const int row0 = slice * 16;
                    const int sm = std::min(16, M - row0);
                    const auto splan = plan_lm_head_topk(kN, kK, top_k, sm, kSm120DefaultSms);
                    DevBuf<float> d_sv(static_cast<size_t>(sm) * top_k);
                    DevBuf<int32_t> d_si(static_cast<size_t>(sm) * top_k);
                    DevBuf<uint8_t> d_sws(splan.total_workspace_bytes);
                    launch_lm_head_topk_bf16_batched(
                        reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + static_cast<size_t>(row0) * kK),
                        reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                        d_sv.ptr, d_si.ptr, d_sws.ptr, splan.total_workspace_bytes,
                        sm, kN, kK, top_k, stream, kSm120DefaultSms);
                    CUDA_OK(cudaGetLastError());
                    const auto sv = d_sv.download(stream);
                    const auto si = d_si.download(stream);
                    const size_t base = static_cast<size_t>(row0) * top_k;
                    bool exact = std::equal(sv.begin(), sv.end(), got_vals.begin() + base) &&
                                 std::equal(si.begin(), si.end(), got_ids.begin() + base);
                    expect(exact,
                           "lm_head_topk M=" + std::to_string(M) + " slice=" + std::to_string(slice) +
                               " k=" + std::to_string(top_k) + " must be bit-exact vs M<=16 TC");
                }
            }
        }
    }

    // 3b. Unaligned K=24 AND 16B-aligned non-32B v4 fallback for launch_lm_head_topk_bf16_batched
    //     at M = 17, 32 with top_k = 1, 20, 64 (including exact 3-way tie-breaking!).
    {
        constexpr int kSmallN = 131, kOddK = 24;
        auto h_ws = gen(static_cast<size_t>(kSmallN) * kOddK);
        std::copy_n(h_ws.data() + static_cast<size_t>(5) * kOddK, kOddK,
                    h_ws.data() + static_cast<size_t>(67) * kOddK);
        std::copy_n(h_ws.data() + static_cast<size_t>(5) * kOddK, kOddK,
                    h_ws.data() + static_cast<size_t>(129) * kOddK);
        DevBuf<uint16_t> d_ws_mat(h_ws.size());
        d_ws_mat.upload(h_ws, stream);
        for (int M : {17, 32}) {
            const auto h_xs = gen(static_cast<size_t>(M) * kOddK);
            DevBuf<uint16_t> d_xs(h_xs.size());
            d_xs.upload(h_xs, stream);
            for (int top_k : {1, 20, 64}) {
                std::vector<float> cpu_vals(static_cast<size_t>(M) * top_k, 0.0f);
                std::vector<int32_t> cpu_ids(static_cast<size_t>(M) * top_k, -1);
                lm_head_topk_bf16_batched_cpu(h_xs, h_ws, cpu_vals, cpu_ids, M, kSmallN, kOddK, top_k);
                const auto plan = plan_lm_head_topk(kSmallN, kOddK, top_k, M, kSm120DefaultSms);
                DevBuf<float> d_vals(static_cast<size_t>(M) * top_k);
                DevBuf<int32_t> d_ids(static_cast<size_t>(M) * top_k);
                DevBuf<uint8_t> d_ws(plan.total_workspace_bytes);
                launch_lm_head_topk_bf16_batched(
                    reinterpret_cast<const __nv_bfloat16*>(d_xs.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_ws_mat.ptr),
                    d_vals.ptr, d_ids.ptr, d_ws.ptr, plan.total_workspace_bytes,
                    M, kSmallN, kOddK, top_k, stream, kSm120DefaultSms);
                CUDA_OK(cudaGetLastError());
                expect(d_vals.download(stream) == cpu_vals && d_ids.download(stream) == cpu_ids,
                       "lm_head_topk v4 fallback K=24 M=" + std::to_string(M) +
                           " top_k=" + std::to_string(top_k) + " mismatch");
            }
        }
        // 16B-aligned non-32B pointer offset (+8 BF16) with K=64 forces v4 fallback on M=24!
        constexpr int M24 = 24, kK64 = 64, kN129 = 129, kOff = 8;
        auto h_x64 = gen(static_cast<size_t>(M24) * kK64);
        auto h_w64 = gen(static_cast<size_t>(kN129) * kK64);
        std::vector<uint16_t> h_x64_pad(h_x64.size() + kOff, 0);
        std::copy(h_x64.begin(), h_x64.end(), h_x64_pad.begin() + kOff);
        std::vector<float> cpu_vals(static_cast<size_t>(M24) * 20, 0.0f);
        std::vector<int32_t> cpu_ids(static_cast<size_t>(M24) * 20, -1);
        lm_head_topk_bf16_batched_cpu(h_x64, h_w64, cpu_vals, cpu_ids, M24, kN129, kK64, 20);
        const auto plan = plan_lm_head_topk(kN129, kK64, 20, M24, kSm120DefaultSms);
        DevBuf<uint16_t> d_xp(h_x64_pad.size()), d_w64(h_w64.size());
        DevBuf<float> d_vals(static_cast<size_t>(M24) * 20);
        DevBuf<int32_t> d_ids(static_cast<size_t>(M24) * 20);
        DevBuf<uint8_t> d_ws(plan.total_workspace_bytes);
        d_xp.upload(h_x64_pad, stream);
        d_w64.upload(h_w64, stream);
        launch_lm_head_topk_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_xp.ptr + kOff),
            reinterpret_cast<const __nv_bfloat16*>(d_w64.ptr),
            d_vals.ptr, d_ids.ptr, d_ws.ptr, plan.total_workspace_bytes,
            M24, kN129, kK64, 20, stream, kSm120DefaultSms);
        CUDA_OK(cudaGetLastError());
        expect(d_vals.download(stream) == cpu_vals && d_ids.download(stream) == cpu_ids,
               "lm_head_topk v4 16B-aligned pointer fallback M=24 mismatch");
    }

    // 4. 10x alternating-overwrite CUDA Graph determinism for overlapped (PDL) argmax (M=64) & topk (M=8, k=20).
    {
        constexpr int M = 64;
        const auto xa = gen(static_cast<size_t>(M) * kK, +0.3f);
        const auto xb = gen(static_cast<size_t>(M) * kK, -0.3f);
        const auto plan = plan_lm_head_argmax(kN, kK, kSm120DefaultSms, M);
        DevBuf<uint16_t> d_x(xa.size());
        DevBuf<int32_t> d_ids(M);
        DevBuf<uint8_t> d_ws(plan.total_workspace_bytes);
        auto launch = [&]() {
            launch_lm_head_greedy_argmax_batched(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                d_ids.ptr, d_ws.ptr, plan.total_workspace_bytes,
                M, kN, kK, stream, kSm120DefaultSms);
        };
        d_x.upload(xa, stream); launch(); const auto ref_a = d_ids.download(stream);
        d_x.upload(xb, stream); launch(); const auto ref_b = d_ids.download(stream);
        expect(ref_a != ref_b, "lm_head_argmax M=64 graph: patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_x.upload(is_a ? xa : xb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_ids.download(stream) != (is_a ? ref_a : ref_b)) ++bad;
        }
        expect(bad == 0, "lm_head_argmax M=64 10x PDL graph mismatches=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }
    for (const auto& [M, kTopK] : std::vector<std::pair<int, int>>{{8, 20}, {32, 20}, {32, 64}}) {
        const auto xa = gen(static_cast<size_t>(M) * kK, +0.3f);
        const auto xb = gen(static_cast<size_t>(M) * kK, -0.3f);
        const auto plan = plan_lm_head_topk(kN, kK, kTopK, M, kSm120DefaultSms);
        DevBuf<uint16_t> d_x(xa.size());
        DevBuf<float> d_vals(static_cast<size_t>(M) * kTopK);
        DevBuf<int32_t> d_ids(static_cast<size_t>(M) * kTopK);
        DevBuf<uint8_t> d_ws(plan.total_workspace_bytes);
        auto launch = [&]() {
            launch_lm_head_topk_bf16_batched(
                reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                d_vals.ptr, d_ids.ptr, d_ws.ptr, plan.total_workspace_bytes,
                M, kN, kK, kTopK, stream, kSm120DefaultSms);
        };
        d_x.upload(xa, stream); launch();
        const auto ref_va = d_vals.download(stream);
        const auto ref_ia = d_ids.download(stream);
        d_x.upload(xb, stream); launch();
        const auto ref_vb = d_vals.download(stream);
        const auto ref_ib = d_ids.download(stream);
        expect(ref_ia != ref_ib, "lm_head_topk graph: patterns must differ");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        int bad = 0;
        for (int iter = 0; iter < 10; ++iter) {
            const bool is_a = (iter & 1) == 0;
            d_x.upload(is_a ? xa : xb, stream);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_vals.download(stream) != (is_a ? ref_va : ref_vb) ||
                d_ids.download(stream) != (is_a ? ref_ia : ref_ib)) ++bad;
        }
        expect(bad == 0,
               "lm_head_topk M=" + std::to_string(M) + " k=" + std::to_string(kTopK) +
                   " 10x PDL graph mismatches=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    std::cout << "[PASS] gpu_lm_head_fused (argmax M=8,16,17,32,48,64 + topk M=1,8,16,17,24,32 k=1,20,64 + v4/16B fallbacks + 10x PDL graphs)\n";
}

// The odd-N unit test above exercises tail handling. Use the production shape here
// to check Top-K merging using exact BF16 logits from one-hot activations.
void test_lm_head_topk_ties_gpu(cudaStream_t stream) {
    constexpr int n = 248320, k = 2048;
    constexpr int stride = 64 * 2 * kSm120DefaultSms;
    const auto plan = plan_lm_head_topk(n, k, 64, 32, kSm120DefaultSms);
    DevBuf<uint16_t> w(static_cast<size_t>(n) * k), x(32 * k);
    DevBuf<uint8_t> ws(plan.total_workspace_bytes);

    // Four rows cover all zeros, all-negative ties across CTAs, ties across
    // repeated tiles in one CTA, and winners in the very last vocabulary tile.
    std::vector<uint16_t> cols(n * 4, 0), input(32 * k, 0);
    for (int i = 0; i < n; ++i) {
        cols[i * 4 + 1] = f32_to_bf16_bits(i % 311 == 8 ? -0.5f : -2.0f);
        cols[i * 4 + 2] = f32_to_bf16_bits(i % stride < 9 ? 1.0f : -1.0f);
        cols[i * 4 + 3] = f32_to_bf16_bits(i == n - 1 ? 4.0f : (i >= n - 64 ? 2.0f : 0.0f));
    }
    // Distinct amplitudes expose a row mix-up across 8/16-row MMA tiles.
    for (int r = 0; r < 32; ++r) input[r * k + r % 4] = f32_to_bf16_bits(float(r + 1));
    x.upload(input, stream);
    CUDA_OK(cudaMemsetAsync(w.ptr, 0, w.count * sizeof(uint16_t), stream));
    CUDA_OK(cudaMemcpy2DAsync(w.ptr, k * sizeof(uint16_t), cols.data(), 4 * sizeof(uint16_t),
                              4 * sizeof(uint16_t), n, cudaMemcpyHostToDevice, stream));

    auto check_shape = [&](int m, int top_k, int num_sms) {
        DevBuf<float> values(m * top_k);
        DevBuf<int32_t> ids(m * top_k);
        launch_lm_head_topk_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(x.ptr),
            reinterpret_cast<const __nv_bfloat16*>(w.ptr),
            values.ptr, ids.ptr, ws.ptr, ws.count, m, n, k, top_k, stream, num_sms);
        CUDA_OK(cudaGetLastError());
        const auto got = ids.download(stream);
        const auto scores = values.download(stream);
        int errors = 0;
        for (int r = 0; r < m; ++r) {
            for (int j = 0; j < top_k; ++j) {
                int id = j;
                if (r % 4 == 1) id = 8 + 311 * j;
                if (r % 4 == 2) id = (j / 9) * stride + j % 9;
                if (r % 4 == 3) id = j == 0 ? n - 1 : n - 64 + j - 1;
                const float expected = float(r + 1) * bf16_bits_to_f32(cols[id * 4 + r % 4]);
                const int pos = r * top_k + j;
                if (got[pos] != id || scores[pos] != expected) ++errors;
            }
        }
        expect(errors == 0, "lm_head_topk_ties M=" + std::to_string(m) +
                                " top_k=" + std::to_string(top_k) +
                                " sms=" + std::to_string(num_sms) + " mismatches=" + std::to_string(errors));
    };
    for (int m : {1, 8, 9, 16, 17, 20, 24, 25, 28, 32}) {
        for (int top_k : {1, 15, 16, 17, 20, 31, 32, 33, 64}) {
            check_shape(m, top_k, kSm120DefaultSms);
        }
    }
    // Eight CTAs fit the 15-bit ordinal. Six CTAs must take the wide fallback.
    check_shape(25, 20, 4);
    check_shape(25, 20, 3);
}

void test_hc_combine_norm_down_fused_gpu(cudaStream_t stream) {
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) !=
            CUBLAS_STATUS_SUCCESS) {
        std::cerr << "[FAIL] test_hc_combine_norm_down_fused_gpu: cublas init failed\n";
        ++g_failures;
        return;
    }

    std::mt19937 rng(202629);
    std::normal_distribution<float> dist(0.0f, 0.45f);
    auto gen = [&](size_t n, float shift = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    constexpr int kH = kHcHiddenSize;   // 2048
    constexpr int kS = kHcCount;        // 4
    constexpr int kD = kHcDim;          // 8192
    constexpr int kMaxN = kHcPackedRows; // 272

    // Reuse one shared down_weight [272, 8192] (~4.25 MiB) across all cases (< 12 MiB total VRAM).
    const auto h_dw = gen(static_cast<size_t>(kMaxN) * kD);
    DevBuf<uint16_t> d_dw(h_dw.size());
    d_dw.upload(h_dw, stream);

    const auto h_nw_full = gen(kD);
    const auto h_nw_shared = gen(kH);
    DevBuf<uint16_t> d_nw_full(kD), d_nw_shared(kH);
    d_nw_full.upload(h_nw_full, stream);
    d_nw_shared.upload(h_nw_shared, stream);

    // 1. Exhaustive correctness check across M = 1..64 (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 48, 64):
    //    both shared==null/inj==null AND shared!=null/inj!=null AND mixed combinations,
    //    covering out_rows=260 (stride=272), out_rows=272 (stride=272), out_rows=256 (stride=256),
    //    odd tail out_rows=259 (stride=272), and weight_shared=false/true.
    struct ShapeCfg {
        int out_rows;
        int stride_packed;
        bool weight_shared;
    };
    const ShapeCfg shapes[] = {
        {260, 272, false},
        {272, 272, false},
        {256, 256, false},
        {259, 272, true},
    };
    constexpr float kAlpha = 1.0f;
    constexpr float kBeta = 0.0f;

    for (int M : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 32, 33, 48, 64}) {
        const auto res = gen(static_cast<size_t>(M) * kD);
        const auto routed = gen(static_cast<size_t>(M) * kH);
        const auto shared = gen(static_cast<size_t>(M) * kH);
        const auto sgate = gen(static_cast<size_t>(M));
        const auto inj_compact = gen(static_cast<size_t>(M) * kS);
        std::vector<uint16_t> inj_strided(static_cast<size_t>(M) * kMaxN, 0);
        for (int r = 0; r < M; ++r) {
            for (int s = 0; s < kS; ++s) {
                inj_strided[static_cast<size_t>(r) * kMaxN + kHcLowRank + s] =
                    inj_compact[static_cast<size_t>(r) * kS + s];
            }
        }

        DevBuf<uint16_t> d_res(res.size()), d_routed(routed.size()), d_shared(shared.size()),
            d_sgate(sgate.size()), d_inj(inj_strided.size()),
            d_out_res(res.size()), d_out_norm(res.size()),
            d_ref_res(res.size()), d_ref_norm(res.size());
        d_res.upload(res, stream);
        d_routed.upload(routed, stream);
        d_shared.upload(shared, stream);
        d_sgate.upload(sgate, stream);
        d_inj.upload(inj_strided, stream);

        for (bool has_shared : {false, true}) {
            for (bool has_inj : {false, true}) {
                // Run full 4-shape sweep on key M={1,2,4,8,16,17,32,33,48,64} and primary shape on intermediate M.
                const size_t n_shapes =
                    (M == 1 || M == 2 || M == 4 || M == 8 || M == 16 ||
                     M == 17 || M == 32 || M == 33 || M == 48 || M == 64) ? 4u : 1u;
                for (size_t si = 0; si < n_shapes; ++si) {
                    const auto& sc = shapes[si];
                    const int N = sc.out_rows;
                    const int sp = sc.stride_packed;
                    DevBuf<uint16_t> d_out_packed(static_cast<size_t>(M) * sp);
                    DevBuf<uint16_t> d_ref_packed(static_cast<size_t>(M) * sp);
                    CUDA_OK(cudaMemsetAsync(d_out_packed.ptr, 0, static_cast<size_t>(M) * sp * 2, stream));
                    CUDA_OK(cudaMemsetAsync(d_ref_packed.ptr, 0, static_cast<size_t>(M) * sp * 2, stream));

                    const __nv_bfloat16* p_sh =
                        has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_shared.ptr) : nullptr;
                    const __nv_bfloat16* p_sg =
                        has_shared ? reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr) : nullptr;
                    const __nv_bfloat16* p_inj =
                        has_inj ? reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + kHcLowRank) : nullptr;
                    const __nv_bfloat16* p_nw = reinterpret_cast<const __nv_bfloat16*>(
                        sc.weight_shared ? d_nw_shared.ptr : d_nw_full.ptr);

                    launch_hc_combine_norm_down_fused(
                        reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                        reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                        p_sh, p_sg, p_inj, p_nw,
                        reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr),
                        reinterpret_cast<__nv_bfloat16*>(d_out_res.ptr),
                        reinterpret_cast<__nv_bfloat16*>(d_out_norm.ptr),
                        reinterpret_cast<__nv_bfloat16*>(d_out_packed.ptr),
                        M, N, kD, kH, has_shared ? kH : 0, has_inj ? kMaxN : 0,
                        kD, kD, sp, kH, kS, sc.weight_shared, kRmsNormEps, stream);
                    CUDA_OK(cudaGetLastError());

                    // Reference GPU path: separate launch_hc_combine_norm + strict-FP32 cublasGemmEx.
                    launch_hc_combine_norm(
                        reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                        reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                        p_sh, p_sg, p_inj, p_nw,
                        reinterpret_cast<__nv_bfloat16*>(d_ref_res.ptr),
                        reinterpret_cast<__nv_bfloat16*>(d_ref_norm.ptr),
                        M, kD, kH, has_shared ? kH : 0, has_inj ? kMaxN : 0,
                        kD, kD, kH, kS, sc.weight_shared, kRmsNormEps, stream);
                    cublasStatus_t st = cublasGemmEx(
                        blas, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, M, kD,
                        &kAlpha,
                        d_dw.ptr, CUDA_R_16BF, kD,
                        d_ref_norm.ptr, CUDA_R_16BF, kD,
                        &kBeta,
                        d_ref_packed.ptr, CUDA_R_16BF, sp,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    expect(st == CUBLAS_STATUS_SUCCESS, "hc_combine_norm_down ref cublasGemmEx failed");

                    const auto got_res = d_out_res.download(stream);
                    const auto got_norm = d_out_norm.download(stream);
                    const auto got_pack = d_out_packed.download(stream);
                    const auto ref_res = d_ref_res.download(stream);
                    const auto ref_norm = d_ref_norm.download(stream);
                    const auto ref_pack = d_ref_packed.download(stream);

                    const std::string tag =
                        "hc_combine_norm_down_fused M=" + std::to_string(M) +
                        " N=" + std::to_string(N) + " sp=" + std::to_string(sp) +
                        " sh=" + std::to_string(has_shared) +
                        " inj=" + std::to_string(has_inj) +
                        " ws=" + std::to_string(sc.weight_shared);
                    check_bf16_match(got_res, ref_res, tag + " res_gpu", 1, 1e-3f);
                    check_bf16_match(got_norm, ref_norm, tag + " norm_gpu", 1, 1e-3f);
                    check_bf16_match(got_pack, ref_pack, tag + " pack_gpu", 1, 2e-2f);

                    if (M == 1 && N == kMaxN && has_inj) {
                        // Compare the whole chain to a serialized launch with the same
                        // reduction order. The immutable down buffer is also large enough
                        // to supply deterministic [8192, 256] weights for the up stage.
                        DevBuf<uint16_t> d_mix(kH);
                        auto run_chain = [&](bool chain) {
                            CUDA_OK(cudaMemsetAsync(d_mix.ptr, chain ? 0xff : 0, kH * sizeof(uint16_t), stream));
                            CUDA_OK(cudaMemsetAsync(d_out_res.ptr, 0xff, kD * sizeof(uint16_t), stream));
                            CUDA_OK(cudaMemsetAsync(d_out_norm.ptr, 0xff, kD * sizeof(uint16_t), stream));
                            CUDA_OK(cudaMemsetAsync(d_out_packed.ptr, 0xff, sp * sizeof(uint16_t), stream));
                            launch_hc_combine_norm_down_fused_pdl(
                                reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                                p_sh, p_sg, p_inj, p_nw,
                                reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr),
                                reinterpret_cast<__nv_bfloat16*>(d_out_res.ptr),
                                reinterpret_cast<__nv_bfloat16*>(d_out_norm.ptr),
                                reinterpret_cast<__nv_bfloat16*>(d_out_packed.ptr),
                                M, N, kD, kH, has_shared ? kH : 0, kMaxN,
                                kD, kD, sp, kH, kS, false, kRmsNormEps, stream,
                                /*pdl_wait=*/!chain, /*pdl_trigger=*/chain);
                            launch_hc_silu_up_gate_mix_fused_pdl(
                                reinterpret_cast<const __nv_bfloat16*>(d_out_packed.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr),
                                reinterpret_cast<const __nv_bfloat16*>(d_out_norm.ptr),
                                reinterpret_cast<__nv_bfloat16*>(d_mix.ptr),
                                M, sp, kD, kH, kH, kS, kHcLowRank, stream,
                                /*pdl_wait=*/chain, /*pdl_trigger=*/chain);
                            CUDA_OK(cudaGetLastError());
                            return d_mix.download(stream);
                        };
                        const auto serialized = run_chain(false);
                        expect(d_out_res.download(stream) == got_res, tag + " residual bits");
                        expect(d_out_norm.download(stream) == got_norm, tag + " norm bits");
                        expect(d_out_packed.download(stream) == got_pack, tag + " packed bits");
                        expect(run_chain(true) == serialized, tag + " PDL gate mix bits");
                    }

                    // Also cross-check against CPU reference on representative cases.
                    if (si == 0 && (M == 1 || M == 4 || M == 16 || M == 17 || M == 32 || M == 33 || M == 48 || M == 64)) {
                        std::vector<uint16_t> cpu_res(static_cast<size_t>(M) * kD);
                        std::vector<uint16_t> cpu_norm(static_cast<size_t>(M) * kD);
                        std::vector<uint16_t> cpu_pack(static_cast<size_t>(M) * N);
                        hc_combine_norm_down_cpu(
                            res, routed,
                            has_shared ? std::span<const uint16_t>(shared) : std::span<const uint16_t>{},
                            has_shared ? std::span<const uint16_t>(sgate) : std::span<const uint16_t>{},
                            has_inj ? std::span<const uint16_t>(inj_compact) : std::span<const uint16_t>{},
                            sc.weight_shared ? std::span<const uint16_t>(h_nw_shared)
                                             : std::span<const uint16_t>(h_nw_full),
                            std::span<const uint16_t>(h_dw.data(), static_cast<size_t>(N) * kD),
                            cpu_res, cpu_norm, cpu_pack, M, N, kH, kS, kRmsNormEps);
                        std::vector<uint16_t> got_compact(static_cast<size_t>(M) * N);
                        for (int r = 0; r < M; ++r) {
                            std::copy_n(got_pack.data() + static_cast<size_t>(r) * sp,
                                        N, got_compact.data() + static_cast<size_t>(r) * N);
                        }
                        check_bf16_match(got_res, cpu_res, tag + " res_cpu", 1, 1e-3f);
                        check_bf16_match(got_norm, cpu_norm, tag + " norm_cpu", 2, 2e-3f);
                        check_bf16_match(got_compact, cpu_pack, tag + " pack_cpu", 2, 5e-2f);
                    }
                }
            }
        }
    }

    // 2. Fallback paths: M=65 (> 64), 16B-aligned (non-32B), and aliased in-place (out_res==res, inj inside out_packed).
    {
        for (int mode = 0; mode < 3; ++mode) {
            const int M = (mode == 0) ? 65 : 4;
            const int N = 260;
            const int sp = kMaxN;
            const size_t ptr_off = (mode == 1) ? 8u : 0u; // 16B-aligned non-32B when mode==1
            const auto res = gen(static_cast<size_t>(M) * kD);
            const auto routed = gen(static_cast<size_t>(M) * kH);
            const auto shared = gen(static_cast<size_t>(M) * kH);
            const auto sgate = gen(static_cast<size_t>(M));
            const auto inj_compact = gen(static_cast<size_t>(M) * kS);
            std::vector<uint16_t> res_p(res.size() + ptr_off, 0);
            std::copy(res.begin(), res.end(), res_p.begin() + ptr_off);
            std::vector<uint16_t> pack_init(static_cast<size_t>(M) * sp, 0);
            for (int r = 0; r < M; ++r) {
                for (int s = 0; s < kS; ++s) {
                    pack_init[static_cast<size_t>(r) * sp + kHcLowRank + s] =
                        inj_compact[static_cast<size_t>(r) * kS + s];
                }
            }
            std::vector<uint16_t> cpu_res(res.size()), cpu_norm(res.size()), cpu_pack(static_cast<size_t>(M) * N);
            hc_combine_norm_down_cpu(
                res, routed, shared, sgate, inj_compact, h_nw_full,
                std::span<const uint16_t>(h_dw.data(), static_cast<size_t>(N) * kD),
                cpu_res, cpu_norm, cpu_pack, M, N, kH, kS, kRmsNormEps);

            DevBuf<uint16_t> d_res(res_p.size()), d_routed(routed.size()), d_shared(shared.size()),
                d_sgate(sgate.size()), d_out_res(res_p.size()), d_out_norm(res_p.size()),
                d_packed(pack_init.size());
            d_res.upload(res_p, stream);
            d_routed.upload(routed, stream);
            d_shared.upload(shared, stream);
            d_sgate.upload(sgate, stream);
            d_packed.upload(pack_init, stream);

            uint16_t* out_res_p = (mode == 2) ? (d_res.ptr + ptr_off) : (d_out_res.ptr + ptr_off);
            const __nv_bfloat16* inj_ptr = reinterpret_cast<const __nv_bfloat16*>(d_packed.ptr + kHcLowRank);
            // mode==0/1: separate injection buffer; mode==2: aliased injection inside out_packed!
            DevBuf<uint16_t> d_inj_sep(pack_init.size());
            if (mode != 2) {
                d_inj_sep.upload(pack_init, stream);
                inj_ptr = reinterpret_cast<const __nv_bfloat16*>(d_inj_sep.ptr + kHcLowRank);
            }
            launch_hc_combine_norm_down_fused(
                reinterpret_cast<const __nv_bfloat16*>(d_res.ptr + ptr_off),
                reinterpret_cast<const __nv_bfloat16*>(d_routed.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_shared.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_sgate.ptr),
                inj_ptr,
                reinterpret_cast<const __nv_bfloat16*>(d_nw_full.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr),
                reinterpret_cast<__nv_bfloat16*>(out_res_p),
                reinterpret_cast<__nv_bfloat16*>(d_out_norm.ptr + ptr_off),
                reinterpret_cast<__nv_bfloat16*>(d_packed.ptr),
                M, N, kD, kH, kH, sp, kD, kD, sp, kH, kS, false, kRmsNormEps, stream);
            CUDA_OK(cudaGetLastError());

            auto got_res_p = (mode == 2) ? d_res.download(stream) : d_out_res.download(stream);
            auto got_norm_p = d_out_norm.download(stream);
            auto got_pack_s = d_packed.download(stream);
            std::vector<uint16_t> got_res(got_res_p.begin() + ptr_off, got_res_p.end());
            std::vector<uint16_t> got_norm(got_norm_p.begin() + ptr_off, got_norm_p.end());
            std::vector<uint16_t> got_pack(static_cast<size_t>(M) * N);
            for (int r = 0; r < M; ++r) {
                std::copy_n(got_pack_s.data() + static_cast<size_t>(r) * sp,
                            N, got_pack.data() + static_cast<size_t>(r) * N);
            }
            const std::string tag = "hc_combine_norm_down_fallback mode=" + std::to_string(mode);
            check_bf16_match(got_res, cpu_res, tag + " res", 1, 1e-3f);
            check_bf16_match(got_norm, cpu_norm, tag + " norm", 2, 2e-3f);
            check_bf16_match(got_pack, cpu_pack, tag + " pack", 2, 5e-2f);
        }
    }

    // 3. CUDA Graph 10x alternating-overwrite determinism at M = 1, 2, 4, 8, 16, 17, 32, 33, 48, 64 (both sh=0/inj=0 and sh=1/inj=1).
    for (int M : {1, 2, 4, 8, 16, 17, 32, 33, 48, 64}) {
        for (int mode = 0; mode < 2; ++mode) {
            const bool has_sh = (mode == 1);
            const bool has_inj = (mode == 1);
            const int N = 260;
            const int sp = kMaxN;
            const auto res_a = gen(static_cast<size_t>(M) * kD, +0.35f);
            const auto res_b = gen(static_cast<size_t>(M) * kD, -0.35f);
            const auto rt_a = gen(static_cast<size_t>(M) * kH, +0.25f);
            const auto rt_b = gen(static_cast<size_t>(M) * kH, -0.25f);
            const auto sh_a = gen(static_cast<size_t>(M) * kH, -0.3f);
            const auto sh_b = gen(static_cast<size_t>(M) * kH, +0.3f);
            const auto sg_a = gen(static_cast<size_t>(M), +0.5f);
            const auto sg_b = gen(static_cast<size_t>(M), -0.5f);
            const auto inj_a = gen(static_cast<size_t>(M) * sp, +0.4f);
            const auto inj_b = gen(static_cast<size_t>(M) * sp, -0.4f);

            DevBuf<uint16_t> d_res(res_a.size()), d_rt(rt_a.size()), d_sh(sh_a.size()),
                d_sg(sg_a.size()), d_inj(inj_a.size()),
                d_ores(res_a.size()), d_onorm(res_a.size()), d_opack(static_cast<size_t>(M) * sp);
            CUDA_OK(cudaMemsetAsync(d_opack.ptr, 0, static_cast<size_t>(M) * sp * 2, stream));

            auto launch = [&]() {
                launch_hc_combine_norm_down_fused(
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_rt.ptr),
                    has_sh ? reinterpret_cast<const __nv_bfloat16*>(d_sh.ptr) : nullptr,
                    has_sh ? reinterpret_cast<const __nv_bfloat16*>(d_sg.ptr) : nullptr,
                    has_inj ? reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + kHcLowRank) : nullptr,
                    reinterpret_cast<const __nv_bfloat16*>(d_nw_full.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_ores.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_onorm.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_opack.ptr),
                    M, N, kD, kH, has_sh ? kH : 0, has_inj ? sp : 0,
                    kD, kD, sp, kH, kS, false, kRmsNormEps, stream);
            };

            d_res.upload(res_a, stream); d_rt.upload(rt_a, stream);
            if (has_sh) { d_sh.upload(sh_a, stream); d_sg.upload(sg_a, stream); }
            if (has_inj) d_inj.upload(inj_a, stream);
            launch();
            const auto ref_ra = d_ores.download(stream);
            const auto ref_na = d_onorm.download(stream);
            const auto ref_pa = d_opack.download(stream);

            d_res.upload(res_b, stream); d_rt.upload(rt_b, stream);
            if (has_sh) { d_sh.upload(sh_b, stream); d_sg.upload(sg_b, stream); }
            if (has_inj) d_inj.upload(inj_b, stream);
            launch();
            const auto ref_rb = d_ores.download(stream);
            const auto ref_nb = d_onorm.download(stream);
            const auto ref_pb = d_opack.download(stream);
            expect(ref_pa != ref_pb, "fused_down graph: patterns must differ");

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch();
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            int bad = 0;
            for (int iter = 0; iter < 10; ++iter) {
                const bool is_a = (iter & 1) == 0;
                d_res.upload(is_a ? res_a : res_b, stream);
                d_rt.upload(is_a ? rt_a : rt_b, stream);
                if (has_sh) {
                    d_sh.upload(is_a ? sh_a : sh_b, stream);
                    d_sg.upload(is_a ? sg_a : sg_b, stream);
                }
                if (has_inj) d_inj.upload(is_a ? inj_a : inj_b, stream);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                if (d_ores.download(stream) != (is_a ? ref_ra : ref_rb) ||
                    d_onorm.download(stream) != (is_a ? ref_na : ref_nb) ||
                    d_opack.download(stream) != (is_a ? ref_pa : ref_pb)) {
                    ++bad;
                }
            }
            expect(bad == 0,
                   "fused_down 10x overwrite graph M=" + std::to_string(M) +
                       " mode=" + std::to_string(mode) + " mismatches=" + std::to_string(bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }

    cublasDestroy(blas);
    std::cout << "[PASS] gpu_hc_combine_norm_down_fused (M=1,2,3,4,7,8,9,15,16,17,32,33,48,64 sh/inj=0/1 N=260/272/256/259 vs GPU+CPU + fallbacks + 10x graph)\n";
}

void test_gemm_bf16_m1_64_gpu(cudaStream_t stream) {
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) !=
            CUBLAS_STATUS_SUCCESS) {
        std::cerr << "[FAIL] test_gemm_bf16_m1_64_gpu: cublas init failed\n";
        ++g_failures;
        return;
    }

    std::mt19937 rng(202625);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    auto gen = [&](size_t n, float shift = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    // Reuse one shared W/X/Y/WS allocation (< 70 MiB total VRAM, strictly < 512 MiB).
    constexpr size_t kMaxW = size_t{12352} * 2048; // 48.25 MiB
    constexpr size_t kMaxX = size_t{64} * 8192;    // 1 MiB
    constexpr size_t kMaxY = size_t{64} * 12288;   // 1.5 MiB
    constexpr size_t kWsBytes = size_t{16} << 20;  // 16 MiB
    DevBuf<uint16_t> d_w(kMaxW), d_x(kMaxX), d_y_got(kMaxY), d_y_ref(kMaxY);
    DevBuf<uint8_t> d_ws(kWsBytes);

    // Repeat the first 64 rows for BA to preserve the random stream for other cases.
    constexpr size_t kBa = size_t{64} * 2048;
    auto h_w = gen(kMaxW - kBa);
    h_w.resize(kMaxW);
    std::copy_n(h_w.begin(), kBa, h_w.end() - kBa);
    const auto h_x = gen(kMaxX);
    d_w.upload(h_w, stream);
    d_x.upload(h_x, stream);

    struct GemmShape {
        const char* name;
        int n;
        int k;
    };
    const GemmShape shapes[] = {
        {"gdn_ba",       64, 2048},
        {"router",      256, 2048},
        {"hc_down",     272, 8192},
        {"s512x2048",   512, 2048},
        {"qsa_idx",     640, 2048},
        {"sh_gate_up", 1024, 2048},
        {"sh_down",    2048,  512},
        {"mtp_fc",     2048, 2048},
        {"out_proj",   2048, 4096},
        {"s2048x8192", 2048, 8192},
        {"s4096x2048", 4096, 2048},
        {"hc_up",      8192,  256},
        {"s8192x2048", 8192, 2048},
        {"qsa_qkv",    9216, 2048},
        {"ple_kv",    10240, 2048},
        {"gdn_qkvz",  12288, 2048},
        {"odd_n_500",   500, 2048},
        {"odd_n_2045", 2045, 2048},
    };
    const int ms[] = {1, 2, 4, 5, 8, 9, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64};

    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    for (const auto& sh : shapes) {
        for (int m : ms) {
            const size_t mn = static_cast<size_t>(m) * sh.n;
            gemm_bf16(blas,
                      reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                      reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                      reinterpret_cast<__nv_bfloat16*>(d_y_got.ptr),
                      m, sh.n, sh.k, d_ws.ptr, kWsBytes, stream, kSm120DefaultSms);
            CUDA_OK(cudaGetLastError());

            cublasStatus_t st = cublasGemmEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N,
                sh.n, m, sh.k,
                &alpha,
                d_w.ptr, CUDA_R_16BF, sh.k,
                d_x.ptr, CUDA_R_16BF, sh.k,
                &beta,
                d_y_ref.ptr, CUDA_R_16BF, sh.n,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            expect(st == CUBLAS_STATUS_SUCCESS, std::string("cublasGemmEx ref failed on ") + sh.name);

            std::vector<uint16_t> got(mn), ref(mn);
            CUDA_OK(cudaMemcpyAsync(got.data(), d_y_got.ptr, mn * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(ref.data(), d_y_ref.ptr, mn * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            check_bf16_match(got, ref,
                             std::string("gemm_bf16 ") + sh.name + " M=" + std::to_string(m),
                             1, 2e-2f);
        }
    }

    // 20x alternating overwrite CUDA Graph determinism across representative M=1..64 TC & GEMV paths.
    const std::tuple<const char*, int, int, int> graph_cases[] = {
        {"gdn_qkvz_m4",   4, 12288, 2048},
        {"out_proj_m48", 48,  2048, 4096},
        {"out_proj_m64", 64,  2048, 4096},
        {"sh_gu_m64",    64,  1024, 2048},
        {"hc_up_m32",    32,  8192,  256},
        {"hc_up_m64",    64,  8192,  256},
        {"ple_kv_m48",   48, 10240, 2048},
        {"ple_kv_m64",   64, 10240, 2048},
        {"qsa_qkv_m16",  16,  9216, 2048},
        {"s4096_m24",    24,  4096, 2048},
    };
    for (const auto& [tag, m, n, k] : graph_cases) {
        const size_t x_cnt = static_cast<size_t>(m) * k;
        const size_t y_cnt = static_cast<size_t>(m) * n;
        const auto xa = gen(x_cnt, +0.4f);
        const auto xb = gen(x_cnt, -0.4f);
        auto launch = [&]() {
            gemm_bf16(blas,
                      reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                      reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                      reinterpret_cast<__nv_bfloat16*>(d_y_got.ptr),
                      m, n, k, d_ws.ptr, kWsBytes, stream, kSm120DefaultSms);
        };
        CUDA_OK(cudaMemcpyAsync(d_x.ptr, xa.data(), x_cnt * 2, cudaMemcpyHostToDevice, stream));
        launch();
        std::vector<uint16_t> ref_a(y_cnt), ref_b(y_cnt), got(y_cnt);
        CUDA_OK(cudaMemcpyAsync(ref_a.data(), d_y_got.ptr, y_cnt * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(d_x.ptr, xb.data(), x_cnt * 2, cudaMemcpyHostToDevice, stream));
        launch();
        CUDA_OK(cudaMemcpyAsync(ref_b.data(), d_y_got.ptr, y_cnt * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        expect(ref_a != ref_b, std::string("gemm graph patterns must differ: ") + tag);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            CUDA_OK(cudaMemcpyAsync(d_x.ptr, (is_a ? xa : xb).data(), x_cnt * 2,
                                    cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaGraphLaunch(exec, stream));
            CUDA_OK(cudaMemcpyAsync(got.data(), d_y_got.ptr, y_cnt * 2,
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            if (got != (is_a ? ref_a : ref_b)) ++bad;
        }
        expect(bad == 0, std::string("gemm graph 20x overwrite mismatch on ") + tag);
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    // 2. Vectorized store check (bit-exact 0-ULP between 8B/4B aligned and unaligned y+1/y+2)
    //    across kWarpsK == 1 (hc_up, odd_n_500x256, odd_n_2045x256) and kWarpsK == 2, 4, 8, 16!
    {
        const std::tuple<const char*, int, int, int> vec_store_cases[] = {
            {"k1_hc_up_m16",    16, 8192,  256}, // 1x4x1 (kWarpsK=1)
            {"k1_hc_up_m32",    32, 8192,  256}, // 4x1x1n2 (kWarpsK=1)
            {"k1_odd500_m16",   16,  500,  256}, // 1x4x1 odd/non-8 mult N
            {"k1_odd2045_m32",  32, 2045,  256}, // 4x1x1n2 odd N
            {"k2_qkvz_m64",     64, 12288, 2048}, // 4x1x2 (kWarpsK=2)
            {"k4_out_m32",      32, 2048, 4096}, // 2x2x4 (kWarpsK=4)
            {"k4_odd2045_m32",  32, 2045, 2048}, // 2x2x4 odd N
            {"k8_out_m16",      16, 2048, 4096}, // 1x2x8 (kWarpsK=8)
            {"k8_shgu_m32",     32, 1024, 2048}, // 1x2x8 (kWarpsK=8)
            {"k16_gdn_ba_m16",  16,   64, 2048}, // 1x1x16 (kWarpsK=16)
            {"k16_odd500_m16",  16,  500, 2048}, // 1x1x16 non-8 mult N
            {"k16_odd501_m24",  24,  501, 2048}, // 1x1x16 odd N
        };
        DevBuf<uint16_t> d_y_unaligned(kMaxY + 4);
        for (const auto& [tag, m, n, k] : vec_store_cases) {
            const size_t mn = static_cast<size_t>(m) * n;
            gemm_bf16(blas,
                      reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                      reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                      reinterpret_cast<__nv_bfloat16*>(d_y_got.ptr),
                      m, n, k, d_ws.ptr, kWsBytes, stream, kSm120DefaultSms);
            CUDA_OK(cudaGetLastError());
            std::vector<uint16_t> got_aligned(mn);
            CUDA_OK(cudaMemcpyAsync(got_aligned.data(), d_y_got.ptr, mn * 2,
                                    cudaMemcpyDeviceToHost, stream));
            for (int y_off : {1, 2}) { // +2B (unaligned for both bf16x2 and uint2) & +4B (4B-aligned, non-8B)
                CUDA_OK(cudaMemsetAsync(d_y_unaligned.ptr, 0xA5, (mn + 4) * 2, stream));
                gemm_bf16(blas,
                          reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                          reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                          reinterpret_cast<__nv_bfloat16*>(d_y_unaligned.ptr + y_off),
                          m, n, k, d_ws.ptr, kWsBytes, stream, kSm120DefaultSms);
                CUDA_OK(cudaGetLastError());
                std::vector<uint16_t> got_off(mn);
                CUDA_OK(cudaMemcpyAsync(got_off.data(), d_y_unaligned.ptr + y_off, mn * 2,
                                        cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
                expect(got_aligned == got_off,
                       std::string("gemm_tc_2dwarp vec-store bit-exact mismatch vs scalar on ") +
                           tag + " y_off=" + std::to_string(y_off));
            }
        }
    }

    // 3. Overlapped kernel launch (PDL) wait/trigger verification for M = 9..32 Cluster-DSMEM v8 (hc_down/fhc_down/odd_n)
    //    AND 2D-warp TC shapes: bit-exact match vs non-PDL + 20x alternating-overwrite chained PDL CUDA Graph!
    {
        const std::tuple<const char*, int, int, int> pdl_cases[] = {
            {"gdn_qkvzba_m1",       1, 12352, 2048},
            {"qsa_qkv_idx_m1",      1,  9856, 2048},
            {"out_proj_m1",         1,  2048, 4096},
            {"cluster_hcdown_m9",   9,  272, 8192},
            {"cluster_hcdown_m16", 16,  272, 8192},
            {"cluster_hcdown_m17", 17,  272, 8192},
            {"cluster_hcdown_m24", 24,  272, 8192},
            {"cluster_hcdown_m32", 32,  272, 8192},
            {"cluster_fhcdown_m32",32,  256, 8192},
            {"cluster_odd269_m24", 24,  269, 8192},
            {"cluster_512_m32",    32,  512, 8192},
            {"tc2d_outproj_m17",   17, 2048, 4096},
            {"tc2d_outproj_m32",   32, 2048, 4096},
            {"tc2d_hcup_m32",      32, 8192,  256},
            {"tc2d_qkvz_m24",      24, 12288, 2048},
            {"tc2d_gdnba_m32",     32,   64, 2048},
            {"tc2d_shdown_m32",    32, 2048,  512},
        };
        for (const auto& [tag, m, n, k] : pdl_cases) {
            expect(gemm_bf16_supports_pdl(m, n, k),
                   std::string("expected gemm_bf16_supports_pdl==true for ") + tag);
            const size_t mn = static_cast<size_t>(m) * n;
            gemm_bf16(blas,
                      reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                      reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                      reinterpret_cast<__nv_bfloat16*>(d_y_ref.ptr),
                      m, n, k, d_ws.ptr, kWsBytes, stream, kSm120DefaultSms);
            std::vector<uint16_t> ref(mn), got(mn);
            CUDA_OK(cudaMemcpyAsync(ref.data(), d_y_ref.ptr, mn * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            for (bool pw : {false, true}) {
                for (bool pt : {false, true}) {
                    if (!pw && !pt) continue;
                    CUDA_OK(cudaMemsetAsync(d_y_got.ptr, 0, mn * 2, stream));
                    gemm_bf16_pdl(blas,
                                  reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                  reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                                  reinterpret_cast<__nv_bfloat16*>(d_y_got.ptr),
                                  m, n, k, d_ws.ptr, kWsBytes, stream, pw, pt, kSm120DefaultSms);
                    CUDA_OK(cudaGetLastError());
                    CUDA_OK(cudaMemcpyAsync(got.data(), d_y_got.ptr, mn * 2,
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaStreamSynchronize(stream));
                    if (m == 1) {
                        expect(got == ref, std::string("PDL changed BF16 bits for ") + tag);
                    }
                    // Chained overlapped launch (PDL) uses exact same K accumulation order -> must match within 1 ULP (exact for same kernel).
                    check_bf16_match(got, ref,
                                     std::string("gemm_bf16_pdl ") + tag +
                                         " w=" + std::to_string(pw) + " t=" + std::to_string(pt),
                                     0, 0.0f);
                }
            }
        }
        // Chained producer -> consumer overlapped launch (PDL) 20x alternating-overwrite CUDA Graph:
        // hop 1: [M, 8192] @ [256, 8192]^T -> [M, 256] (gemm_tc_cluster_v8_kernel with pdl_trigger=true)
        // hop 2: [M, 256] @ [8192, 256]^T -> [M, 8192] (gemm_tc_2dwarp_kernel with pdl_wait=true, pdl_trigger=true)
        // hop 3: [M, 8192] @ [272, 8192]^T -> [M, 272] (gemm_tc_cluster_v8_kernel with pdl_wait=true, pdl_trigger=true)
        for (int m : {9, 16, 17, 24, 32}) {
            const size_t x_cnt = static_cast<size_t>(m) * 8192;
            const size_t mid1_cnt = static_cast<size_t>(m) * 256;
            const size_t out_cnt = static_cast<size_t>(m) * 272;
            const auto xa = gen(x_cnt, +0.4f);
            const auto xb = gen(x_cnt, -0.4f);
            DevBuf<uint16_t> d_mid1(mid1_cnt), d_mid2(x_cnt), d_out(out_cnt);
            auto run_chain = [&](bool use_pdl) {
                gemm_bf16_pdl(blas,
                              reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                              reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                              reinterpret_cast<__nv_bfloat16*>(d_mid1.ptr),
                              m, 256, 8192, d_ws.ptr, kWsBytes, stream,
                              /*pdl_wait=*/false, /*pdl_trigger=*/use_pdl, kSm120DefaultSms);
                gemm_bf16_pdl(blas,
                              reinterpret_cast<const __nv_bfloat16*>(d_mid1.ptr),
                              reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                              reinterpret_cast<__nv_bfloat16*>(d_mid2.ptr),
                              m, 8192, 256, d_ws.ptr, kWsBytes, stream,
                              /*pdl_wait=*/use_pdl, /*pdl_trigger=*/use_pdl, kSm120DefaultSms);
                gemm_bf16_pdl(blas,
                              reinterpret_cast<const __nv_bfloat16*>(d_mid2.ptr),
                              reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                              reinterpret_cast<__nv_bfloat16*>(d_out.ptr),
                              m, 272, 8192, d_ws.ptr, kWsBytes, stream,
                              /*pdl_wait=*/use_pdl, /*pdl_trigger=*/use_pdl, kSm120DefaultSms);
            };
            CUDA_OK(cudaMemcpyAsync(d_x.ptr, xa.data(), x_cnt * 2, cudaMemcpyHostToDevice, stream));
            run_chain(false);
            const auto ref_a = d_out.download(stream);
            CUDA_OK(cudaMemcpyAsync(d_x.ptr, xb.data(), x_cnt * 2, cudaMemcpyHostToDevice, stream));
            run_chain(false);
            const auto ref_b = d_out.download(stream);
            expect(ref_a != ref_b, "cluster_v8 PDL chain patterns must differ M=" + std::to_string(m));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_chain(true);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            int bad = 0;
            for (int iter = 0; iter < 20; ++iter) {
                const bool is_a = (iter & 1) == 0;
                CUDA_OK(cudaMemcpyAsync(d_x.ptr, (is_a ? xa : xb).data(), x_cnt * 2,
                                        cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaGraphLaunch(exec, stream));
                if (d_out.download(stream) != (is_a ? ref_a : ref_b)) ++bad;
            }
            expect(bad == 0,
                   "cluster_v8 3-hop PDL 20x overwrite graph M=" + std::to_string(m) +
                       " mismatches=" + std::to_string(bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }

    // Compare raw BF16 bits with eight independent decode rows, including the
    // short-K and 16-byte-aligned fallbacks. Reuse the random weights above.
    const std::tuple<int, int, int> verify_cases[] = {
        {8192, 256, 0}, {64, 2048, 0}, {640, 2048, 0}, {9216, 2048, 0},
        {2048, 4096, 0}, {2048, 4096, 8}, {272, 8192, 0},
    };
    for (const auto& [n, k, offset] : verify_cases) {
        auto hx = gen(8 * k);
        // A single FP32 chain loses the unit term. Decode groups even and odd terms.
        for (int r = 0; r < 8; ++r) std::fill_n(hx.data() + r * k, 3, f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> first(k);
        first[0] = f32_to_bf16_bits(16777216.0f);
        first[1] = f32_to_bf16_bits(1.0f);
        first[2] = f32_to_bf16_bits(-16777216.0f);
        CUDA_OK(cudaMemcpyAsync(d_x.ptr + offset, hx.data(), hx.size() * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_w.ptr, first.data(), k * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream));
        const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + offset);
        const auto* w = reinterpret_cast<const __nv_bfloat16*>(d_w.ptr);
        auto* y = reinterpret_cast<__nv_bfloat16*>(d_y_got.ptr);
        auto* ar = reinterpret_cast<__nv_bfloat16*>(d_y_ref.ptr);
        for (int r = 0; r < 8; ++r) {
            gemm_bf16_pdl(blas, x + r * k, w, ar + r * n, 1, n, k,
                          nullptr, 0, stream, false, false);
        }
        CUDA_OK(cudaGetLastError());
        std::vector<uint16_t> ref(8 * n), got(8 * n + 16);
        CUDA_OK(cudaMemcpyAsync(ref.data(), ar, ref.size() * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        for (int m = 2; m <= 8; ++m) {
            const int mn = m * n;
            const size_t bytes = (mn + 16) * sizeof(uint16_t);
            for (int flags = 0; flags < 4; ++flags) {
                CUDA_OK(cudaMemsetAsync(y, 0xa5, bytes, stream));
                gemm_bf16_ar_verify_pdl(blas, x, w, y, m, n, k, nullptr, 0, stream,
                                        (flags & 1) != 0, (flags & 2) != 0);
                CUDA_OK(cudaGetLastError());
                CUDA_OK(cudaMemcpyAsync(got.data(), y, bytes, cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
                const auto tag = "gemm_bf16_ar_verify_pdl M=" + std::to_string(m) +
                    " N=" + std::to_string(n) + " K=" + std::to_string(k) +
                    " offset=" + std::to_string(offset) + " flags=" + std::to_string(flags);
                expect(std::equal(ref.begin(), ref.begin() + mn, got.begin()), tag + " differs from M=1");
                expect(std::count(got.begin() + mn, got.begin() + mn + 16, 0xa5a5) == 16,
                       tag + " wrote past output");
            }
        }
    }

    // Each independent AR group uses physical M=B, including its original
    // scalar/MMA selection and K partition. The final group can be padded
    // for the reference only. The candidate must leave the padding untouched.
    const std::tuple<int, int, int> batch_verify_cases[] = {
        {8191, 256, 0}, {2048, 512, 0}, {64, 2048, 0}, {640, 2048, 0},
        {1024, 2048, 0}, {9216, 2048, 0}, {9856, 2048, 0}, {12288, 2048, 0}, {12352, 2048, 0},
        {2048, 4096, 0}, {2048, 4096, 8}, {272, 8192, 0}, {257, 8192, 0},
    };
    for (const auto& [n, k, offset] : batch_verify_cases) {
        constexpr int rows = 40;
        auto hx = gen(rows * k);
        std::vector<uint16_t> probe(3 * k);
        // Cancellation in one lane, across 16 vs 4 MMA K-warps, and across
        // 2 vs 8 scalar K-warps. The remaining output channels use random W.
        for (int j = 0; j < 3; ++j) {
            const int stride = j == 0 ? 1 : (j == 1 ? 64 : 512);
            const int last = j == 1 ? 512 : stride * 2;
            if (last >= k) continue;
            probe[j * k] = f32_to_bf16_bits(16777216.0f);
            probe[j * k + stride] = f32_to_bf16_bits(1.0f);
            probe[j * k + last] = f32_to_bf16_bits(-16777216.0f);
            for (int r = 0; r < rows; ++r) {
                for (int c : {0, stride, last}) hx[r * k + c] = f32_to_bf16_bits(1.0f);
            }
        }
        CUDA_OK(cudaMemcpyAsync(d_x.ptr + offset, hx.data(), hx.size() * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_w.ptr, probe.data(), probe.size() * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream));
        const auto* x = reinterpret_cast<const __nv_bfloat16*>(d_x.ptr + offset);
        const auto* w = reinterpret_cast<const __nv_bfloat16*>(d_w.ptr);
        auto* y = reinterpret_cast<__nv_bfloat16*>(d_y_got.ptr);
        auto* ar = reinterpret_cast<__nv_bfloat16*>(d_y_ref.ptr);
        std::vector<uint16_t> ref(32 * n), got(32 * n + 16);
        for (int b : {2, 3, 4, 6, 8}) {
            for (int r = 0; r < 32; r += b) {
                gemm_bf16_pdl(blas, x + r * k, w, ar + r * n, b, n, k,
                              nullptr, 0, stream, false, false);
            }
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaMemcpyAsync(ref.data(), ar, ref.size() * sizeof(uint16_t),
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            for (int m : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 20, 24, 28, 31, 32}) {
                if (offset && m % b) continue;
                const int mn = m * n;
                const size_t bytes = (mn + 16) * sizeof(uint16_t);
                for (int flags = 0; flags < 4; ++flags) {
                    CUDA_OK(cudaMemsetAsync(y, 0xa5, bytes, stream));
                    gemm_bf16_batched_ar_verify_pdl(blas, x, w, y, m, n, k, nullptr, 0,
                                                    stream, (flags & 1) != 0, (flags & 2) != 0, b);
                    CUDA_OK(cudaGetLastError());
                    CUDA_OK(cudaMemcpyAsync(got.data(), y, bytes, cudaMemcpyDeviceToHost, stream));
                    CUDA_OK(cudaStreamSynchronize(stream));
                    const auto tag = "batched AR verify B=" + std::to_string(b) +
                        " M=" + std::to_string(m) + " N=" + std::to_string(n) +
                        " K=" + std::to_string(k) + " offset=" + std::to_string(offset) +
                        " flags=" + std::to_string(flags);
                    expect(std::equal(ref.begin(), ref.begin() + mn, got.begin()), tag + " differs from AR");
                    expect(std::count(got.begin() + mn, got.begin() + mn + 16, 0xa5a5) == 16,
                           tag + " wrote past output");
                }
            }
        }
    }

    cublasDestroy(blas);
    std::cout << "[PASS] gpu_gemm_bf16_m1_64 (18 shapes x 17 M-values vs cublasGemmEx + vec-store 0-ULP + M=9..32 cluster_v8/2D PDL 20x graphs)\n";
}

void test_sampler_safety_and_determinism_gpu(cudaStream_t stream, int part = 0) {
    constexpr int kV = kQwen4VocabSize;  // 248320
    constexpr uint16_t kBfNan = 0x7FC0u;
    constexpr uint16_t kBfPosInf = 0x7F80u;
    constexpr uint16_t kBfNegInf = 0xFF80u;
    constexpr uint16_t kBfMaxFin = 0x7F7Fu; // ~3.3895e38 (overflows FP32 when divided by 0.01f)
    constexpr uint16_t kBfZero = 0x0000u;
    constexpr uint16_t kBfNegZero = 0x8000u;

    auto check_in_vocab = [&](int32_t tok, int vocab, const std::string& tag) {
        expect(tok >= 0 && tok < vocab,
               tag + ": token out of [0, " + std::to_string(vocab) + "), got " + std::to_string(tok));
    };

    // Build 8 adversarial full-vocab (V = 248320) rows (8 * 248320 * 2B = 3.8 MiB VRAM):
    //   row 0: all NaN
    //   row 1: 50% NaN + finite peak at 123456 (tie at 200000 -> lower ID 123456 wins)
    //   row 2: single +Inf at 248319 (last vocab ID), rest finite/NaN/-Inf
    //   row 3: multi +Inf at {17, 99999, 240000}, rest finite
    //   row 4: all -Inf (all-masked)
    //   row 5: sparse finite {500, 12000, 248310}, rest -Inf
    //   row 6: all equal (-0.0f / +0.0f mix -> all equal 0.0)
    //   row 7: huge finite BF16 (kBfMaxFin at 7777 and 8888, rest -5.0f -> overflows FP32 / 0.01f)
    constexpr int kAdvB = 8;
    std::vector<uint16_t> h_adv(static_cast<size_t>(kAdvB) * kV, kBfZero);
    std::mt19937 rng(202626);
    std::uniform_real_distribution<float> udist(-4.0f, 4.0f);
    for (int i = 0; i < kV; ++i) {
        h_adv[0 * kV + i] = kBfNan;
        h_adv[1 * kV + i] = (i & 1) ? kBfNan : f32_to_bf16_bits(-2.0f + 0.00001f * (i % 100));
        h_adv[2 * kV + i] = (i % 3 == 0) ? kBfNan : ((i % 3 == 1) ? kBfNegInf : f32_to_bf16_bits(udist(rng)));
        h_adv[3 * kV + i] = f32_to_bf16_bits(udist(rng));
        h_adv[4 * kV + i] = kBfNegInf;
        h_adv[5 * kV + i] = kBfNegInf;
        h_adv[6 * kV + i] = (i & 1) ? kBfNegZero : kBfZero;
        h_adv[7 * kV + i] = f32_to_bf16_bits(-5.0f);
    }
    h_adv[1 * kV + 123456] = f32_to_bf16_bits(9.5f);
    h_adv[1 * kV + 200000] = f32_to_bf16_bits(9.5f);
    h_adv[2 * kV + 248319] = kBfPosInf;
    h_adv[3 * kV + 17] = kBfPosInf;
    h_adv[3 * kV + 99999] = kBfPosInf;
    h_adv[3 * kV + 240000] = kBfPosInf;
    h_adv[5 * kV + 500] = f32_to_bf16_bits(2.0f);
    h_adv[5 * kV + 12000] = f32_to_bf16_bits(3.5f);
    h_adv[5 * kV + 248310] = f32_to_bf16_bits(1.0f);
    h_adv[7 * kV + 7777] = kBfMaxFin;
    h_adv[7 * kV + 8888] = kBfMaxFin;

    DevBuf<uint16_t> d_adv(h_adv.size());
    d_adv.upload(h_adv, stream);
    DevBuf<int32_t> d_out(kAdvB);
    DevBuf<float> d_pvals(static_cast<size_t>(kAdvB) * kSamplerBlocksPerRow);
    DevBuf<int32_t> d_pids(static_cast<size_t>(kAdvB) * kSamplerBlocksPerRow);

    // 1. Greedy argmax on all 8 adversarial full-vocab rows (32B-aligned) + determinism check.
    if (part == 0 || part == 1) {
        launch_greedy_argmax_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_adv.ptr), d_out.ptr,
            d_pvals.ptr, d_pids.ptr, kAdvB, kV, kSamplerBlocksPerRow, stream);
        CUDA_OK(cudaGetLastError());
        const auto g1 = d_out.download(stream);
        launch_greedy_argmax_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_adv.ptr), d_out.ptr,
            d_pvals.ptr, d_pids.ptr, kAdvB, kV, kSamplerBlocksPerRow, stream);
        const auto g2 = d_out.download(stream);
        expect(g1 == g2, "greedy_argmax adversarial must be 100% deterministic");
        for (int r = 0; r < kAdvB; ++r) check_in_vocab(g1[r], kV, "greedy adv r=" + std::to_string(r));
        expect(g1[0] == 0, "greedy all-NaN -> 0, got " + std::to_string(g1[0]));
        expect(g1[1] == 123456, "greedy NaN+tie -> 123456, got " + std::to_string(g1[1]));
        expect(g1[2] == 248319, "greedy single +Inf -> 248319, got " + std::to_string(g1[2]));
        expect(g1[3] == 17, "greedy multi +Inf -> lowest ID 17, got " + std::to_string(g1[3]));
        expect(g1[4] == 0, "greedy all -Inf -> 0, got " + std::to_string(g1[4]));
        expect(g1[5] == 12000, "greedy sparse finite -> 12000, got " + std::to_string(g1[5]));
        expect(g1[6] == 0, "greedy all-equal +-0 -> 0, got " + std::to_string(g1[6]));
        expect(g1[7] == 7777, "greedy max finite tie -> 7777, got " + std::to_string(g1[7]));
    }
    // Also test odd vocab tail (V = 259) and unaligned pointer (+1 BF16) on all-NaN and +Inf.
    if (part == 0 || part == 1) {
        const int oddV = 259;
        std::vector<uint16_t> odd_buf(oddV + 1, kBfNan);
        DevBuf<uint16_t> d_odd(odd_buf.size());
        DevBuf<int32_t> d_odd_out(1);
        d_odd.upload(odd_buf, stream);
        launch_greedy_argmax_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_odd.ptr + 1), d_odd_out.ptr,
            d_pvals.ptr, d_pids.ptr, 1, oddV, 4, stream);
        expect(d_odd_out.download(stream)[0] == 0, "greedy odd unaligned all-NaN -> 0");
        odd_buf[1 + 258] = kBfPosInf;
        d_odd.upload(odd_buf, stream);
        launch_greedy_argmax_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_odd.ptr + 1), d_odd_out.ptr,
            d_pvals.ptr, d_pids.ptr, 1, oddV, 4, stream);
        expect(d_odd_out.download(stream)[0] == 258, "greedy odd unaligned +Inf tail -> 258");
    }

    // 2. Single-row launch_sample_bf16 across greedy, fast top-k, radix top-k/top-p/min-p,
    //    temperature (0.0, 0.01, 0.8), and repetition/frequency/presence penalties on ALL 8 adversarial rows!
    if (part == 0 || part == 2) {
        const auto ws_layout = plan_sampler_workspace(kV, kSamplerBlocksPerRow);
        DevBuf<uint8_t> d_ws(ws_layout.total_bytes);
        DevBuf<int32_t> d_tok(1);
        std::vector<int32_t> prompt_ids = {0, 17, 500, 7777, 123456};
        std::vector<int32_t> output_ids = {17, 17, 12000, 123456, 248319};
        DevBuf<int32_t> d_prompt(prompt_ids.size()), d_output(output_ids.size());
        d_prompt.upload(prompt_ids, stream);
        d_output.upload(output_ids, stream);

        const std::vector<SamplingConfig> cfgs = {
            // 0: pure greedy
            SamplingConfig{0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f},
            // 1: penalized greedy (rep + freq + pres)
            SamplingConfig{0.0f, 0, 1.0f, 0.0f, 1.5f, 0.4f, 0.6f},
            // 2: fast top-k=32 + top-p=0.9 + small temp=0.01 (overflow stress)
            SamplingConfig{0.01f, 32, 0.9f, 0.0f, 1.0f, 0.0f, 0.0f},
            // 3: radix top-k=128 + top-p=0.85 + min_p=0.05 + temp=0.7 + all penalties
            SamplingConfig{0.7f, 128, 0.85f, 0.05f, 1.3f, 0.5f, 0.3f},
            // 4: radix top-k=0 (full vocab) + top-p=0.5 + temp=1.2
            SamplingConfig{1.2f, 0, 0.5f, 0.0f, 1.0f, 0.0f, 0.0f},
        };
        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            for (int r = 0; r < kAdvB; ++r) {
                const auto* row_ptr = reinterpret_cast<const __nv_bfloat16*>(
                    d_adv.ptr + static_cast<size_t>(r) * kV);
                launch_sample_bf16(row_ptr, d_tok.ptr, cfgs[ci],
                                   d_prompt.ptr, static_cast<int>(prompt_ids.size()),
                                   d_output.ptr, static_cast<int>(output_ids.size()),
                                   0.37, kV, d_ws.ptr, ws_layout.total_bytes, stream);
                CUDA_OK(cudaGetLastError());
                const int32_t t1 = d_tok.download(stream)[0];
                int32_t t2 = t1;
                if (part == 0) {
                    launch_sample_bf16(row_ptr, d_tok.ptr, cfgs[ci],
                                       d_prompt.ptr, static_cast<int>(prompt_ids.size()),
                                       d_output.ptr, static_cast<int>(output_ids.size()),
                                       0.37, kV, d_ws.ptr, ws_layout.total_bytes, stream);
                    t2 = d_tok.download(stream)[0];
                }
                const std::string tag = "sample_bf16 cfg=" + std::to_string(ci) + " r=" + std::to_string(r);
                check_in_vocab(t1, kV, tag);
                expect(t1 == t2, tag + ": nondeterministic (" + std::to_string(t1) + " vs " + std::to_string(t2) + ")");
                if (r == 0 || r == 4) {
                    expect(t1 == 0, tag + ": all-NaN/all-masked must emit 0, got " + std::to_string(t1));
                } else if (r == 2) {
                    expect(t1 == 248319, tag + ": single +Inf must emit 248319, got " + std::to_string(t1));
                } else if (r == 3) {
                    expect(t1 == 17 || t1 == 99999 || t1 == 240000,
                           tag + ": multi +Inf must emit one of {17,99999,240000}, got " + std::to_string(t1));
                } else if (r == 5) {
                    expect(t1 == 500 || t1 == 12000 || t1 == 248310,
                           tag + ": sparse finite must emit one of {500,12000,248310}, got " + std::to_string(t1));
                } else if (r == 7 && ci != 1 && ci != 3) {
                    expect(t1 == 7777 || t1 == 8888,
                           tag + ": huge finite overflow must emit 7777 or 8888, got " + std::to_string(t1));
                }
            }
        }
    }

    // 3. Batched launch_sample_bf16_batched on all 8 adversarial full-vocab rows (fast topk + radix + NaN temp/u)
    //    AND 10x CUDA Graph determinism!
    if (part == 0 || part == 3) {
        const auto bws = plan_batched_sampler_workspace(kAdvB, kV, /*include_radix_fallback=*/true);
        DevBuf<uint8_t> d_bws(bws.total_bytes);
        const float qnan_f = std::numeric_limits<float>::quiet_NaN();
        const double qnan_d = std::numeric_limits<double>::quiet_NaN();
        std::vector<float> h_temp = {0.7f, 0.7f, 0.5f, 0.8f, 0.7f, 0.7f, qnan_f, 0.01f};
        std::vector<int32_t> h_topk = {64, 32, 0, 128, 64, 16, 64, 64}; // mixes fast<=64 and radix (0, 128)
        std::vector<float> h_topp = {0.9f, 0.8f, 0.9f, 0.7f, 0.9f, 0.95f, 0.9f, 0.9f};
        std::vector<double> h_u = {qnan_d, -0.5, 0.5, 0.4, 2.0, 0.5, 0.5, 0.49};
        DevBuf<float> d_temp(kAdvB), d_topp(kAdvB);
        DevBuf<int32_t> d_topk(kAdvB);
        DevBuf<double> d_u(kAdvB);
        d_temp.upload(h_temp, stream);
        d_topk.upload(h_topk, stream);
        d_topp.upload(h_topp, stream);
        d_u.upload(h_u, stream);

        launch_sample_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_adv.ptr), d_out.ptr,
            d_temp.ptr, d_topk.ptr, d_topp.ptr, d_u.ptr,
            kAdvB, kV, d_bws.ptr, bws.total_bytes, stream, /*allow_radix_fallback=*/true);
        CUDA_OK(cudaGetLastError());
        const auto b1 = d_out.download(stream);
        for (int r = 0; r < kAdvB; ++r) check_in_vocab(b1[r], kV, "batched adv r=" + std::to_string(r));
        expect(b1[0] == 0, "batched all-NaN -> 0");
        expect(b1[2] == 248319, "batched radix single +Inf -> 248319");
        expect(b1[3] == 17 || b1[3] == 99999 || b1[3] == 240000, "batched radix multi +Inf");
        expect(b1[4] == 0, "batched all -Inf -> 0");
        expect(b1[5] == 500 || b1[5] == 12000 || b1[5] == 248310, "batched sparse finite");
        expect(b1[6] == 0, "batched NaN temp all-equal -> greedy 0");
        expect(b1[7] == 7777 || b1[7] == 8888, "batched huge finite overflow");

        // 10x CUDA Graph determinism on fast path (allow_radix_fallback=false, all top_k<=64)
        h_topk[2] = 64;
        h_topk[3] = 64;
        d_topk.upload(h_topk, stream);
        launch_sample_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_adv.ptr), d_out.ptr,
            d_temp.ptr, d_topk.ptr, d_topp.ptr, d_u.ptr,
            kAdvB, kV, d_bws.ptr, bws.total_bytes, stream, /*allow_radix_fallback=*/false);
        const auto ref_g = d_out.download(stream);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_sample_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_adv.ptr), d_out.ptr,
            d_temp.ptr, d_topk.ptr, d_topp.ptr, d_u.ptr,
            kAdvB, kV, d_bws.ptr, bws.total_bytes, stream, /*allow_radix_fallback=*/false);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        const int graph_iters = (part == 0) ? 10 : 1;
        for (int it = 0; it < graph_iters; ++it) {
            CUDA_OK(cudaGraphLaunch(exec, stream));
            expect(d_out.download(stream) == ref_g, "batched graph determinism iter=" + std::to_string(it));
        }
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    // 4. Direct Top-K sampler (launch_sample_from_topk_f32_batched) + MTP verify (both full-vocab
    //    launch_mtp_verify_stochastic_bf16 and direct launch_mtp_verify_stochastic_from_topk_f32):
    //    adversarial safety + exact match vs CPU reference!
    if (part == 0 || part == 4) {
        constexpr int kKMax = 64;
        constexpr int kB = 4;
        constexpr int kDraftLen = 3; // 4 steps: 0..3
        constexpr int kRows = kB * (kDraftLen + 1); // 16 rows
        const float qnan_f = std::numeric_limits<float>::quiet_NaN();
        const float pinf_f = std::numeric_limits<float>::infinity();
        const float ninf_f = -std::numeric_limits<float>::infinity();

        // 4a. Direct sample_from_topk_f32_batched on 8 adversarial rows:
        //   0: all NaN; 1: leading NaNs + unsorted finite; 2: single +Inf; 3: multi +Inf;
        //   4: all -Inf; 5: out-of-vocab IDs (-5, kV, 999999) + 1 valid; 6: all equal; 7: 3e38/0.01 overflow
        std::vector<float> h_tkv(static_cast<size_t>(kAdvB) * kKMax, ninf_f);
        std::vector<int32_t> h_tki(static_cast<size_t>(kAdvB) * kKMax, 0);
        for (int i = 0; i < kKMax; ++i) {
            h_tkv[0 * kKMax + i] = qnan_f; h_tki[0 * kKMax + i] = i;
            h_tkv[1 * kKMax + i] = (i < 10) ? qnan_f : (static_cast<float>(i) * 0.1f);
            h_tki[1 * kKMax + i] = 1000 + i;
            h_tkv[2 * kKMax + i] = (i == 5) ? pinf_f : 1.0f; h_tki[2 * kKMax + i] = 500 + i;
            h_tkv[3 * kKMax + i] = (i == 2 || i == 7) ? pinf_f : 0.0f; h_tki[3 * kKMax + i] = 700 + i;
            h_tkv[4 * kKMax + i] = ninf_f; h_tki[4 * kKMax + i] = 300 + i;
            h_tkv[5 * kKMax + i] = 5.0f; h_tki[5 * kKMax + i] = (i == 3) ? 4242 : ((i & 1) ? -5 : (kV + i));
            h_tkv[6 * kKMax + i] = 2.0f; h_tki[6 * kKMax + i] = 2000 + (kKMax - 1 - i);
            h_tkv[7 * kKMax + i] = (i < 2) ? 3.38e38f : -1.0f; h_tki[7 * kKMax + i] = 9000 + i;
        }
        std::vector<float> h_t(kAdvB, 0.7f), h_p(kAdvB, 0.9f);
        h_t[7] = 0.01f;
        std::vector<int32_t> h_k(kAdvB, kKMax);
        std::vector<double> h_u(kAdvB, 0.42);
        DevBuf<float> d_tkv(h_tkv.size()), d_t(kAdvB), d_p(kAdvB);
        DevBuf<int32_t> d_tki(h_tki.size()), d_k(kAdvB), d_to(kAdvB);
        DevBuf<double> d_u(kAdvB);
        d_tkv.upload(h_tkv, stream); d_tki.upload(h_tki, stream);
        d_t.upload(h_t, stream); d_k.upload(h_k, stream);
        d_p.upload(h_p, stream); d_u.upload(h_u, stream);

        launch_sample_from_topk_f32_batched(
            d_tkv.ptr, d_tki.ptr, d_to.ptr, d_t.ptr, d_k.ptr, d_p.ptr, d_u.ptr,
            kAdvB, kKMax, kV, stream);
        CUDA_OK(cudaGetLastError());
        const auto s1 = d_to.download(stream);
        launch_sample_from_topk_f32_batched(
            d_tkv.ptr, d_tki.ptr, d_to.ptr, d_t.ptr, d_k.ptr, d_p.ptr, d_u.ptr,
            kAdvB, kKMax, kV, stream);
        const auto s2 = d_to.download(stream);
        expect(s1 == s2, "sample_from_topk_f32 adversarial must be deterministic");
        for (int r = 0; r < kAdvB; ++r) check_in_vocab(s1[r], kV, "from_topk adv r=" + std::to_string(r));
        expect(s1[0] == 0, "from_topk all-NaN -> 0");
        expect(s1[1] >= 1010 && s1[1] < 1064, "from_topk leading-NaN must skip NaN slots");
        expect(s1[2] == 505, "from_topk single +Inf -> 505");
        expect(s1[3] == 702 || s1[3] == 707, "from_topk multi +Inf -> 702 or 707");
        expect(s1[4] == 0, "from_topk all -Inf -> 0");
        expect(s1[5] == 4242, "from_topk out-of-vocab IDs filtered -> 4242");
        expect(s1[6] >= 2000 && s1[6] < 2064, "from_topk all-equal in support");
        expect(s1[7] == 9000 || s1[7] == 9001, "from_topk huge finite overflow -> 9000 or 9001");

        // 4b. MTP verify stochastic (full-vocab fast+radix AND direct top-k) on adversarial + normal cases!
        constexpr int kSmallV = 1024;
        std::vector<uint16_t> h_mlog(static_cast<size_t>(kRows) * kSmallV, kBfNegInf);
        std::vector<float> h_mtkv(static_cast<size_t>(kRows) * kKMax, ninf_f);
        std::vector<int32_t> h_mtki(static_cast<size_t>(kRows) * kKMax, 0);
        // Lane 0: all NaN across all steps; draft has out-of-vocab -7 -> must reject and emit 0!
        // Lane 1: single +Inf at token (100 + step) -> draft matches steps 0,1, mismatches step 2 -> accepted=2, emitted=102!
        // Lane 2: all -Inf (all-masked) with top_k=0 (radix fallback!), draft={0, 5, 0} -> accepts step 0 (0==0), rejects step 1 (5!=0), emitted=0!
        // Lane 3: normal finite logits (random), test exact bit-for-bit match between full-vocab and from_topk!
        std::normal_distribution<float> ndist(0.0f, 2.5f);
        for (int step = 0; step <= kDraftLen; ++step) {
            for (int b = 0; b < kB; ++b) {
                const int row = step * kB + b;
                uint16_t* rp = h_mlog.data() + static_cast<size_t>(row) * kSmallV;
                if (b == 0) {
                    std::fill_n(rp, kSmallV, kBfNan);
                } else if (b == 1) {
                    for (int i = 0; i < kSmallV; ++i) rp[i] = f32_to_bf16_bits(-2.0f);
                    rp[100 + step] = kBfPosInf;
                } else if (b == 2) {
                    std::fill_n(rp, kSmallV, kBfNegInf);
                } else {
                    for (int i = 0; i < kSmallV; ++i) rp[i] = f32_to_bf16_bits(ndist(rng));
                }
                // Build exact top-64 descending for from_topk comparison
                std::vector<std::pair<float, int32_t>> pairs;
                pairs.reserve(kSmallV);
                for (int i = 0; i < kSmallV; ++i) {
                    float v = bf16_bits_to_f32(rp[i]);
                    if (!std::isnan(v)) {
                        if (v == 0.0f) v = 0.0f;
                        pairs.push_back({v, i});
                    }
                }
                std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& c) {
                    return (a.first > c.first) || (a.first == c.first && a.second < c.second);
                });
                for (int i = 0; i < kKMax; ++i) {
                    if (i < static_cast<int>(pairs.size())) {
                        h_mtkv[static_cast<size_t>(row) * kKMax + i] = pairs[i].first;
                        h_mtki[static_cast<size_t>(row) * kKMax + i] = pairs[i].second;
                    } else {
                        h_mtkv[static_cast<size_t>(row) * kKMax + i] = qnan_f;
                        h_mtki[static_cast<size_t>(row) * kKMax + i] = 0;
                    }
                }
            }
        }
        std::vector<int32_t> h_draft = {
            -7, 999999, 0,       // lane 0 (out-of-vocab draft on all-NaN)
            100, 101, 555,       // lane 1 (matches +Inf on steps 0,1, mismatches step 2)
            0, 5, 0,             // lane 2 (all-masked radix: step 0 matches 0, step 1 rejects 5)
            h_mtki[3 * kKMax], h_mtki[(kB + 3) * kKMax], h_mtki[(2 * kB + 3) * kKMax] // lane 3
        };
        std::vector<float> h_mt = {0.7f, 0.8f, 0.7f, 0.7f};
        std::vector<int32_t> h_mk = {64, 64, 0, 64}; // lane 2 uses radix fallback!
        std::vector<float> h_mp = {0.9f, 0.9f, 0.9f, 0.9f};
        std::vector<double> h_ua(kB * kDraftLen, 0.15);
        std::vector<double> h_us(kB * (kDraftLen + 1), 0.33);

        const auto mws = plan_batched_sampler_workspace(kRows, kSmallV, true);
        DevBuf<uint16_t> d_mlog(h_mlog.size());
        DevBuf<float> d_mtkv(h_mtkv.size()), d_mt(kB), d_mp(kB);
        DevBuf<int32_t> d_mtki(h_mtki.size()), d_draft(h_draft.size()), d_mk(kB);
        DevBuf<double> d_ua(h_ua.size()), d_us(h_us.size());
        DevBuf<uint8_t> d_mws(mws.total_bytes);
        DevBuf<MtpVerifyDeviceOutput> d_mout_full(kB), d_mout_topk(kB);
        d_mlog.upload(h_mlog, stream); d_mtkv.upload(h_mtkv, stream); d_mtki.upload(h_mtki, stream);
        d_draft.upload(h_draft, stream); d_mt.upload(h_mt, stream); d_mk.upload(h_mk, stream);
        d_mp.upload(h_mp, stream); d_ua.upload(h_ua, stream); d_us.upload(h_us, stream);

        launch_mtp_verify_stochastic_bf16(
            reinterpret_cast<const __nv_bfloat16*>(d_mlog.ptr), d_draft.ptr,
            d_mt.ptr, d_mk.ptr, d_mp.ptr, d_ua.ptr, d_us.ptr, d_mout_full.ptr,
            kB, kDraftLen, kSmallV, d_mws.ptr, mws.total_bytes, stream, kB, /*allow_radix_fallback=*/true);
        CUDA_OK(cudaGetLastError());
        const auto res_full = d_mout_full.download(stream);

        // Run direct topk verify with lane 2 switched to k=64 too (from_topk requires 1<=k<=64)
        h_mk[2] = 64;
        d_mk.upload(h_mk, stream);
        launch_mtp_verify_stochastic_from_topk_f32(
            d_mtkv.ptr, d_mtki.ptr, d_draft.ptr,
            d_mt.ptr, d_mk.ptr, d_mp.ptr, d_ua.ptr, d_us.ptr, d_mout_topk.ptr,
            kB, kDraftLen, kKMax, kSmallV, stream, kB);
        CUDA_OK(cudaGetLastError());
        const auto res_topk = d_mout_topk.download(stream);

        // Verify all committed tokens in [0, kSmallV), exact safety & full-vs-topk consistency!
        for (int b = 0; b < kB; ++b) {
            for (const auto& [lbl, r] : std::vector<std::pair<std::string, MtpVerifyDeviceOutput>>{
                     {"mtp_full", res_full[b]}, {"mtp_topk", res_topk[b]}}) {
                check_in_vocab(r.emitted_token, kSmallV, lbl + " b=" + std::to_string(b) + " emitted");
                for (int i = 0; i <= r.accepted; ++i) {
                    check_in_vocab(r.committed_tokens[i], kSmallV,
                                   lbl + " b=" + std::to_string(b) + " comm[" + std::to_string(i) + "]");
                }
            }
        }
        // Lane 0 (all-NaN, draft=-7): accepted=0, emitted=0
        expect(res_full[0].accepted == 0 && res_full[0].emitted_token == 0, "mtp_full all-NaN -> acc=0, tok=0");
        expect(res_topk[0].accepted == 0 && res_topk[0].emitted_token == 0, "mtp_topk all-NaN -> acc=0, tok=0");
        // Lane 1 (+Inf): accepted=2, emitted=102
        expect(res_full[1].accepted == 2 && res_full[1].emitted_token == 102, "mtp_full +Inf -> acc=2, tok=102");
        expect(res_topk[1].accepted == 2 && res_topk[1].emitted_token == 102, "mtp_topk +Inf -> acc=2, tok=102");
        // Lane 2 (all-masked): accepted=1 (draft[0]==0 accepted, draft[1]==5 rejected), emitted=0
        expect(res_full[2].accepted == 1 && res_full[2].emitted_token == 0, "mtp_full radix all-masked -> acc=1, tok=0");
        expect(res_topk[2].accepted == 1 && res_topk[2].emitted_token == 0, "mtp_topk all-masked -> acc=1, tok=0");
        // Lane 3 (normal finite): full-vocab and direct from_topk must match bit-for-bit!
        expect(res_full[3].accepted == res_topk[3].accepted &&
               res_full[3].emitted_token == res_topk[3].emitted_token,
               "mtp full vs from_topk parity mismatch on lane 3");
    }

    // 5. Bit-exact match of sample_bf16_batched and sample_from_topk_f32_batched vs sample_bf16_cpu
    //    across 64 random rows (temp=0, 0.3, 0.7, 1.3; top_k=1, 8, 32, 64; top_p=0.5, 0.9, 1.0).
    if (part == 0 || part == 5) {
        constexpr int kTestV = 1024;
        constexpr int kTestB = 32;
        constexpr int kKMax = 64;
        std::normal_distribution<float> ndist(0.0f, 2.0f);
        std::vector<uint16_t> h_log(static_cast<size_t>(kTestB) * kTestV);
        std::vector<float> h_tkv(static_cast<size_t>(kTestB) * kKMax);
        std::vector<int32_t> h_tki(static_cast<size_t>(kTestB) * kKMax);
        std::vector<float> h_t(kTestB), h_p(kTestB);
        std::vector<int32_t> h_k(kTestB), cpu_ref(kTestB);
        std::vector<double> h_u(kTestB);
        const float temps[4] = {0.0f, 0.3f, 0.7f, 1.3f};
        const int32_t ks[4] = {1, 8, 32, 64};
        const float ps[3] = {0.5f, 0.9f, 1.0f};
        for (int b = 0; b < kTestB; ++b) {
            uint16_t* rp = h_log.data() + static_cast<size_t>(b) * kTestV;
            std::vector<std::pair<float, int32_t>> pairs(kTestV);
            for (int i = 0; i < kTestV; ++i) {
                rp[i] = f32_to_bf16_bits(ndist(rng));
                float v = bf16_bits_to_f32(rp[i]);
                if (v == 0.0f) v = 0.0f;
                pairs[i] = {v, i};
            }
            std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& c) {
                return (a.first > c.first) || (a.first == c.first && a.second < c.second);
            });
            for (int i = 0; i < kKMax; ++i) {
                h_tkv[static_cast<size_t>(b) * kKMax + i] = pairs[i].first;
                h_tki[static_cast<size_t>(b) * kKMax + i] = pairs[i].second;
            }
            h_t[b] = temps[b % 4];
            h_k[b] = ks[(b / 4) % 4];
            h_p[b] = ps[b % 3];
            h_u[b] = 0.03 + 0.029 * b;
            SamplingConfig cfg{};
            cfg.temperature = h_t[b];
            cfg.top_k = h_k[b];
            cfg.top_p = h_p[b];
            cpu_ref[b] = sample_bf16_cpu(
                std::span<const uint16_t>(rp, kTestV), cfg, h_u[b]);
        }
        const auto bws = plan_batched_sampler_workspace(kTestB, kTestV, false);
        DevBuf<uint16_t> d_log(h_log.size());
        DevBuf<float> d_tkv(h_tkv.size()), d_t(kTestB), d_p(kTestB);
        DevBuf<int32_t> d_tki(h_tki.size()), d_k(kTestB), d_o1(kTestB), d_o2(kTestB);
        DevBuf<double> d_u(kTestB);
        DevBuf<uint8_t> d_bws(bws.total_bytes);
        d_log.upload(h_log, stream); d_tkv.upload(h_tkv, stream); d_tki.upload(h_tki, stream);
        d_t.upload(h_t, stream); d_k.upload(h_k, stream); d_p.upload(h_p, stream); d_u.upload(h_u, stream);

        launch_sample_bf16_batched(
            reinterpret_cast<const __nv_bfloat16*>(d_log.ptr), d_o1.ptr,
            d_t.ptr, d_k.ptr, d_p.ptr, d_u.ptr, kTestB, kTestV,
            d_bws.ptr, bws.total_bytes, stream, false);
        launch_sample_from_topk_f32_batched(
            d_tkv.ptr, d_tki.ptr, d_o2.ptr,
            d_t.ptr, d_k.ptr, d_p.ptr, d_u.ptr, kTestB, kKMax, kTestV, stream);
        CUDA_OK(cudaGetLastError());
        const auto got1 = d_o1.download(stream);
        const auto got2 = d_o2.download(stream);
        int mm1 = 0, mm2 = 0;
        for (int b = 0; b < kTestB; ++b) {
            if (got1[b] != cpu_ref[b]) ++mm1;
            if (got2[b] != cpu_ref[b]) ++mm2;
        }
        expect(mm1 == 0, "sample_bf16_batched vs CPU mismatches=" + std::to_string(mm1));
        expect(mm2 == 0, "sample_from_topk_f32_batched vs CPU mismatches=" + std::to_string(mm2));
    }

    std::cout << "[PASS] gpu_sampler_safety_and_determinism (V=248320 NaN/+Inf/-Inf/equal/overflow/masked + penalties + MTP + CPU parity + 10x graph)\n";
}

void test_hc_ple_pdl_chaining_gpu(cudaStream_t stream) {
    constexpr int kH = kHcHiddenSize;    // 2048
    constexpr int kS = kHcCount;         // 4
    constexpr int kD = kHcDim;           // 8192
    constexpr int kR = kHcLowRank;       // 256
    constexpr int kP = kHcPackedRows;    // 272
    constexpr int kSL = kPleHistoryLen;  // 9
    constexpr int kKV = kD + kH;         // 10240

    std::mt19937 rng(20261225);
    std::normal_distribution<float> dist(0.0f, 0.45f);
    auto gen = [&](size_t n, float shift = 0.0f) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_bf16_bits(dist(rng) + shift);
        return v;
    };

    // Reuse weights across all M={1,2,3,4,6,8} (< 14 MiB total VRAM).
    const auto h_dw = gen(static_cast<size_t>(kP) * kD);
    const auto h_uw = gen(static_cast<size_t>(kD) * kR);
    const auto h_nw = gen(kD);
    const auto h_nk = gen(kD);
    const auto h_nq = gen(kD);
    const auto h_nc = gen(kD);
    const auto h_cw = gen(static_cast<size_t>(kD) * kPleKernelSize);
    DevBuf<uint16_t> d_dw(h_dw.size()), d_uw(h_uw.size()), d_nw(h_nw.size()),
        d_nk(h_nk.size()), d_nq(h_nq.size()), d_nc(h_nc.size()), d_cw(h_cw.size());
    d_dw.upload(h_dw, stream);
    d_uw.upload(h_uw, stream);
    d_nw.upload(h_nw, stream);
    d_nk.upload(h_nk, stream);
    d_nq.upload(h_nq, stream);
    d_nc.upload(h_nc, stream);
    d_cw.upload(h_cw, stream);

    // 1. Chained HC overlapped launch (PDL) test: hc_combine_norm_down_fused_pdl -> hc_silu_up_gate_mix_fused_pdl
    //    (plus chained 2nd-hop down_fused_pdl with pdl_wait=true -> up_fused_pdl!)
    //    across M = {1, 2, 3, 4, 6, 8, 17, 32, 33, 48, 64}, comparing bit-for-bit against non-PDL + 20x graph!
    for (int M : {1, 2, 3, 4, 6, 8, 17, 32, 33, 48, 64}) {
        for (bool has_sh : {false, true}) {
            const auto res_a = gen(static_cast<size_t>(M) * kD, +0.4f);
            const auto res_b = gen(static_cast<size_t>(M) * kD, -0.4f);
            const auto rt_a = gen(static_cast<size_t>(M) * kH, +0.25f);
            const auto rt_b = gen(static_cast<size_t>(M) * kH, -0.25f);
            const auto sh_a = gen(static_cast<size_t>(M) * kH, -0.3f);
            const auto sh_b = gen(static_cast<size_t>(M) * kH, +0.3f);
            const auto sg_a = gen(static_cast<size_t>(M), +0.6f);
            const auto sg_b = gen(static_cast<size_t>(M), -0.6f);
            const auto inj_a = gen(static_cast<size_t>(M) * kP, +0.35f);
            const auto inj_b = gen(static_cast<size_t>(M) * kP, -0.35f);

            DevBuf<uint16_t> d_res(res_a.size()), d_rt(rt_a.size()), d_sh(sh_a.size()),
                d_sg(sg_a.size()), d_inj(inj_a.size()),
                d_ores_ref(res_a.size()), d_onorm_ref(res_a.size()),
                d_opack_ref(static_cast<size_t>(M) * kP), d_out_ref(static_cast<size_t>(M) * kH),
                d_ores_pdl(res_a.size()), d_onorm_pdl(res_a.size()),
                d_opack_pdl(static_cast<size_t>(M) * kP), d_out_pdl(static_cast<size_t>(M) * kH),
                d_ores2(res_a.size()), d_onorm2(res_a.size()),
                d_opack2(static_cast<size_t>(M) * kP), d_out2(static_cast<size_t>(M) * kH);

            auto upload_pat = [&](bool is_a) {
                d_res.upload(is_a ? res_a : res_b, stream);
                d_rt.upload(is_a ? rt_a : rt_b, stream);
                if (has_sh) {
                    d_sh.upload(is_a ? sh_a : sh_b, stream);
                    d_sg.upload(is_a ? sg_a : sg_b, stream);
                }
                d_inj.upload(is_a ? inj_a : inj_b, stream);
            };

            auto run_pair = [&](bool use_pdl,
                                uint16_t* ores, uint16_t* onorm, uint16_t* opack, uint16_t* out_b) {
                launch_hc_combine_norm_down_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_rt.ptr),
                    has_sh ? reinterpret_cast<const __nv_bfloat16*>(d_sh.ptr) : nullptr,
                    has_sh ? reinterpret_cast<const __nv_bfloat16*>(d_sg.ptr) : nullptr,
                    reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + kR),
                    reinterpret_cast<const __nv_bfloat16*>(d_nw.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(ores),
                    reinterpret_cast<__nv_bfloat16*>(onorm),
                    reinterpret_cast<__nv_bfloat16*>(opack),
                    M, kP, kD, kH, has_sh ? kH : 0, kP, kD, kD, kP, kH, kS,
                    false, kRmsNormEps, stream,
                    /*pdl_wait=*/false, /*pdl_trigger=*/use_pdl);
                launch_hc_silu_up_gate_mix_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(opack),
                    reinterpret_cast<const __nv_bfloat16*>(d_uw.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(onorm),
                    reinterpret_cast<__nv_bfloat16*>(out_b),
                    M, kP, kD, kH, kH, kS, kR, stream,
                    /*pdl_wait=*/use_pdl, /*pdl_trigger=*/use_pdl);
                // 2nd chained hop tests pdl_wait=true on down_fused (incl. Cluster-K=8!).
                launch_hc_combine_norm_down_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(ores),
                    reinterpret_cast<const __nv_bfloat16*>(out_b),
                    nullptr, nullptr,
                    reinterpret_cast<const __nv_bfloat16*>(opack + kR),
                    reinterpret_cast<const __nv_bfloat16*>(d_nw.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_ores2.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_onorm2.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_opack2.ptr),
                    M, kP, kD, kH, 0, kP, kD, kD, kP, kH, kS,
                    false, kRmsNormEps, stream,
                    /*pdl_wait=*/use_pdl, /*pdl_trigger=*/use_pdl);
                launch_hc_silu_up_gate_mix_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_opack2.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_uw.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_onorm2.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_out2.ptr),
                    M, kP, kD, kH, kH, kS, kR, stream,
                    /*pdl_wait=*/use_pdl, /*pdl_trigger=*/use_pdl);
            };

            // Reference non-PDL on pattern A & B
            upload_pat(true);
            run_pair(false, d_ores_ref.ptr, d_onorm_ref.ptr, d_opack_ref.ptr, d_out_ref.ptr);
            const auto ref_out1_a = d_out_ref.download(stream);
            const auto ref_out2_a = d_out2.download(stream);
            upload_pat(false);
            run_pair(false, d_ores_ref.ptr, d_onorm_ref.ptr, d_opack_ref.ptr, d_out_ref.ptr);
            const auto ref_out1_b = d_out_ref.download(stream);
            const auto ref_out2_b = d_out2.download(stream);
            expect(ref_out1_a != ref_out1_b && ref_out2_a != ref_out2_b,
                   "hc_pdl chain: patterns A and B must differ");

            // Eager PDL must be bit-identical to non-PDL!
            upload_pat(true);
            run_pair(true, d_ores_pdl.ptr, d_onorm_pdl.ptr, d_opack_pdl.ptr, d_out_pdl.ptr);
            const std::string tag = "hc_pdl M=" + std::to_string(M) + " sh=" + std::to_string(has_sh);
            expect(d_out_pdl.download(stream) == ref_out1_a, tag + " hop1 eager PDL != non-PDL");
            expect(d_out2.download(stream) == ref_out2_a, tag + " hop2 eager PDL != non-PDL");

            // 20x alternating-overwrite CUDA Graph with full 4-kernel PDL chain!
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_pair(true, d_ores_pdl.ptr, d_onorm_pdl.ptr, d_opack_pdl.ptr, d_out_pdl.ptr);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            int bad = 0;
            for (int iter = 0; iter < 20; ++iter) {
                const bool is_a = (iter & 1) == 0;
                upload_pat(is_a);
                CUDA_OK(cudaGraphLaunch(exec, stream));
                if (d_out_pdl.download(stream) != (is_a ? ref_out1_a : ref_out1_b) ||
                    d_out2.download(stream) != (is_a ? ref_out2_a : ref_out2_b)) {
                    ++bad;
                }
            }
            expect(bad == 0, tag + " 20x PDL graph overwrite mismatches=" + std::to_string(bad));
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }

    // 2. Chained PLE overlapped launch (PDL) test: launch_ple_gate_pdl -> launch_ple_dilated_conv_decode_pdl
    //    across M = {1, 2, 3, 4, 6, 8} (incl. null_state_id & has_init=false/true) + 20x graph!
    for (int M : {1, 2, 3, 4, 6, 8}) {
        const int num_slots = M + 1;
        const auto kv_a = gen(static_cast<size_t>(M) * kKV, +0.5f);
        const auto kv_b = gen(static_cast<size_t>(M) * kKV, -0.5f);
        const auto hid_a = gen(static_cast<size_t>(M) * kD, -0.3f);
        const auto hid_b = gen(static_cast<size_t>(M) * kD, +0.3f);
        const auto st0 = gen(static_cast<size_t>(num_slots) * kSL * kD, +0.1f);
        std::vector<int32_t> sids(M);
        std::vector<uint8_t> hi(M);
        for (int r = 0; r < M; ++r) {
            sids[r] = (M >= 3 && r == M - 1) ? -1 : r;
            hi[r] = static_cast<uint8_t>((r & 1) == 0 ? 1 : 0);
        }

        DevBuf<uint16_t> d_kv(kv_a.size()), d_hid(hid_a.size()),
            d_g(static_cast<size_t>(M) * kD), d_n(static_cast<size_t>(M) * kD),
            d_st(st0.size());
        DevBuf<int32_t> d_sid(M);
        DevBuf<uint8_t> d_hi(M);
        d_sid.upload(sids, stream);
        d_hi.upload(hi, stream);

        auto run_ple = [&](bool use_pdl) {
            launch_ple_gate_pdl(
                reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr + kD),
                reinterpret_cast<const __nv_bfloat16*>(d_hid.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_nk.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_nq.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_nc.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_g.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_n.ptr),
                M, kKV, kKV, kH, kS, kRmsNormEps, stream,
                /*pdl_wait=*/false, /*pdl_trigger=*/use_pdl);
            launch_ple_dilated_conv_decode_pdl(
                reinterpret_cast<const __nv_bfloat16*>(d_n.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_st.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_cw.ptr),
                reinterpret_cast<__nv_bfloat16*>(d_g.ptr),
                reinterpret_cast<const __nv_bfloat16*>(d_hid.ptr),
                d_sid.ptr, d_hi.ptr, M,
                static_cast<int64_t>(kSL) * kD, kD, 1, kD, kPleKernelSize, kPleDilation, -1,
                stream, /*pdl_wait=*/use_pdl, /*pdl_trigger=*/use_pdl);
        };

        auto upload_ple = [&](bool is_a) {
            d_kv.upload(is_a ? kv_a : kv_b, stream);
            d_hid.upload(is_a ? hid_a : hid_b, stream);
            d_st.upload(st0, stream);
        };

        upload_ple(true); run_ple(false);
        const auto ref_ga = d_g.download(stream), ref_sta = d_st.download(stream);
        upload_ple(false); run_ple(false);
        const auto ref_gb = d_g.download(stream), ref_stb = d_st.download(stream);
        expect(ref_ga != ref_gb && ref_sta != ref_stb, "ple_pdl chain: patterns must differ");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        run_ple(true);
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        int bad = 0;
        for (int iter = 0; iter < 20; ++iter) {
            const bool is_a = (iter & 1) == 0;
            upload_ple(is_a);
            CUDA_OK(cudaGraphLaunch(exec, stream));
            if (d_g.download(stream) != (is_a ? ref_ga : ref_gb) ||
                d_st.download(stream) != (is_a ? ref_sta : ref_stb)) {
                ++bad;
            }
        }
        expect(bad == 0, "ple_pdl M=" + std::to_string(M) +
                             " 20x PDL graph overwrite mismatches=" + std::to_string(bad));
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }

    // 3. Test launch_hc_combine_norm_pdl (pdl_wait=true, pdl_trigger=true) chaining check at M=1,4,8.
    for (int M : {1, 4, 8}) {
        const auto res = gen(static_cast<size_t>(M) * kD);
        const auto rt = gen(static_cast<size_t>(M) * kH);
        const auto sh = gen(static_cast<size_t>(M) * kH);
        const auto sg = gen(static_cast<size_t>(M));
        const auto inj = gen(static_cast<size_t>(M) * kS);
        DevBuf<uint16_t> d_res(res.size()), d_rt(rt.size()), d_sh(sh.size()),
            d_sg(sg.size()), d_inj(inj.size()),
            d_or1(res.size()), d_on1(res.size()), d_or2(res.size()), d_on2(res.size());
        d_res.upload(res, stream); d_rt.upload(rt, stream);
        d_sh.upload(sh, stream); d_sg.upload(sg, stream); d_inj.upload(inj, stream);
        launch_hc_combine_norm_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_rt.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sh.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sg.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_nw.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_or1.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_on1.ptr),
            M, kD, kH, kH, kS, kD, kD, kH, kS, false, kRmsNormEps, stream, false, false);
        launch_hc_combine_norm_pdl(
            reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_rt.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sh.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_sg.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr),
            reinterpret_cast<const __nv_bfloat16*>(d_nw.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_or2.ptr),
            reinterpret_cast<__nv_bfloat16*>(d_on2.ptr),
            M, kD, kH, kH, kS, kD, kD, kH, kS, false, kRmsNormEps, stream, true, true);
        expect(d_or1.download(stream) == d_or2.download(stream) &&
               d_on1.download(stream) == d_on2.download(stream),
               "hc_combine_norm_pdl bit-exact mismatch at M=" + std::to_string(M));
    }

    std::cout << "[PASS] gpu_hc_ple_pdl_chaining (M=1,2,3,4,6,8,17,32,33,48,64 4-kernel HC PDL + PLE PDL + 20x overwrite graphs)\n";
}

struct GraphSlot {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    template <typename Fn>
    void capture(cudaStream_t s, Fn fn) {
        CUDA_OK(cudaStreamSynchronize(s));
        CUDA_OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        fn();
        CUDA_OK(cudaStreamEndCapture(s, &g));
        CUDA_OK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    }
    float measure_us(cudaStream_t s, int iters, int reps) const {
        cudaEvent_t e0, e1;
        CUDA_OK(cudaEventCreate(&e0));
        CUDA_OK(cudaEventCreate(&e1));
        CUDA_OK(cudaEventRecord(e0, s));
        for (int i = 0; i < iters; ++i) CUDA_OK(cudaGraphLaunch(ge, s));
        CUDA_OK(cudaEventRecord(e1, s));
        CUDA_OK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_OK(cudaEventDestroy(e0));
        CUDA_OK(cudaEventDestroy(e1));
        return ms * 1000.0f / static_cast<float>(iters * reps);
    }
    ~GraphSlot() {
        if (ge) cudaGraphExecDestroy(ge);
        if (g) cudaGraphDestroy(g);
    }
};

void run_hc_ple_pdl_microbench(cudaStream_t stream) {
    constexpr int kMaxM = 8;
    constexpr int kH = kHcHiddenSize;
    constexpr int kS = kHcCount;
    constexpr int kD = kHcDim;
    constexpr int kR = kHcLowRank;
    constexpr int kP = kHcPackedRows;
    constexpr int kSL = kPleHistoryLen;
    constexpr int kKV = kD + kH;
    constexpr int kSets = 20; // 20 * (4.46 + 4.19) MiB = 173 MiB > 128 MiB L2
    const size_t dw_elems = static_cast<size_t>(kP) * kD;
    const size_t uw_elems = static_cast<size_t>(kD) * kR;

    DevBuf<uint16_t> d_res(kMaxM * kD), d_rt(kMaxM * kH), d_sh(kMaxM * kH), d_sg(kMaxM),
        d_inj(kMaxM * kP), d_nw(kD), d_or(kMaxM * kD), d_on(kMaxM * kD), d_pk(kMaxM * kP),
        d_ob(kMaxM * kH), d_dw(kSets * dw_elems), d_uw(kSets * uw_elems),
        d_kv(kMaxM * kKV), d_nk(kD), d_nq(kD), d_nc(kD), d_pg(kMaxM * kD), d_pn(kMaxM * kD),
        d_pst(kMaxM * kSL * kD), d_pcw(kD * kPleKernelSize);
    DevBuf<int32_t> d_sids(kMaxM);
    DevBuf<uint8_t> d_hi(kMaxM);
    CUDA_OK(cudaMemsetAsync(d_res.ptr, 0x3C, d_res.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_rt.ptr, 0x3C, d_rt.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_sh.ptr, 0x3C, d_sh.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_sg.ptr, 0x3C, d_sg.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_inj.ptr, 0x3C, d_inj.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_nw.ptr, 0x3C, d_nw.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_pk.ptr, 0x3C, d_pk.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_dw.ptr, 0x3C, d_dw.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_uw.ptr, 0x3C, d_uw.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_kv.ptr, 0x3C, d_kv.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_nk.ptr, 0x3C, d_nk.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_nq.ptr, 0x3C, d_nq.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_nc.ptr, 0x3C, d_nc.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_pst.ptr, 0x3C, d_pst.count * 2, stream));
    CUDA_OK(cudaMemsetAsync(d_pcw.ptr, 0x3C, d_pcw.count * 2, stream));
    std::vector<int32_t> h_sids = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<uint8_t> h_hi(kMaxM, 1);
    d_sids.upload(h_sids, stream);
    d_hi.upload(h_hi, stream);

    std::printf("\n=== SM120 HC/PLE INTERLEAVED MICROBENCH (cold-L2 20-layer graph, best-of-12 us/op) ===\n");
    std::printf("%-3s | %7s %7s | %9s %8s %6s | %8s %8s | %9s %8s %6s\n",
                "M", "down", "up", "hc_noPDL", "hc_PDL", "gain",
                "ple_g", "ple_c", "ple_noPDL", "ple_PDL", "gain");
    std::printf("----+-----------------+---------------------------+-------------------+--------------------------\n");

    for (int M : {1, 2, 3, 4, 6, 8}) {
        GraphSlot g_down, g_up, g_hc_no, g_hc_pdl, g_pg, g_pc, g_ple_no, g_ple_pdl;
        g_down.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_hc_combine_norm_down_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_rt.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_sh.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_sg.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + kR),
                    reinterpret_cast<const __nv_bfloat16*>(d_nw.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr + l * dw_elems),
                    reinterpret_cast<__nv_bfloat16*>(d_or.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_on.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pk.ptr),
                    M, kP, kD, kH, kH, kP, kD, kD, kP, kH, kS, false, kRmsNormEps, stream,
                    false, false);
            }
        });
        g_up.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_hc_silu_up_gate_mix_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_pk.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_uw.ptr + l * uw_elems),
                    reinterpret_cast<const __nv_bfloat16*>(d_on.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_ob.ptr),
                    M, kP, kD, kH, kH, kS, kR, stream, false, false);
            }
        });
        g_hc_no.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_hc_combine_norm_down_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_rt.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_sh.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_sg.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + kR),
                    reinterpret_cast<const __nv_bfloat16*>(d_nw.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr + l * dw_elems),
                    reinterpret_cast<__nv_bfloat16*>(d_or.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_on.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pk.ptr),
                    M, kP, kD, kH, kH, kP, kD, kD, kP, kH, kS, false, kRmsNormEps, stream,
                    false, false);
                launch_hc_silu_up_gate_mix_fused_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_pk.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_uw.ptr + l * uw_elems),
                    reinterpret_cast<const __nv_bfloat16*>(d_on.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_ob.ptr),
                    M, kP, kD, kH, kH, kS, kR, stream, false, false);
            }
        });
        g_hc_pdl.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_hc_combine_norm_down_fused(
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_rt.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_sh.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_sg.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_inj.ptr + kR),
                    reinterpret_cast<const __nv_bfloat16*>(d_nw.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr + l * dw_elems),
                    reinterpret_cast<__nv_bfloat16*>(d_or.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_on.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pk.ptr),
                    M, kP, kD, kH, kH, kP, kD, kD, kP, kH, kS, false, kRmsNormEps, stream);
                launch_hc_silu_up_gate_mix_fused(
                    reinterpret_cast<const __nv_bfloat16*>(d_pk.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_uw.ptr + l * uw_elems),
                    reinterpret_cast<const __nv_bfloat16*>(d_on.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_ob.ptr),
                    M, kP, kD, kH, kH, kS, kR, stream);
            }
        });
        g_pg.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_ple_gate_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr + kD),
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nk.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nq.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nc.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pg.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pn.ptr),
                    M, kKV, kKV, kH, kS, kRmsNormEps, stream, false, false);
            }
        });
        g_pc.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_ple_dilated_conv_decode_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_pn.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pst.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_pcw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pg.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    d_sids.ptr, d_hi.ptr, M,
                    static_cast<int64_t>(kSL) * kD, kD, 1, kD, kPleKernelSize, kPleDilation, -1,
                    stream, false, false);
            }
        });
        g_ple_no.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_ple_gate_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr + kD),
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nk.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nq.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nc.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pg.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pn.ptr),
                    M, kKV, kKV, kH, kS, kRmsNormEps, stream, false, false);
                launch_ple_dilated_conv_decode_pdl(
                    reinterpret_cast<const __nv_bfloat16*>(d_pn.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pst.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_pcw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pg.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    d_sids.ptr, d_hi.ptr, M,
                    static_cast<int64_t>(kSL) * kD, kD, 1, kD, kPleKernelSize, kPleDilation, -1,
                    stream, false, false);
            }
        });
        g_ple_pdl.capture(stream, [&]() {
            for (int l = 0; l < kSets; ++l) {
                launch_ple_gate(
                    reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_kv.ptr + kD),
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nk.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nq.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_nc.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pg.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pn.ptr),
                    M, kKV, kKV, kH, kS, kRmsNormEps, stream);
                launch_ple_dilated_conv_decode(
                    reinterpret_cast<const __nv_bfloat16*>(d_pn.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pst.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_pcw.ptr),
                    reinterpret_cast<__nv_bfloat16*>(d_pg.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_res.ptr),
                    d_sids.ptr, d_hi.ptr, M,
                    static_cast<int64_t>(kSL) * kD, kD, 1, kD, kPleKernelSize, kPleDilation, -1,
                    stream);
            }
        });

        float t_down = 1e9f, t_up = 1e9f, t_hc_no = 1e9f, t_hc_pdl = 1e9f;
        float t_pg = 1e9f, t_pc = 1e9f, t_ple_no = 1e9f, t_ple_pdl = 1e9f;
        for (int r = 0; r < 12; ++r) {
            t_down    = std::min(t_down,    g_down.measure_us(stream, 10, kSets));
            t_up      = std::min(t_up,      g_up.measure_us(stream, 10, kSets));
            t_hc_no   = std::min(t_hc_no,   g_hc_no.measure_us(stream, 10, kSets));
            t_hc_pdl  = std::min(t_hc_pdl,  g_hc_pdl.measure_us(stream, 10, kSets));
            t_pg      = std::min(t_pg,      g_pg.measure_us(stream, 10, kSets));
            t_pc      = std::min(t_pc,      g_pc.measure_us(stream, 10, kSets));
            t_ple_no  = std::min(t_ple_no,  g_ple_no.measure_us(stream, 10, kSets));
            t_ple_pdl = std::min(t_ple_pdl, g_ple_pdl.measure_us(stream, 10, kSets));
        }
        std::printf("%-3d | %7.2f %7.2f | %9.2f %8.2f %5.2fx | %8.2f %8.2f | %9.2f %8.2f %5.2fx\n",
                    M, t_down, t_up, t_hc_no, t_hc_pdl, t_hc_no / t_hc_pdl,
                    t_pg, t_pc, t_ple_no, t_ple_pdl, t_ple_no / t_ple_pdl);
    }
}

void run_gemm_lowb_microbench(cudaStream_t stream) {
    cublasHandle_t blas = nullptr;
    CUDA_OK(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
    CUDA_OK(cublasSetStream(blas, stream) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
    CUDA_OK(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) ==
                    CUBLAS_STATUS_SUCCESS
                ? cudaSuccess
                : cudaErrorUnknown);

    // 1. Target BF16 LM Head Top-K (N=248320, K=2048, top_k=20, 64) vs unfused cublasGemmEx at M=1,4,8,16,24,32.
    {
        constexpr int kN = 248320;
        constexpr int kK = 2048;
        constexpr int kMaxM = 32;
        const auto max_plan = plan_lm_head_topk(kN, kK, 64, kMaxM, kSm120DefaultSms);
        DevBuf<uint16_t> d_w(static_cast<size_t>(kN) * kK);
        DevBuf<uint16_t> d_x(static_cast<size_t>(kMaxM) * kK);
        DevBuf<uint16_t> d_logits(static_cast<size_t>(kMaxM) * kN);
        DevBuf<float> d_vals(static_cast<size_t>(kMaxM) * 64);
        DevBuf<int32_t> d_ids(static_cast<size_t>(kMaxM) * 64);
        DevBuf<uint8_t> d_ws(max_plan.total_workspace_bytes);
        CUDA_OK(cudaMemsetAsync(d_w.ptr, 0x3C, d_w.count * 2, stream));
        CUDA_OK(cudaMemsetAsync(d_x.ptr, 0x3C, d_x.count * 2, stream));
        constexpr float alpha = 1.0f, beta = 0.0f;

        std::printf("\n=== SM120 LM HEAD BF16 TOP-K MICROBENCH (N=248320, K=2048, best-of-10 us) ===\n");
        std::printf("%-3s | %12s | %11s %7s | %11s %7s | %10s\n",
                    "M", "cublasGemmEx", "fused_k20", "vs_gemm", "fused_k64", "vs_gemm", "BW_k20(GB/s)");
        std::printf("----+--------------+---------------------+---------------------+------------\n");
        for (int M : {1, 4, 8, 16, 24, 32}) {
            GraphSlot g_gemm, g_k20, g_k64;
            g_gemm.capture(stream, [&]() {
                cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                             kN, M, kK, &alpha,
                             d_w.ptr, CUDA_R_16BF, kK,
                             d_x.ptr, CUDA_R_16BF, kK,
                             &beta,
                             d_logits.ptr, CUDA_R_16BF, kN,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            });
            g_k20.capture(stream, [&]() {
                launch_lm_head_topk_bf16_batched(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                    d_vals.ptr, d_ids.ptr, d_ws.ptr, max_plan.total_workspace_bytes,
                    M, kN, kK, 20, stream, kSm120DefaultSms);
            });
            g_k64.capture(stream, [&]() {
                launch_lm_head_topk_bf16_batched(
                    reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                    reinterpret_cast<const __nv_bfloat16*>(d_w.ptr),
                    d_vals.ptr, d_ids.ptr, d_ws.ptr, max_plan.total_workspace_bytes,
                    M, kN, kK, 64, stream, kSm120DefaultSms);
            });
            float t_gemm = 1e9f, t_k20 = 1e9f, t_k64 = 1e9f;
            for (int r = 0; r < 10; ++r) {
                t_gemm = std::min(t_gemm, g_gemm.measure_us(stream, 5, 1));
                t_k20  = std::min(t_k20,  g_k20.measure_us(stream, 5, 1));
                t_k64  = std::min(t_k64,  g_k64.measure_us(stream, 5, 1));
            }
            const double w_gb = static_cast<double>(kN) * kK * 2.0 / 1e9;
            const double bw_k20 = w_gb / (t_k20 * 1e-6);
            std::printf("%-3d | %10.2f us | %9.2f us %6.2fx | %9.2f us %6.2fx | %8.1f GB/s\n",
                        M, t_gemm, t_k20, t_gemm / t_k20, t_k64, t_gemm / t_k64, bw_k20);
        }
    }

    // 2. Chained M=9..32 Cluster-DSMEM v8 overlapped launch (PDL) (fhc_down 256x8192 -> hc_up 8192x256 -> hc_down 272x8192)
    //    cold-L2 20-layer CUDA Graph (non-PDL vs PDL)!
    {
        constexpr int kSets = 20;
        constexpr int kMaxM = 32;
        const size_t dw_elems = size_t{272} * 8192;
        const size_t uw_elems = size_t{8192} * 256;
        DevBuf<uint16_t> d_dw(kSets * dw_elems), d_uw(kSets * uw_elems);
        DevBuf<uint16_t> d_x(kMaxM * 8192), d_m1(kMaxM * 256), d_m2(kMaxM * 8192), d_out(kMaxM * 272);
        CUDA_OK(cudaMemsetAsync(d_dw.ptr, 0x3C, d_dw.count * 2, stream));
        CUDA_OK(cudaMemsetAsync(d_uw.ptr, 0x3C, d_uw.count * 2, stream));
        CUDA_OK(cudaMemsetAsync(d_x.ptr, 0x3C, d_x.count * 2, stream));

        std::printf("\n=== SM120 CLUSTER-DSMEM v8 PDL MICROBENCH (cold-L2 20x 2-hop fhc_down->hc_up, us/pair) ===\n");
        std::printf("%-3s | %10s %10s %7s | %12s\n", "M", "noPDL(us)", "PDL(us)", "gain", "delta_80L(us)");
        std::printf("----+-----------------------------+-------------\n");
        for (int M : {9, 16, 24, 32}) {
            GraphSlot g_no, g_pdl;
            g_no.capture(stream, [&]() {
                for (int l = 0; l < kSets; ++l) {
                    gemm_bf16(blas,
                              reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                              reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr + l * dw_elems),
                              reinterpret_cast<__nv_bfloat16*>(d_m1.ptr),
                              M, 256, 8192, nullptr, 0, stream, kSm120DefaultSms);
                    gemm_bf16(blas,
                              reinterpret_cast<const __nv_bfloat16*>(d_m1.ptr),
                              reinterpret_cast<const __nv_bfloat16*>(d_uw.ptr + l * uw_elems),
                              reinterpret_cast<__nv_bfloat16*>(d_m2.ptr),
                              M, 8192, 256, nullptr, 0, stream, kSm120DefaultSms);
                }
            });
            g_pdl.capture(stream, [&]() {
                for (int l = 0; l < kSets; ++l) {
                    gemm_bf16_pdl(blas,
                                  reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                                  reinterpret_cast<const __nv_bfloat16*>(d_dw.ptr + l * dw_elems),
                                  reinterpret_cast<__nv_bfloat16*>(d_m1.ptr),
                                  M, 256, 8192, nullptr, 0, stream,
                                  /*pdl_wait=*/(l > 0), /*pdl_trigger=*/true, kSm120DefaultSms);
                    gemm_bf16_pdl(blas,
                                  reinterpret_cast<const __nv_bfloat16*>(d_m1.ptr),
                                  reinterpret_cast<const __nv_bfloat16*>(d_uw.ptr + l * uw_elems),
                                  reinterpret_cast<__nv_bfloat16*>(d_m2.ptr),
                                  M, 8192, 256, nullptr, 0, stream,
                                  /*pdl_wait=*/true, /*pdl_trigger=*/(l + 1 < kSets), kSm120DefaultSms);
                }
            });
            float t_no = 1e9f, t_pdl = 1e9f;
            for (int r = 0; r < 12; ++r) {
                t_no  = std::min(t_no,  g_no.measure_us(stream, 10, kSets));
                t_pdl = std::min(t_pdl, g_pdl.measure_us(stream, 10, kSets));
            }
            std::printf("%-3d | %10.2f %10.2f %6.2fx | %+11.1f us\n",
                        M, t_no, t_pdl, t_no / t_pdl, (t_pdl - t_no) * 80.0f);
        }
    }

    // 3. 2D-warp vectorized store microbench across kWarpsK=1,2,4,8,16 (cold-L2 rotating W sets).
    {
        struct BenchShape {
            const char* name;
            int m;
            int n;
            int k;
            int sets;
        };
        const BenchShape bshapes[] = {
            {"hc_up_k1_m16",    16,  8192,  256, 40},
            {"hc_up_k1_m32",    32,  8192,  256, 40},
            {"qkvz_k4_m32",     32, 12288, 2048,  4},
            {"qkvz_k2_m64",     64, 12288, 2048,  4},
            {"outproj_k8_m16",  16,  2048, 4096, 12},
            {"outproj_k4_m32",  32,  2048, 4096, 12},
            {"qsa_idx_k16_m16", 16,   640, 2048, 60},
        };
        std::printf("\n=== SM120 2D-WARP VECTORIZED STORE MICROBENCH (cold-L2 graph, best-of-12 us/op) ===\n");
        std::printf("%-16s | %10s %10s\n", "shape", "aligned", "unaligned(+1)");
        std::printf("-----------------+----------------------\n");
        for (const auto& bs : bshapes) {
            const size_t w_elems = static_cast<size_t>(bs.n) * bs.k;
            DevBuf<uint16_t> d_w(bs.sets * w_elems);
            DevBuf<uint16_t> d_x(static_cast<size_t>(bs.m) * bs.k);
            DevBuf<uint16_t> d_y(static_cast<size_t>(bs.m) * bs.n + 4);
            CUDA_OK(cudaMemsetAsync(d_w.ptr, 0x3C, d_w.count * 2, stream));
            CUDA_OK(cudaMemsetAsync(d_x.ptr, 0x3C, d_x.count * 2, stream));
            GraphSlot g_al, g_un;
            g_al.capture(stream, [&]() {
                for (int l = 0; l < bs.sets; ++l) {
                    gemm_bf16(blas,
                              reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                              reinterpret_cast<const __nv_bfloat16*>(d_w.ptr + l * w_elems),
                              reinterpret_cast<__nv_bfloat16*>(d_y.ptr),
                              bs.m, bs.n, bs.k, nullptr, 0, stream, kSm120DefaultSms);
                }
            });
            g_un.capture(stream, [&]() {
                for (int l = 0; l < bs.sets; ++l) {
                    gemm_bf16(blas,
                              reinterpret_cast<const __nv_bfloat16*>(d_x.ptr),
                              reinterpret_cast<const __nv_bfloat16*>(d_w.ptr + l * w_elems),
                              reinterpret_cast<__nv_bfloat16*>(d_y.ptr + 1),
                              bs.m, bs.n, bs.k, nullptr, 0, stream, kSm120DefaultSms);
                }
            });
            float t_al = 1e9f, t_un = 1e9f;
            for (int r = 0; r < 12; ++r) {
                t_al = std::min(t_al, g_al.measure_us(stream, 8, bs.sets));
                t_un = std::min(t_un, g_un.measure_us(stream, 8, bs.sets));
            }
            std::printf("%-16s | %8.2f us %8.2f us\n", bs.name, t_al, t_un);
        }
    }

    cublasDestroy(blas);
}

}  // namespace

int main(int argc, char** argv) {
    bool skip_gemm = false;
    bool only_hc = false;
    bool only_fused_down = false;
    bool only_pdl = false;
    bool run_bench = false;
    bool run_bench_gemm = false;
    bool only_sampler = false;
    int sampler_part = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--skip-gemm") {
            skip_gemm = true;
        } else if (arg == "--only-hc") {
            only_hc = true;
        } else if (arg == "--only-fused-down") {
            only_fused_down = true;
        } else if (arg == "--only-pdl") {
            only_pdl = true;
        } else if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--bench-gemm") {
            run_bench_gemm = true;
        } else if (arg == "--only-sampler") {
            only_sampler = true;
        } else if (arg == "--sampler-part" && i + 1 < argc) {
            only_sampler = true;
            sampler_part = std::atoi(argv[++i]);
        }
    }
    int dev_count = 0;
    const cudaError_t probe = cudaGetDeviceCount(&dev_count);
    if (probe == cudaErrorNoDevice || (probe == cudaSuccess && dev_count == 0)) {
        std::cout << "[SKIP] engine_hc_gpu_test: no CUDA device available\n";
        return 77;
    }
    CUDA_OK(probe);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    if (only_fused_down) {
        test_hc_combine_norm_down_fused_gpu(stream);
    } else if (only_pdl) {
        test_hc_ple_pdl_chaining_gpu(stream);
    } else if (!only_sampler && !run_bench && !run_bench_gemm) {
        test_hc_combine_norm_gpu(stream);
        test_hc_silu_gate_mix_ple_gpu(stream);
        test_ple_gate_and_conv_gpu(stream);
        test_hc_overwrite_coherence_and_sigmoid_edges_gpu(stream);
        test_hc_silu_up_gate_mix_fused_gpu(stream);
        test_hc_silu_up_gate_mix_fused_aux_capture_gpu(stream);
        test_hc_combine_norm_down_fused_gpu(stream);
        test_hc_ple_pdl_chaining_gpu(stream);
    }
    if (!only_hc && !only_fused_down && !only_pdl && !run_bench && !run_bench_gemm) {
        test_sampler_safety_and_determinism_gpu(stream, sampler_part);
    }
    if (!skip_gemm && !only_hc && !only_fused_down && !only_pdl && !only_sampler && !run_bench && !run_bench_gemm) {
        test_gemm_bf16_m1_64_gpu(stream);
        test_lm_head_fused_gpu(stream);
        test_lm_head_topk_ties_gpu(stream);
    }
    if (run_bench) {
        run_hc_ple_pdl_microbench(stream);
    }
    if (run_bench_gemm) {
        run_gemm_lowb_microbench(stream);
    }

    CUDA_OK(cudaStreamDestroy(stream));
    if (g_failures > 0) {
        std::cerr << "engine_hc_gpu_test FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "ALL engine_hc_gpu_test checks PASSED\n";
    return 0;
}
