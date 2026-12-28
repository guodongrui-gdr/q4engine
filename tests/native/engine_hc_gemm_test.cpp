// CPU-only unit tests for q4::engine HC, PLE, Split-K GEMV planner, and Sampler.
// Run with CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.

#include "engine/ops/gemm.hpp"
#include "engine/models/qwen4/hc.hpp"
#include "engine/ops/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {

using namespace q4::engine;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n";       \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                 \
    do {                                                                                       \
        const double _a = static_cast<double>(a);                                              \
        const double _b = static_cast<double>(b);                                              \
        if (std::isnan(_a) || std::isnan(_b) || std::abs(_a - _b) > (tol)) {                   \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #a " (" << _a        \
                      << ") vs " #b " (" << _b << "), tol=" << (tol) << "\n";                  \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

std::vector<uint16_t> to_bf16(const std::vector<float>& src) {
    std::vector<uint16_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        out[i] = f32_to_bf16_bits(src[i]);
    }
    return out;
}

void test_bf16_and_fp8_conversions() {
    // Round-to-nearest-even check on exact halfway cases.
    EXPECT_TRUE(f32_to_bf16_bits(1.0f) == 0x3F80u);
    EXPECT_TRUE(f32_to_bf16_bits(-2.0f) == 0xC000u);
    EXPECT_TRUE(f32_to_bf16_bits(0.0f) == 0x0000u);
    // Halfway between 0x3F80 and 0x3F81 -> ties to even (0x3F80).
    const float half_even = std::bit_cast<float>(0x3F808000u);
    EXPECT_TRUE(f32_to_bf16_bits(half_even) == 0x3F80u);
    // Halfway between 0x3F81 and 0x3F82 -> ties to even (0x3F82).
    const float half_odd = std::bit_cast<float>(0x3F818000u);
    EXPECT_TRUE(f32_to_bf16_bits(half_odd) == 0x3F82u);
    // Quiet NaN stays NaN.
    EXPECT_TRUE(std::isnan(bf16_bits_to_f32(f32_to_bf16_bits(std::numeric_limits<float>::quiet_NaN()))));

    // FP8 E4M3FN checks.
    EXPECT_NEAR(fp8_e4m3fn_to_f32(0x00), 0.0f, 0.0);
    EXPECT_NEAR(fp8_e4m3fn_to_f32(0x38), 1.0f, 0.0); // exp=7, mant=0
    EXPECT_NEAR(fp8_e4m3fn_to_f32(0xB8), -1.0f, 0.0);
    EXPECT_NEAR(fp8_e4m3fn_to_f32(0x7E), 448.0f, 0.0); // max finite E4M3FN
    EXPECT_NEAR(fp8_e4m3fn_to_f32(0x01), std::ldexp(1.0f, -9), 0.0); // min subnormal
    EXPECT_TRUE(std::isnan(fp8_e4m3fn_to_f32(0x7F)));
    EXPECT_TRUE(std::isnan(fp8_e4m3fn_to_f32(0xFF)));
}

// Reproduces q4engine/sm120/head.py::_cpu_mix exactly and checks our HC primitives match bit-for-bit.
void test_hc_matches_head_cpu_mix() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.75f);

    const int m = 3;
    const int H = 16; // small hidden for fast exhaustive CPU check (same formulas as 2048)
    const int S = kHcCount;
    const int D = H * S;
    const int R = 8;

    auto rand_vec = [&](int n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return to_bf16(v);
    };

    const auto hidden = rand_vec(m * D);
    const auto routed = rand_vec(m * H);
    const auto shared = rand_vec(m * H);
    const auto shared_gate = rand_vec(m);
    const auto injection = rand_vec(m * S);
    const auto affine = rand_vec(D);
    const auto w_down = rand_vec(R * D);
    const auto w_up = rand_vec(D * R);

    // Our modular HC pipeline.
    std::vector<uint16_t> comb_res(m * D), norm(m * D), low(m * R), low_act(m * R);
    std::vector<uint16_t> up_logits(m * D), mixed(m * H);
    hc_combine_norm_cpu(hidden, routed, shared, shared_gate, injection, affine,
                        comb_res, norm, m, H, S, kRmsNormEps);
    gemm_bf16_cpu(norm, w_down, low, m, R, D);
    hc_silu_cpu(low, low_act, m, R, S);
    gemm_bf16_cpu(low_act, w_up, up_logits, m, D, R);
    hc_gate_mix_cpu(norm, up_logits, mixed, m, H, S);

    // Direct inline transcription of q4engine/sm120/head.py::_cpu_mix.
    for (int t = 0; t < m; ++t) {
        const float sg = sigmoid_f32(bf16_bits_to_f32(shared_gate[t]));
        std::vector<float> x_bf16(D);
        for (int s = 0; s < S; ++s) {
            const float g = 2.0f * sigmoid_f32(bf16_bits_to_f32(injection[t * S + s]) / 4.0f);
            for (int i = 0; i < H; ++i) {
                const float blk = bf16_bits_to_f32(routed[t * H + i]) +
                                  sg * bf16_bits_to_f32(shared[t * H + i]);
                const float h_val = bf16_bits_to_f32(hidden[t * D + s * H + i]);
                const uint16_t xb = f32_to_bf16_bits(h_val + g * blk);
                EXPECT_TRUE(xb == comb_res[t * D + s * H + i]);
                x_bf16[s * H + i] = bf16_bits_to_f32(xb);
            }
        }
        std::vector<uint16_t> ref_norm(D);
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
            for (int i = 0; i < H; ++i) ss += x_bf16[s * H + i] * x_bf16[s * H + i];
            const float rrms = 1.0f / std::sqrt(ss / static_cast<float>(H) + kRmsNormEps);
            for (int i = 0; i < H; ++i) {
                const float y = x_bf16[s * H + i] * rrms;
                ref_norm[s * H + i] = f32_to_bf16_bits(y + y * bf16_bits_to_f32(affine[s * H + i]));
                EXPECT_TRUE(ref_norm[s * H + i] == norm[t * D + s * H + i]);
            }
        }
        std::vector<uint16_t> ref_low(R);
        for (int r = 0; r < R; ++r) {
            float acc = 0.0f;
            for (int c = 0; c < D; ++c) {
                acc += bf16_bits_to_f32(ref_norm[c]) * bf16_bits_to_f32(w_down[r * D + c]);
            }
            const float v = bf16_bits_to_f32(f32_to_bf16_bits(acc)) / 4.0f;
            ref_low[r] = f32_to_bf16_bits(v * sigmoid_f32(v));
            EXPECT_TRUE(ref_low[r] == low_act[t * R + r]);
        }
        std::vector<float> ref_logits(D);
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) {
                acc += bf16_bits_to_f32(ref_low[r]) * bf16_bits_to_f32(w_up[d * R + r]);
            }
            ref_logits[d] = bf16_bits_to_f32(f32_to_bf16_bits(acc));
        }
        for (int i = 0; i < H; ++i) {
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                sum += bf16_bits_to_f32(ref_norm[s * H + i]) *
                       sigmoid_f32(ref_logits[s * H + i]);
            }
            const uint16_t ref_out = f32_to_bf16_bits(sum / 4.0f);
            EXPECT_TRUE(ref_out == mixed[t * H + i]);
        }
    }

    // Verify full 2048/8192/256/272 geometry constants.
    EXPECT_TRUE(kHcHiddenSize == 2048);
    EXPECT_TRUE(kHcCount == 4);
    EXPECT_TRUE(kHcDim == 8192);
    EXPECT_TRUE(kHcLowRank == 256);
    EXPECT_TRUE(kHcPackedRows == 272);
}

void test_hc_combine_rounding_boundary() {
    // Craft a case where FP32 (routed + sigmoid(gate)*shared) differs from BF16-rounded intermediate.
    const int H = 4;
    const int D = H * kHcCount;
    std::vector<uint16_t> res(D, f32_to_bf16_bits(0.0f));
    std::vector<uint16_t> routed(H, f32_to_bf16_bits(1.0f));
    std::vector<uint16_t> shared(H, f32_to_bf16_bits(0.01f));
    std::vector<uint16_t> gate(1, f32_to_bf16_bits(0.0f)); // sigmoid(0) = 0.5 -> 0.5 * 0.01 = 0.005
    std::vector<uint16_t> out(D);
    hc_combine_cpu(res, routed, shared, gate, {}, out, 1, H, kHcCount);
    const float expected = round_bf16_f32(
        1.0f + 0.5f * bf16_bits_to_f32(f32_to_bf16_bits(0.01f)));
    EXPECT_TRUE(out[0] == f32_to_bf16_bits(expected));
    // Verify shared weight grouped_gemma_rmsnorm matches full repeated weight.
    std::vector<uint16_t> x(D), w_shared(H), w_full(D), y1(D), y2(D);
    for (int i = 0; i < D; ++i) x[i] = f32_to_bf16_bits(0.2f * static_cast<float>(i + 1));
    for (int i = 0; i < H; ++i) {
        w_shared[i] = f32_to_bf16_bits(0.1f * static_cast<float>(i));
        for (int s = 0; s < kHcCount; ++s) w_full[s * H + i] = w_shared[i];
    }
    grouped_gemma_rmsnorm_cpu(x, w_shared, y1, 1, D, kHcCount, kRmsNormEps);
    grouped_gemma_rmsnorm_cpu(x, w_full, y2, 1, D, kHcCount, kRmsNormEps);
    EXPECT_TRUE(y1 == y2);
}

void test_ple_gate_and_dilated_conv() {
    // 1. Tap indexing matches joined = concat(history[0..8], normed[0..N-1]), taps at j + 3*k.
    // Row j=0: taps at [0, 3, 6, 9] -> state[0], state[3], state[6], input[0].
    auto s0 = ple_conv_tap_source(0, 0);
    auto s1 = ple_conv_tap_source(0, 1);
    auto s2 = ple_conv_tap_source(0, 2);
    auto s3 = ple_conv_tap_source(0, 3);
    EXPECT_TRUE(s0.from_state && s0.index == 0);
    EXPECT_TRUE(s1.from_state && s1.index == 3);
    EXPECT_TRUE(s2.from_state && s2.index == 6);
    EXPECT_TRUE(!s3.from_state && s3.index == 0);

    // Row j=5: taps at [5, 8, 11, 14] -> state[5], state[8], input[2], input[5].
    auto p0 = ple_conv_tap_source(5, 0);
    auto p1 = ple_conv_tap_source(5, 1);
    auto p2 = ple_conv_tap_source(5, 2);
    auto p3 = ple_conv_tap_source(5, 3);
    EXPECT_TRUE(p0.from_state && p0.index == 5);
    EXPECT_TRUE(p1.from_state && p1.index == 8);
    EXPECT_TRUE(!p2.from_state && p2.index == 2);
    EXPECT_TRUE(!p3.from_state && p3.index == 5);

    // Row j=9: all taps come from input [0, 3, 6, 9].
    for (int k = 0; k < 4; ++k) {
        auto tk = ple_conv_tap_source(9, k);
        EXPECT_TRUE(!tk.from_state && tk.index == 3 * k);
    }

    // Writeback indexing for qlen=1, qlen=3, qlen=9, qlen=12.
    {
        auto w0 = ple_conv_writeback_source(0, 1);
        auto w7 = ple_conv_writeback_source(7, 1);
        auto w8 = ple_conv_writeback_source(8, 1);
        EXPECT_TRUE(w0.from_state && w0.index == 1);
        EXPECT_TRUE(w7.from_state && w7.index == 8);
        EXPECT_TRUE(!w8.from_state && w8.index == 0);
    }
    {
        auto w5 = ple_conv_writeback_source(5, 3);
        auto w6 = ple_conv_writeback_source(6, 3);
        auto w8 = ple_conv_writeback_source(8, 3);
        EXPECT_TRUE(w5.from_state && w5.index == 8);
        EXPECT_TRUE(!w6.from_state && w6.index == 0);
        EXPECT_TRUE(!w8.from_state && w8.index == 2);
    }
    {
        auto w0 = ple_conv_writeback_source(0, 12);
        auto w8 = ple_conv_writeback_source(8, 12);
        EXPECT_TRUE(!w0.from_state && w0.index == 3);
        EXPECT_TRUE(!w8.from_state && w8.index == 11);
    }

    // 2. Prefill vs decode-by-token equivalence on dilated conv + residual fusion.
    const int C = 8;
    const int T = 14;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> normed(T * C), weights(C * kPleKernelSize), gated(T * C), outer(T * C);
    for (auto& v : normed) v = f32_to_bf16_bits(dist(rng));
    for (auto& v : weights) v = f32_to_bf16_bits(dist(rng) * 0.5f);
    for (auto& v : gated) v = f32_to_bf16_bits(dist(rng));
    for (auto& v : outer) v = f32_to_bf16_bits(dist(rng));

    std::vector<uint16_t> state_prefill(kPleHistoryLen * C), state_decode(kPleHistoryLen * C);
    for (int i = 0; i < kPleHistoryLen * C; ++i) {
        const uint16_t val = f32_to_bf16_bits(dist(rng));
        state_prefill[i] = val;
        state_decode[i] = val;
    }

    std::vector<uint16_t> out_prefill = gated;
    ple_dilated_conv_cpu(normed, weights, state_prefill, out_prefill, outer, T, true, C);

    std::vector<uint16_t> out_decode(T * C);
    for (int t = 0; t < T; ++t) {
        std::vector<uint16_t> g_step(gated.begin() + t * C, gated.begin() + (t + 1) * C);
        std::vector<uint16_t> o_step(outer.begin() + t * C, outer.begin() + (t + 1) * C);
        std::vector<uint16_t> x_step(normed.begin() + t * C, normed.begin() + (t + 1) * C);
        ple_dilated_conv_cpu(x_step, weights, state_decode, g_step, o_step, 1, true, C);
        std::copy(g_step.begin(), g_step.end(), out_decode.begin() + t * C);
    }
    EXPECT_TRUE(out_prefill == out_decode);
    EXPECT_TRUE(state_prefill == state_decode);

    // 3. No initial state matches zeroed history.
    std::vector<uint16_t> st_noinit(kPleHistoryLen * C, 0x7FFF); // garbage must be ignored
    std::vector<uint16_t> st_zero(kPleHistoryLen * C, 0);
    std::vector<uint16_t> out_noinit = gated, out_zero = gated;
    ple_dilated_conv_cpu(normed, weights, st_noinit, out_noinit, outer, T, false, C);
    ple_dilated_conv_cpu(normed, weights, st_zero, out_zero, outer, T, true, C);
    EXPECT_TRUE(out_noinit == out_zero);
    EXPECT_TRUE(st_noinit == st_zero);

    // 4. ple_gate_cpu produces finite outputs and respects sign/floor semantics.
    const int H = 8;
    const int D = H * kHcCount;
    std::vector<uint16_t> key(D), val(H), hid(D), nk(D, 0), nq(D, 0), nc(D, 0);
    std::vector<uint16_t> g_out(D), n_out(D);
    for (int i = 0; i < D; ++i) {
        key[i] = f32_to_bf16_bits(dist(rng));
        hid[i] = f32_to_bf16_bits(dist(rng));
    }
    for (int i = 0; i < H; ++i) val[i] = f32_to_bf16_bits(1.0f);
    ple_gate_cpu(key, val, hid, nk, nq, nc, g_out, n_out, 1, H, kHcCount, kRmsNormEps);
    for (int i = 0; i < D; ++i) {
        EXPECT_TRUE(std::isfinite(bf16_bits_to_f32(g_out[i])));
        EXPECT_TRUE(std::isfinite(bf16_bits_to_f32(n_out[i])));
    }
    // Zero key => dot = 0 => sign = 0 => sigmoid(0) = 0.5 => gated == 0.5 * val.
    std::fill(key.begin(), key.end(), uint16_t{0});
    ple_gate_cpu(key, val, hid, nk, nq, nc, g_out, n_out, 1, H, kHcCount, kRmsNormEps);
    for (int i = 0; i < D; ++i) {
        EXPECT_NEAR(bf16_bits_to_f32(g_out[i]), 0.5f, 1e-3);
    }
}

void test_splitk_tile_geometry_and_math() {
    // 1. M > 64 must fall back to cuBLAS / cuBLASLt; prefill cuBLASLt covers M >= 65
    // (including 65..255 chunked/incremental prefill and M >= 256 full prefill),
    // while small-M strict-FP32 split-K cuBLASLt covers 5 <= M <= 64 (fallback when TC/GEMV
    // does not engage, e.g. hc_down M=33..64, qsa_qkv/ple_kv M=17..64).
    EXPECT_TRUE(kGemvScalarMaxM == 6);
    EXPECT_TRUE(kGemvMaxCustomM == 64);
    EXPECT_TRUE(kLmHeadMaxTopK == 64);
    EXPECT_TRUE(kLmHeadMaxBatchM == 32);
    EXPECT_TRUE(kLmHeadArgmaxMaxBatchM == 64);
    EXPECT_TRUE(kLtMinM == 65);
    EXPECT_TRUE(kLtSmallMinM == 5);
    EXPECT_TRUE(kLtSmallMaxM == 64);
    for (int m : {0, 1, 4, 5, 8, 16, 32, 64}) {
        EXPECT_TRUE(!use_cublaslt_bf16(m));
    }
    for (int m : {65, 96, 128, 192, 255, 256, 257, 512, 1024, 4096, 8192}) {
        EXPECT_TRUE(use_cublaslt_bf16(m));
    }
    for (int m : {0, 1, 4, 65, 128, 255, 256, 512}) {
        EXPECT_TRUE(!use_cublaslt_small_bf16(m));
    }
    for (int m : {5, 8, 16, 32, 64}) {
        EXPECT_TRUE(use_cublaslt_small_bf16(m));
    }
    // Shape-gated small-M dispatch: never intercepts LM Head (N > 16384); M <= 16 restricts to
    // split-K-benefiting projections (N <= 4096, K >= 2048); M=17..64 covers all N <= 16384.
    for (int m : {5, 8, 16, 32, 64}) {
        EXPECT_TRUE(!use_cublaslt_small_bf16(m, 248320, 2048)); // LM Head stays on cublasGemmEx
    }
    for (int m : {5, 8, 16}) {
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 64, 2048));     // gdn_ba
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 272, 8192));    // hc_down
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 256, 8192));    // fhc_down
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 640, 2048));    // qsa_idx
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 2048, 4096));   // out_proj
        EXPECT_TRUE(!use_cublaslt_small_bf16(m, 8192, 256));   // hc_up (short K)
        EXPECT_TRUE(!use_cublaslt_small_bf16(m, 9216, 2048));  // qsa_qkv (wide N)
        EXPECT_TRUE(!use_cublaslt_small_bf16(m, 10240, 2048)); // ple_kv (wide N)
        EXPECT_TRUE(!use_cublaslt_small_bf16(m, 12288, 2048)); // gdn_qkvz (wide N)
    }
    for (int m : {32, 64}) {
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 8192, 256));
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 9216, 2048));
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 10240, 2048));
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 12288, 2048));
        EXPECT_TRUE(use_cublaslt_small_bf16(m, 2048, 4096));
    }
    // Huge vocab LM Head uses custom GEMV only for M=1..6; M >= 7 falls back to cublasGemmEx.
    for (int m : {7, 8, 16, 32, 128}) {
        const auto p = plan_gemv_splitk(m, 248320, 2048);
        EXPECT_TRUE(!p.use_custom_gemv);
    }
    // M > 64 dense shapes fall back to cuBLASLt / cuBLAS.
    for (int m : {65, 96, 128, 256}) {
        EXPECT_TRUE(!plan_gemv_splitk(m, 2048, 4096).use_custom_gemv);
        EXPECT_TRUE(!plan_gemv_splitk(m, 64, 2048).use_custom_gemv);
        EXPECT_TRUE(!plan_gemv_splitk(m, 12288, 2048).use_custom_gemv);
    }
    // M = 9..64 2D warp-tiled zero-spill TC path (split_k == 1, workspace == 0, ZERO splitKreduce):
    // Covers ALL winning dense projections across M=9..64 wherever it strictly beats cublasLt/GemmEx.
    {
        for (int m : {9, 12, 16, 17, 24, 32, 48, 64}) {
            // Ultra-narrow N (gdn_ba, router): 1x1x16 across all M=9..64.
            for (int n : {64, 256}) {
                const auto p = plan_gemv_splitk(m, n, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 1 && p.warps_per_row == 16 &&
                            p.tc_warp_mtiles == 1 && p.tc_warp_ntiles == 1);
                EXPECT_TRUE(p.rows_per_block == 8 && p.threads_per_block == 512);
                EXPECT_TRUE(p.grid_n == (n + 7) / 8 && p.grid_m == (m + 15) / 16);
            }
            // Narrow-N medium-K (512x2048): 1x1x16 (M<=32), 1x2x8 (M<=64).
            {
                const auto p = plan_gemv_splitk(m, 512, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 32) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 1 && p.warps_per_row == 16);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 8);
                }
            }
            // qsa_idx (640x2048): 1x1x16 (M<=16), 1x2x8 (M=17..64).
            {
                const auto p = plan_gemv_splitk(m, 640, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 16) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 1 && p.warps_per_row == 16 && p.grid_n == 80);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 8 && p.grid_n == 40);
                }
            }
            // shared_gate_up (1024x2048): 1x1x16 (M<=16), 1x2x8 (M<=32), 1x2x8m2_L2 (M=33..64).
            {
                const auto p = plan_gemv_splitk(m, 1024, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                EXPECT_TRUE(p.threads_per_block == 512);
                if (m <= 16) {
                    EXPECT_TRUE(p.rows_per_block == 8 && p.tc_warps_m == 1 &&
                                p.tc_warps_n == 1 && p.warps_per_row == 16);
                } else {
                    EXPECT_TRUE(p.rows_per_block == 16 && p.tc_warps_m == 1 &&
                                p.tc_warps_n == 2 && p.warps_per_row == 8);
                }
                EXPECT_TRUE(p.tc_warp_mtiles == (m <= 32 ? 1 : 2));
                EXPECT_TRUE(p.tc_keep_l2_w == (m > 32));
            }
            // shared_down (2048x512): 1x2x4 (M<=32), 2x2x4m2 (M=33..64).
            {
                const auto p = plan_gemv_splitk(m, 2048, 512);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                EXPECT_TRUE(p.rows_per_block == 16);
                EXPECT_TRUE(p.tc_warps_m == (m <= 32 ? 1 : 2) && p.warps_per_row == 4 &&
                            p.tc_warp_mtiles == (m <= 32 ? 1 : 2));
            }
            // out_proj (2048x4096), mtp_fc (2048x2048), 2048x8192:
            // 1x2x8 (M<=16), 2x2x4 (M<=32), 1x2x4n2 (M<=48), 1x2x4m2n2 (M<=64).
            for (int k : {2048, 4096, 8192}) {
                const auto p = plan_gemv_splitk(m, 2048, k);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 16) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 8 && p.rows_per_block == 16);
                } else if (m <= 32) {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 2 && p.warps_per_row == 4 && p.rows_per_block == 16);
                } else if (m <= 48) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 4 &&
                                p.tc_warp_mtiles == 1 && p.tc_warp_ntiles == 2 && p.rows_per_block == 32);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 4 &&
                                p.tc_warp_mtiles == 2 && p.tc_warp_ntiles == 2 && p.rows_per_block == 32);
                }
            }
            // hc_up (8192x256): 1x4x1 0-SMEM (M<=16), 2x2x1n2 0-SMEM (M<=32), 4x2x1 0-SMEM (M<=48), 2x2x2m2 (M<=64).
            {
                const auto p = plan_gemv_splitk(m, 8192, 256);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 16) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 4 && p.warps_per_row == 1 && p.rows_per_block == 32);
                } else if (m <= 32) {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 2 && p.warps_per_row == 1 && p.tc_warp_ntiles == 2 && p.rows_per_block == 32);
                } else if (m <= 48) {
                    EXPECT_TRUE(p.tc_warps_m == 4 && p.tc_warps_n == 2 && p.warps_per_row == 1);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 2 && p.warps_per_row == 2 && p.tc_warp_mtiles == 2);
                }
            }
            // 2560x2048 (dflash2_qkv) & 4096x2048: 1x2x4 (M<=16, 100% active), 2x1x4 (M<=32), 4x1x2 (M<=64).
            for (int n_med : {2560, 4096}) {
                const auto p = plan_gemv_splitk(m, n_med, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 16) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 4);
                } else if (m <= 32) {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 1 && p.warps_per_row == 4);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 4 && p.tc_warps_n == 1 && p.warps_per_row == 2);
                }
            }
            // gdn_qkvz (12288x2048): 1x2x4 (M<=16), 2x1x4 (M<=32), 4x1x2 (M<=64).
            {
                const auto p = plan_gemv_splitk(m, 12288, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 16) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 4);
                } else if (m <= 32) {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 1 && p.warps_per_row == 4);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 4 && p.tc_warps_n == 1 && p.warps_per_row == 2);
                }
            }
            // 8192x2048: 1x2x4 (M<=16), 2x1x4 (M<=32), 4x2x1 0-SMEM (M<=64).
            {
                const auto p = plan_gemv_splitk(m, 8192, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 16) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 4);
                } else if (m <= 32) {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 1 && p.warps_per_row == 4);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 4 && p.tc_warps_n == 2 && p.warps_per_row == 1);
                }
            }
            // ple_kv (10240x2048): 1x2x4 (M<=16), 2x1x4 (M<=32), 3x1x2n2 (M<=48), 2x1x2m2n2 (M<=64).
            {
                const auto p = plan_gemv_splitk(m, 10240, 2048);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
                if (m <= 16) {
                    EXPECT_TRUE(p.tc_warps_m == 1 && p.tc_warps_n == 2 && p.warps_per_row == 4);
                } else if (m <= 32) {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 1 && p.warps_per_row == 4);
                } else if (m <= 48) {
                    EXPECT_TRUE(p.tc_warps_m == 3 && p.tc_warps_n == 1 && p.warps_per_row == 2 && p.tc_warp_ntiles == 2);
                } else {
                    EXPECT_TRUE(p.tc_warps_m == 2 && p.tc_warps_n == 1 && p.warps_per_row == 2 &&
                                p.tc_warp_mtiles == 2 && p.tc_warp_ntiles == 2);
                }
            }
            // qsa_qkv (9216x2048) & qsa_qkv_idx (9856x2048): 1x2x4 (M<=16), 2x1x4 (M<=32); M=33..64 stays on cublasLt (sk=1).
            for (int qsa_n : {9216, 9856}) {
                const auto p = plan_gemv_splitk(m, qsa_n, 2048);
                if (m <= 16) {
                    EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.tc_warps_m == 1 &&
                                p.tc_warps_n == 2 && p.warps_per_row == 4 && p.tc_warp_ntiles == 1);
                } else if (m <= 32) {
                    EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.tc_warps_m == 2 &&
                                p.tc_warps_n == 1 && p.warps_per_row == 4 && p.tc_warp_ntiles == 1);
                } else {
                    EXPECT_TRUE(!p.use_custom_gemv);
                }
            }
        }
        // hc_down / fhc_down / 512x8192: TC 1x1x16 for M=9..32; portable SM120 Cluster-DSMEM
        // cp.async TC (zero workspace, zero splitKreduce) for M=33..64!
        for (int n : {256, 272, 512}) {
            for (int m : {9, 16, 17, 24, 32}) {
                const auto p = plan_gemv_splitk(m, n, 8192);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.tc_warps_m == 1 &&
                            p.warps_per_row == 16 && p.tc_cluster_k == 1);
            }
            for (int m : {33, 48, 56, 64}) {
                const auto p = plan_gemv_splitk(m, n, 8192);
                EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 &&
                            p.workspace_bytes == 0 && p.grid_m == 2);
                if (n <= 288) {
                    EXPECT_TRUE(p.tc_cluster_k == 8 && p.rows_per_block == 16 &&
                                p.threads_per_block == 64 && p.grid_k == 8);
                } else if (m <= 56) {
                    EXPECT_TRUE(p.tc_cluster_k == 4 && p.rows_per_block == 16 &&
                                p.threads_per_block == 64 && p.grid_k == 4);
                } else {
                    EXPECT_TRUE(p.tc_cluster_k == 8 && p.rows_per_block == 32 &&
                                p.threads_per_block == 128 && p.grid_k == 8);
                }
            }
        }
    }
    // Unaligned K falls back to cuBLAS.
    EXPECT_TRUE(!plan_gemv_splitk(1, 2048, 2050).use_custom_gemv);
    EXPECT_TRUE(!plan_gemv_splitk(5, 2048, 2050).use_custom_gemv);
    EXPECT_TRUE(!plan_gemv_splitk(8, 2048, 2050).use_custom_gemv);
    EXPECT_TRUE(!plan_gemv_splitk(32, 2048, 2050).use_custom_gemv);

    // Single-CTA SM120 BF16 Tensor Core path at M=7..8 (split_k == 1, workspace == 0, ZERO splitKreduce).
    // Note: gdn_ba (64x2048) stays on 64-CTA 1-row/CTA 4w scalar coop for M=1..8 (beats 8-CTA TC).
    const std::tuple<int, int, int, int, int> tc_m78_shapes[] = {
        {256, 2048,  8, 16, 16},  // router
        {272, 8192,  8, 16, 16},  // hc_down
        {256, 8192,  8, 16, 16},  // fhc_down
        {640, 2048,  8, 16, 16},  // qsa_idx
        {1024, 2048, 8, 16, 16},  // shared_gate_up (lean REG:40 16w)
        {2048, 512,  8,  4,  4},  // shared_down (4w, 4 CTAs/SM)
        {2048, 4096, 8, 16, 16},  // out_proj (lean REG:40 16w)
        {2048, 8192, 8, 16, 16},  // 2048x8192 (16w)
        {8192, 256, 32,  1,  4},  // hc_up (4x1 independent N-warps, 0 SMEM/sync)
    };
    for (const auto& [n, k, exp_rpb, exp_wpr, exp_wpb] : tc_m78_shapes) {
        for (int m : {7, 8}) {
            const auto p = plan_gemv_splitk(m, n, k);
            EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma);
            EXPECT_TRUE(p.split_k == 1 && p.grid_k == 1 && p.workspace_bytes == 0);
            EXPECT_TRUE(p.rows_per_block == exp_rpb && p.warps_per_row == exp_wpr);
            EXPECT_TRUE(p.threads_per_block == exp_wpb * 32);
            EXPECT_TRUE(p.grid_n == (n + exp_rpb - 1) / exp_rpb);
            EXPECT_TRUE(gemm_bf16_supports_pdl(p));
        }
    }
    // Wide-N (9216..12288 x 2048):
    // - M=1..2: scalar 1-row 2w coop
    // - M=3: scalar 1-row 2w coop for n < 10240 (qsa_qkv/qsa_qkv_idx); lean TC 16w for n >= 10240 (ple_kv/gdn_qkvz)
    // - M=4..8: lean REG:38 TC 16w (3 CTAs/SM = 48 warps/SM)
    // - M=9..16: 2D warp-tiled TC!
    for (int n : {9216, 9856, 10240, 12288}) {
        for (int m : {1, 2}) {
            const auto p = plan_gemv_splitk(m, n, 2048);
            EXPECT_TRUE(p.use_custom_gemv && !p.use_tc_mma && p.rows_per_block == 1 &&
                        p.warps_per_row == 2);
            EXPECT_TRUE(gemm_bf16_supports_pdl(p));
        }
        {
            const auto p3 = plan_gemv_splitk(3, n, 2048);
            if (n >= 10240) {
                EXPECT_TRUE(p3.use_custom_gemv && p3.use_tc_mma && p3.warps_per_row == 16);
            } else {
                EXPECT_TRUE(p3.use_custom_gemv && !p3.use_tc_mma && p3.rows_per_block == 1 &&
                            p3.warps_per_row == 2);
            }
            EXPECT_TRUE(gemm_bf16_supports_pdl(p3));
        }
        for (int m : {4, 5, 6, 8}) {
            const auto p = plan_gemv_splitk(m, n, 2048);
            EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.warps_per_row == 16);
            EXPECT_TRUE(gemm_bf16_supports_pdl(p));
        }
        for (int m : {12, 16, 17, 24, 32}) {
            const auto p = plan_gemv_splitk(m, n, 2048);
            EXPECT_TRUE(p.use_custom_gemv && p.use_tc_mma && p.split_k == 1 && p.workspace_bytes == 0);
            EXPECT_TRUE(gemm_bf16_supports_pdl(p));
        }
        EXPECT_TRUE(!gemm_bf16_supports_pdl(33, n, 2048));
        EXPECT_TRUE(!gemm_bf16_supports_pdl(64, n, 2048));
    }
    // M=6..8: hc_down/fhc_down/router/qsa_idx/shared_gate_up/out_proj/hc_up engage TC;
    // gdn_ba (64x2048) stays scalar 1-row 4w coop (64 CTAs) across all M=1..8 with overlapped kernel launch (PDL) support.
    EXPECT_TRUE(plan_gemv_splitk(6, 272, 8192).use_tc_mma);
    EXPECT_TRUE(plan_gemv_splitk(6, 256, 8192).use_tc_mma);
    EXPECT_TRUE(plan_gemv_splitk(6, 256, 2048).use_tc_mma);
    EXPECT_TRUE(plan_gemv_splitk(6, 640, 2048).use_tc_mma);
    EXPECT_TRUE(plan_gemv_splitk(6, 1024, 2048).use_tc_mma);
    EXPECT_TRUE(plan_gemv_splitk(6, 2048, 4096).use_tc_mma);
    EXPECT_TRUE(plan_gemv_splitk(6, 8192, 256).use_tc_mma);
    for (int m : {1, 2, 3, 4, 6, 7, 8}) {
        const auto pba = plan_gemv_splitk(m, 64, 2048);
        EXPECT_TRUE(pba.use_custom_gemv && !pba.use_tc_mma && pba.rows_per_block == 1 &&
                    pba.warps_per_row == 4 && pba.grid_n == 64);
        EXPECT_TRUE(gemm_bf16_supports_pdl(pba));
    }

    // 2. Qwen4 LM Head (248320 x 2048): saturates SMs with split_k = 1, zero workspace (M=1..6).
    for (int m = 1; m <= 6; ++m) {
        const auto p = plan_gemv_splitk(m, 248320, 2048);
        EXPECT_TRUE(p.use_custom_gemv && !p.use_tc_mma);
        EXPECT_TRUE(p.split_k == 1);
        EXPECT_TRUE(p.workspace_bytes == 0);
        EXPECT_TRUE(p.rows_per_block == 8);
        EXPECT_TRUE(p.warps_per_row == 1);
        EXPECT_TRUE(p.grid_n * p.rows_per_block >= 248320);
        EXPECT_TRUE(p.k_chunk_elems == 2048);
        EXPECT_TRUE(!gemm_bf16_supports_pdl(p));
    }

    // 3. M=1..3 scalar 1-row coop on out_proj (8w at M=1; 2w at M=2,3), router, qsa_idx, sh_gate_up;
    // M=1..5 scalar 1-row coop on hc_down, fhc_down; M=1..8 scalar on gdn_ba;
    // M=1..2 shared_down uses 1-warp 4-row v8; M=3..8 TC on hc_up (4x1), shared_down (4w);
    // M=4..8 lean REG:38 TC 16w on out_proj, router, qsa_idx, sh_gate_up, mtp_fc, qsa_qkv.
    {
        const auto out1 = plan_gemv_splitk(1, 2048, 4096);
        const auto out2 = plan_gemv_splitk(2, 2048, 4096);
        const auto out3 = plan_gemv_splitk(3, 2048, 4096);
        const auto out4 = plan_gemv_splitk(4, 2048, 4096);
        EXPECT_TRUE(out1.use_custom_gemv && !out1.use_tc_mma && out1.rows_per_block == 1 && out1.warps_per_row == 8);
        EXPECT_TRUE(out2.use_custom_gemv && !out2.use_tc_mma && out2.rows_per_block == 1 && out2.warps_per_row == 2);
        EXPECT_TRUE(out3.use_custom_gemv && !out3.use_tc_mma && out3.rows_per_block == 1 && out3.warps_per_row == 2);
        EXPECT_TRUE(out4.use_custom_gemv && out4.use_tc_mma && out4.warps_per_row == 16);
        const auto sd1 = plan_gemv_splitk(1, 2048, 512);
        const auto sd2 = plan_gemv_splitk(2, 2048, 512);
        const auto sd3 = plan_gemv_splitk(3, 2048, 512);
        const auto sd4 = plan_gemv_splitk(4, 2048, 512);
        EXPECT_TRUE(sd1.use_custom_gemv && !sd1.use_tc_mma && sd1.rows_per_block == 4 && sd1.warps_per_row == 1 && sd1.threads_per_block == 128);
        EXPECT_TRUE(sd2.use_custom_gemv && !sd2.use_tc_mma && sd2.rows_per_block == 4 && sd2.warps_per_row == 1 && sd2.threads_per_block == 128);
        EXPECT_TRUE(sd3.use_custom_gemv && sd3.use_tc_mma && sd3.warps_per_row == 4);
        EXPECT_TRUE(sd4.use_custom_gemv && sd4.use_tc_mma && sd4.warps_per_row == 4);
        EXPECT_TRUE(plan_gemv_splitk(4, 8192, 256).use_tc_mma);
        EXPECT_TRUE(gemm_bf16_supports_pdl(1, 8192, 256));
        EXPECT_TRUE(gemm_bf16_supports_pdl(4, 8192, 256));
        EXPECT_TRUE(gemm_bf16_supports_pdl(8, 8192, 256));
        EXPECT_TRUE(gemm_bf16_supports_pdl(1, 2048, 512));
        EXPECT_TRUE(gemm_bf16_supports_pdl(4, 2048, 512));
        EXPECT_TRUE(gemm_bf16_supports_pdl(8, 2048, 4096));
        EXPECT_TRUE(!gemm_bf16_supports_pdl(1, 2048, 2050));
        EXPECT_TRUE(gemm_bf16_supports_pdl(9, 2048, 4096));
        EXPECT_TRUE(gemm_bf16_supports_pdl(16, 2048, 4096));
        EXPECT_TRUE(gemm_bf16_supports_pdl(16, 8192, 256));
        EXPECT_TRUE(gemm_bf16_supports_pdl(16, 64, 2048));
        EXPECT_TRUE(gemm_bf16_supports_pdl(16, 2560, 2048));
        EXPECT_TRUE(gemm_bf16_supports_pdl(16, 2048, 10240));
        EXPECT_TRUE(gemm_bf16_supports_pdl(17, 2048, 4096));
        EXPECT_TRUE(gemm_bf16_supports_pdl(32, 2048, 4096));
        EXPECT_TRUE(gemm_bf16_supports_pdl(9, 272, 8192));
        EXPECT_TRUE(gemm_bf16_supports_pdl(16, 272, 8192));
        EXPECT_TRUE(gemm_bf16_supports_pdl(17, 272, 8192));
        EXPECT_TRUE(gemm_bf16_supports_pdl(32, 272, 8192));
        EXPECT_TRUE(gemm_bf16_supports_pdl(32, 256, 8192));
        EXPECT_TRUE(gemm_bf16_supports_pdl(32, 8192, 256));
        EXPECT_TRUE(gemm_bf16_supports_pdl(32, 64, 2048));
        EXPECT_TRUE(!gemm_bf16_supports_pdl(33, 2048, 4096));
        EXPECT_TRUE(!gemm_bf16_supports_pdl(33, 272, 8192));
        EXPECT_TRUE(!gemm_bf16_supports_pdl(64, 2048, 4096));
        // Exhaustive Qwen4-35B-A3B & DFlash2 M=1..16 dense projection coverage check:
        // ZERO dense projections fall through to cuBLASLt, and M=9..16 has ZERO idle M-warps.
        const std::pair<int, int> all_dense_shapes[] = {
            {64, 2048},    // gdn_ba
            {256, 2048},   // router / dflash2_selector
            {256, 8192},   // fhc_down
            {272, 8192},   // hc_down
            {512, 2048},   // dflash2_kv / dflash2_conv
            {640, 2048},   // qsa_idx
            {1024, 2048},  // shared_gate_up
            {2048, 512},   // shared_down
            {2048, 2048},  // mtp_fc / dflash2_o
            {2048, 4096},  // gdn_out_proj / qsa_o_proj
            {2048, 6144},  // dflash2_down
            {2048, 10240}, // dflash2_fc
            {2560, 2048},  // dflash2_qkv
            {8192, 256},   // hc_up
            {9216, 2048},  // qsa_qkv
            {9856, 2048},  // qsa_qkv_idx
            {10240, 2048}, // ple_kv
            {12288, 2048}, // gdn_qkvz / dflash2_gate_up
        };
        for (const auto& [dn, dk] : all_dense_shapes) {
            for (int dm : {1, 2, 4, 8, 9, 16}) {
                const auto dp = plan_gemv_splitk(dm, dn, dk);
                EXPECT_TRUE(dp.use_custom_gemv && dp.split_k == 1 && dp.workspace_bytes == 0);
                EXPECT_TRUE(gemm_bf16_supports_pdl(dp));
                if (dm >= 9) {
                    EXPECT_TRUE(dp.use_tc_mma && dp.tc_warps_m == 1 && dp.tc_warp_mtiles == 1 && dp.grid_m == 1);
                }
            }
        }
        // M=4 router (256x2048) & 512x2048 engage lean REG:38 TC 16w; M=3 stays on scalar coop v8.
        {
            const auto rt3 = plan_gemv_splitk(3, 256, 2048);
            const auto rt4 = plan_gemv_splitk(4, 256, 2048);
            const auto s512_4 = plan_gemv_splitk(4, 512, 2048);
            EXPECT_TRUE(rt3.use_custom_gemv && !rt3.use_tc_mma && rt3.warps_per_row == 4);
            EXPECT_TRUE(rt4.use_custom_gemv && rt4.use_tc_mma && rt4.warps_per_row == 16);
            EXPECT_TRUE(s512_4.use_custom_gemv && s512_4.use_tc_mma && s512_4.warps_per_row == 16);
        }
        EXPECT_TRUE(!plan_gemv_splitk(2, 8192, 256).use_tc_mma);
        EXPECT_TRUE(!plan_gemv_splitk(2, 2048, 512).use_tc_mma);
    }

    // 4. Narrow-N (N <= 1024, K >= 2048):
    // - hc_down/fhc_down (K=8192) & gdn_ba (N=64): single-CTA 1-row/CTA cooperative v8 at M=1..5.
    // - qsa_idx (640x2048) & sh_gate_up (1024x2048): scalar 1-row coop at M=1..3, lean TC 16w at M=4..8.
    const std::tuple<int, int, int, int, int> narrow_scalar_shapes[] = {
        {272, 8192, 8, 8, 5},  // HC down + inject: 1 row/CTA -> 272 CTAs (M=1..5)
        {256, 8192, 8, 8, 5},  // Final HC down: 1 row/CTA -> 256 CTAs (M=1..5)
        {64, 2048, 4, 4, 8},   // GDN in_proj_ba: 1 row/CTA -> 64 CTAs (M=1..8)
        {640, 2048, 8, 4, 3},  // QSA indexer: 1 row/CTA -> 8w at M=1, 4w at M=2..3
        {1024, 2048, 4, 2, 3}, // Shared gate+up: 1 row/CTA -> 4w at M=1,3; 2w at M=2
    };
    for (const auto& [n, k, exp_wpr_m1, exp_wpr_m2, max_sc_m] : narrow_scalar_shapes) {
        for (int m : {1, 2, 3, 4, 5}) {
            if (m > max_sc_m) continue;
            const auto p = plan_gemv_splitk(m, n, k);
            const int exp_wpr = (m == 1) ? exp_wpr_m1 : ((m == 3 && n == 1024) ? 4 : exp_wpr_m2);
            EXPECT_TRUE(p.use_custom_gemv && !p.use_tc_mma);
            EXPECT_TRUE(p.split_k == 1 && p.grid_k == 1 && p.workspace_bytes == 0);
            EXPECT_TRUE(p.rows_per_block == 1 && p.warps_per_row == exp_wpr);
            EXPECT_TRUE(p.threads_per_block == exp_wpr * 32);
            EXPECT_TRUE(p.grid_n == n && p.k_chunk_elems == k);
        }
    }

    // 5. Small-K wide-N (hc_up 8192x256): M=1..2 uses 1-warp 2-row half-warp v8 (256-bit X, 0 SMEM/sync);
    // LM Head uses 4-warp 2-row v8.
    {
        for (int m : {1, 2}) {
            const auto phc = plan_gemv_splitk(m, 8192, 256, kSm120DefaultSms, 0);
            EXPECT_TRUE(phc.use_custom_gemv && !phc.use_tc_mma && phc.split_k == 1);
            EXPECT_TRUE(phc.rows_per_block == 2 && phc.warps_per_row == 1 && phc.threads_per_block == 32);
            EXPECT_TRUE(phc.grid_n == 4096 && phc.workspace_bytes == 0);
        }

        const auto plm = plan_gemv_splitk(2, 248320, 2048, kSm120DefaultSms, 0);
        EXPECT_TRUE(plm.use_custom_gemv && !plm.use_tc_mma && plm.split_k == 1);
        EXPECT_TRUE(plm.rows_per_block == 8 && plm.warps_per_row == 1 && plm.threads_per_block == 128);
        EXPECT_TRUE(plm.grid_n == (248320 + 7) / 8 && plm.workspace_bytes == 0);
    }

    // 6. Verify explicit Split-K range helper & FP32 accumulation equivalence for manual plans.
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const int M = 3, N = 64, K = 2048;
    std::vector<uint16_t> X(M * K), W(N * K), Y_ref(M * N);
    for (auto& v : X) v = f32_to_bf16_bits(dist(rng));
    for (auto& v : W) v = f32_to_bf16_bits(dist(rng));
    gemm_bf16_cpu(X, W, Y_ref, M, N, K);

    GemvPlan plan = plan_gemv_splitk(M, N, K);
    EXPECT_TRUE(plan.split_k == 1 && plan.warps_per_row == 4);
    // Also exercise manual split_k > 1 range partitioning.
    plan.split_k = 8;
    plan.grid_k = 8;
    plan.k_chunk_elems = ((K / kGemvVecWidth + plan.split_k - 1) / plan.split_k) * kGemvVecWidth;
    {
        int covered = 0;
        for (int s = 0; s < plan.split_k; ++s) {
            int kb = 0, ke = 0;
            splitk_range(plan, s, kb, ke);
            EXPECT_TRUE(kb == covered);
            EXPECT_TRUE(ke >= kb && ke <= K);
            EXPECT_TRUE((kb % kGemvVecWidth) == 0);
            covered = ke;
        }
        EXPECT_TRUE(covered == K);
    }
    std::vector<float> partials(static_cast<size_t>(plan.split_k) * M * N, 0.0f);
    for (int s = 0; s < plan.split_k; ++s) {
        int kb = 0, ke = 0;
        splitk_range(plan, s, kb, ke);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int kk = kb; kk < ke; ++kk) {
                    acc += bf16_bits_to_f32(X[m * K + kk]) * bf16_bits_to_f32(W[n * K + kk]);
                }
                partials[(static_cast<size_t>(s) * M + m) * N + n] = acc;
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float total = 0.0f;
            for (int s = 0; s < plan.split_k; ++s) {
                total += partials[(static_cast<size_t>(s) * M + m) * N + n];
            }
            const float ref = bf16_bits_to_f32(Y_ref[m * N + n]);
            const float got = bf16_bits_to_f32(f32_to_bf16_bits(total));
            EXPECT_NEAR(got, ref, 1e-2);
        }
    }

    // 7. Fused LM Head greedy argmax planner & CPU equivalence (incl. tie-breaking).
    {
        const auto plan_lm = plan_lm_head_argmax(248320, 2048, 188);
        EXPECT_TRUE(plan_lm.grid_blocks == 188 * 4);
        EXPECT_TRUE(plan_lm.warps_per_block == 8);
        EXPECT_TRUE(plan_lm.threads_per_block == 256);
        EXPECT_TRUE((plan_lm.total_workspace_bytes % kGemvWorkspaceAlign) == 0);
        // Tiny partial buffer vs full 496 KB BF16 logits buffer.
        EXPECT_TRUE(plan_lm.total_workspace_bytes < 16384u);

        // Nonpositive counts request device detection at launch. The CPU plan
        // must also cover a device with more SMs than the default target.
        for (int requested : {-1, 0}) {
            const auto arg = plan_lm_head_argmax(248320, 2048, requested, 8);
            const auto top = plan_lm_head_topk(248320, 2048, 20, 8, requested);
            EXPECT_TRUE(arg.grid_blocks == 4 * kSm120DefaultSms);
            EXPECT_TRUE(top.grid_blocks == 2 * kSm120DefaultSms);
            for (int detected : {3, 120, 188, 256}) {
                const int sms = lm_head_sms(requested, detected);
                EXPECT_TRUE(sms == std::min(kSm120DefaultSms, detected));
                EXPECT_TRUE(plan_lm_head_argmax(248320, 2048, sms, 8).total_workspace_bytes <=
                            arg.total_workspace_bytes);
                EXPECT_TRUE(plan_lm_head_topk(248320, 2048, 20, 8, sms).total_workspace_bytes <=
                            top.total_workspace_bytes);
            }
        }
        EXPECT_TRUE(plan_lm_head_argmax(248320, 2048, 3, 8).grid_blocks == 12);
        EXPECT_TRUE(plan_lm_head_topk(248320, 2048, 20, 8, 3).grid_blocks == 6);

        const int lN = 32, lK = 16;
        std::vector<uint16_t> lx(lK), lw(lN * lK), ly(lN);
        for (auto& v : lx) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : lw) v = f32_to_bf16_bits(dist(rng));
        // Force an exact tie between rows 7 and 19.
        std::copy(lw.begin() + 7 * lK, lw.begin() + 8 * lK, lw.begin() + 19 * lK);
        gemm_bf16_cpu(lx, lw, ly, 1, lN, lK);
        EXPECT_TRUE(lm_head_greedy_argmax_cpu(lx, lw, lN, lK) == greedy_argmax_bf16_cpu(ly));
        // Direct tie test: lower row index wins.
        std::vector<uint16_t> tx(8, f32_to_bf16_bits(1.0f));
        std::vector<uint16_t> tw(4 * 8, f32_to_bf16_bits(0.0f));
        tw[1 * 8] = f32_to_bf16_bits(2.0f);
        tw[3 * 8] = f32_to_bf16_bits(2.0f);
        EXPECT_TRUE(lm_head_greedy_argmax_cpu(tx, tw, 4, 8) == 1);

        // Batched M=1..64 planner sizing & tie-break equivalence vs unfused GEMV + argmax.
        for (int bm : {1, 2, 3, 4, 5, 6, 16, 17, 32, 48, 64}) {
            const auto plan_bm = plan_lm_head_argmax(248320, 2048, 188, bm);
            EXPECT_TRUE(plan_bm.m == bm);
            EXPECT_TRUE(plan_bm.grid_blocks == 188 * 4);
            EXPECT_TRUE(plan_bm.partial_vals_bytes >=
                        static_cast<size_t>(bm) * static_cast<size_t>(plan_bm.grid_blocks) * sizeof(float));
            EXPECT_TRUE(plan_bm.partial_ids_bytes >=
                        static_cast<size_t>(bm) * static_cast<size_t>(plan_bm.grid_blocks) * sizeof(int32_t));
            EXPECT_TRUE((plan_bm.total_workspace_bytes % kGemvWorkspaceAlign) == 0);
            EXPECT_TRUE(plan_bm.total_workspace_bytes ==
                        plan_bm.partial_vals_bytes + plan_bm.partial_ids_bytes);
            // Tiny partial buffer (< 512 KiB even at M=64 vs 31.8 MiB [64, 248320] BF16 logits).
            EXPECT_TRUE(plan_bm.total_workspace_bytes < (size_t{512} << 10));
            if (bm == 1) {
                EXPECT_TRUE(plan_bm.total_workspace_bytes == plan_lm.total_workspace_bytes);
            }

            std::vector<uint16_t> bx(static_cast<size_t>(bm) * lK);
            std::vector<uint16_t> by(static_cast<size_t>(bm) * lN);
            std::vector<int32_t> bids(static_cast<size_t>(bm), -1);
            for (auto& v : bx) v = f32_to_bf16_bits(dist(rng));
            gemm_bf16_cpu(bx, lw, by, bm, lN, lK);
            lm_head_greedy_argmax_batched_cpu(bx, lw, bids, bm, lN, lK);
            for (int r = 0; r < bm; ++r) {
                const auto row_logits = std::span<const uint16_t>(by).subspan(
                    static_cast<size_t>(r) * lN, static_cast<size_t>(lN));
                EXPECT_TRUE(bids[r] == greedy_argmax_bf16_cpu(row_logits));
            }
        }
        // Batched exact tie test: lower row index wins for every row in M=4 and M=64.
        for (int tm : {4, 64}) {
            std::vector<uint16_t> btx(static_cast<size_t>(tm) * 8, f32_to_bf16_bits(1.0f));
            std::vector<int32_t> btids(static_cast<size_t>(tm), -1);
            lm_head_greedy_argmax_batched_cpu(btx, tw, btids, tm, 4, 8);
            for (int r = 0; r < tm; ++r) {
                EXPECT_TRUE(btids[r] == 1);
            }
        }

        // 7b. Fused batched LM Head Top-K planner & CPU reference (M=1..32, 1 <= top_k <= 64).
        for (int bm : {1, 4, 8, 16, 17, 24, 32}) {
            for (int tk : {1, 20, 64}) {
                const auto ptk = plan_lm_head_topk(248320, 2048, tk, bm, 188);
                EXPECT_TRUE(ptk.m == bm && ptk.top_k == tk);
                EXPECT_TRUE(ptk.grid_blocks == 188 * 2);
                EXPECT_TRUE(ptk.threads_per_block == 256 && ptk.warps_per_block == 8);
                EXPECT_TRUE((ptk.partial_vals_bytes % kGemvWorkspaceAlign) == 0);
                EXPECT_TRUE((ptk.partial_ids_bytes % kGemvWorkspaceAlign) == 0);
                EXPECT_TRUE(ptk.total_workspace_bytes ==
                            ptk.partial_vals_bytes + ptk.partial_ids_bytes);
                // Strictly smaller than [M, 248320] FP32/BF16 logits when top_k <= 64.
                EXPECT_TRUE(ptk.total_workspace_bytes < (size_t{6} << 20));
            }
        }
        // Small-N clamps grid_blocks to ceil(N / 64).
        EXPECT_TRUE(plan_lm_head_topk(100, 2048, 20, 4, 188).grid_blocks == 2);

        // CPU Top-K equivalence vs full GEMV + sort (including ties and K=1 == argmax).
        const int tkN = 80, tkK = 16;
        std::vector<uint16_t> tkx(4 * tkK), tkw(tkN * tkK), tky(4 * tkN);
        for (auto& v : tkx) v = f32_to_bf16_bits(dist(rng));
        for (auto& v : tkw) v = f32_to_bf16_bits(dist(rng));
        // Inject 3-way tie at rows 5, 29, 71.
        std::copy(tkw.begin() + 5 * tkK, tkw.begin() + 6 * tkK, tkw.begin() + 29 * tkK);
        std::copy(tkw.begin() + 5 * tkK, tkw.begin() + 6 * tkK, tkw.begin() + 71 * tkK);
        gemm_bf16_cpu(tkx, tkw, tky, 4, tkN, tkK);

        std::vector<int32_t> arg_ids(4, -1);
        lm_head_greedy_argmax_batched_cpu(tkx, tkw, arg_ids, 4, tkN, tkK);

        for (int tk : {1, 5, 20, 64}) {
            std::vector<float> out_v(4 * tk, 0.0f);
            std::vector<int32_t> out_i(4 * tk, -1);
            lm_head_topk_bf16_batched_cpu(tkx, tkw, out_v, out_i, 4, tkN, tkK, tk);
            for (int r = 0; r < 4; ++r) {
                std::vector<std::pair<float, int32_t>> ref(tkN);
                for (int c = 0; c < tkN; ++c) {
                    ref[c] = {bf16_bits_to_f32(tky[r * tkN + c]), c};
                }
                std::stable_sort(ref.begin(), ref.end(), [](const auto& a, const auto& b) {
                    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                });
                EXPECT_TRUE(out_i[r * tk] == arg_ids[r]);
                for (int j = 0; j < tk; ++j) {
                    EXPECT_TRUE(out_v[r * tk + j] == ref[j].first);
                    EXPECT_TRUE(out_i[r * tk + j] == ref[j].second);
                }
            }
        }
        // Invalid top_k (> 64 or > N) must throw.
        {
            std::vector<float> ov(64);
            std::vector<int32_t> oi(64);
            bool threw = false;
            try {
                lm_head_topk_bf16_batched_cpu(tkx, tkw, ov, oi, 1, tkN, tkK, 65);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            EXPECT_TRUE(threw);
            threw = false;
            try {
                lm_head_topk_bf16_batched_cpu(tkx, tkw, ov, oi, 1, 8, tkK, 9);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            EXPECT_TRUE(threw);
        }
    }
    // 8. Deterministic SM120 cublasLt candidate scoring (CPU-only, no live timing loop).
    {
        // SM120 stage calibration: on K >= 512, TILE_128x128 32x6 (12) and 64x3 (15) beat 32x4 (10),
        // and TILE_64x128/128x64 64x4 (16) beats 32x6 (12); on short K < 512, 32x4/32x6 stay fastest.
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 2048, 1024, {21, 20, 12, 2}) >
                    lt_score_sm120_candidate(1024, 2048, 1024, {21, 20, 10, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 2048, 256, {21, 20, 10, 2}) >
                    lt_score_sm120_candidate(1024, 2048, 256, {21, 20, 15, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(512, 2048, 2048, {21, 18, 16, 1}) >
                    lt_score_sm120_candidate(512, 2048, 2048, {21, 18, 12, 0}));
        // Square 128x128 beats rectangular 64x256/256x64 when total parallel block rounds are equal.
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 2048, 1024, {21, 20, 10, 2}) >
                    lt_score_sm120_candidate(1024, 2048, 1024, {21, 19, 10, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 2048, 1024, {21, 20, 10, 2}) >
                    lt_score_sm120_candidate(1024, 2048, 1024, {21, 21, 10, 0}));
        // Partially filled small/medium prefill prefers 128x64 / 128x128 over 256x128 (32x3).
        EXPECT_TRUE(lt_score_sm120_candidate(512, 6144, 2048, {21, 18, 12, 3}) >
                    lt_score_sm120_candidate(512, 6144, 2048, {21, 23, 9, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 12288, 2048, {21, 20, 10, 2}) >
                    lt_score_sm120_candidate(1024, 12288, 2048, {21, 23, 9, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(2048, 6144, 2048, {21, 20, 10, 2}) >
                    lt_score_sm120_candidate(2048, 6144, 2048, {21, 23, 9, 0}));
        // At 128 CTAs (256x2048), 1-CTA/SM TILE_64x64 64x6 (18) / 32x10 (25) beats packed 32x6 (12).
        EXPECT_TRUE(lt_score_sm120_candidate(256, 2048, 2048, {21, 15, 18, 1}) >
                    lt_score_sm120_candidate(256, 2048, 2048, {21, 15, 12, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(256, 2048, 2048, {21, 15, 25, 1}) >
                    lt_score_sm120_candidate(256, 2048, 2048, {21, 15, 12, 0}));
        // Prevent 64x64 from overriding 128x128 (32x4) on partially filled medium shapes.
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 2048, 1024, {21, 20, 10, 2}) >
                    lt_score_sm120_candidate(1024, 2048, 1024, {21, 15, 12, 5}));
        EXPECT_TRUE(lt_score_sm120_candidate(512, 4096, 1024, {21, 20, 10, 1}) >
                    lt_score_sm120_candidate(512, 4096, 1024, {21, 15, 12, 5}));
        // Large fully saturated M=4096 shapes prefer 256x128/128x256 (32x3) where SM fill efficiency >= 82%.
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 9216, 2048, {21, 24, 9, 0}) >
                    lt_score_sm120_candidate(4096, 9216, 2048, {21, 20, 10, 2}));
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 9856, 2048, {21, 24, 9, 0}) >
                    lt_score_sm120_candidate(4096, 9856, 2048, {21, 20, 10, 2}));
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 12288, 2048, {21, 24, 9, 0}) >
                    lt_score_sm120_candidate(4096, 12288, 2048, {21, 20, 10, 2}));
        // Canonical SM120 algo_id=21 strictly beats algo_id=23.
        EXPECT_TRUE(lt_score_sm120_candidate(512, 2048, 2048, {21, 18, 12, 3}) >
                    lt_score_sm120_candidate(512, 2048, 2048, {23, 18, 12, 0}));
        // Preferred stage IDs match SM120 probe winners.
        EXPECT_TRUE(lt_preferred_stages_sm120(23) == 9);
        EXPECT_TRUE(lt_preferred_stages_sm120(24) == 9);
        EXPECT_TRUE(lt_preferred_stages_sm120(20) == 10);
        EXPECT_TRUE(lt_preferred_stages_sm120(18) == 12);
        EXPECT_TRUE(lt_preferred_stages_sm120(15) == 12);
        // Deterministic repeatability.
        const float s1 = lt_score_sm120_candidate(2048, 9856, 2048, {21, 20, 10, 2});
        const float s2 = lt_score_sm120_candidate(2048, 9856, 2048, {21, 20, 10, 2});
        EXPECT_TRUE(s1 == s2);

        // SM120 calibrated prefill & M=65..255 scoring checks:
        // 1) TILE_64x64 32x10 (1 CTA/SM, s=25) beats 32x6 (2 CTAs/SM, s=12) and 128x64 when 128 < ctas <= 188.
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 640, 2048, {21, 15, 25, 1}) >
                    lt_score_sm120_candidate(1024, 640, 2048, {21, 15, 12, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 640, 2048, {21, 15, 25, 1}) >
                    lt_score_sm120_candidate(1024, 640, 2048, {21, 18, 12, 0}));
        // 2) TILE_128x64 (1 CTA/SM) beats packed TILE_64x64 when ctas_64x64 > 188 (e.g. 1024x1024x2048).
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 1024, 2048, {21, 18, 12, 1}) >
                    lt_score_sm120_candidate(1024, 1024, 2048, {21, 15, 12, 0}));
        // 3) Single-round TILE_128x256 (s=9) beats 2-round 128x128 & 3-round 128x64 on K-short wide shapes.
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 4096, 256, {21, 23, 9, 1}) >
                    lt_score_sm120_candidate(1024, 4096, 256, {21, 18, 12, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(1024, 4096, 256, {21, 23, 9, 1}) >
                    lt_score_sm120_candidate(1024, 4096, 256, {21, 20, 10, 0}));
        // 4) Narrow-N large-M hc_down (4096x272x8192): TILE_64x128 (160 CTAs) beats under-saturated TILE_128x128 (96 CTAs).
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 272, 8192, {21, 17, 12, 1}) >
                    lt_score_sm120_candidate(4096, 272, 8192, {21, 20, 10, 0}));
        // 5) Under-saturated M=128 / M=512 split-K strictly beats un-split sk=1.
        EXPECT_TRUE(lt_score_sm120_candidate(128, 272, 8192, {21, 15, 25, 0}, kSm120DefaultSms, 12) >
                    lt_score_sm120_candidate(128, 272, 8192, {21, 15, 12, 0}, kSm120DefaultSms, 1));
        EXPECT_TRUE(lt_score_sm120_candidate(512, 640, 2048, {21, 17, 12, 0}, kSm120DefaultSms, 4) >
                    lt_score_sm120_candidate(512, 640, 2048, {21, 15, 12, 0}, kSm120DefaultSms, 1));
        EXPECT_TRUE(lt_score_sm120_candidate(128, 640, 2048, {21, 15, 25, 0}, kSm120DefaultSms, 9) >
                    lt_score_sm120_candidate(128, 640, 2048, {21, 17, 15, 0}, kSm120DefaultSms, 1));

        // SM120 cold-prefill scorer upgrades:
        // 1) gdn_qkvz M=2048: 128x128 64x3 (20,15) beats 128x256 32x3 (23,9) and 32x4 (20,10).
        EXPECT_TRUE(lt_score_sm120_candidate(2048, 12288, 2048, {21, 20, 15, 2}) >
                    lt_score_sm120_candidate(2048, 12288, 2048, {21, 23, 9, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(2048, 12288, 2048, {21, 20, 15, 2}) >
                    lt_score_sm120_candidate(2048, 12288, 2048, {21, 20, 10, 1}));
        // 2) Heavy multi-round TILE_128x64 (512 CTAs = 2.72 rounds) yields to 1-round TILE_128x256 (128 CTAs).
        EXPECT_TRUE(lt_score_sm120_candidate(2048, 2048, 4096, {21, 23, 9, 0}) >
                    lt_score_sm120_candidate(2048, 2048, 4096, {21, 18, 12, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 1024, 2048, {21, 23, 9, 0}) >
                    lt_score_sm120_candidate(4096, 1024, 2048, {21, 18, 12, 0}));
        // 3) K >= 4096 TILE_64x128 prefers 64x4 (16) over 32x6 (12), and exact sk=8 beats uneven sk=9.
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 272, 8192, {21, 17, 16, 1}) >
                    lt_score_sm120_candidate(4096, 272, 8192, {21, 17, 12, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(512, 272, 8192, {21, 17, 12, 1}, kSm120DefaultSms, 8) >
                    lt_score_sm120_candidate(512, 272, 8192, {21, 17, 12, 0}, kSm120DefaultSms, 9));
        // 4) Large-workspace split-K (>10 MiB) yields to sk=1 on fhc_down M=4096/8192.
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 256, 8192, {21, 17, 16, 1}, kSm120DefaultSms, 1) >
                    lt_score_sm120_candidate(4096, 256, 8192, {21, 18, 12, 0}, kSm120DefaultSms, 4));
        EXPECT_TRUE(lt_score_sm120_candidate(8192, 256, 8192, {21, 20, 15, 1}, kSm120DefaultSms, 1) >
                    lt_score_sm120_candidate(8192, 256, 8192, {21, 20, 10, 0}, kSm120DefaultSms, 4));
        // 5) Tall 1-col grid (gdn_ba M=8192, 128 CTAs) prefers 1-CTA/SM 64x6 (18) > 32x10 (25) > packed 32x6 (12).
        EXPECT_TRUE(lt_score_sm120_candidate(8192, 64, 2048, {21, 15, 18, 1}) >
                    lt_score_sm120_candidate(8192, 64, 2048, {21, 15, 12, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(8192, 64, 2048, {21, 15, 18, 1}) >
                    lt_score_sm120_candidate(8192, 64, 2048, {21, 15, 25, 0}));

        // SM120 cold-L2 prefill scorer calibration checks:
        // 1) >= 3-round TILE_128x128 with K >= 2048 prefers 64x3 (15) > 32x6 (12) > 32x4 (10)
        //    (out_proj M=4096, sh_gate_up M=8192).
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 2048, 4096, {21, 20, 15, 2}) >
                    lt_score_sm120_candidate(4096, 2048, 4096, {21, 20, 12, 1}));
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 2048, 4096, {21, 20, 12, 2}) >
                    lt_score_sm120_candidate(4096, 2048, 4096, {21, 20, 10, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(8192, 1024, 2048, {21, 20, 15, 2}) >
                    lt_score_sm120_candidate(8192, 1024, 2048, {21, 20, 10, 0}));
        // 2) gdn_ba M=4096: exact sk=4 TILE_64x128 64x4 (17,16) beats uneven sk=5 and 32x10 sk=1.
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 64, 2048, {21, 17, 16, 1}, kSm120DefaultSms, 4) >
                    lt_score_sm120_candidate(4096, 64, 2048, {21, 17, 12, 0}, kSm120DefaultSms, 5));
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 64, 2048, {21, 17, 16, 1}, kSm120DefaultSms, 4) >
                    lt_score_sm120_candidate(4096, 64, 2048, {21, 15, 25, 0}, kSm120DefaultSms, 1));
        // 3) SM120 cold-L2 tuning checks:
        //    - router M=4096 (256x2048): TILE_64x128 64x4 (17,16) beats TILE_128x64 32x6 (18,12) (+26%).
        EXPECT_TRUE(lt_score_sm120_candidate(4096, 256, 2048, {21, 17, 16, 2}) >
                    lt_score_sm120_candidate(4096, 256, 2048, {21, 18, 12, 0}));
        //    - gdn_qkvz M=512 (12288x2048): 3-round TILE_128x128 32x6 (20,12) beats 5-round TILE_128x64 (18,12) (+6.6%).
        EXPECT_TRUE(lt_score_sm120_candidate(512, 12288, 2048, {21, 20, 12, 2}) >
                    lt_score_sm120_candidate(512, 12288, 2048, {21, 18, 12, 0}));
        //    - out_proj M=512 & M=256 (2048x4096): TILE_128x128 64x3 split-K beats TILE_128x64 32x6 (+13..25%).
        EXPECT_TRUE(lt_score_sm120_candidate(512, 2048, 4096, {21, 20, 15, 2}, kSm120DefaultSms, 2) >
                    lt_score_sm120_candidate(512, 2048, 4096, {21, 18, 12, 0}, kSm120DefaultSms, 1));
        EXPECT_TRUE(lt_score_sm120_candidate(256, 2048, 4096, {21, 20, 15, 2}, kSm120DefaultSms, 4) >
                    lt_score_sm120_candidate(256, 2048, 4096, {21, 18, 12, 0}, kSm120DefaultSms, 2));
        //    - sh_gate_up M=512 & router M=2048 (128 CTAs): 1-CTA/SM 64x6 (15,18) beats packed 32x6 (15,12) (+22..25%).
        EXPECT_TRUE(lt_score_sm120_candidate(512, 1024, 2048, {21, 15, 18, 1}) >
                    lt_score_sm120_candidate(512, 1024, 2048, {21, 15, 12, 0}));
        EXPECT_TRUE(lt_score_sm120_candidate(2048, 256, 2048, {21, 15, 18, 1}) >
                    lt_score_sm120_candidate(2048, 256, 2048, {21, 15, 12, 0}));
        //    - sh_down M=512 (2048x512): TILE_128x64 64x4 (18,16) beats 32x6 (18,12) (+16.6%).
        EXPECT_TRUE(lt_score_sm120_candidate(512, 2048, 512, {21, 18, 16, 1}) >
                    lt_score_sm120_candidate(512, 2048, 512, {21, 18, 12, 0}));
        //    - hc_down M=2048 (272x8192): TILE_64x256 32x4 sk=4 (19,10) beats TILE_64x128 32x6 sk=2 (+12.7%).
        EXPECT_TRUE(lt_score_sm120_candidate(2048, 272, 8192, {21, 19, 10, 2}, kSm120DefaultSms, 4) >
                    lt_score_sm120_candidate(2048, 272, 8192, {21, 17, 12, 0}, kSm120DefaultSms, 2));
        //    - M=256 sh_gate_up avoids uneven sk=5 in favor of exact sk=4 TILE_128x64 64x4 (18,16).
        EXPECT_TRUE(lt_score_sm120_candidate(256, 1024, 2048, {21, 18, 16, 1}, kSm120DefaultSms, 4) >
                    lt_score_sm120_candidate(256, 1024, 2048, {21, 18, 12, 0}, kSm120DefaultSms, 5));

        // Small-M (5..64) deterministic strict-FP32 split-K scorer:
        // 1) Prefers 128x2 (20) / 32x10 (25) / 32x6 (12) over 64x2 (14) / 64x1 (13) / 128x1 (19) / 64x6 (18).
        EXPECT_TRUE(lt_score_sm120_small_candidate(8, 272, 8192, {21, 11, 20, 1}, 38) >
                    lt_score_sm120_small_candidate(8, 272, 8192, {21, 11, 14, 0}, 43));
        EXPECT_TRUE(lt_score_sm120_small_candidate(16, 272, 8192, {21, 11, 20, 1}, 38) >
                    lt_score_sm120_small_candidate(16, 272, 8192, {21, 11, 14, 0}, 43));
        EXPECT_TRUE(lt_score_sm120_small_candidate(8, 272, 8192, {21, 11, 14, 1}, 22) >
                    lt_score_sm120_small_candidate(8, 272, 8192, {21, 11, 19, 0}, 47));
        EXPECT_TRUE(lt_score_sm120_small_candidate(64, 2048, 2048, {21, 15, 12, 1}, 4) >
                    lt_score_sm120_small_candidate(64, 2048, 2048, {21, 15, 18, 0}, 4));
        EXPECT_TRUE(lt_score_sm120_small_candidate(32, 2048, 2048, {21, 15, 25, 1}, 5) >
                    lt_score_sm120_small_candidate(32, 2048, 2048, {21, 11, 13, 0}, 8));
        EXPECT_TRUE(lt_score_sm120_small_candidate(8, 2560, 2048, {21, 11, 14, 1}, 8) >
                    lt_score_sm120_small_candidate(8, 2560, 2048, {21, 11, 19, 0}, 4));
        // 2) Never lets higher-split-K 64x2 (14) override faster #0 64x1 (13) on qsa_idx / out_proj.
        EXPECT_TRUE(lt_score_sm120_small_candidate(8, 640, 2048, {21, 11, 13, 0}, 27) >
                    lt_score_sm120_small_candidate(8, 640, 2048, {21, 11, 14, 1}, 32));
        EXPECT_TRUE(lt_score_sm120_small_candidate(16, 2048, 4096, {21, 11, 13, 0}, 27) >
                    lt_score_sm120_small_candidate(16, 2048, 4096, {21, 11, 14, 1}, 43));
        // 3) Prefers moderate-split-K TILE_64x64 32x10 (sk=8) over high-split-K sk=27/43 on out_proj.
        EXPECT_TRUE(lt_score_sm120_small_candidate(16, 2048, 4096, {21, 15, 25, 3}, 8) >
                    lt_score_sm120_small_candidate(16, 2048, 4096, {21, 11, 13, 0}, 27));
        // 4) Never downgrades TILE_64x64 (15) to TILE_16x16 (5) on LM Head.
        EXPECT_TRUE(lt_score_sm120_small_candidate(8, 248320, 2048, {21, 15, 18, 0}, 1) >
                    lt_score_sm120_small_candidate(8, 248320, 2048, {21, 5, 20, 1}, 1));
        EXPECT_TRUE(lt_score_sm120_small_candidate(16, 248320, 2048, {21, 15, 18, 0}, 1) >
                    lt_score_sm120_small_candidate(16, 248320, 2048, {21, 5, 20, 1}, 1));
        // 5) Keeps M=32 TILE_64x64 (32x6) upgrade on hc_up / qsa_qkv / gdn_qkvz and avoids M=64 out_proj bloat.
        EXPECT_TRUE(lt_score_sm120_small_candidate(32, 8192, 256, {21, 15, 12, 1}, 1) >
                    lt_score_sm120_small_candidate(32, 8192, 256, {21, 11, 19, 0}, 1));
        EXPECT_TRUE(lt_score_sm120_small_candidate(32, 12288, 2048, {21, 15, 12, 2}, 1) >
                    lt_score_sm120_small_candidate(32, 12288, 2048, {21, 11, 19, 0}, 1));
        EXPECT_TRUE(lt_score_sm120_small_candidate(64, 2048, 4096, {21, 18, 16, 0}, 9) >
                    lt_score_sm120_small_candidate(64, 2048, 4096, {21, 21, 10, 2}, 15));
        EXPECT_TRUE(lt_score_sm120_small_candidate(64, 2048, 4096, {21, 18, 16, 0}, 9) >
                    lt_score_sm120_small_candidate(64, 2048, 4096, {21, 17, 12, 4}, 9));
    }
}

void test_full_vocab_bf16_target_probs() {
    // A full-vocabulary cutoff would retain 64 tokens instead of ceil(65 / 2).
    const std::vector<uint16_t> flat(128, f32_to_bf16_bits(1.0f));
    for (float top_p : {0.5f, 1.0f}) {
        const auto p = probabilities_bf16_cpu(flat, {.top_k = 65, .top_p = top_p});
        const size_t kept = top_p == 0.5f ? 33u : 65u;
        double sum = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            EXPECT_NEAR(p[i], i < kept ? 1.0 / static_cast<double>(kept) : 0.0, 1e-15);
            sum += p[i];
        }
        EXPECT_NEAR(sum, 1.0, 1e-14);
    }

    const auto logits = to_bf16({-0.0078125f, 0.0f, -std::numeric_limits<float>::infinity()});
    for (int k : {-1, 0, 65}) {
        const auto p = probabilities_bf16_cpu(logits, {.temperature = 0.001f, .top_k = k});
        const double w = std::exp(-0.78125);
        EXPECT_NEAR(p[0], w / (1.0 + w), 1e-15);
        EXPECT_NEAR(p[1], 1.0 / (1.0 + w), 1e-15);
        EXPECT_TRUE(p[2] == 0.0);
    }

    // A mixed batch can send a greedy lane through the same fallback.
    const auto tied = to_bf16({-1.0f, 2.0f, 2.0f});
    const auto greedy = probabilities_bf16_cpu(tied, {.temperature = 0.0f});
    EXPECT_TRUE(greedy[0] == 0.0 && greedy[1] == 1.0 && greedy[2] == 0.0);
}

void test_sampler_rules() {
    // 1. Order-preserving sortable_f32_key checks (including -0.0 == +0.0 and -inf).
    const float vals[] = {-std::numeric_limits<float>::infinity(), -100.0f, -1.5f, -0.001f,
                          0.0f, 0.001f, 1.5f, 100.0f};
    EXPECT_TRUE(sortable_f32_key(-0.0f) == sortable_f32_key(0.0f));
    for (size_t i = 0; i + 1 < std::size(vals); ++i) {
        const uint32_t a = sortable_f32_key(vals[i]);
        const uint32_t b = sortable_f32_key(vals[i + 1]);
        EXPECT_TRUE(a < b);
        EXPECT_TRUE(unsortable_f32_key(a) == vals[i]);
    }

    // 2. Greedy Argmax breaks ties by LOWER token ID.
    {
        const std::vector<uint16_t> logits = to_bf16({1.0f, 3.0f, 2.0f, 3.0f, 3.0f, -5.0f});
        EXPECT_TRUE(greedy_argmax_bf16_cpu(logits) == 1);
    }

    // 3. Temperature normalization matches sampling.py (clamp <0.01 to 0.01, T=0 clears filters).
    {
        SamplingConfig tiny{.temperature = 0.001f, .top_k = 5, .top_p = 0.5f};
        const auto norm_tiny = normalize_sampling_config(tiny);
        EXPECT_NEAR(norm_tiny.temperature, 0.01f, 1e-7);

        SamplingConfig greedy{.temperature = 0.0f, .top_k = 5, .top_p = 0.5f, .min_p = 0.2f};
        const auto norm_g = normalize_sampling_config(greedy);
        EXPECT_TRUE(norm_g.top_k == 0);
        EXPECT_NEAR(norm_g.top_p, 1.0f, 1e-7);
        EXPECT_NEAR(norm_g.min_p, 0.0f, 1e-7);

        bool threw = false;
        try {
            normalize_sampling_config({.temperature = 2.5f});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    }

    // 4. Penalties (repetition, frequency, presence) exact ordering matching sampling.py.
    {
        const std::vector<float> raw = {2.0f, -2.0f, 1.0f, 0.5f};
        const std::vector<int32_t> prompt = {0};
        const std::vector<int32_t> output = {1, 1, 2};
        SamplingConfig cfg{
            .temperature = 1.0f,
            .repetition_penalty = 2.0f,
            .frequency_penalty = 0.5f,
            .presence_penalty = 0.25f,
        };
        const auto out = process_logits_cpu(raw, cfg, prompt, output);
        // tok 0 (prompt only, positive): 2.0 / 2.0 = 1.0
        EXPECT_NEAR(out[0], 1.0f, 1e-6);
        // tok 1 (output x2, negative): -2.0 * 2.0 - 0.5*2 - 0.25 = -5.25
        EXPECT_NEAR(out[1], -5.25f, 1e-6);
        // tok 2 (output x1, positive): 1.0 / 2.0 - 0.5*1 - 0.25 = -0.25
        EXPECT_NEAR(out[2], -0.25f, 1e-6);
        // tok 3 (unseen): unchanged 0.5
        EXPECT_NEAR(out[3], 0.5f, 1e-6);
    }

    // 5. Exact top_k with lower-ID tie-breaking.
    {
        const std::vector<float> raw = {0.0f, 2.0f, 2.0f, 5.0f, 2.0f, -1.0f};
        SamplingConfig cfg{.temperature = 1.0f, .top_k = 3};
        const auto out = process_logits_cpu(raw, cfg);
        // Keep tok 3 (5.0) and lowest two tied 2.0s (tok 1, tok 2). Drop tok 4!
        EXPECT_TRUE(std::isfinite(out[1]) && std::isfinite(out[2]) && std::isfinite(out[3]));
        EXPECT_TRUE(std::isinf(out[0]) && out[0] < 0.0f);
        EXPECT_TRUE(std::isinf(out[4]) && out[4] < 0.0f);
        EXPECT_TRUE(std::isinf(out[5]) && out[5] < 0.0f);
    }

    // 6. min_p filtering.
    {
        const std::vector<float> raw = {10.0f, 8.0f, 5.0f};
        SamplingConfig cfg{.temperature = 1.0f, .min_p = 0.1f};
        const auto out = process_logits_cpu(raw, cfg);
        // threshold = 10 + log(0.1) = 7.6974 -> keep 10.0 and 8.0, drop 5.0.
        EXPECT_TRUE(std::isfinite(out[0]) && std::isfinite(out[1]));
        EXPECT_TRUE(std::isinf(out[2]) && out[2] < 0.0f);
    }

    // 7. top_p (nucleus) filtering + probability mass & CDF draw.
    {
        const std::vector<float> raw = {0.0f, 2.0f, 2.0f, 3.0f};
        // Weights shifted by 3.0: e^0=1.0, e^-1=0.3679, e^-1=0.3679, e^-3=0.0498; sum=1.7856
        // Ordered probs: tok3=0.5600, tok1=0.2060, tok2=0.2060, tok0=0.0279
        // top_p=0.7 -> tok3 (0.56) < 0.7, tok3+tok1 (0.766) >= 0.7 -> keep {3, 1} ONLY (lower-ID tie break!).
        SamplingConfig cfg{.temperature = 1.0f, .top_p = 0.7f};
        const auto probs = probabilities_cpu(raw, cfg);
        EXPECT_TRUE(probs[3] > 0.0 && probs[1] > 0.0);
        EXPECT_TRUE(probs[2] == 0.0 && probs[0] == 0.0);
        EXPECT_NEAR(probs[3] + probs[1], 1.0, 1e-12);
        EXPECT_TRUE(draw_from_probs_cpu(probs, 0.0) == 1);
        EXPECT_TRUE(draw_from_probs_cpu(probs, 0.999999) == 3);
    }

    // 8. Sampler workspace layout for full 248,320 Qwen4 vocabulary is 256B aligned.
    {
        const auto ws = plan_sampler_workspace(kQwen4VocabSize);
        EXPECT_TRUE((ws.work_logits_offset % 256) == 0);
        EXPECT_TRUE((ws.counts_offset % 256) == 0);
        EXPECT_TRUE((ws.seen_offset % 256) == 0);
        EXPECT_TRUE((ws.hist_counts_offset % 256) == 0);
        EXPECT_TRUE((ws.hist_sums_offset % 256) == 0);
        EXPECT_TRUE((ws.total_bytes % 256) == 0);
        EXPECT_TRUE(ws.total_bytes > static_cast<size_t>(kQwen4VocabSize) * 9);
    }
}

} // namespace

int main() {
    test_bf16_and_fp8_conversions();
    test_hc_matches_head_cpu_mix();
    test_hc_combine_rounding_boundary();
    test_ple_gate_and_dilated_conv();
    test_splitk_tile_geometry_and_math();
    test_sampler_rules();
    test_full_vocab_bf16_target_probs();

    if (g_failures == 0) {
        std::cout << "engine_hc_gemm_test: ALL TESTS PASSED\n";
        return 0;
    }
    std::cerr << "engine_hc_gemm_test: " << g_failures << " failure(s)\n";
    return 1;
}
