#pragma once

#include "engine/core/dtype.hpp"
#include "engine/models/hy41/config.hpp"
#include "engine/ops/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// FP8 E4M3FN 128x128 block-quantized linear operator parameters for Hy4.1-flash-INT4.
inline constexpr int kHy41Fp8BlockSize = static_cast<int>(Hy41Config::kFp8BlockSize); // 128
inline constexpr size_t kHy41Fp8WorkspaceAlign = 256;
inline constexpr int kHy41Fp8DirectMaxM = 16;
inline constexpr int kHy41Fp8DefaultMaxNTile = 4096;

// ============================================================================
// Pure-CPU shape and workspace planning helpers
// ============================================================================

// Number of 128-row scale blocks for an output dimension of size n.
inline constexpr int hy41_fp8_scale_rows(int n) noexcept {
    return (n > 0) ? ((n - 1) / kHy41Fp8BlockSize + 1) : 0;
}

// Number of 128-column scale blocks for a reduction dimension of size k.
inline constexpr int hy41_fp8_scale_cols(int k) noexcept {
    return (k > 0) ? ((k - 1) / kHy41Fp8BlockSize + 1) : 0;
}

// Required workspace bytes (256-byte aligned) for M > 16 tiled dequantization.
// Aligns the row tile height to a multiple of 128 (at least 128 when max_n_tile > 0)
// so large projections such as [120832, 3072] stay within a bounded buffer budget.
inline size_t hy41_fp8_linear_workspace_bytes(
    int n, int k, int max_n_tile = kHy41Fp8DefaultMaxNTile) noexcept {
    if (n <= 0 || k <= 0) {
        return 0;
    }
    const int aligned_max_tile =
        (max_n_tile > 0)
            ? std::max(kHy41Fp8BlockSize,
                       (max_n_tile / kHy41Fp8BlockSize) * kHy41Fp8BlockSize)
            : n;
    const int tile_n = std::min(n, aligned_max_tile);
    const size_t raw_bytes =
        static_cast<size_t>(tile_n) * static_cast<size_t>(k) * sizeof(uint16_t);
    return q4::engine::align_up_bytes(raw_bytes, kHy41Fp8WorkspaceAlign);
}

// ============================================================================
// Pure-CPU reference implementations
// ============================================================================

// Dequantize rows [row_offset, row_offset + n) of an FP8 E4M3FN matrix w_fp8
// with 128x128 BF16 block scales w_scale into row-major BF16 w_bf16_out [n, k].
// - w_fp8 stores the full [total_n, k] row-major matrix (total_n defaults to
//   row_offset + n when negative).
// - w_scale stores [ceil(total_n / 128), ceil(k / 128)] in row-major BF16 bits.
// - Exact formula: w_f32(r, c) = fp8_e4m3fn_to_f32(w_fp8[r * k + c]) *
//                                bf16_bits_to_f32(w_scale[(r / 128) * scale_cols + (c / 128)]).
inline void hy41_fp8_dequantize_block128_cpu(
    std::span<const uint8_t> w_fp8,
    std::span<const uint16_t> w_scale,
    std::span<uint16_t> w_bf16_out,
    int n,
    int k,
    int row_offset = 0,
    int total_n = -1) {
    if (n < 0 || k < 0 || row_offset < 0) {
        throw std::invalid_argument(
            "hy41_fp8_dequantize_block128_cpu: negative dimension or row_offset");
    }
    const int64_t end_row = static_cast<int64_t>(row_offset) + static_cast<int64_t>(n);
    if (total_n >= 0 && end_row > static_cast<int64_t>(total_n)) {
        throw std::invalid_argument(
            "hy41_fp8_dequantize_block128_cpu: row_offset + n exceeds total_n");
    }
    if (n == 0 || k == 0) {
        return;
    }

    const int eff_total_n = (total_n < 0) ? static_cast<int>(end_row) : total_n;
    const int scale_rows = hy41_fp8_scale_rows(eff_total_n);
    const int scale_cols = hy41_fp8_scale_cols(k);
    const size_t req_w_fp8 =
        static_cast<size_t>(eff_total_n) * static_cast<size_t>(k);
    const size_t req_w_scale =
        static_cast<size_t>(scale_rows) * static_cast<size_t>(scale_cols);
    const size_t req_w_out =
        static_cast<size_t>(n) * static_cast<size_t>(k);
    if (w_fp8.size() < req_w_fp8 ||
        w_scale.size() < req_w_scale ||
        w_bf16_out.size() < req_w_out) {
        throw std::invalid_argument(
            "hy41_fp8_dequantize_block128_cpu: input or output span too small");
    }

    for (int r = 0; r < n; ++r) {
        const int global_r = row_offset + r;
        const size_t scale_row_off =
            static_cast<size_t>(global_r / kHy41Fp8BlockSize) *
            static_cast<size_t>(scale_cols);
        const size_t src_row_off =
            static_cast<size_t>(global_r) * static_cast<size_t>(k);
        const size_t dst_row_off =
            static_cast<size_t>(r) * static_cast<size_t>(k);
        for (int blk_c = 0; blk_c < k; blk_c += kHy41Fp8BlockSize) {
            const float scale = q4::engine::bf16_bits_to_f32(
                w_scale[scale_row_off + static_cast<size_t>(blk_c / kHy41Fp8BlockSize)]);
            const int blk_end = std::min(k, blk_c + kHy41Fp8BlockSize);
            for (int c = blk_c; c < blk_end; ++c) {
                const float w_f32 =
                    q4::engine::fp8_e4m3fn_to_f32(
                        w_fp8[src_row_off + static_cast<size_t>(c)]) * scale;
                w_bf16_out[dst_row_off + static_cast<size_t>(c)] =
                    q4::engine::f32_to_bf16_bits(w_f32);
            }
        }
    }
}

// Compute Y[M, N] = X[M, K] @ W[N, K]^T on CPU with 128x128 FP8 E4M3FN
// dequantization (BF16 scales), strict FP32 accumulation, and BF16 output.
inline void hy41_fp8_linear_cpu(
    std::span<const uint16_t> x,
    std::span<const uint8_t> w_fp8,
    std::span<const uint16_t> w_scale,
    std::span<uint16_t> y,
    int m,
    int n,
    int k) {
    if (m < 0 || n < 0 || k < 0) {
        throw std::invalid_argument("hy41_fp8_linear_cpu: negative matrix dimension");
    }
    if (m == 0 || n == 0) {
        return;
    }

    const int scale_rows = hy41_fp8_scale_rows(n);
    const int scale_cols = hy41_fp8_scale_cols(k);
    const size_t req_x = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t req_w = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t req_scale =
        static_cast<size_t>(scale_rows) * static_cast<size_t>(scale_cols);
    const size_t req_y = static_cast<size_t>(m) * static_cast<size_t>(n);
    if (x.size() < req_x || w_fp8.size() < req_w ||
        w_scale.size() < req_scale || y.size() < req_y) {
        throw std::invalid_argument(
            "hy41_fp8_linear_cpu: input or output span too small");
    }

    for (int row_m = 0; row_m < m; ++row_m) {
        const size_t x_row_off = static_cast<size_t>(row_m) * static_cast<size_t>(k);
        const size_t y_row_off = static_cast<size_t>(row_m) * static_cast<size_t>(n);
        for (int col_n = 0; col_n < n; ++col_n) {
            const size_t scale_row_off =
                static_cast<size_t>(col_n / kHy41Fp8BlockSize) *
                static_cast<size_t>(scale_cols);
            const size_t w_row_off =
                static_cast<size_t>(col_n) * static_cast<size_t>(k);
            float acc = 0.0f;
            for (int blk_c = 0; blk_c < k; blk_c += kHy41Fp8BlockSize) {
                const float scale = q4::engine::bf16_bits_to_f32(
                    w_scale[scale_row_off + static_cast<size_t>(blk_c / kHy41Fp8BlockSize)]);
                const int blk_end = std::min(k, blk_c + kHy41Fp8BlockSize);
                for (int c = blk_c; c < blk_end; ++c) {
                    const float xv = q4::engine::bf16_bits_to_f32(
                        x[x_row_off + static_cast<size_t>(c)]);
                    const float wv = q4::engine::fp8_e4m3fn_to_f32(
                        w_fp8[w_row_off + static_cast<size_t>(c)]) * scale;
                    acc += xv * wv;
                }
            }
            y[y_row_off + static_cast<size_t>(col_n)] = q4::engine::f32_to_bf16_bits(acc);
        }
    }
}

// Compute fused FP8 128x128 gate + up projections with SwiGLU activation on CPU:
//   gate[m, n] = bf16(sum_k x[m, k] * (w_gate_fp8[n, k] * w_gate_scale[n/128, k/128]))
//   up[m, n]   = bf16(sum_k x[m, k] * (w_up_fp8[n, k]   * w_up_scale[n/128, k/128]))
//   out[m, n]  = bf16(silu(gate[m, n]) * up[m, n])
inline void hy41_fp8_gate_up_swiglu_cpu(
    std::span<const uint16_t> x,
    std::span<const uint8_t> w_gate_fp8,
    std::span<const uint16_t> w_gate_scale,
    std::span<const uint8_t> w_up_fp8,
    std::span<const uint16_t> w_up_scale,
    std::span<uint16_t> out,
    int m,
    int n,
    int k) {
    if (m < 0 || n < 0 || k < 0) {
        throw std::invalid_argument(
            "hy41_fp8_gate_up_swiglu_cpu: negative matrix dimension");
    }
    if (m == 0 || n == 0) {
        return;
    }

    const int scale_rows = hy41_fp8_scale_rows(n);
    const int scale_cols = hy41_fp8_scale_cols(k);
    const size_t req_x = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t req_w = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t req_scale =
        static_cast<size_t>(scale_rows) * static_cast<size_t>(scale_cols);
    const size_t req_out = static_cast<size_t>(m) * static_cast<size_t>(n);
    if (x.size() < req_x || w_gate_fp8.size() < req_w ||
        w_gate_scale.size() < req_scale || w_up_fp8.size() < req_w ||
        w_up_scale.size() < req_scale || out.size() < req_out) {
        throw std::invalid_argument(
            "hy41_fp8_gate_up_swiglu_cpu: input or output span too small");
    }

    for (int row_m = 0; row_m < m; ++row_m) {
        const size_t x_row_off = static_cast<size_t>(row_m) * static_cast<size_t>(k);
        const size_t out_row_off = static_cast<size_t>(row_m) * static_cast<size_t>(n);
        for (int col_n = 0; col_n < n; ++col_n) {
            const size_t scale_row_off =
                static_cast<size_t>(col_n / kHy41Fp8BlockSize) *
                static_cast<size_t>(scale_cols);
            const size_t w_row_off =
                static_cast<size_t>(col_n) * static_cast<size_t>(k);
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (int blk_c = 0; blk_c < k; blk_c += kHy41Fp8BlockSize) {
                const size_t sc_idx =
                    scale_row_off + static_cast<size_t>(blk_c / kHy41Fp8BlockSize);
                const float sg = q4::engine::bf16_bits_to_f32(w_gate_scale[sc_idx]);
                const float su = q4::engine::bf16_bits_to_f32(w_up_scale[sc_idx]);
                const int blk_end = std::min(k, blk_c + kHy41Fp8BlockSize);
                float blk_g = 0.0f;
                float blk_u = 0.0f;
                for (int c = blk_c; c < blk_end; ++c) {
                    const float xv = q4::engine::bf16_bits_to_f32(
                        x[x_row_off + static_cast<size_t>(c)]);
                    blk_g += xv * q4::engine::fp8_e4m3fn_to_f32(
                                      w_gate_fp8[w_row_off + static_cast<size_t>(c)]);
                    blk_u += xv * q4::engine::fp8_e4m3fn_to_f32(
                                      w_up_fp8[w_row_off + static_cast<size_t>(c)]);
                }
                acc_g += blk_g * sg;
                acc_u += blk_u * su;
            }
            const float gb = q4::engine::bf16_bits_to_f32(q4::engine::f32_to_bf16_bits(acc_g));
            const float ub = q4::engine::bf16_bits_to_f32(q4::engine::f32_to_bf16_bits(acc_u));
            const float silu = (gb <= -80.0f) ? 0.0f : (gb / (1.0f + std::exp(-gb)));
            out[out_row_off + static_cast<size_t>(col_n)] =
                q4::engine::f32_to_bf16_bits(silu * ub);
        }
    }
}

// ============================================================================
// CUDA operator interfaces (SM120 FP8 E4M3FN 128x128 + BF16 scale)
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Dequantize rows [row_offset, row_offset + n_rows) of FP8 E4M3FN matrix w_fp8
// (base pointer of [total_n, k]) with BF16 block scales w_scale (base pointer of
// [ceil(total_n / 128), scale_cols]) into row-major BF16 buffer w_bf16_out [n_rows, k].
// Supports arbitrary n_rows, k, and non-negative row_offset (including 128-aligned tiles).
void launch_hy41_fp8_dequantize_block128(
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* w_bf16_out,
    int n_rows,
    int k,
    int row_offset,
    int scale_cols,
    cudaStream_t stream);

// Row-major linear projection Y[M, N] = X[M, K] @ W[N, K]^T with strict FP32 accumulation:
// - M = 1..4: vectorized 128-bit streaming FP8 GEMV (2 rows/warp, hoisted block-128 scale,
//   cooperative K-parallelism for wide K, zero workspace, overlapped launch support).
// - M = 5..32: single-pass SM120 BF16 Tensor Core GEMM (mma.sync.m16n8k16, strict FP32
//   accumulation, 256-bit streaming FP8 loads, hoisted block-128 scale, zero workspace).
// - M = 33..64: high-occupancy register-B SM120 BF16 Tensor Core GEMM (BM=48/64, BN=32,
//   BK=128, 256-bit streaming FP8 loads, double-buffered async X, wave-aware Split-K).
// - M > 64: high-throughput SM120 BF16 Tensor Core GEMM (BK=64 raw-FP8 shared memory via
//   hardware async copy + direct register-B FP8-to-BF16 dequantization, WM=64/WN=64 warp tile;
//   128x256x64 3-stage for large prefill and 128x128x64 2-stage for smaller grids, with
//   deterministic hybrid data-parallel/Stream-K and lockstep Stream-K scheduling).
// - Non-aligned K shapes fall back to tiled dequantization + cuBLAS (when blas != nullptr)
//   or the general online-dequantize kernel.
void launch_hy41_fp8_linear(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms = q4::engine::kSm120DefaultSms);

// Fused FP8 128x128 gate + up linear projections with SwiGLU activation:
//   out[M, N] = SiLU(X[M, K] @ W_gate[N, K]^T) * (X[M, K] @ W_up[N, K]^T)
// Uses strict FP32 accumulation and zero external workspace across all batch sizes M
// (vectorized GEMV for M=1..4, single-pass Tensor Core for M=5..32, and 3-stage
// pipelined tiled Tensor Core with occupancy-aware BN=32/64 + Split-K for M>32).
void launch_hy41_fp8_gate_up_swiglu(
    const __nv_bfloat16* x,
    const uint8_t* w_gate_fp8,
    const __nv_bfloat16* w_gate_scale,
    const uint8_t* w_up_fp8,
    const __nv_bfloat16* w_up_scale,
    __nv_bfloat16* out,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms = q4::engine::kSm120DefaultSms);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::hy41
