// Focused source file split from gemm.cu: BF16 GEMV/AR-verify kernels, strict-FP32 cuBLASLt
// plan cache (backed by process-wide lock-free CublasLtRuntime), and public gemm_bf16 API.
// Compiled GPU instruction guarantees: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/gemm_detail.cuh"
#include "engine/ops/cublas_lt_runtime.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace q4::engine {

namespace gemm_detail {
void dispatch_gate_up_swiglu_tc(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* w_up,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger);
} // namespace gemm_detail

namespace {

using gemm_detail::accum_u4_2rows_fp32;
using gemm_detail::accum_u4_smem_2rows_fp32;
using gemm_detail::dot_u4_bf16_fp32;
using gemm_detail::dot_u4_bf16_fp32_dual;
using gemm_detail::halfwarp_reduce_sum_gemv;
using gemm_detail::launch_tc_pdl_ex;
using gemm_detail::ld_ca_f32;
using gemm_detail::ld_ca_s32;
using gemm_detail::ld_ca_uint4;
using gemm_detail::ld_ca_v8;
using gemm_detail::ld_cs_uint4;
using gemm_detail::ld_el_v8;
using gemm_detail::ld_na_ef_128b_v8;
using gemm_detail::ld_na_ef_v8;
using gemm_detail::ptr_aligned16;
using gemm_detail::ptr_aligned32;
using gemm_detail::warp_reduce_sum_gemv;

// Vectorized warp-reduced Split-K BF16 GEMV kernel (128-bit v4 fallback, strict FP32 accumulation).
// Each warp computes all kMTile output rows for one weight row W[n, :] simultaneously,
// reusing every 128-bit (uint4 = 8 BF16) streaming weight load kMTile times.
template <int kMTile, bool kWritePartials>
__global__ __launch_bounds__(128, (kMTile <= 4 ? 8 : 4)) void gemv_bf16_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ partials,
    int n,
    int k,
    int k_chunk_elems) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int row_n = blockIdx.x * warps_per_block + warp_id;
    if (row_n >= n) {
        return;
    }

    const int split_idx = blockIdx.y;
    const int k_begin = split_idx * k_chunk_elems;
    const int k_end = min(k, k_begin + k_chunk_elems);
    const int k_vec_begin = k_begin >> 3;
    const int k_vec_end = k_end >> 3;
    const int k_vec = k >> 3;

    const uint4* __restrict__ w_vec =
        reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row_n) * k_vec;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    float acc[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc[m] = 0.0f;
    }

    int kv = k_vec_begin + lane;
    if constexpr (kMTile == 1) {
        for (; kv + 96 < k_vec_end; kv += 128) {
            const uint4 wv0 = ld_cs_uint4(w_vec + kv);
            const uint4 wv1 = ld_cs_uint4(w_vec + kv + 32);
            const uint4 wv2 = ld_cs_uint4(w_vec + kv + 64);
            const uint4 wv3 = ld_cs_uint4(w_vec + kv + 96);
            acc[0] = dot_u4_bf16_fp32(wv0, ld_ca_uint4(x_base + kv), acc[0]);
            acc[0] = dot_u4_bf16_fp32(wv1, ld_ca_uint4(x_base + kv + 32), acc[0]);
            acc[0] = dot_u4_bf16_fp32(wv2, ld_ca_uint4(x_base + kv + 64), acc[0]);
            acc[0] = dot_u4_bf16_fp32(wv3, ld_ca_uint4(x_base + kv + 96), acc[0]);
        }
    } else {
        for (; kv + 32 < k_vec_end; kv += 64) {
            const uint4 wv0 = ld_cs_uint4(w_vec + kv);
            const uint4 wv1 = ld_cs_uint4(w_vec + kv + 32);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                const uint4* xm = x_base + static_cast<int64_t>(m) * k_vec;
                acc[m] = dot_u4_bf16_fp32(wv0, ld_ca_uint4(xm + kv), acc[m]);
                acc[m] = dot_u4_bf16_fp32(wv1, ld_ca_uint4(xm + kv + 32), acc[m]);
            }
        }
    }
    for (; kv < k_vec_end; kv += 32) {
        const uint4 wv = ld_cs_uint4(w_vec + kv);
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = dot_u4_bf16_fp32(
                wv, ld_ca_uint4(x_base + static_cast<int64_t>(m) * k_vec + kv), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float sum = warp_reduce_sum_gemv(acc[m]);
        if (lane == 0) {
            if constexpr (kWritePartials) {
                partials[(static_cast<int64_t>(split_idx) * kMTile + m) * n + row_n] = sum;
            } else {
                y[static_cast<int64_t>(m) * n + row_n] = __float2bfloat16_rn(sum);
            }
        }
    }
}

// Native SM120 256-bit (32B = 16 BF16) Split-K BF16 GEMV kernel (strict FP32 accumulation).
// 4 warps/block x 2 rows/warp = 8 rows/block, ZERO __syncthreads(), ZERO shared memory!
// Issues 2 concurrent 256-bit reads (ld_na_ef_v8) across (row0, row1) per K-step (2x prefetch)
// and reuses every activation load/unpack across both rows. Requires 32B-aligned W and
// K % 16 == 0 (and k_chunk_elems % 16 == 0 when split_k > 1).
template <int kMTile, bool kWritePartials>
__global__ __launch_bounds__(128, (kMTile <= 4 ? 6 : 4)) void gemv_bf16_splitk_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ partials,
    int n,
    int k,
    int k_chunk_elems) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int row0 = (blockIdx.x * warps_per_block + warp_id) * 2;
    if (row0 >= n) {
        return;
    }
    const bool has_row1 = (row0 + 1 < n);

    const int split_idx = blockIdx.y;
    const int k_begin = split_idx * k_chunk_elems;
    const int k_end = min(k, k_begin + k_chunk_elems);
    const int k_vec_begin = k_begin >> 3;
    const int k_vec_end = k_end >> 3;
    const int k_vec = k >> 3;

    const uint4* __restrict__ w0_vec =
        reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row0) * k_vec;
    const uint4* __restrict__ w1_vec = has_row1 ? (w0_vec + k_vec) : w0_vec;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    float acc0[kMTile];
    float acc1[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int kv = k_vec_begin + lane * 2; kv + 1 < k_vec_end; kv += 64) {
        uint4 wa0, wa1, wb0, wb1;
        ld_na_ef_128b_v8(w0_vec + kv, wa0, wa1);
        ld_na_ef_128b_v8(w1_vec + kv, wb0, wb1);
        accum_u4_2rows_fp32(wa0, wb0, x_base, k_vec, kv, acc0, acc1);
        accum_u4_2rows_fp32(wa1, wb1, x_base, k_vec, kv + 1, acc0, acc1);
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float s0 = warp_reduce_sum_gemv(acc0[m]);
        const float s1 = warp_reduce_sum_gemv(acc1[m]);
        if (lane == 0) {
            if constexpr (kWritePartials) {
                const int64_t base_idx = (static_cast<int64_t>(split_idx) * kMTile + m) * n + row0;
                partials[base_idx] = s0;
                if (has_row1) {
                    partials[base_idx + 1] = s1;
                }
            } else {
                const int64_t base_idx = static_cast<int64_t>(m) * n + row0;
                y[base_idx] = __float2bfloat16_rn(s0);
                if (has_row1) {
                    y[base_idx + 1] = __float2bfloat16_rn(s1);
                }
            }
        }
    }
}

// Native SM120 256-bit (32B = 16 BF16) half-warp (16 lanes/row) 2-row GEMV for K <= 512
// (e.g. hc_up 8192x256 at M=2, shared_down 2048x512 at M=1): 64 threads = 4 half-warps x 2 rows
// = 8 rows/block, 100% active lanes, 2x concurrent 256-bit reads + 2x x reuse, ZERO __syncthreads(),
// ZERO shared memory. Requires 32B-aligned W, 16 <= K <= 512, K % 16 == 0, split_k == 1.
template <int kMTile>
__global__ __launch_bounds__(64, 8) void gemv_bf16_halfwarp_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k) {
    const int hw_id = threadIdx.x >> 4; // 0..3
    const int lane16 = threadIdx.x & 15;
    const int row0 = (blockIdx.x * 4 + hw_id) * 2;
    const bool has_row0 = (row0 < n);
    const bool has_row1 = (row0 + 1 < n);

    const int k_vec = k >> 3;
    const uint4* __restrict__ w0_vec =
        reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(has_row0 ? row0 : 0) * k_vec;
    const uint4* __restrict__ w1_vec = has_row1 ? (w0_vec + k_vec) : w0_vec;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    float acc0[kMTile];
    float acc1[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if (has_row0) {
        for (int kv = lane16 * 2; kv + 1 < k_vec; kv += 32) {
            uint4 wa0, wa1, wb0, wb1;
            ld_na_ef_128b_v8(w0_vec + kv, wa0, wa1);
            ld_na_ef_128b_v8(w1_vec + kv, wb0, wb1);
            accum_u4_2rows_fp32(wa0, wb0, x_base, k_vec, kv, acc0, acc1);
            accum_u4_2rows_fp32(wa1, wb1, x_base, k_vec, kv + 1, acc0, acc1);
        }
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float s0 = halfwarp_reduce_sum_gemv(acc0[m]);
        const float s1 = halfwarp_reduce_sum_gemv(acc1[m]);
        if (lane16 == 0 && has_row0) {
            const int64_t base_idx = static_cast<int64_t>(m) * n + row0;
            y[base_idx] = __float2bfloat16_rn(s0);
            if (has_row1) {
                y[base_idx + 1] = __float2bfloat16_rn(s1);
            }
        }
    }
}

// Ultra-lean M=1..2 SM120 256-bit half-warp 1-row/hw GEMV for K <= 256 (e.g. hc_up 8192x256):
// 32 threads (1 warp) = 2 half-warps x 1 row = 2 rows/block, 256-bit L1::evict_last X load,
// strict FP32 accum, ZERO shared memory, ZERO __syncthreads(). Requires 32B-aligned X and W,
// 16 <= K <= 256, K % 16 == 0. Supports independent SM120 overlapped-launch wait/trigger.
template <int kMTile, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(32, 16) void gemv_bf16_halfwarp_1row_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k) {
    const int hw_id = threadIdx.x >> 4; // 0..1
    const int lane16 = threadIdx.x & 15;
    const int row = blockIdx.x * 2 + hw_id;
    const int k_vec = k >> 3;
    const int kv = lane16 * 2;
    const bool active = (row < n && kv + 1 < k_vec);
    uint4 w0{0, 0, 0, 0}, w1{0, 0, 0, 0};
    if (active) {
        const uint4* __restrict__ w_vec =
            reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row) * k_vec;
        ld_na_ef_v8(w_vec + kv, w0, w1);
    }
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    if constexpr (kMTile == 1) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (active) {
            const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
            uint4 x0, x1;
            ld_el_v8(x_base + kv, x0, x1);
            dot_u4_bf16_fp32_dual(w0, x0, acc0, acc1);
            dot_u4_bf16_fp32_dual(w1, x1, acc0, acc1);
        }
        const float sum = halfwarp_reduce_sum_gemv(acc0 + acc1);
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        if (lane16 == 0 && row < n) {
            y[row] = __float2bfloat16_rn(sum);
        }
    } else {
        float acc[kMTile];
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = 0.0f;
        }
        if (active) {
            const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                uint4 x0, x1;
                ld_el_v8(x_base + static_cast<int64_t>(m) * k_vec + kv, x0, x1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float a = acc[m];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp0[j]);
                    const float2 xf = __bfloat1622float2(xp0[j]);
                    a = fmaf(xf.x, wf.x, a);
                    a = fmaf(xf.y, wf.y, a);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp1[j]);
                    const float2 xf = __bfloat1622float2(xp1[j]);
                    a = fmaf(xf.x, wf.x, a);
                    a = fmaf(xf.y, wf.y, a);
                }
                acc[m] = a;
            }
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            const float sum = halfwarp_reduce_sum_gemv(acc[m]);
            if (lane16 == 0 && row < n) {
                y[static_cast<int64_t>(m) * n + row] = __float2bfloat16_rn(sum);
            }
        }
    }
}

// Zero-shared-memory, zero-__syncthreads() SM120 256-bit 1-warp-per-row GEMV (kWarpsPerBlock independent
// rows/block, strict FP32 accum). Eliminates warp idle time on K == 512 (sh_down 2048x512).
// Requires 32B-aligned X and W, K % 16 == 0. Supports independent SM120 overlapped-launch wait/trigger.
template <int kMTile, int kWarpsPerBlock, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(kWarpsPerBlock * 32, (kWarpsPerBlock <= 4 ? 6 : 3))
void gemv_bf16_1warp_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_n = blockIdx.x * kWarpsPerBlock + warp_id;
    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    if (row_n >= n) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const uint4* __restrict__ w_vec =
        reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row_n) * k_vec;
    int kv = lane * 2;
    if constexpr (kMTile == 1) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (kv + 1 < k_vec) {
            uint4 cur_w0, cur_w1;
            ld_na_ef_128b_v8(w_vec + kv, cur_w0, cur_w1);
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
            // Software-pipeline immutable W only (X hits L1::evict_last -> cuts 8+ live regs,
            // boosting occupancy from 24 -> 32-48 warps/SM with zero spills).
            #pragma unroll 1
            for (; kv + 65 < k_vec; kv += 64) {
                uint4 nxt_w0, nxt_w1, cur_x0, cur_x1;
                ld_na_ef_128b_v8(w_vec + kv + 64, nxt_w0, nxt_w1);
                ld_el_v8(x_base + kv, cur_x0, cur_x1);
                dot_u4_bf16_fp32_dual(cur_w0, cur_x0, acc0, acc1);
                dot_u4_bf16_fp32_dual(cur_w1, cur_x1, acc0, acc1);
                cur_w0 = nxt_w0;
                cur_w1 = nxt_w1;
            }
            uint4 cur_x0, cur_x1;
            ld_el_v8(x_base + kv, cur_x0, cur_x1);
            dot_u4_bf16_fp32_dual(cur_w0, cur_x0, acc0, acc1);
            dot_u4_bf16_fp32_dual(cur_w1, cur_x1, acc0, acc1);
        } else {
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
        const float sum = warp_reduce_sum_gemv(acc0 + acc1);
        if (lane == 0) {
            y[row_n] = __float2bfloat16_rn(sum);
        }
    } else {
        float acc[kMTile];
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = 0.0f;
        }
        if (kv + 1 < k_vec) {
            uint4 w0, w1;
            ld_na_ef_128b_v8(w_vec + kv, w0, w1);
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
            for (;;) {
                const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
                const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
                #pragma unroll
                for (int m = 0; m < kMTile; ++m) {
                    uint4 x0, x1;
                    ld_el_v8(x_base + static_cast<int64_t>(m) * k_vec + kv, x0, x1);
                    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float a = acc[m];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __bfloat1622float2(wp0[j]);
                        const float2 xf = __bfloat1622float2(xp0[j]);
                        a = fmaf(xf.x, wf.x, a);
                        a = fmaf(xf.y, wf.y, a);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __bfloat1622float2(wp1[j]);
                        const float2 xf = __bfloat1622float2(xp1[j]);
                        a = fmaf(xf.x, wf.x, a);
                        a = fmaf(xf.y, wf.y, a);
                    }
                    acc[m] = a;
                }
                kv += 64;
                if (kv + 1 >= k_vec) {
                    break;
                }
                ld_na_ef_128b_v8(w_vec + kv, w0, w1);
            }
        } else {
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            const float sum = warp_reduce_sum_gemv(acc[m]);
            if (lane == 0) {
                y[static_cast<int64_t>(m) * n + row_n] = __float2bfloat16_rn(sum);
            }
        }
    }
}

// Single-block cooperative multi-warp-per-row BF16 GEMV (128-bit v4 fallback, strict FP32 accumulation).
// Splits K across kWarpsPerRow warps in the same block and reduces deterministically in
// shared memory — ZERO partial buffer, ZERO extra Split-K reduce kernel launch!
template <int kMTile, int kWarpsPerRow>
__global__ __launch_bounds__(
    kWarpsPerRow * 32,
    (kWarpsPerRow <= 2 ? (kMTile <= 4 ? 8 : 4) : (kWarpsPerRow == 4 ? (kMTile <= 4 ? 4 : 3) : 2)))
void gemv_bf16_coop_row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k) {
    __shared__ float s_acc[kMTile][kWarpsPerRow];
    const int row_n = blockIdx.x;
    if (row_n >= n) {
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    constexpr int kStride = kWarpsPerRow * 32;

    const uint4* __restrict__ w_vec =
        reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row_n) * k_vec;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    float acc[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc[m] = 0.0f;
    }

    int kv = warp_id * 32 + lane;
    if constexpr (kMTile == 1) {
        for (; kv + 3 * kStride < k_vec; kv += 4 * kStride) {
            const uint4 wv0 = ld_cs_uint4(w_vec + kv);
            const uint4 wv1 = ld_cs_uint4(w_vec + kv + kStride);
            const uint4 wv2 = ld_cs_uint4(w_vec + kv + 2 * kStride);
            const uint4 wv3 = ld_cs_uint4(w_vec + kv + 3 * kStride);
            acc[0] = dot_u4_bf16_fp32(wv0, ld_ca_uint4(x_base + kv), acc[0]);
            acc[0] = dot_u4_bf16_fp32(wv1, ld_ca_uint4(x_base + kv + kStride), acc[0]);
            acc[0] = dot_u4_bf16_fp32(wv2, ld_ca_uint4(x_base + kv + 2 * kStride), acc[0]);
            acc[0] = dot_u4_bf16_fp32(wv3, ld_ca_uint4(x_base + kv + 3 * kStride), acc[0]);
        }
    } else {
        for (; kv + kStride < k_vec; kv += 2 * kStride) {
            const uint4 wv0 = ld_cs_uint4(w_vec + kv);
            const uint4 wv1 = ld_cs_uint4(w_vec + kv + kStride);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                const uint4* xm = x_base + static_cast<int64_t>(m) * k_vec;
                acc[m] = dot_u4_bf16_fp32(wv0, ld_ca_uint4(xm + kv), acc[m]);
                acc[m] = dot_u4_bf16_fp32(wv1, ld_ca_uint4(xm + kv + kStride), acc[m]);
            }
        }
    }
    for (; kv < k_vec; kv += kStride) {
        const uint4 wv = ld_cs_uint4(w_vec + kv);
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = dot_u4_bf16_fp32(
                wv, ld_ca_uint4(x_base + static_cast<int64_t>(m) * k_vec + kv), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float sum = warp_reduce_sum_gemv(acc[m]);
        if (lane == 0) {
            s_acc[m][warp_id] = sum;
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float total = s_acc[m][0];
            #pragma unroll
            for (int kw = 1; kw < kWarpsPerRow; ++kw) {
                total += s_acc[m][kw];
            }
            y[static_cast<int64_t>(m) * n + row_n] = __float2bfloat16_rn(total);
        }
    }
}

// SM120 Blackwell 256-bit (32B = 16 BF16) streaming cooperative multi-warp-per-row GEMV (1 row/block).
// Uses ld.global.L1::no_allocate.L2::evict_first.v8.b32 to halve weight load issue count
// and avoid L1/L2 thrashing on read-once weight matrices (requires 32B-aligned W, K % 16 == 0).
// For M=1..8 with 32B-aligned X (kXAligned32=true), uses 256-bit L1::evict_last X loads,
// dual FP32 accumulators + 2-stage SW pipeline (M=1), and low-reg 1-uint4 unpack (M=2..8).
// Supports independent SM120 overlapped-launch wait/trigger: prefetches immutable W before waiting on
// predecessor completion, NEVER reads X before waiting, and signals completion on ALL exit paths.
template <int kMTile, int kWarpsPerRow, bool kXAligned32 = false,
          bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(
    kWarpsPerRow * 32,
    (kMTile <= 4
         ? (kWarpsPerRow <= 2 ? 8 : (kWarpsPerRow == 4 ? 4 : 2))
         : (kWarpsPerRow <= 2 ? 4 : (kWarpsPerRow == 4 ? 3 : 2))))
void gemv_bf16_coop_row_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k) {
    __shared__ float s_acc[kMTile][kWarpsPerRow];
    const int row_n = blockIdx.x;
    if (row_n >= n) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    constexpr int kStride = kWarpsPerRow * 64;

    const uint4* __restrict__ w_vec =
        reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row_n) * k_vec;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    float acc[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc[m] = 0.0f;
    }

    int kv = warp_id * 64 + lane * 2;
    if constexpr (kMTile == 1 && kXAligned32) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (kv + 1 < k_vec) {
            uint4 cur_w0, cur_w1;
            ld_na_ef_v8(w_vec + kv, cur_w0, cur_w1);
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
            // Pipeline W and X across all warps processing a row.
            uint4 cur_x0, cur_x1;
            ld_el_v8(x_base + kv, cur_x0, cur_x1);
            kv += kStride;
            for (; kv + 1 < k_vec; kv += kStride) {
                uint4 nxt_w0, nxt_w1, nxt_x0, nxt_x1;
                ld_na_ef_v8(w_vec + kv, nxt_w0, nxt_w1);
                ld_el_v8(x_base + kv, nxt_x0, nxt_x1);
                dot_u4_bf16_fp32_dual(cur_w0, cur_x0, acc0, acc1);
                dot_u4_bf16_fp32_dual(cur_w1, cur_x1, acc0, acc1);
                cur_w0 = nxt_w0;
                cur_w1 = nxt_w1;
                cur_x0 = nxt_x0;
                cur_x1 = nxt_x1;
            }
            dot_u4_bf16_fp32_dual(cur_w0, cur_x0, acc0, acc1);
            dot_u4_bf16_fp32_dual(cur_w1, cur_x1, acc0, acc1);
        } else {
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
        acc[0] = acc0 + acc1;
    } else if constexpr (kMTile >= 2 && kMTile <= 8 && kXAligned32) {
        auto accum_chunk = [&](uint4 w0, uint4 w1, int cur_kv) {
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                uint4 x0, x1;
                ld_el_v8(x_base + static_cast<int64_t>(m) * k_vec + cur_kv, x0, x1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float a = acc[m];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp0[j]);
                    const float2 xf = __bfloat1622float2(xp0[j]);
                    a = fmaf(xf.x, wf.x, a);
                    a = fmaf(xf.y, wf.y, a);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp1[j]);
                    const float2 xf = __bfloat1622float2(xp1[j]);
                    a = fmaf(xf.x, wf.x, a);
                    a = fmaf(xf.y, wf.y, a);
                }
                acc[m] = a;
            }
        };

        if constexpr (kPdlWait) {
            // Prefetch first immutable weight chunk BEFORE waiting for predecessor launch completion (ZERO reads of X before waiting!).
            uint4 w0{0, 0, 0, 0}, w1{0, 0, 0, 0};
            const bool has_first = (kv + 1 < k_vec);
            if (has_first) {
                ld_na_ef_v8(w_vec + kv, w0, w1);
            }
            cudaGridDependencySynchronize();
            if (has_first) {
                accum_chunk(w0, w1, kv);
                for (kv += kStride; kv + 1 < k_vec; kv += kStride) {
                    ld_na_ef_v8(w_vec + kv, w0, w1);
                    accum_chunk(w0, w1, kv);
                }
            }
        } else {
            // Clean unpeeled loop keeps REG <= 60 for M=4 (zero register pressure bloat).
            for (; kv + 1 < k_vec; kv += kStride) {
                uint4 w0, w1;
                ld_na_ef_v8(w_vec + kv, w0, w1);
                accum_chunk(w0, w1, kv);
            }
        }
    } else {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kMTile == 1) {
            for (; kv + kStride + 1 < k_vec; kv += 2 * kStride) {
                uint4 w0, w1, w2, w3;
                ld_na_ef_128b_v8(w_vec + kv, w0, w1);
                ld_na_ef_128b_v8(w_vec + kv + kStride, w2, w3);
                acc[0] = dot_u4_bf16_fp32(w0, ld_ca_uint4(x_base + kv), acc[0]);
                acc[0] = dot_u4_bf16_fp32(w1, ld_ca_uint4(x_base + kv + 1), acc[0]);
                acc[0] = dot_u4_bf16_fp32(w2, ld_ca_uint4(x_base + kv + kStride), acc[0]);
                acc[0] = dot_u4_bf16_fp32(w3, ld_ca_uint4(x_base + kv + kStride + 1), acc[0]);
            }
            if (kv + 1 < k_vec) {
                uint4 w0, w1;
                ld_na_ef_128b_v8(w_vec + kv, w0, w1);
                acc[0] = dot_u4_bf16_fp32(w0, ld_ca_uint4(x_base + kv), acc[0]);
                acc[0] = dot_u4_bf16_fp32(w1, ld_ca_uint4(x_base + kv + 1), acc[0]);
            }
        } else {
            for (; kv + 1 < k_vec; kv += kStride) {
                uint4 w0, w1;
                ld_na_ef_128b_v8(w_vec + kv, w0, w1);
                #pragma unroll
                for (int m = 0; m < kMTile; ++m) {
                    const uint4* xm = x_base + static_cast<int64_t>(m) * k_vec + kv;
                    acc[m] = dot_u4_bf16_fp32(w0, ld_ca_uint4(xm), acc[m]);
                    acc[m] = dot_u4_bf16_fp32(w1, ld_ca_uint4(xm + 1), acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float sum = warp_reduce_sum_gemv(acc[m]);
        if (lane == 0) {
            s_acc[m][warp_id] = sum;
        }
    }
    if constexpr (kPdlTrigger && !(kMTile == 1 && kXAligned32)) {
        // Trigger downstream PDL right before __syncthreads() once the K-loop has finished
        // so barrier + reduction + epilogue + CTA drain overlap with downstream launch without
        // stealing SM slots during the K-loop.
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float total = s_acc[m][0];
            #pragma unroll
            for (int kw = 1; kw < kWarpsPerRow; ++kw) {
                total += s_acc[m][kw];
            }
            y[static_cast<int64_t>(m) * n + row_n] = __float2bfloat16_rn(total);
        }
    }
}

// Greedy verification must reproduce gemv_bf16_coop_row_v8_kernel<1,...>.
// Share a weight vector across tokens, keeping separate even/odd FP32 chains
// through the entire K loop. The M=1 plan also determines the shuffle tree
// and the order of the final serial sum over warps.
constexpr int kVerifyWait = 1;
constexpr int kVerifyTrigger = 2;

template <int kM, int kWarps, int kK>
__global__ __launch_bounds__(kWarps * 32)
void gemv_bf16_ar_verify_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int pdl_flags) {
    constexpr int kStride = kWarps * 32 * 16;
    static_assert(kK % 512 == 0 && (kK <= kStride || kK == 2 * kStride));
    const int row = blockIdx.x;
    const int col = threadIdx.x * 16;
    const auto* wr = w + static_cast<int64_t>(row) * kK;
    uint4 w0{}, w1{}, w2{}, w3{};
    if (col < kK) {
        ld_na_ef_v8(wr + col, w0, w1);
    }
    if constexpr (kK == 2 * kStride) {
        ld_na_ef_v8(wr + col + kStride, w2, w3);
    }
    if (pdl_flags & kVerifyWait) {
        cudaGridDependencySynchronize();
    }

    // Small M can interleave tokens for ILP. At larger M finish both K
    // chunks per token to shorten the live ranges of the dual accumulators.
    constexpr int kTile = kM <= 3 ? kM : 1;
    __shared__ float sums[kWarps][kM];
    #pragma unroll
    for (int first = 0; first < kM; first += kTile) {
        float even[kTile]{}, odd[kTile]{};
        #pragma unroll
        for (int base = 0; base < kK; base += kStride) {
            if (base + col < kK) {
                #pragma unroll
                for (int i = 0; i < kTile; ++i) {
                    uint4 x0, x1;
                    ld_el_v8(x + (first + i) * kK + base + col, x0, x1);
                    dot_u4_bf16_fp32_dual(base == 0 ? w0 : w2, x0, even[i], odd[i]);
                    dot_u4_bf16_fp32_dual(base == 0 ? w1 : w3, x1, even[i], odd[i]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < kTile; ++i) {
            const float sum = warp_reduce_sum_gemv(even[i] + odd[i]);
            if ((threadIdx.x & 31) == 0) {
                sums[threadIdx.x >> 5][first + i] = sum;
            }
        }
    }
    if (pdl_flags & kVerifyTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();
    // One lane per token lets the independent serial additions run in parallel.
    const int token = threadIdx.x;
    if (token < kM) {
        float total = sums[0][token];
        #pragma unroll
        for (int kw = 1; kw < kWarps; ++kw) {
            total += sums[kw][token];
        }
        y[static_cast<int64_t>(token) * n + row] = __float2bfloat16_rn(total);
    }
}

// B=2..8 scalar decode uses one FP32 chain per token and lane. Tile the
// verification rows independently of B, but keep the AR K stride, XOR
// shuffle tree and ascending warp sum. W is shared across eight rows.
constexpr int kBatchVerifyRows = 8;
template <int kWarps, int kK>
__global__ __launch_bounds__(kWarps * 32)
void gemv_bf16_batched_ar_verify_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int flags) {
    constexpr bool kHalf = kK == 256;
    constexpr int kStride = kHalf ? 256 : kWarps * 512;
    static_assert(kK % kStride == 0 && (!kHalf || kWarps == 1));
    const int first = blockIdx.y * kBatchVerifyRows;
    const int row = kHalf ? blockIdx.x * 2 + (threadIdx.x >> 4) : blockIdx.x;
    const int col = (kHalf ? (threadIdx.x & 15) : threadIdx.x) * 16;
    uint4 w0{}, w1{};
    if (row < n) ld_na_ef_v8(w + static_cast<int64_t>(row) * kK + col, w0, w1);
    if (flags & kVerifyWait) cudaGridDependencySynchronize();

    float acc[kBatchVerifyRows]{};
    #pragma unroll 1
    for (int base = 0; base < kK; base += kStride) {
        if (base != 0) ld_na_ef_v8(w + static_cast<int64_t>(row) * kK + base + col, w0, w1);
        #pragma unroll
        for (int i = 0; i < kBatchVerifyRows; ++i) {
            if (first + i < m) {
                uint4 x0, x1;
                ld_el_v8(x + (first + i) * kK + base + col, x0, x1);
                acc[i] = dot_u4_bf16_fp32(w0, x0, acc[i]);
                acc[i] = dot_u4_bf16_fp32(w1, x1, acc[i]);
            }
        }
    }
    if (flags & kVerifyTrigger) cudaTriggerProgrammaticLaunchCompletion();
    __shared__ float sums[kWarps][kBatchVerifyRows];
    #pragma unroll
    for (int i = 0; i < kBatchVerifyRows; ++i) {
        if (first + i < m) {
            const float v = kHalf ? halfwarp_reduce_sum_gemv(acc[i]) : warp_reduce_sum_gemv(acc[i]);
            if constexpr (kWarps == 1) {
                if (col == 0 && row < n) y[(first + i) * n + row] = __float2bfloat16_rn(v);
            } else if ((threadIdx.x & 31) == 0) {
                sums[threadIdx.x >> 5][i] = v;
            }
        }
    }
    if constexpr (kWarps > 1) {
        __syncthreads();
        const int i = threadIdx.x;
        if (i < kBatchVerifyRows && first + i < m) {
            float v = sums[0][i];
            #pragma unroll
            for (int kw = 1; kw < kWarps; ++kw) v += sums[kw][i];
            y[(first + i) * n + row] = __float2bfloat16_rn(v);
        }
    }
}

// SM120 Blackwell 256-bit cooperative multi-warp 2-rows/block GEMV (strict FP32 accumulation).
// Issues 2 concurrent 256-bit reads across (row0, row1) per K-step and reuses every x load/unpack
// across both weight rows — ZERO extra Split-K reduce launch, requires 32B-aligned W, K % 16 == 0.
template <int kMTile, int kWarpsPerRow>
__global__ __launch_bounds__(
    kWarpsPerRow * 32,
    (kWarpsPerRow <= 2 ? (kMTile <= 4 ? 6 : 4) : (kWarpsPerRow == 4 ? 3 : 2)))
void gemv_bf16_coop_row_v8_2row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k) {
    __shared__ float s_acc0[kMTile][kWarpsPerRow];
    __shared__ float s_acc1[kMTile][kWarpsPerRow];
    const int row0 = blockIdx.x * 2;
    if (row0 >= n) {
        return;
    }
    const bool has_row1 = (row0 + 1 < n);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    constexpr int kStride = kWarpsPerRow * 64;

    const uint4* __restrict__ w0_vec =
        reinterpret_cast<const uint4*>(w) + static_cast<int64_t>(row0) * k_vec;
    const uint4* __restrict__ w1_vec = has_row1 ? (w0_vec + k_vec) : w0_vec;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    float acc0[kMTile];
    float acc1[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (int kv = warp_id * 64 + lane * 2; kv + 1 < k_vec; kv += kStride) {
        uint4 wa0, wa1, wb0, wb1;
        ld_na_ef_128b_v8(w0_vec + kv, wa0, wa1);
        ld_na_ef_128b_v8(w1_vec + kv, wb0, wb1);
        accum_u4_2rows_fp32(wa0, wb0, x_base, k_vec, kv, acc0, acc1);
        accum_u4_2rows_fp32(wa1, wb1, x_base, k_vec, kv + 1, acc0, acc1);
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float s0 = warp_reduce_sum_gemv(acc0[m]);
        const float s1 = warp_reduce_sum_gemv(acc1[m]);
        if (lane == 0) {
            s_acc0[m][warp_id] = s0;
            s_acc1[m][warp_id] = s1;
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float t0 = s_acc0[m][0];
            float t1 = s_acc1[m][0];
            #pragma unroll
            for (int kw = 1; kw < kWarpsPerRow; ++kw) {
                t0 += s_acc0[m][kw];
                t1 += s_acc1[m][kw];
            }
            const int64_t base_idx = static_cast<int64_t>(m) * n + row0;
            y[base_idx] = __float2bfloat16_rn(t0);
            if (has_row1) {
                y[base_idx + 1] = __float2bfloat16_rn(t1);
            }
        }
    }
}

// Deterministic FP32 Split-K reduction -> single final BF16 rounding.
__global__ __launch_bounds__(256, 4) void gemv_splitk_reduce_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int split_k) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(m) * n;
    if (idx >= total) {
        return;
    }
    const int64_t mn = total;
    float acc = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        acc += ld_ca_f32(partials + static_cast<int64_t>(s) * mn + idx);
    }
    y[idx] = __float2bfloat16_rn(acc);
}


inline void* align_ws_256(void* ws, size_t ws_bytes, size_t& out_bytes) noexcept {
    if (ws == nullptr || ws_bytes == 0) {
        out_bytes = 0;
        return nullptr;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
    const uintptr_t aligned = (addr + 255u) & ~uintptr_t{255u};
    const size_t delta = static_cast<size_t>(aligned - addr);
    if (delta >= ws_bytes) {
        out_bytes = 0;
        return nullptr;
    }
    out_bytes = std::min(ws_bytes - delta, kLtMaxWorkspaceBytes);
    return reinterpret_cast<void*>(aligned);
}

inline size_t bucket_lt_workspace(size_t bytes) noexcept {
    if (bytes >= (size_t{32} << 20)) return size_t{32} << 20;
    if (bytes >= (size_t{16} << 20)) return size_t{16} << 20;
    if (bytes >= (size_t{8} << 20))  return size_t{8} << 20;
    if (bytes >= (size_t{4} << 20))  return size_t{4} << 20;
    if (bytes >= (size_t{2} << 20))  return size_t{2} << 20;
    if (bytes >= (size_t{1} << 20))  return size_t{1} << 20;
    return 0;
}

// ============================================================================
// Strict-FP32 cached cublasLtMatmul dispatch for M >= kLtMinM (CUDA Graph safe).
// Deterministic heuristic selection only — zero live GPU timing autotune.
// ============================================================================

struct LtCacheKey {
    int device = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    size_t ws_bucket = 0;

    bool operator==(const LtCacheKey& o) const noexcept {
        return device == o.device && m == o.m && n == o.n && k == o.k &&
               ws_bucket == o.ws_bucket;
    }
};

struct LtCacheKeyHash {
    size_t operator()(const LtCacheKey& key) const noexcept {
        size_t h = static_cast<size_t>(key.device) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<size_t>(key.m) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.n) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.k) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= key.ws_bucket + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct LtCacheEntry {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
    int split_k = 1;
    bool valid = false;

    ~LtCacheEntry() {
        if (layout_c != nullptr) cublasLtMatrixLayoutDestroy(layout_c);
        if (layout_b != nullptr) cublasLtMatrixLayoutDestroy(layout_b);
        if (layout_a != nullptr) cublasLtMatrixLayoutDestroy(layout_a);
        if (desc != nullptr) cublasLtMatmulDescDestroy(desc);
    }
};


struct Bf16LtPlanCache {
    std::mutex mu;
    std::unordered_map<LtCacheKey, std::unique_ptr<LtCacheEntry>, LtCacheKeyHash> cache;
};

// Intentionally leaked on process exit so CUDA driver teardown never races static destructors.
Bf16LtPlanCache& bf16_lt_plan_cache() {
    static Bf16LtPlanCache* g_cache = new Bf16LtPlanCache();
    return *g_cache;
}

bool stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &status);
    if (err != cudaSuccess) {
        // Conservative: never allocate or query heuristics if capture state cannot be verified.
        return true;
    }
    return status != cudaStreamCaptureStatusNone;
}

bool lt_candidate_strict_fp32(const cublasLtMatmulAlgo_t& alg,
                              size_t ws_bytes,
                              size_t ws_limit,
                              int& out_split_k) noexcept {
    uint64_t flags = 0;
    size_t bytes = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(&alg, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                          &flags, sizeof(flags), &bytes) != CUBLAS_STATUS_SUCCESS ||
        bytes != sizeof(flags)) {
        return false;
    }
    const uint64_t acc = flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK;
    const uint64_t inp = flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_INPUT_TYPE_MASK;
    if (acc != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F ||
        inp != CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF) {
        return false;
    }
    int split_k = 1;
    uint32_t red_scheme = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                             &split_k, sizeof(split_k), &bytes) != CUBLAS_STATUS_SUCCESS ||
        bytes != sizeof(split_k)) {
        return false;
    }
    if (cublasLtMatmulAlgoConfigGetAttribute(&alg, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                             &red_scheme, sizeof(red_scheme), &bytes) != CUBLAS_STATUS_SUCCESS ||
        bytes != sizeof(red_scheme)) {
        return false;
    }
    if (ws_bytes > ws_limit) {
        return false;
    }
    out_split_k = split_k;
    if (split_k <= 1) {
        return red_scheme == CUBLASLT_REDUCTION_SCHEME_NONE;
    }
    // Only full compute-type FP32 partial-sum reduction is allowed (never BF16/inplace).
    return red_scheme == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE && ws_bytes > 0;
}


const LtCacheEntry* lookup_lt_entry(int device, int m, int n, int k,
                                    size_t avail_ws, size_t exact_bucket) {
    Bf16LtPlanCache& rt = bf16_lt_plan_cache();
    std::lock_guard<std::mutex> lock(rt.mu);
    auto it = rt.cache.find(LtCacheKey{device, m, n, k, exact_bucket});
    if (it != rt.cache.end()) {
        return it->second.get();
    }
    // Fallback during capture (or when another cached workspace bucket suffices): reuse any
    // valid cached plan whose workspace fits within caller's aligned buffer.
    static constexpr size_t kBuckets[] = {
        size_t{32} << 20, size_t{16} << 20, size_t{8} << 20,
        size_t{4} << 20,  size_t{2} << 20,  size_t{1} << 20, 0u
    };
    for (size_t b : kBuckets) {
        if (b == exact_bucket) continue;
        auto it2 = rt.cache.find(LtCacheKey{device, m, n, k, b});
        if (it2 != rt.cache.end() && it2->second->valid &&
            it2->second->workspace_bytes <= avail_ws) {
            return it2->second.get();
        }
    }
    return nullptr;
}

// Build strict-FP32 descriptors & deterministically pick the highest-scoring valid
// strict-FP32 candidate on SM120 using lt_score_sm120_candidate (M >= 65) or
// lt_score_sm120_small_candidate (5 <= M <= 64).
// Zero live GPU timing autotune; pure CPU descriptor/heuristic evaluation.
std::unique_ptr<LtCacheEntry> build_lt_entry(
    cublasLtHandle_t lt,
    int m, int n, int k,
    size_t ws_budget,
    int num_sms) {
    auto entry = std::make_unique<LtCacheEntry>();

    if (cublasLtMatmulDescCreate(&entry->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS) {
        return entry;
    }
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(entry->desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                       &op_t, sizeof(op_t)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(entry->desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                       &op_n, sizeof(op_n)) != CUBLAS_STATUS_SUCCESS) {
        return entry;
    }
    int8_t fast_accum = 0;
    const cublasStatus_t fa_st = cublasLtMatmulDescSetAttribute(
        entry->desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    if (fa_st != CUBLAS_STATUS_SUCCESS && fa_st != CUBLAS_STATUS_NOT_SUPPORTED) {
        return entry;
    }

    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T via column-major transpose identity.
    if (cublasLtMatrixLayoutCreate(&entry->layout_a, CUDA_R_16BF, k, n, k) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&entry->layout_b, CUDA_R_16BF, k, m, k) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&entry->layout_c, CUDA_R_16BF, n, m, n) !=
            CUBLAS_STATUS_SUCCESS) {
        return entry;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        return entry;
    }
    const uint64_t ws_max = static_cast<uint64_t>(ws_budget);
    const uint32_t red_mask =
        CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws_max, sizeof(ws_max)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &red_mask, sizeof(red_mask)) != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        return entry;
    }

    std::array<cublasLtMatmulHeuristicResult_t, 32> results{};
    int returned = 0;
    const cublasStatus_t h_st = cublasLtMatmulAlgoGetHeuristic(
        lt, entry->desc, entry->layout_a, entry->layout_b,
        entry->layout_c, entry->layout_c, pref,
        static_cast<int>(results.size()), results.data(), &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (h_st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        return entry;
    }

    auto read_algo_i32 = [](const cublasLtMatmulAlgo_t& alg,
                            cublasLtMatmulAlgoConfigAttributes_t attr) noexcept -> int {
        int val = 0;
        size_t sz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&alg, attr, &val, sizeof(val), &sz) !=
                CUBLAS_STATUS_SUCCESS ||
            sz != sizeof(val)) {
            return 0;
        }
        return val;
    };

    struct Candidate {
        cublasLtMatmulAlgo_t algo{};
        size_t workspace_bytes = 0;
        int split_k = 1;
    };
    bool selected = false;
    Candidate chosen{};
    float best_score = -1.0e30f;

    auto consider_prefill_algo = [&](const cublasLtMatmulAlgo_t& alg, int hidx) noexcept {
        cublasLtMatmulHeuristicResult_t checked{};
        if (cublasLtMatmulAlgoCheck(lt, entry->desc, entry->layout_a, entry->layout_b,
                                    entry->layout_c, entry->layout_c,
                                    &alg, &checked) != CUBLAS_STATUS_SUCCESS ||
            checked.state != CUBLAS_STATUS_SUCCESS ||
            checked.workspaceSize > ws_budget) {
            return;
        }
        int split_k = 1;
        if (!lt_candidate_strict_fp32(alg, checked.workspaceSize, ws_budget, split_k)) {
            return;
        }
        const LtAlgoScoreInput key{
            read_algo_i32(alg, CUBLASLT_ALGO_CONFIG_ID),
            read_algo_i32(alg, CUBLASLT_ALGO_CONFIG_TILE_ID),
            read_algo_i32(alg, CUBLASLT_ALGO_CONFIG_STAGES_ID),
            hidx,
        };
        const float score = lt_score_sm120_candidate(m, n, k, key, num_sms, split_k);
        if (!selected || score > best_score) {
            chosen = Candidate{alg, checked.workspaceSize, split_k};
            best_score = score;
            selected = true;
        }
    };

    cublasLtMatmulAlgo_t base_alg21{};
    const bool has_alg21 =
        (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                /*algoId=*/21, &base_alg21) == CUBLAS_STATUS_SUCCESS);

    auto try_synth_sm120_algo = [&](int tile_id, int stages_id, int split_k, int hidx) noexcept {
        if (!has_alg21 || stages_id <= 0) return;
        const int sk = std::max(1, split_k);
        if (sk > 1 && ws_budget == 0) return;
        cublasLtMatmulAlgo_t alg = base_alg21;
        uint32_t red = (sk <= 1) ? CUBLASLT_REDUCTION_SCHEME_NONE
                                 : CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        if (cublasLtMatmulAlgoConfigSetAttribute(&alg, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                 &tile_id, sizeof(tile_id)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigSetAttribute(&alg, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                 &stages_id, sizeof(stages_id)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigSetAttribute(&alg, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                 &sk, sizeof(sk)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulAlgoConfigSetAttribute(&alg, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                 &red, sizeof(red)) != CUBLAS_STATUS_SUCCESS) {
            return;
        }
        consider_prefill_algo(alg, hidx);
    };

    const bool small_m_splitk = use_cublaslt_small_bf16(m, n, k);
    for (int i = 0; i < returned; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
        int split_k = 1;
        if (!lt_candidate_strict_fp32(results[i].algo, results[i].workspaceSize,
                                      ws_budget, split_k)) {
            continue;
        }
        cublasLtMatmulHeuristicResult_t checked{};
        if (cublasLtMatmulAlgoCheck(lt, entry->desc, entry->layout_a, entry->layout_b,
                                    entry->layout_c, entry->layout_c,
                                    &results[i].algo, &checked) != CUBLAS_STATUS_SUCCESS ||
            checked.state != CUBLAS_STATUS_SUCCESS ||
            checked.workspaceSize > ws_budget) {
            continue;
        }
        if (small_m_splitk) {
            // 5 <= M <= 64: allow strict-FP32 COMPUTE_TYPE split-K candidates (deterministic
            // SM120 stage-aware selection, zero live autotune; existing M=8/16/32/64 path intact).
            if (split_k > 1 && checked.workspaceSize == 0) {
                continue;
            }
            const int algo_id = read_algo_i32(results[i].algo, CUBLASLT_ALGO_CONFIG_ID);
            const int tile_id = read_algo_i32(results[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID);
            const int stages_id = read_algo_i32(results[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID);
            const float score = lt_score_sm120_small_candidate(
                m, n, k, LtAlgoScoreInput{algo_id, tile_id, stages_id, i}, split_k);
            if (!selected || score > best_score) {
                chosen = Candidate{results[i].algo, checked.workspaceSize, split_k};
                best_score = score;
                selected = true;
            }
            continue;
        }

        // M >= 65: score both split_k == 1 and strict-FP32 COMPUTE_TYPE split_k > 1 heuristics.
        if (split_k > 1 && checked.workspaceSize == 0) {
            continue;
        }
        const int algo_id = read_algo_i32(results[i].algo, CUBLASLT_ALGO_CONFIG_ID);
        const int tile_id = read_algo_i32(results[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID);
        const int stages_id = read_algo_i32(results[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID);
        const float score = lt_score_sm120_candidate(
            m, n, k, LtAlgoScoreInput{algo_id, tile_id, stages_id, i}, num_sms, split_k);
        if (!selected || score > best_score) {
            chosen = Candidate{results[i].algo, checked.workspaceSize, split_k};
            best_score = score;
            selected = true;
        }
        // Check canonical SM120 K=32 pipeline stage twin(s) for the same tile & split_k (CPU-only).
        const int pref_stg = lt_preferred_stages_sm120(tile_id);
        if (pref_stg > 0 && (algo_id != 21 || stages_id != pref_stg)) {
            try_synth_sm120_algo(tile_id, pref_stg, split_k, i + 64);
        }
        if (tile_id == 15 && (algo_id != 21 || stages_id != 25)) {
            try_synth_sm120_algo(15, 25, split_k, i + 96);
        }
    }

    // For M >= 65, systematically evaluate the compact canonical SM120 algo_id=21 tile family
    // purely on CPU (9 sk=1 configs + targeted FP32 split-K only when base grid < num_sms).
    if (!small_m_splitk && has_alg21 && num_sms > 0) {
        struct TileStage {
            int tile_id;
            int stages_id;
        };
        static constexpr TileStage kCanonSk1[] = {
            {24, 9},  // 256x128, 32x3
            {23, 9},  // 128x256, 32x3
            {20, 10}, // 128x128, 32x4
            {20, 11}, // 128x128, 32x5
            {20, 12}, // 128x128, 32x6 (SM120 cold-L2 winner on K >= 512)
            {20, 15}, // 128x128, 64x3 (faster on deep multi-wave / K=8192)
            {19, 10}, // 64x256,  32x4
            {21, 10}, // 256x64,  32x4
            {17, 12}, // 64x128,  32x6
            {17, 16}, // 64x128,  64x4 (SM120 cold-L2 winner on K >= 512)
            {18, 12}, // 128x64,  32x6
            {18, 16}, // 128x64,  64x4 (SM120 cold-L2 winner on K >= 512)
            {15, 25}, // 64x64,   32x10 (1 block/SM)
            {15, 18}, // 64x64,   64x6  (1 block/SM, faster on K >= 1024)
            {15, 12}, // 64x64,   32x6  (2 blocks/SM)
        };
        int synth_idx = 128;
        for (const auto& ts : kCanonSk1) {
            try_synth_sm120_algo(ts.tile_id, ts.stages_id, 1, synth_idx++);
        }

        if (ws_budget > 0 && k >= 512) {
            const int64_t mn_bytes =
                static_cast<int64_t>(4) * static_cast<int64_t>(m) * static_cast<int64_t>(n);
            const int max_sk_ws = (mn_bytes > 0)
                                      ? static_cast<int>(std::min<int64_t>(
                                            24, static_cast<int64_t>(ws_budget) / mn_bytes))
                                      : 0;
            const int max_sk_k = std::min(24, k / 128);
            const int max_sk = std::min(max_sk_ws, max_sk_k);
            if (max_sk >= 2) {
                const int64_t pack_thresh = (static_cast<int64_t>(num_sms) * 2) / 3 + 3;
                auto synth_splitk_for = [&](int tile_id, int stages_id) noexcept {
                    int tn = 0, tm = 0;
                    float pk = 0.0f;
                    if (!lt_tile_dims_and_peak(tile_id, tn, tm, pk)) return;
                    const int64_t base_ctas =
                        ((static_cast<int64_t>(n) + tn - 1) / tn) *
                        ((static_cast<int64_t>(m) + tm - 1) / tm);
                    if (base_ctas <= 0 || base_ctas >= num_sms) return;
                    const int sk_fill = static_cast<int>(
                        std::min<int64_t>(max_sk, static_cast<int64_t>(num_sms) / base_ctas));
                    const int sk_nopack = static_cast<int>(
                        std::min<int64_t>(max_sk, pack_thresh / base_ctas));
                    const int cand_sks[] = {2, 3, 4, 6, 8, 12, sk_fill / 2, sk_nopack, sk_fill};
                    int tried[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                    int n_tried = 0;
                    for (int sk : cand_sks) {
                        if (sk < 2 || sk > max_sk) continue;
                        bool dup = false;
                        for (int j = 0; j < n_tried; ++j) {
                            if (tried[j] == sk) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        tried[n_tried++] = sk;
                        try_synth_sm120_algo(tile_id, stages_id, sk, synth_idx++);
                    }
                };
                static constexpr TileStage kSplitKBase[] = {
                    {15, 25}, // 64x64 32x10 (1 block/SM)
                    {15, 18}, // 64x64 64x6  (1 block/SM)
                    {15, 12}, // 64x64 32x6  (2 blocks/SM)
                    {17, 16}, // 64x128 64x4
                    {17, 12}, // 64x128 32x6
                    {18, 16}, // 128x64 64x4
                    {18, 12}, // 128x64 32x6
                    {19, 10}, // 64x256 32x4
                    {21, 10}, // 256x64 32x4
                    {20, 12}, // 128x128 32x6
                    {20, 15}, // 128x128 64x3
                    {20, 10}, // 128x128 32x4
                };
                for (const auto& ts : kSplitKBase) {
                    synth_splitk_for(ts.tile_id, ts.stages_id);
                }
                if (m <= 256 && n <= 128) {
                    // Ultra-narrow projections (e.g. GDN in_proj_ba 64x2048 at M=65..256).
                    synth_splitk_for(11, 20); // 32x32 128x2
                    synth_splitk_for(11, 14); // 32x32 64x2
                }
            }
        }
    }

    if (!selected) {
        return entry;
    }

    entry->algo = chosen.algo;
    entry->workspace_bytes = chosen.workspace_bytes;
    entry->split_k = chosen.split_k;
    entry->valid = true;
    return entry;
}



template <typename KernelFn>
void launch_gemv_pdl_ex(
    KernelFn kernel,
    int grid_x,
    int block_x,
    cudaStream_t stream,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int n,
    int k) {
    launch_pdl_kernel_ex(
        kernel, dim3(static_cast<unsigned int>(grid_x)),
        dim3(static_cast<unsigned int>(block_x)), stream,
        x, w, y, n, k);
}

template <int kWarps, int kK>
void dispatch_gemv_ar_verify(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    cudaStream_t stream,
    int flags) {
    auto run = [&](auto kernel) {
        if (flags & kVerifyWait) {
            launch_gemv_pdl_ex(kernel, n, kWarps * 32, stream, x, w, y, n, flags);
        } else {
            kernel<<<n, kWarps * 32, 0, stream>>>(x, w, y, n, flags);
            Q4_CHECK_CUDA_LAUNCH();
        }
    };
    switch (m) {
        case 2: return run(gemv_bf16_ar_verify_kernel<2, kWarps, kK>);
        case 3: return run(gemv_bf16_ar_verify_kernel<3, kWarps, kK>);
        case 4: return run(gemv_bf16_ar_verify_kernel<4, kWarps, kK>);
        case 5: return run(gemv_bf16_ar_verify_kernel<5, kWarps, kK>);
        case 6: return run(gemv_bf16_ar_verify_kernel<6, kWarps, kK>);
        case 7: return run(gemv_bf16_ar_verify_kernel<7, kWarps, kK>);
        case 8: return run(gemv_bf16_ar_verify_kernel<8, kWarps, kK>);
        default: throw std::invalid_argument("dispatch_gemv_ar_verify: expected M in [2, 8]");
    }
}

template <int kMTile, bool kPdlWait = false, bool kPdlTrigger = false>
void dispatch_gemv_m(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float* partials,
    const GemvPlan& plan,
    cudaStream_t stream) {
    const bool use_v8 = ptr_aligned32(w) && (plan.k >= 16) && ((plan.k & 15) == 0);
    const bool x_aligned32 = ptr_aligned32(x);
    auto launch_sc = [&](auto kernel, int grid_x, int block_x) {
        if constexpr (kPdlWait) {
            launch_gemv_pdl_ex(kernel, grid_x, block_x, stream, x, w, y, plan.n, plan.k);
        } else {
            kernel<<<grid_x, block_x, 0, stream>>>(x, w, y, plan.n, plan.k);
            Q4_CHECK_CUDA_LAUNCH();
        }
    };

    if (plan.split_k == 1 && plan.warps_per_row > 1 &&
        (plan.rows_per_block == 1 || plan.rows_per_block == 2)) {
        const bool two_row = (plan.rows_per_block == 2);
        const int grid_2r = (plan.n + 1) / 2;
        switch (plan.warps_per_row) {
            case 2:
                if constexpr (kMTile <= 6) {
                    if (use_v8 && two_row) {
                        gemv_bf16_coop_row_v8_2row_kernel<kMTile, 2><<<grid_2r, 64, 0, stream>>>(
                            x, w, y, plan.n, plan.k);
                        Q4_CHECK_CUDA_LAUNCH();
                        return;
                    }
                }
                if (use_v8) {
                    if (x_aligned32) {
                        launch_sc(
                            gemv_bf16_coop_row_v8_kernel<kMTile, 2, true, kPdlWait, kPdlTrigger>,
                            plan.n, 64);
                        return;
                    }
                    gemv_bf16_coop_row_v8_kernel<kMTile, 2, false, false, false>
                        <<<plan.n, 64, 0, stream>>>(x, w, y, plan.n, plan.k);
                } else {
                    gemv_bf16_coop_row_kernel<kMTile, 2><<<plan.n, 64, 0, stream>>>(
                        x, w, y, plan.n, plan.k);
                }
                Q4_CHECK_CUDA_LAUNCH();
                return;
            case 4:
                if constexpr (kMTile <= 6) {
                    if (use_v8 && two_row) {
                        gemv_bf16_coop_row_v8_2row_kernel<kMTile, 4><<<grid_2r, 128, 0, stream>>>(
                            x, w, y, plan.n, plan.k);
                        Q4_CHECK_CUDA_LAUNCH();
                        return;
                    }
                }
                if (use_v8) {
                    if (x_aligned32) {
                        launch_sc(
                            gemv_bf16_coop_row_v8_kernel<kMTile, 4, true, kPdlWait, kPdlTrigger>,
                            plan.n, 128);
                        return;
                    }
                    gemv_bf16_coop_row_v8_kernel<kMTile, 4, false, false, false>
                        <<<plan.n, 128, 0, stream>>>(x, w, y, plan.n, plan.k);
                } else {
                    gemv_bf16_coop_row_kernel<kMTile, 4><<<plan.n, 128, 0, stream>>>(
                        x, w, y, plan.n, plan.k);
                }
                Q4_CHECK_CUDA_LAUNCH();
                return;
            case 8:
                if constexpr (kMTile <= 6) {
                    if (use_v8 && two_row) {
                        gemv_bf16_coop_row_v8_2row_kernel<kMTile, 8><<<grid_2r, 256, 0, stream>>>(
                            x, w, y, plan.n, plan.k);
                        Q4_CHECK_CUDA_LAUNCH();
                        return;
                    }
                }
                if (use_v8) {
                    if (x_aligned32) {
                        launch_sc(
                            gemv_bf16_coop_row_v8_kernel<kMTile, 8, true, kPdlWait, kPdlTrigger>,
                            plan.n, 256);
                        return;
                    }
                    gemv_bf16_coop_row_v8_kernel<kMTile, 8, false, false, false>
                        <<<plan.n, 256, 0, stream>>>(x, w, y, plan.n, plan.k);
                } else {
                    gemv_bf16_coop_row_kernel<kMTile, 8><<<plan.n, 256, 0, stream>>>(
                        x, w, y, plan.n, plan.k);
                }
                Q4_CHECK_CUDA_LAUNCH();
                return;
            default:
                break;
        }
    }

    // Zero-shared-memory, zero-__syncthreads() 1-warp-per-row 256-bit fast path (4 rows/block):
    // sh_down (2048x512, M=1..2).
    if constexpr (kMTile <= 4) {
        if (use_v8 && x_aligned32 && plan.split_k == 1 && plan.warps_per_row == 1 &&
            plan.rows_per_block == 4 && plan.warps_per_block == 4 && plan.k >= 512) {
            const int grid_1w = (plan.n + 3) / 4;
            launch_sc(gemv_bf16_1warp_v8_kernel<kMTile, 4, kPdlWait, kPdlTrigger>, grid_1w, 128);
            return;
        }
    }

    // Half-warp 256-bit fast paths for short K <= 512 (hc_up 8192x256, shared_down 2048x512).
    if (use_v8 && plan.split_k == 1 && plan.k <= 256) {
        if constexpr (kMTile <= 2) {
            if (x_aligned32 && plan.rows_per_block == 2) {
                const int grid_hw1 = (plan.n + 1) / 2;
                launch_sc(
                    gemv_bf16_halfwarp_1row_v8_kernel<kMTile, kPdlWait, kPdlTrigger>,
                    grid_hw1, 32);
                return;
            }
        }
        if constexpr (kMTile <= 6) {
            const int grid_hw = (plan.n + 7) / 8;
            gemv_bf16_halfwarp_v8_kernel<kMTile><<<grid_hw, 64, 0, stream>>>(
                x, w, y, plan.n, plan.k);
            Q4_CHECK_CUDA_LAUNCH();
            return;
        }
    }
    if constexpr (kMTile <= 6) {
        if (use_v8 && plan.split_k == 1 && plan.k <= 512 && plan.rows_per_block == 8 &&
            plan.warps_per_block == 2) {
            const int grid_hw = (plan.n + 7) / 8;
            gemv_bf16_halfwarp_v8_kernel<kMTile><<<grid_hw, 64, 0, stream>>>(
                x, w, y, plan.n, plan.k);
            Q4_CHECK_CUDA_LAUNCH();
            return;
        }

        const bool use_splitk_v8 =
            use_v8 && (plan.split_k == 1 || ((plan.k_chunk_elems & 15) == 0));
        if (use_splitk_v8) {
            const dim3 grid_v8((plan.n + 7) / 8, plan.grid_k);
            if (plan.split_k > 1) {
                gemv_bf16_splitk_v8_kernel<kMTile, true><<<grid_v8, 128, 0, stream>>>(
                    x, w, y, partials, plan.n, plan.k, plan.k_chunk_elems);
                Q4_CHECK_CUDA_LAUNCH();
                const int64_t total = static_cast<int64_t>(plan.m) * plan.n;
                const int threads = 256;
                const int blocks = static_cast<int>((total + threads - 1) / threads);
                gemv_splitk_reduce_kernel<<<blocks, threads, 0, stream>>>(
                    partials, y, plan.m, plan.n, plan.split_k);
                Q4_CHECK_CUDA_LAUNCH();
            } else {
                gemv_bf16_splitk_v8_kernel<kMTile, false><<<grid_v8, 128, 0, stream>>>(
                    x, w, y, nullptr, plan.n, plan.k, plan.k_chunk_elems);
                Q4_CHECK_CUDA_LAUNCH();
            }
            return;
        }
    }

    // Clean 128-bit v4 fallback when W is only 16B-aligned or K/k_chunk is not a multiple of 16.
    const dim3 grid_v4((plan.n + 3) / 4, plan.grid_k);
    if (plan.split_k > 1) {
        gemv_bf16_splitk_kernel<kMTile, true><<<grid_v4, 128, 0, stream>>>(
            x, w, y, partials, plan.n, plan.k, plan.k_chunk_elems);
        Q4_CHECK_CUDA_LAUNCH();
        const int64_t total = static_cast<int64_t>(plan.m) * plan.n;
        const int threads = 256;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        gemv_splitk_reduce_kernel<<<blocks, threads, 0, stream>>>(
            partials, y, plan.m, plan.n, plan.split_k);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        gemv_bf16_splitk_kernel<kMTile, false><<<grid_v4, 128, 0, stream>>>(
            x, w, y, nullptr, plan.n, plan.k, plan.k_chunk_elems);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

template <int kMTile>
void dispatch_gemv_m_pdl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    const GemvPlan& plan,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    if (pdl_wait && pdl_trigger) {
        dispatch_gemv_m<kMTile, true, true>(x, w, y, nullptr, plan, stream);
    } else if (pdl_wait) {
        dispatch_gemv_m<kMTile, true, false>(x, w, y, nullptr, plan, stream);
    } else if (pdl_trigger) {
        dispatch_gemv_m<kMTile, false, true>(x, w, y, nullptr, plan, stream);
    } else {
        dispatch_gemv_m<kMTile, false, false>(x, w, y, nullptr, plan, stream);
    }
}



} // namespace

void launch_gemv_bf16_splitk(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    float* partials,
    const GemvPlan& plan,
    cudaStream_t stream) {
    if (!plan.use_custom_gemv) {
        throw std::invalid_argument("launch_gemv_bf16_splitk: plan does not use custom GEMV");
    }
    if (plan.use_tc_mma) {
        if (plan.m < 1 || plan.m > kGemvMaxCustomM) {
            throw std::invalid_argument("launch_gemv_bf16_splitk: TC MMA M must be in [1, 64]");
        }
        if ((plan.k < 64) || ((plan.k & 63) != 0) || !ptr_aligned32(x) || !ptr_aligned32(w)) {
            throw std::invalid_argument(
                "launch_gemv_bf16_splitk: TC MMA requires K % 64 == 0 and 32B-aligned x, w");
        }
        gemm_detail::dispatch_smallm_tc(x, w, y, plan, stream, q4_get_device_sm_count(kSm120DefaultSms));
        return;
    }
    if (plan.split_k > 1 && partials == nullptr) {
        throw std::invalid_argument("launch_gemv_bf16_splitk: split_k > 1 requires FP32 partials");
    }
    if (!ptr_aligned16(x) || !ptr_aligned16(w)) {
        throw std::invalid_argument("launch_gemv_bf16_splitk: x and w must be 16-byte aligned");
    }
    switch (plan.m) {
        case 1: dispatch_gemv_m<1>(x, w, y, partials, plan, stream); break;
        case 2: dispatch_gemv_m<2>(x, w, y, partials, plan, stream); break;
        case 3: dispatch_gemv_m<3>(x, w, y, partials, plan, stream); break;
        case 4: dispatch_gemv_m<4>(x, w, y, partials, plan, stream); break;
        case 5: dispatch_gemv_m<5>(x, w, y, partials, plan, stream); break;
        case 6: dispatch_gemv_m<6>(x, w, y, partials, plan, stream); break;
        case 7: dispatch_gemv_m<7>(x, w, y, partials, plan, stream); break;
        case 8: dispatch_gemv_m<8>(x, w, y, partials, plan, stream); break;
        default:
            throw std::invalid_argument("launch_gemv_bf16_splitk: scalar GEMV M must be in [1, 8]");
    }
}

bool warmup_gemm_bf16_lt(
    int m,
    int n,
    int k,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if ((!use_cublaslt_bf16(m) && !use_cublaslt_small_bf16(m, n, k)) || n <= 0 || k <= 0) {
        return false;
    }
    if (stream_is_capturing(stream)) {
        return false;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return false;
    }
    const size_t ws_budget = bucket_lt_workspace(std::min(workspace_bytes, kLtMaxWorkspaceBytes));
    const LtCacheKey key{device, m, n, k, ws_budget};
    {
        Bf16LtPlanCache& rt = bf16_lt_plan_cache();
        std::lock_guard<std::mutex> lock(rt.mu);
        auto it = rt.cache.find(key);
        if (it != rt.cache.end()) {
            return it->second->valid;
        }
    }
    cublasLtHandle_t lt = get_shared_cublas_lt_handle(device, /*allow_create=*/true);
    if (lt == nullptr) {
        return false;
    }
    const int num_sms = q4_get_device_sm_count_for(device, kSm120DefaultSms);
    auto entry = build_lt_entry(lt, m, n, k, ws_budget, num_sms);
    const bool ok = entry->valid;
    Bf16LtPlanCache& rt = bf16_lt_plan_cache();
    std::lock_guard<std::mutex> lock(rt.mu);
    auto [it, inserted] = rt.cache.emplace(key, std::move(entry));
    return it->second->valid || (!inserted && ok);
}

void gemm_bf16(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return;
    }

    // Prefer cuBLASLt for M = 49..64 and ultra-deep K dense projections
    // such as df2_fc (2048x10240).
    const bool prefer_lt_m64 =
        (m > 48 && m <= kLtSmallMaxM && n >= 2048 && n <= kLtSmallMaxN && k >= 8192 &&
         ptr_aligned16(x) && ptr_aligned16(w) && ptr_aligned16(y));

    const int eff_sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count(kSm120DefaultSms);
    const size_t avail_ws_raw = (fp32_workspace != nullptr) ? workspace_bytes : 0u;
    const GemvPlan plan = plan_gemv_splitk(m, n, k, eff_sms, avail_ws_raw);
    if (plan.use_custom_gemv && !prefer_lt_m64) {
        if (plan.use_tc_mma) {
            if (ptr_aligned32(x) && ptr_aligned32(w)) {
                gemm_detail::dispatch_smallm_tc(x, w, y, plan, stream, eff_sms);
                return;
            }
        } else if (ptr_aligned16(x) && ptr_aligned16(w)) {
            float* partials = (plan.split_k > 1) ? static_cast<float*>(fp32_workspace) : nullptr;
            launch_gemv_bf16_splitk(x, w, y, partials, plan, stream);
            return;
        }
    }

    // - 5 <= M <= 64 (shape-gated, 16B aligned): deterministic strict-FP32 cached cublasLtMatmul
    //   allowing COMPUTE_TYPE FP32 split-K where it beats/matches cublasGemmEx (excludes LM Head
    //   N > 16384 and M <= 16 wide-N/short-K shapes).
    // - M >= 65 (chunked/incremental prefill 65..255 and large prefill >= 256, 16B aligned):
    //   deterministic strict-FP32 cached cublasLtMatmul using SM120 physics-calibrated scoring.
    // - Otherwise (or unaligned): cublasGemmEx directly.
    if ((use_cublaslt_bf16(m) || use_cublaslt_small_bf16(m, n, k)) &&
        ptr_aligned16(x) && ptr_aligned16(w) && ptr_aligned16(y)) {
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            const bool is_capturing = stream_is_capturing(stream);
            size_t aligned_ws_bytes = 0;
            void* aligned_ws = align_ws_256(fp32_workspace, workspace_bytes, aligned_ws_bytes);
            const size_t ws_bucket = bucket_lt_workspace(aligned_ws_bytes);

            cublasLtHandle_t lt = get_shared_cublas_lt_handle(device, /*allow_create=*/!is_capturing);
            const LtCacheEntry* entry =
                lookup_lt_entry(device, m, n, k, aligned_ws_bytes, ws_bucket);

            // Once the per-device cuBLASLt handle exists, build_lt_entry performs pure CPU
            // descriptor/heuristic queries (no kernel launch, no device alloc, no stream sync),
            // safe even during CUDA Graph capture so un-prewarmed decode buckets still hit Lt.
            if (entry == nullptr && lt != nullptr) {
                const LtCacheKey key{device, m, n, k, ws_bucket};
                auto built = build_lt_entry(lt, m, n, k, ws_bucket, eff_sms);
                Bf16LtPlanCache& rt = bf16_lt_plan_cache();
                std::lock_guard<std::mutex> lock(rt.mu);
                auto [it, inserted] = rt.cache.emplace(key, std::move(built));
                (void)inserted;
                entry = it->second.get();
            }

            if (lt != nullptr && entry != nullptr && entry->valid &&
                entry->workspace_bytes <= aligned_ws_bytes) {
                constexpr float alpha = 1.0f;
                constexpr float beta = 0.0f;
                void* run_ws = (entry->workspace_bytes > 0) ? aligned_ws : nullptr;
                const cublasStatus_t st = cublasLtMatmul(
                    lt, entry->desc, &alpha,
                    w, entry->layout_a,
                    x, entry->layout_b,
                    &beta,
                    y, entry->layout_c,
                    y, entry->layout_c,
                    &entry->algo,
                    run_ws, entry->workspace_bytes,
                    stream);
                if (st == CUBLAS_STATUS_SUCCESS) {
                    return;
                }
            }
        }
    }

    // cuBLAS fallback (strict FP32 accumulation, disallow BF16 reduced-precision reductions).
    if (blas == nullptr) {
        throw std::invalid_argument("gemm_bf16: cuBLAS handle required for M > 4 or unaligned shape");
    }
    Q4_CHECK(cublasSetStream(blas, stream));
    Q4_CHECK(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    // Row-major X[M, K] @ W[N, K]^T via column-major transpose identity.
    Q4_CHECK(cublasGemmEx(
        blas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        n, m, k,
        &alpha,
        w, CUDA_R_16BF, k,
        x, CUDA_R_16BF, k,
        &beta,
        y, CUDA_R_16BF, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));
}

void gemm_bf16_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    if (m <= 0 || n <= 0 || k <= 0) {
        return;
    }
    const int eff_sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count(kSm120DefaultSms);
    if (!pdl_wait && !pdl_trigger) {
        gemm_bf16(blas, x, w, y, m, n, k, fp32_workspace, workspace_bytes, stream, eff_sms);
        return;
    }
    const size_t avail_ws_raw = (fp32_workspace != nullptr) ? workspace_bytes : 0u;
    const GemvPlan plan = plan_gemv_splitk(m, n, k, eff_sms, avail_ws_raw);
    if (gemm_bf16_supports_pdl(plan) && ptr_aligned32(x) && ptr_aligned32(w)) {
        if (plan.use_tc_mma) {
            gemm_detail::dispatch_smallm_tc_pdl(x, w, y, plan, stream, pdl_wait, pdl_trigger, eff_sms);
            return;
        }
        switch (m) {
            case 1: dispatch_gemv_m_pdl<1>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            case 2: dispatch_gemv_m_pdl<2>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            case 3: dispatch_gemv_m_pdl<3>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            case 4: dispatch_gemv_m_pdl<4>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            case 5: dispatch_gemv_m_pdl<5>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            case 6: dispatch_gemv_m_pdl<6>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            case 7: dispatch_gemv_m_pdl<7>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            case 8: dispatch_gemv_m_pdl<8>(x, w, y, plan, stream, pdl_wait, pdl_trigger); return;
            default: break;
        }
    }
    gemm_bf16(blas, x, w, y, m, n, k, fp32_workspace, workspace_bytes, stream, eff_sms);
}

void gemm_bf16_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms) {
    gemm_bf16_pdl(blas, x, w, y, m, n, k, fp32_workspace, workspace_bytes, stream,
                  /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
}

void gemm_bf16_ar_verify_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    const int eff_sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count(kSm120DefaultSms);
    if (m < 2 || m > 8 || n <= 0 || k <= 0) {
        gemm_bf16_pdl(blas, x, w, y, m, n, k, fp32_workspace, workspace_bytes, stream,
                      pdl_wait, pdl_trigger, eff_sms);
        return;
    }
    const auto ar = plan_gemv_splitk(1, n, k, eff_sms, workspace_bytes);
    if (ar.rows_per_block == 1 && !ar.use_tc_mma && gemm_bf16_supports_pdl(ar) &&
        ptr_aligned32(x) && ptr_aligned32(w)) {
        const int flags = (pdl_wait ? kVerifyWait : 0) | (pdl_trigger ? kVerifyTrigger : 0);
        if (k == 2048 && ar.warps_per_row == 2) { // QKV, QKVZBA, PLE
            return dispatch_gemv_ar_verify<2, 2048>(x, w, y, m, n, stream, flags);
        }
        if (k == 4096 && ar.warps_per_row == 8) { // GDN/QSA out
            return dispatch_gemv_ar_verify<8, 4096>(x, w, y, m, n, stream, flags);
        }
        if (k == 8192 && ar.warps_per_row == 8) { // HC down
            return dispatch_gemv_ar_verify<8, 8192>(x, w, y, m, n, stream, flags);
        }
        if (k == 2048 && ar.warps_per_row == 4) { // separate GDN BA
            return dispatch_gemv_ar_verify<4, 2048>(x, w, y, m, n, stream, flags);
        }
        if (k == 2048 && ar.warps_per_row == 8) { // separate QSA index
            return dispatch_gemv_ar_verify<8, 2048>(x, w, y, m, n, stream, flags);
        }
    }
    // Preserve AR rounding for atypical layouts and short-K projections.
    for (int r = 0; r < m; ++r) {
        gemm_bf16_pdl(blas, x + static_cast<int64_t>(r) * k, w, y + static_cast<int64_t>(r) * n,
                      1, n, k, fp32_workspace, workspace_bytes, stream,
                      pdl_wait && r == 0, pdl_trigger && r + 1 == m, eff_sms);
    }
}

void gemm_bf16_batched_ar_verify_pdl(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* fp32_workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int ar_batch,
    int num_sms) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    if (ar_batch < 2 || ar_batch > 8 || m < 2 || m > 32) {
        throw std::invalid_argument("batched AR verify requires 2 <= B <= 8 and 2 <= M <= 32");
    }
    const int eff_sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count(kSm120DefaultSms);
    auto ar = plan_gemv_splitk(ar_batch, n, k, eff_sms, fp32_workspace ? workspace_bytes : 0);
    if (m != ar_batch && gemm_bf16_supports_pdl(ar) && ptr_aligned32(x) && ptr_aligned32(w)) {
        if (ar.use_tc_mma) {
            ar.m = m;
            if (m <= 8) {
                return gemm_detail::dispatch_smallm_tc_pdl(x, w, y, ar, stream, pdl_wait, pdl_trigger, eff_sms);
            }
            if (ar.warps_per_row == 16) {
                gemm_detail::dispatch_tc_ar16_batched_verify(
                    x, w, y, m, n, k, ar.grid_n, eff_sms, stream, pdl_wait, pdl_trigger);
                return;
            }
            // Short-K projections use the same 64-element MMA steps with
            // one or four K-warps. Only expand the M and N grid dimensions.
            if (ar.warps_per_row == 1 || ar.warps_per_row == 4) {
                ar.grid_m = (m + 15) / 16;
                if (ar.warps_per_row == 4) {
                    ar.tc_warps_n = 2;
                    ar.grid_n = (n + 15) / 16;
                }
                return gemm_detail::dispatch_smallm_tc_pdl(x, w, y, ar, stream, pdl_wait, pdl_trigger, eff_sms);
            }
        } else {
            const int flags = (pdl_wait ? kVerifyWait : 0) | (pdl_trigger ? kVerifyTrigger : 0);
            auto launch = [&]<int Warps, int K>() {
                const dim3 grid(K == 256 ? (n + 1) / 2 : n,
                                (m + kBatchVerifyRows - 1) / kBatchVerifyRows);
                auto kernel = gemv_bf16_batched_ar_verify_kernel<Warps, K>;
                if (pdl_wait) {
                    launch_tc_pdl_ex(kernel, grid, Warps * 32, stream, x, w, y, m, n, flags);
                } else {
                    kernel<<<grid, Warps * 32, 0, stream>>>(x, w, y, m, n, flags);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            };
            if (ar.rows_per_block == 1) {
                if (k == 2048 && ar.warps_per_row == 2) return launch.template operator()<2, 2048>();
                if (k == 2048 && ar.warps_per_row == 4) return launch.template operator()<4, 2048>();
                if (k == 4096 && ar.warps_per_row == 2) return launch.template operator()<2, 4096>();
                if (k == 8192 && ar.warps_per_row == 8) return launch.template operator()<8, 8192>();
            }
            if (k == 256 && ar.rows_per_block == 2) return launch.template operator()<1, 256>();
            if (k == 512 && ar.rows_per_block == 4) return launch.template operator()<1, 512>();
        }
    }
    // Keep vendor-library and unaligned fallbacks on the same physical B.
    if (m % ar_batch != 0) {
        throw std::invalid_argument("batched AR verify fallback requires complete AR groups");
    }
    for (int r = 0; r < m; r += ar_batch) {
        gemm_bf16_pdl(blas, x + static_cast<int64_t>(r) * k, w, y + static_cast<int64_t>(r) * n,
                      ar_batch, n, k, fp32_workspace, workspace_bytes, stream,
                      pdl_wait && r == 0, pdl_trigger && r + ar_batch == m, eff_sms);
    }
}

namespace {

// Fast device SwiGLU matching unfused BF16 GEMM + dense SwiGLU semantics via SFU EX2 + RCP
// (zero external library calls, strict FP32 evaluation after BF16 rounding of gate & up).
__device__ __forceinline__ float swiglu_bf16_from_accs(float gate_f32, float up_f32) {
    const float gb = __bfloat162float(__float2bfloat16_rn(gate_f32));
    const float ub = __bfloat162float(__float2bfloat16_rn(up_f32));
    float e_neg_g = 0.0f;
    const float neg_g_log2e = -gb * 1.4426950408889634f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e_neg_g) : "f"(neg_g_log2e));
    float inv_denom = 0.0f;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv_denom) : "f"(1.0f + e_neg_g));
    const float silu = (gb <= -80.0f) ? 0.0f : (gb * inv_denom);
    return silu * ub;
}

// SM120 256-bit cooperative 1-row/block fused BF16 Gate+Up GEMV + SwiGLU for M = 1..3.
// Reads each activation chunk X[m, kv] ONCE via ld_el_v8 and streams both W_gate and W_up
// via ld_na_ef_v8, eliminating 1 GEMM launch + 1 SwiGLU launch + [M, 2N] DRAM round-trip.
template <int kMTile, int kWarpsPerRow, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(kWarpsPerRow * 32, (kWarpsPerRow <= 2 ? 6 : 3))
void gemv_bf16_gate_up_swiglu_coop_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k) {
    __shared__ float s_g[kMTile][kWarpsPerRow];
    __shared__ float s_u[kMTile][kWarpsPerRow];

    const int row_n = blockIdx.x;
    if (row_n >= n) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    constexpr int kStride = kWarpsPerRow * 64;

    const int64_t row_off = static_cast<int64_t>(row_n) * k_vec;
    const uint4* __restrict__ wg_vec = reinterpret_cast<const uint4*>(w_gate) + row_off;
    const uint4* __restrict__ wu_vec = reinterpret_cast<const uint4*>(w_up) + row_off;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    float acc_g[kMTile];
    float acc_u[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    int kv = warp_id * 64 + lane * 2;
    if constexpr (kMTile == 1) {
        float ag0 = 0.0f, ag1 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f;
        if (kv + 1 < k_vec) {
            uint4 wg0, wg1, wu0, wu1;
            ld_na_ef_v8(wg_vec + kv, wg0, wg1);
            ld_na_ef_v8(wu_vec + kv, wu0, wu1);
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
            uint4 x0, x1;
            ld_el_v8(x_base + kv, x0, x1);
            dot_u4_bf16_fp32_dual(wg0, x0, ag0, ag1);
            dot_u4_bf16_fp32_dual(wg1, x1, ag0, ag1);
            dot_u4_bf16_fp32_dual(wu0, x0, au0, au1);
            dot_u4_bf16_fp32_dual(wu1, x1, au0, au1);
            #pragma unroll 1
            for (kv += kStride; kv + 1 < k_vec; kv += kStride) {
                ld_na_ef_v8(wg_vec + kv, wg0, wg1);
                ld_na_ef_v8(wu_vec + kv, wu0, wu1);
                ld_el_v8(x_base + kv, x0, x1);
                dot_u4_bf16_fp32_dual(wg0, x0, ag0, ag1);
                dot_u4_bf16_fp32_dual(wg1, x1, ag0, ag1);
                dot_u4_bf16_fp32_dual(wu0, x0, au0, au1);
                dot_u4_bf16_fp32_dual(wu1, x1, au0, au1);
            }
        } else {
            if constexpr (kPdlWait) {
                cudaGridDependencySynchronize();
            }
            if constexpr (kPdlTrigger) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
        acc_g[0] = ag0 + ag1;
        acc_u[0] = au0 + au1;
    } else {
        auto accum_chunk = [&](uint4 wg0, uint4 wg1, uint4 wu0, uint4 wu1, int cur_kv) {
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                uint4 x0, x1;
                ld_el_v8(x_base + static_cast<int64_t>(m) * k_vec + cur_kv, x0, x1);
                acc_g[m] = dot_u4_bf16_fp32(wg0, x0, acc_g[m]);
                acc_g[m] = dot_u4_bf16_fp32(wg1, x1, acc_g[m]);
                acc_u[m] = dot_u4_bf16_fp32(wu0, x0, acc_u[m]);
                acc_u[m] = dot_u4_bf16_fp32(wu1, x1, acc_u[m]);
            }
        };
        if constexpr (kPdlWait) {
            uint4 wg0{0, 0, 0, 0}, wg1{0, 0, 0, 0};
            uint4 wu0{0, 0, 0, 0}, wu1{0, 0, 0, 0};
            const bool has_first = (kv + 1 < k_vec);
            if (has_first) {
                ld_na_ef_v8(wg_vec + kv, wg0, wg1);
                ld_na_ef_v8(wu_vec + kv, wu0, wu1);
            }
            cudaGridDependencySynchronize();
            if (has_first) {
                accum_chunk(wg0, wg1, wu0, wu1, kv);
                #pragma unroll 1
                for (kv += kStride; kv + 1 < k_vec; kv += kStride) {
                    ld_na_ef_v8(wg_vec + kv, wg0, wg1);
                    ld_na_ef_v8(wu_vec + kv, wu0, wu1);
                    accum_chunk(wg0, wg1, wu0, wu1, kv);
                }
            }
        } else {
            #pragma unroll 1
            for (; kv + 1 < k_vec; kv += kStride) {
                uint4 wg0, wg1, wu0, wu1;
                ld_na_ef_v8(wg_vec + kv, wg0, wg1);
                ld_na_ef_v8(wu_vec + kv, wu0, wu1);
                accum_chunk(wg0, wg1, wu0, wu1, kv);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float sg = warp_reduce_sum_gemv(acc_g[m]);
        const float su = warp_reduce_sum_gemv(acc_u[m]);
        if (lane == 0) {
            s_g[m][warp_id] = sg;
            s_u[m][warp_id] = su;
        }
    }
    if constexpr (kPdlTrigger && kMTile > 1) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float tg = s_g[m][0];
            float tu = s_u[m][0];
            #pragma unroll
            for (int kw = 1; kw < kWarpsPerRow; ++kw) {
                tg += s_g[m][kw];
                tu += s_u[m][kw];
            }
            y[static_cast<int64_t>(m) * n + row_n] =
                __float2bfloat16_rn(swiglu_bf16_from_accs(tg, tu));
        }
    }
}

// General strict-FP32 fallback fused BF16 Gate+Up + SwiGLU kernel (supports any M, N, K and alignment).
__global__ __launch_bounds__(128, 4)
void gemm_bf16_gate_up_swiglu_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_n = blockIdx.x * 4 + warp_id;
    const int row_m = blockIdx.y;
    if (row_n >= n || row_m >= m) {
        return;
    }

    const __nv_bfloat16* __restrict__ xm = x + static_cast<int64_t>(row_m) * k;
    const __nv_bfloat16* __restrict__ wg = w_gate + static_cast<int64_t>(row_n) * k;
    const __nv_bfloat16* __restrict__ wu = w_up + static_cast<int64_t>(row_n) * k;

    float ag = 0.0f;
    float au = 0.0f;
    for (int kk = lane; kk < k; kk += 32) {
        const float xv = __bfloat162float(xm[kk]);
        ag = fmaf(xv, __bfloat162float(wg[kk]), ag);
        au = fmaf(xv, __bfloat162float(wu[kk]), au);
    }
    ag = warp_reduce_sum_gemv(ag);
    au = warp_reduce_sum_gemv(au);
    if (lane == 0) {
        y[static_cast<int64_t>(row_m) * n + row_n] =
            __float2bfloat16_rn(swiglu_bf16_from_accs(ag, au));
    }
}

template <int kMTile, bool kPdlWait, bool kPdlTrigger>
void dispatch_gate_up_swiglu_gemv_v8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* w_up,
    __nv_bfloat16* y,
    int n,
    int k,
    cudaStream_t stream) {
    const int warps = (n < 1024 || (k >= 4096 && kMTile == 1)) ? 4 : 2;
    auto launch = [&](auto kernel, int block_x) {
        if constexpr (kPdlWait) {
            launch_pdl_kernel_ex(
                kernel, dim3(static_cast<unsigned int>(n)),
                dim3(static_cast<unsigned int>(block_x)), stream,
                x, w_gate, w_up, y, n, k);
        } else {
            kernel<<<n, block_x, 0, stream>>>(x, w_gate, w_up, y, n, k);
            Q4_CHECK_CUDA_LAUNCH();
        }
    };
    if (warps == 4) {
        launch(gemv_bf16_gate_up_swiglu_coop_v8_kernel<kMTile, 4, kPdlWait, kPdlTrigger>, 128);
    } else {
        launch(gemv_bf16_gate_up_swiglu_coop_v8_kernel<kMTile, 2, kPdlWait, kPdlTrigger>, 64);
    }
}

template <int kMTile>
void dispatch_gate_up_swiglu_gemv_v8_pdl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* w_up,
    __nv_bfloat16* y,
    int n,
    int k,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    if (pdl_wait && pdl_trigger) {
        dispatch_gate_up_swiglu_gemv_v8<kMTile, true, true>(x, w_gate, w_up, y, n, k, stream);
    } else if (pdl_wait) {
        dispatch_gate_up_swiglu_gemv_v8<kMTile, true, false>(x, w_gate, w_up, y, n, k, stream);
    } else if (pdl_trigger) {
        dispatch_gate_up_swiglu_gemv_v8<kMTile, false, true>(x, w_gate, w_up, y, n, k, stream);
    } else {
        dispatch_gate_up_swiglu_gemv_v8<kMTile, false, false>(x, w_gate, w_up, y, n, k, stream);
    }
}

} // namespace

void gemm_bf16_gate_up_swiglu(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* w_up,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    (void)num_sms;
    if (m < 0 || n < 0 || k < 0) {
        throw std::invalid_argument("gemm_bf16_gate_up_swiglu: negative matrix dimension");
    }
    if (m == 0 || n == 0) {
        return;
    }
    if (y == nullptr) {
        throw std::invalid_argument("gemm_bf16_gate_up_swiglu: null output pointer");
    }
    if (k == 0) {
        const size_t out_bytes =
            static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(__nv_bfloat16);
        Q4_CHECK(cudaMemsetAsync(y, 0, out_bytes, stream));
        return;
    }
    if (x == nullptr || w_gate == nullptr || w_up == nullptr) {
        throw std::invalid_argument("gemm_bf16_gate_up_swiglu: null input or weight pointer");
    }

    const bool aligned32 = ptr_aligned32(x) && ptr_aligned32(w_gate) && ptr_aligned32(w_up);
    if (m <= 3 && k >= 16 && (k & 15) == 0 && aligned32) {
        switch (m) {
            case 1:
                dispatch_gate_up_swiglu_gemv_v8_pdl<1>(
                    x, w_gate, w_up, y, n, k, stream, pdl_wait, pdl_trigger);
                return;
            case 2:
                dispatch_gate_up_swiglu_gemv_v8_pdl<2>(
                    x, w_gate, w_up, y, n, k, stream, pdl_wait, pdl_trigger);
                return;
            case 3:
                dispatch_gate_up_swiglu_gemv_v8_pdl<3>(
                    x, w_gate, w_up, y, n, k, stream, pdl_wait, pdl_trigger);
                return;
            default:
                break;
        }
    }

    if (m >= 4 && k >= 64 && (k & 63) == 0 && aligned32) {
        gemm_detail::dispatch_gate_up_swiglu_tc(
            x, w_gate, w_up, y, m, n, k, stream, pdl_wait, pdl_trigger);
        return;
    }

    const dim3 grid(static_cast<unsigned int>((n + 3) / 4), static_cast<unsigned int>(m));
    gemm_bf16_gate_up_swiglu_general_kernel<<<grid, 128, 0, stream>>>(
        x, w_gate, w_up, y, m, n, k);
    Q4_CHECK_CUDA_LAUNCH();
}


} // namespace q4::engine
