// Focused source file split from gemm.cu: Fused BF16 LM Head Greedy Argmax & Exact Top-K kernels.
// Compiled GPU instruction guarantees: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/gemm_detail.cuh"

#include <algorithm>
#include <stdexcept>

namespace q4::engine {
namespace {

using gemm_detail::accum_u4_2rows_fp32;
using gemm_detail::accum_u4_smem_2rows_fp32;
using gemm_detail::better_tok;
using gemm_detail::dot_u4_bf16_fp32;
using gemm_detail::ld_ca_f32;
using gemm_detail::ld_ca_s32;
using gemm_detail::ld_ca_uint4;
using gemm_detail::ld_ca_v8;
using gemm_detail::ld_cs_uint4;
using gemm_detail::ld_el_v8;
using gemm_detail::ld_en_efl2_128b_v8;
using gemm_detail::ld_na_ef_128b_v8;
using gemm_detail::ld_na_ef_v8;
using gemm_detail::mma4_m8_v8_bf16_f32;
using gemm_detail::mma4_v8_bf16_f32;
using gemm_detail::ptr_aligned16;
using gemm_detail::ptr_aligned32;
using gemm_detail::warp_reduce_argmax_gemv;
using gemm_detail::warp_reduce_sum_gemv;

// Fast SM120 Blackwell M=1..4 LM Head GEMV + Greedy Argmax (Step 1):
// Caches x[0..kMTile-1][0..k_vec-1] (up to K=2048) once in shared memory via coherent
// ld.global.ca loads, then streams read-once W[N, K] with 256-bit (32B) ld.global.L1::no_allocate
// .L2::evict_first.v8.b32 loads. Requires 32-byte aligned W, even k_vec, and k_vec <= 256.
template <int kMTile>
__global__ __launch_bounds__(256, 4) void lm_head_greedy_argmax_stage1_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int n,
    int k) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kMTile][kWarps];
    __shared__ int32_t s_id[kMTile][kWarps];
    __shared__ uint4 s_x[kMTile][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        for (int i = threadIdx.x; i < k_vec; i += blockDim.x) {
            s_x[m][i] = ld_ca_uint4(x_base + static_cast<int64_t>(m) * k_vec + i);
        }
    }
    __syncthreads();

    float best_val[kMTile];
    int32_t best_id[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        best_val[m] = -INFINITY;
        best_id[m] = n;
    }

    const int row_stride = gridDim.x * kWarps;
    for (int row = blockIdx.x * kWarps + warp_id; row < n; row += row_stride) {
        const uint4* __restrict__ w_vec = w_base + static_cast<int64_t>(row) * k_vec;
        float acc[kMTile];
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = 0.0f;
        }

        int kv = lane * 2;
        for (; kv + 65 < k_vec; kv += 128) {
            uint4 w0, w1, w2, w3;
            ld_na_ef_128b_v8(w_vec + kv, w0, w1);
            ld_na_ef_128b_v8(w_vec + kv + 64, w2, w3);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                acc[m] = dot_u4_bf16_fp32(w0, s_x[m][kv], acc[m]);
                acc[m] = dot_u4_bf16_fp32(w1, s_x[m][kv + 1], acc[m]);
                acc[m] = dot_u4_bf16_fp32(w2, s_x[m][kv + 64], acc[m]);
                acc[m] = dot_u4_bf16_fp32(w3, s_x[m][kv + 65], acc[m]);
            }
        }
        if (kv + 1 < k_vec) {
            uint4 w0, w1;
            ld_na_ef_128b_v8(w_vec + kv, w0, w1);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                acc[m] = dot_u4_bf16_fp32(w0, s_x[m][kv], acc[m]);
                acc[m] = dot_u4_bf16_fp32(w1, s_x[m][kv + 1], acc[m]);
            }
        }

        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = warp_reduce_sum_gemv(acc[m]);
            if (lane == 0) {
                // Round to BF16 before comparison so tie-breaking matches unfused GEMV + argmax.
                const float logit = __bfloat162float(__float2bfloat16_rn(acc[m]));
                if (better_tok(logit, row, best_val[m], best_id[m])) {
                    best_val[m] = logit;
                    best_id[m] = row;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            s_val[m][warp_id] = best_val[m];
            s_id[m][warp_id] = best_id[m];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float v = (lane < kWarps) ? s_val[m][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[m][lane] : n;
            warp_reduce_argmax_gemv(v, id);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(m) * gridDim.x + blockIdx.x;
                partial_vals[out_idx] = v;
                partial_ids[out_idx] = id;
            }
        }
    }
}

// Fast SM120 Blackwell M=4..6 LM Head GEMV + Greedy Argmax (Step 1, 2-row-per-warp 256-bit):
// Caches x[0..kMTile-1][0..k_vec-1] (up to K=2048) once in shared memory via coherent
// ld.global.ca loads, then streams read-once W[N, K] with 2 concurrent 256-bit reads
// loads across (row0, row1), halving shared-memory reads and BF16->FP32 x unpacks.
// Requires 32-byte aligned W, even k_vec, and k_vec <= 256.
template <int kMTile>
__global__ __launch_bounds__(256, (kMTile <= 4 ? 3 : 2)) void lm_head_greedy_argmax_stage1_v8_2row_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int n,
    int k) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kMTile][kWarps];
    __shared__ int32_t s_id[kMTile][kWarps];
    __shared__ uint4 s_x[kMTile][256];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        for (int i = threadIdx.x; i < k_vec; i += blockDim.x) {
            s_x[m][i] = ld_ca_uint4(x_base + static_cast<int64_t>(m) * k_vec + i);
        }
    }
    __syncthreads();

    float best_val[kMTile];
    int32_t best_id[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        best_val[m] = -INFINITY;
        best_id[m] = n;
    }

    const int pair_stride = gridDim.x * kWarps * 2;
    for (int row0 = (blockIdx.x * kWarps + warp_id) * 2; row0 < n; row0 += pair_stride) {
        const bool has_row1 = (row0 + 1 < n);
        const uint4* __restrict__ w0_vec = w_base + static_cast<int64_t>(row0) * k_vec;
        const uint4* __restrict__ w1_vec = has_row1 ? (w0_vec + k_vec) : w0_vec;
        float acc0[kMTile];
        float acc1[kMTile];
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        for (int kv = lane * 2; kv + 1 < k_vec; kv += 64) {
            uint4 wa0, wa1, wb0, wb1;
            ld_na_ef_128b_v8(w0_vec + kv, wa0, wa1);
            ld_na_ef_128b_v8(w1_vec + kv, wb0, wb1);
            accum_u4_smem_2rows_fp32(wa0, wb0, s_x, kv, acc0, acc1);
            accum_u4_smem_2rows_fp32(wa1, wb1, s_x, kv + 1, acc0, acc1);
        }

        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            const float s0 = warp_reduce_sum_gemv(acc0[m]);
            const float s1 = warp_reduce_sum_gemv(acc1[m]);
            if (lane == 0) {
                // Round to BF16 before comparison so tie-breaking matches unfused GEMV + argmax.
                const float l0 = __bfloat162float(__float2bfloat16_rn(s0));
                if (better_tok(l0, row0, best_val[m], best_id[m])) {
                    best_val[m] = l0;
                    best_id[m] = row0;
                }
                if (has_row1) {
                    const float l1 = __bfloat162float(__float2bfloat16_rn(s1));
                    if (better_tok(l1, row0 + 1, best_val[m], best_id[m])) {
                        best_val[m] = l1;
                        best_id[m] = row0 + 1;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            s_val[m][warp_id] = best_val[m];
            s_id[m][warp_id] = best_id[m];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float v = (lane < kWarps) ? s_val[m][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[m][lane] : n;
            warp_reduce_argmax_gemv(v, id);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(m) * gridDim.x + blockIdx.x;
                partial_vals[out_idx] = v;
                partial_ids[out_idx] = id;
            }
        }
    }
}

// Persistent fused M=1..16 LM Head GEMV + Greedy Argmax (Step 1, general fallback):
// Streams W[N, K] once with 128-bit ld.global.cs loads, computes all kMTile dot products
// in FP32, rounds each logit to BF16 in registers before comparison, and writes only
// kMTile (max_val, max_idx) pairs per block.
template <int kMTile>
__global__ __launch_bounds__(256, (kMTile <= 4 ? 4 : (kMTile <= 8 ? 3 : 2)))
void lm_head_greedy_argmax_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int n,
    int k) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kMTile][kWarps];
    __shared__ int32_t s_id[kMTile][kWarps];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    float best_val[kMTile];
    int32_t best_id[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        best_val[m] = -INFINITY;
        best_id[m] = n;
    }

    const int row_stride = gridDim.x * kWarps;
    for (int row = blockIdx.x * kWarps + warp_id; row < n; row += row_stride) {
        const uint4* __restrict__ w_vec = w_base + static_cast<int64_t>(row) * k_vec;
        float acc[kMTile];
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = 0.0f;
        }
        int kv = lane;
        if constexpr (kMTile <= 4) {
            for (; kv + 32 < k_vec; kv += 64) {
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
        for (; kv < k_vec; kv += 32) {
            const uint4 wv = ld_cs_uint4(w_vec + kv);
            #pragma unroll
            for (int m = 0; m < kMTile; ++m) {
                acc[m] = dot_u4_bf16_fp32(
                    wv, ld_ca_uint4(x_base + static_cast<int64_t>(m) * k_vec + kv), acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            acc[m] = warp_reduce_sum_gemv(acc[m]);
            if (lane == 0) {
                // Round to BF16 before comparison so tie-breaking matches unfused GEMV + argmax.
                const float logit = __bfloat162float(__float2bfloat16_rn(acc[m]));
                if (better_tok(logit, row, best_val[m], best_id[m])) {
                    best_val[m] = logit;
                    best_id[m] = row;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            s_val[m][warp_id] = best_val[m];
            s_id[m][warp_id] = best_id[m];
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float v = (lane < kWarps) ? s_val[m][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[m][lane] : n;
            warp_reduce_argmax_gemv(v, id);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(m) * gridDim.x + blockIdx.x;
                partial_vals[out_idx] = v;
                partial_ids[out_idx] = id;
            }
        }
    }
}

template <int kMTile, bool kPdl = false>
__global__ __launch_bounds__(256, 1) void lm_head_greedy_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_token_ids,
    int num_partials) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_id[kWarps];

    const int m = blockIdx.x;
    if (m >= kMTile) {
        if constexpr (kPdl) {
            cudaGridDependencySynchronize();
        }
        return;
    }
    const float* pvals = partial_vals + static_cast<size_t>(m) * num_partials;
    const int32_t* pids = partial_ids + static_cast<size_t>(m) * num_partials;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if constexpr (kPdl) {
        cudaGridDependencySynchronize();
    }
    float best_val = -INFINITY;
    int32_t best_id = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < num_partials; i += blockDim.x) {
        const float v = ld_ca_f32(pvals + i);
        const int32_t id = ld_ca_s32(pids + i);
        if (better_tok(v, id, best_val, best_id)) {
            best_val = v;
            best_id = id;
        }
    }
    warp_reduce_argmax_gemv(best_val, best_id);
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kWarps) ? s_val[lane] : -INFINITY;
        int32_t id = (lane < kWarps) ? s_id[lane] : 0x7FFFFFFF;
        warp_reduce_argmax_gemv(v, id);
        if (lane == 0) {
            out_token_ids[m] = id;
        }
    }
}

// Zero-shuffle SM120 BF16 Tensor Core fused LM Head Greedy Argmax (Step 1, M=1..16).
// Streams W[N, K] once with 256-bit streaming loads with 128B L2 prefetch (ld_na_ef_128b_v8) and strict
// IEEE FP32 mma.sync.m16n8k16 accumulation:
// - kMTile <= 8: uses mma4_m8_v8_bf16_f32 (eliminates dummy x1 regs) with 2xW prefetch
//   and 3 CTAs/SM (REG <= 80).
// - kMTile == 16: 2xW prefetched loop (2 blocks/SM -> exact 1.0 persistent wave at 188*2).
// Triggers SM120 programmatic launch completion after block partials are written so Step 2 overlaps launch latency.
template <int kMTile>
__global__ __launch_bounds__(256, (kMTile <= 8 ? 3 : 2)) void lm_head_greedy_argmax_tc_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m,
    int n,
    int k) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kMTile][kWarps];
    __shared__ int32_t s_id[kMTile][kWarps];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_vec = k >> 3;

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const bool valid_m0 = (g < m);
    const uint4* __restrict__ x0_row = valid_m0 ? (x_base + static_cast<int64_t>(g) * k_vec) : x_base;
    const bool valid_m1 = (kMTile == 16) && (g + 8 < m);
    const uint4* __restrict__ x1_row = valid_m1 ? (x_base + static_cast<int64_t>(g + 8) * k_vec) : x_base;

    float best0_v = -INFINITY;
    int32_t best0_id = n;
    float best1_v = -INFINITY;
    int32_t best1_id = n;

    const int tile_stride = gridDim.x * kWarps * 8;
    for (int n_base = (blockIdx.x * kWarps + warp_id) * 8; n_base < n; n_base += tile_stride) {
        const int r = n_base + g;
        const uint4* __restrict__ w_row =
            w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;
        float c0 = 0.0f;
        float c1 = 0.0f;
        float c2 = 0.0f;
        float c3 = 0.0f;

        int kv = t * 2;
        if constexpr (kMTile == 16) {
            #pragma unroll 1
            for (; kv + 9 < k_vec; kv += 16) {
                uint4 wa0, wb0, wa1, wb1;
                ld_na_ef_128b_v8(w_row + kv, wa0, wb0);
                ld_na_ef_128b_v8(w_row + kv + 8, wa1, wb1);

                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                if (valid_m1) ld_el_v8(x1_row + kv, x1a, x1b);
                mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa0, wb0);

                if (valid_m0) ld_el_v8(x0_row + kv + 8, x0a, x0b);
                if (valid_m1) ld_el_v8(x1_row + kv + 8, x1a, x1b);
                mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa1, wb1);
            }
            if (kv + 1 < k_vec) {
                uint4 wa, wb;
                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                ld_na_ef_128b_v8(w_row + kv, wa, wb);
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                if (valid_m1) ld_el_v8(x1_row + kv, x1a, x1b);
                mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb);
            }
        } else {
            #pragma unroll 1
            for (; kv + 9 < k_vec; kv += 16) {
                uint4 wa0, wb0, wa1, wb1;
                ld_na_ef_128b_v8(w_row + kv, wa0, wb0);
                ld_na_ef_128b_v8(w_row + kv + 8, wa1, wb1);

                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa0, wb0);

                if (valid_m0) ld_el_v8(x0_row + kv + 8, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa1, wb1);
            }
            if (kv + 1 < k_vec) {
                uint4 wa, wb;
                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                ld_na_ef_128b_v8(w_row + kv, wa, wb);
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            }
        }

        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        if (valid_m0) {
            if (col0 < n) {
                const float l0 = __bfloat162float(__float2bfloat16_rn(c0));
                if (better_tok(l0, col0, best0_v, best0_id)) {
                    best0_v = l0;
                    best0_id = col0;
                }
            }
            if (col1 < n) {
                const float l1 = __bfloat162float(__float2bfloat16_rn(c1));
                if (better_tok(l1, col1, best0_v, best0_id)) {
                    best0_v = l1;
                    best0_id = col1;
                }
            }
        }
        if constexpr (kMTile == 16) {
            if (valid_m1) {
                if (col0 < n) {
                    const float l2 = __bfloat162float(__float2bfloat16_rn(c2));
                    if (better_tok(l2, col0, best1_v, best1_id)) {
                        best1_v = l2;
                        best1_id = col0;
                    }
                }
                if (col1 < n) {
                    const float l3 = __bfloat162float(__float2bfloat16_rn(c3));
                    if (better_tok(l3, col1, best1_v, best1_id)) {
                        best1_v = l3;
                        best1_id = col1;
                    }
                }
            }
        }
    }

    // Reduce across the 4 lanes t = 0..3 within each group g.
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, best0_v, off);
        const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, best0_id, off);
        if (better_tok(ov0, oi0, best0_v, best0_id)) {
            best0_v = ov0;
            best0_id = oi0;
        }
        if constexpr (kMTile == 16) {
            const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, best1_v, off);
            const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, best1_id, off);
            if (better_tok(ov1, oi1, best1_v, best1_id)) {
                best1_v = ov1;
                best1_id = oi1;
            }
        }
    }
    if (t == 0) {
        if (g < kMTile) {
            s_val[g][warp_id] = best0_v;
            s_id[g][warp_id] = best0_id;
        }
        if constexpr (kMTile == 16) {
            s_val[g + 8][warp_id] = best1_v;
            s_id[g + 8][warp_id] = best1_id;
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int rm = 0; rm < m; ++rm) {
            float v = (lane < kWarps) ? s_val[rm][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[rm][lane] : n;
            warp_reduce_argmax_gemv(v, id);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(rm) * gridDim.x + blockIdx.x;
                partial_vals[out_idx] = v;
                partial_ids[out_idx] = id;
            }
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// Single-pass zero-shuffle SM120 BF16 Tensor Core fused LM Head Greedy Argmax for M = 17..64.
// kMChunks = 2 covers M = 17..32; kMChunks = 4 covers M = 33..64.
// Reads each 128B chunk of W[N, K] ONCE via ld_na_ef_128b_v8 and reuses it across all kMChunks
// 16-row M-chunks -> ZERO [M, 248320] logits DRAM at B=32/64! Strict IEEE FP32 mma4_v8_bf16_f32.
template <int kMChunks>
__global__ __launch_bounds__(256, 2) void lm_head_greedy_argmax_tc_wide_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m,
    int n,
    int k) {
    constexpr int kWarps = 8;
    constexpr int kMaxRows = kMChunks * 16;
    __shared__ float s_val[kMaxRows][kWarps];
    __shared__ int32_t s_id[kMaxRows][kWarps];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_vec = k >> 3;
    const int64_t stride8 = static_cast<int64_t>(8) * k_vec;

    const uint4* __restrict__ x_base_g =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(g) * k_vec;
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    float best0_v[kMChunks];
    int32_t best0_id[kMChunks];
    float best1_v[kMChunks];
    int32_t best1_id[kMChunks];
    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        best0_v[mc] = -INFINITY;
        best0_id[mc] = n;
        best1_v[mc] = -INFINITY;
        best1_id[mc] = n;
    }

    const int tile_stride = gridDim.x * kWarps * 8;
    for (int n_base = (blockIdx.x * kWarps + warp_id) * 8; n_base < n; n_base += tile_stride) {
        const int r = n_base + g;
        const uint4* __restrict__ w_row =
            w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;

        float c[kMChunks][4];
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            c[mc][0] = 0.0f;
            c[mc][1] = 0.0f;
            c[mc][2] = 0.0f;
            c[mc][3] = 0.0f;
        }

        int kv = t * 2;
        if constexpr (kMChunks == 2) {
            #pragma unroll 1
            for (; kv + 9 < k_vec; kv += 16) {
                uint4 wa0, wb0, wa1, wb1;
                ld_na_ef_128b_v8(w_row + kv, wa0, wb0);
                ld_na_ef_128b_v8(w_row + kv + 8, wa1, wb1);

                const uint4* x_cur0 = x_base_g + kv;
                const uint4* x_cur1 = x_cur0 + 8;
                #pragma unroll
                for (int mc = 0; mc < kMChunks; ++mc) {
                    uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
                    uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
                    if (mc * 16 + g < m) ld_el_v8(x_cur0, x0a, x0b);
                    if (mc * 16 + g + 8 < m) ld_el_v8(x_cur0 + stride8, x1a, x1b);
                    mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                     x0a, x0b, x1a, x1b, wa0, wb0);
                    if (mc * 16 + g < m) ld_el_v8(x_cur1, x0a, x0b);
                    if (mc * 16 + g + 8 < m) ld_el_v8(x_cur1 + stride8, x1a, x1b);
                    mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                     x0a, x0b, x1a, x1b, wa1, wb1);
                    x_cur0 += 2 * stride8;
                    x_cur1 += 2 * stride8;
                }
            }
            if (kv + 1 < k_vec) {
                uint4 wa, wb;
                ld_na_ef_128b_v8(w_row + kv, wa, wb);
                const uint4* x_cur = x_base_g + kv;
                #pragma unroll
                for (int mc = 0; mc < kMChunks; ++mc) {
                    uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
                    uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
                    if (mc * 16 + g < m) ld_el_v8(x_cur, x0a, x0b);
                    x_cur += stride8;
                    if (mc * 16 + g + 8 < m) ld_el_v8(x_cur, x1a, x1b);
                    x_cur += stride8;
                    mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                     x0a, x0b, x1a, x1b, wa, wb);
                }
            }
        } else {
            #pragma unroll 1
            for (; kv + 1 < k_vec; kv += 8) {
                uint4 wa, wb;
                ld_na_ef_128b_v8(w_row + kv, wa, wb);

                const uint4* x_cur = x_base_g + kv;
                #pragma unroll
                for (int mc = 0; mc < kMChunks; ++mc) {
                    uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
                    uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
                    if (mc * 16 + g < m) {
                        ld_el_v8(x_cur, x0a, x0b);
                    }
                    x_cur += stride8;
                    if (mc * 16 + g + 8 < m) {
                        ld_el_v8(x_cur, x1a, x1b);
                    }
                    x_cur += stride8;
                    mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                     x0a, x0b, x1a, x1b, wa, wb);
                }
            }
        }

        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            if (mc * 16 + g < m) {
                if (col0 < n) {
                    const float l0 = __bfloat162float(__float2bfloat16_rn(c[mc][0]));
                    if (better_tok(l0, col0, best0_v[mc], best0_id[mc])) {
                        best0_v[mc] = l0;
                        best0_id[mc] = col0;
                    }
                }
                if (col1 < n) {
                    const float l1 = __bfloat162float(__float2bfloat16_rn(c[mc][1]));
                    if (better_tok(l1, col1, best0_v[mc], best0_id[mc])) {
                        best0_v[mc] = l1;
                        best0_id[mc] = col1;
                    }
                }
            }
            if (mc * 16 + g + 8 < m) {
                if (col0 < n) {
                    const float l2 = __bfloat162float(__float2bfloat16_rn(c[mc][2]));
                    if (better_tok(l2, col0, best1_v[mc], best1_id[mc])) {
                        best1_v[mc] = l2;
                        best1_id[mc] = col0;
                    }
                }
                if (col1 < n) {
                    const float l3 = __bfloat162float(__float2bfloat16_rn(c[mc][3]));
                    if (better_tok(l3, col1, best1_v[mc], best1_id[mc])) {
                        best1_v[mc] = l3;
                        best1_id[mc] = col1;
                    }
                }
            }
        }
    }

    // Reduce across the 4 lanes t = 0..3 within each group g.
    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, best0_v[mc], off);
            const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, best0_id[mc], off);
            if (better_tok(ov0, oi0, best0_v[mc], best0_id[mc])) {
                best0_v[mc] = ov0;
                best0_id[mc] = oi0;
            }
            const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, best1_v[mc], off);
            const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, best1_id[mc], off);
            if (better_tok(ov1, oi1, best1_v[mc], best1_id[mc])) {
                best1_v[mc] = ov1;
                best1_id[mc] = oi1;
            }
        }
        if (t == 0) {
            s_val[mc * 16 + g][warp_id] = best0_v[mc];
            s_id[mc * 16 + g][warp_id] = best0_id[mc];
            s_val[mc * 16 + g + 8][warp_id] = best1_v[mc];
            s_id[mc * 16 + g + 8][warp_id] = best1_id[mc];
        }
    }
    __syncthreads();

    // All 8 warps cooperatively reduce their assigned rows and write block partials.
    for (int rm = warp_id; rm < m; rm += kWarps) {
        float v = (lane < kWarps) ? s_val[rm][lane] : -INFINITY;
        int32_t id = (lane < kWarps) ? s_id[rm][lane] : n;
        warp_reduce_argmax_gemv(v, id);
        if (lane == 0) {
            const size_t out_idx = static_cast<size_t>(rm) * gridDim.x + blockIdx.x;
            partial_vals[out_idx] = v;
            partial_ids[out_idx] = id;
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// Single-pass 2-M-warp x 4-N-warp SM120 BF16 TC fused LM Head Greedy Argmax for M = 33..64.
// Cuts per-warp M-chunks from 4 -> 2 (REG <= 80 -> 3 CTAs/SM instead of REG:128 1 CTA/SM) while
// sharing streaming W in L1 across the 2 cooperating M-warps (ld_en_efl2_128b_v8).
__global__ __launch_bounds__(256, 3) void lm_head_greedy_argmax_tc_wide2wm_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m,
    int n,
    int k) {
    constexpr int kWarpsM = 2;
    constexpr int kWarpsN = 4;
    constexpr int kMChunks = 2;
    __shared__ float s_val[64][kWarpsN];
    __shared__ int32_t s_id[64][kWarpsN];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = warp_id & 3;
    const int wm = warp_id >> 2;
    const int m_off = wm * 32;
    const int k_vec = k >> 3;
    const int64_t stride8 = static_cast<int64_t>(8) * k_vec;

    const uint4* __restrict__ x_base_g =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(m_off + g) * k_vec;
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    float best0_v[kMChunks] = {-INFINITY, -INFINITY};
    int32_t best0_id[kMChunks] = {n, n};
    float best1_v[kMChunks] = {-INFINITY, -INFINITY};
    int32_t best1_id[kMChunks] = {n, n};

    const int tile_stride = gridDim.x * kWarpsN * 8;
    for (int n_base = (blockIdx.x * kWarpsN + wn) * 8; n_base < n; n_base += tile_stride) {
        const int r = n_base + g;
        const uint4* __restrict__ w_row =
            w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;

        float c[kMChunks][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll 1
        for (int kv = t * 2; kv + 1 < k_vec; kv += 8) {
            uint4 wa, wb;
            ld_en_efl2_128b_v8(w_row + kv, wa, wb);
            const uint4* x_cur = x_base_g + kv;
            #pragma unroll
            for (int mc = 0; mc < kMChunks; ++mc) {
                uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
                uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
                if (m_off + mc * 16 + g < m) {
                    ld_el_v8(x_cur, x0a, x0b);
                }
                x_cur += stride8;
                if (m_off + mc * 16 + g + 8 < m) {
                    ld_el_v8(x_cur, x1a, x1b);
                }
                x_cur += stride8;
                mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                 x0a, x0b, x1a, x1b, wa, wb);
            }
        }

        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            if (m_off + mc * 16 + g < m) {
                if (col0 < n) {
                    const float l0 = __bfloat162float(__float2bfloat16_rn(c[mc][0]));
                    if (better_tok(l0, col0, best0_v[mc], best0_id[mc])) {
                        best0_v[mc] = l0;
                        best0_id[mc] = col0;
                    }
                }
                if (col1 < n) {
                    const float l1 = __bfloat162float(__float2bfloat16_rn(c[mc][1]));
                    if (better_tok(l1, col1, best0_v[mc], best0_id[mc])) {
                        best0_v[mc] = l1;
                        best0_id[mc] = col1;
                    }
                }
            }
            if (m_off + mc * 16 + g + 8 < m) {
                if (col0 < n) {
                    const float l2 = __bfloat162float(__float2bfloat16_rn(c[mc][2]));
                    if (better_tok(l2, col0, best1_v[mc], best1_id[mc])) {
                        best1_v[mc] = l2;
                        best1_id[mc] = col0;
                    }
                }
                if (col1 < n) {
                    const float l3 = __bfloat162float(__float2bfloat16_rn(c[mc][3]));
                    if (better_tok(l3, col1, best1_v[mc], best1_id[mc])) {
                        best1_v[mc] = l3;
                        best1_id[mc] = col1;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, best0_v[mc], off);
            const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, best0_id[mc], off);
            if (better_tok(ov0, oi0, best0_v[mc], best0_id[mc])) {
                best0_v[mc] = ov0;
                best0_id[mc] = oi0;
            }
            const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, best1_v[mc], off);
            const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, best1_id[mc], off);
            if (better_tok(ov1, oi1, best1_v[mc], best1_id[mc])) {
                best1_v[mc] = ov1;
                best1_id[mc] = oi1;
            }
        }
        if (t == 0) {
            s_val[m_off + mc * 16 + g][wn] = best0_v[mc];
            s_id[m_off + mc * 16 + g][wn] = best0_id[mc];
            s_val[m_off + mc * 16 + g + 8][wn] = best1_v[mc];
            s_id[m_off + mc * 16 + g + 8][wn] = best1_id[mc];
        }
    }
    __syncthreads();

    for (int rm = warp_id; rm < m; rm += kWarpsM * kWarpsN) {
        float v = (lane < kWarpsN) ? s_val[rm][lane] : -INFINITY;
        int32_t id = (lane < kWarpsN) ? s_id[rm][lane] : n;
        warp_reduce_argmax_gemv(v, id);
        if (lane == 0) {
            const size_t out_idx = static_cast<size_t>(rm) * gridDim.x + blockIdx.x;
            partial_vals[out_idx] = v;
            partial_ids[out_idx] = id;
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// General 128-bit v4 fallback for M = 17..64 (any K % 8 == 0, 16B-aligned X & W).
__global__ __launch_bounds__(256, 2) void lm_head_greedy_argmax_stage1_dyn_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m,
    int n,
    int k) {
    constexpr int kWarps = 8;
    __shared__ float s_val[8][kWarps];
    __shared__ int32_t s_id[8][kWarps];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const int stride = gridDim.x * kWarps;

    for (int m_base = 0; m_base < m; m_base += 8) {
        const int m_rem = min(8, m - m_base);
        float best_val[8];
        int32_t best_id[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            best_val[r] = -INFINITY;
            best_id[r] = n;
        }
        for (int row_n = blockIdx.x * kWarps + warp_id; row_n < n; row_n += stride) {
            const uint4* __restrict__ w_vec = w_base + static_cast<int64_t>(row_n) * k_vec;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int kv = lane; kv < k_vec; kv += 32) {
                const uint4 wv = ld_cs_uint4(w_vec + kv);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < m_rem) {
                        const uint4 xv = ld_ca_uint4(
                            x_base + static_cast<int64_t>(m_base + r) * k_vec + kv);
                        acc[r] = dot_u4_bf16_fp32(wv, xv, acc[r]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r < m_rem) {
                    const float sum = warp_reduce_sum_gemv(acc[r]);
                    if (lane == 0) {
                        const float logit = __bfloat162float(__float2bfloat16_rn(sum));
                        if (better_tok(logit, row_n, best_val[r], best_id[r])) {
                            best_val[r] = logit;
                            best_id[r] = row_n;
                        }
                    }
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_val[r][warp_id] = best_val[r];
                s_id[r][warp_id] = best_id[r];
            }
        }
        __syncthreads();
        if (warp_id < m_rem) {
            float v = (lane < kWarps) ? s_val[warp_id][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[warp_id][lane] : n;
            warp_reduce_argmax_gemv(v, id);
            if (lane == 0) {
                const size_t out_idx =
                    static_cast<size_t>(m_base + warp_id) * gridDim.x + blockIdx.x;
                partial_vals[out_idx] = v;
                partial_ids[out_idx] = id;
            }
        }
        __syncthreads();
    }
}

// Runtime-M stage2 argmax reduction (avoids instantiating 64 templates for M=17..64) with optional PDL.
template <bool kPdl = false>
__global__ __launch_bounds__(256, 2) void lm_head_greedy_argmax_stage2_dyn_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_token_ids,
    int m,
    int num_partials) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_id[kWarps];

    const int rm = blockIdx.x;
    if (rm >= m) {
        if constexpr (kPdl) {
            cudaGridDependencySynchronize();
        }
        return;
    }
    const float* pvals = partial_vals + static_cast<size_t>(rm) * num_partials;
    const int32_t* pids = partial_ids + static_cast<size_t>(rm) * num_partials;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if constexpr (kPdl) {
        cudaGridDependencySynchronize();
    }
    float best_val = -INFINITY;
    int32_t best_id = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < num_partials; i += blockDim.x) {
        const float v = ld_ca_f32(pvals + i);
        const int32_t id = ld_ca_s32(pids + i);
        if (better_tok(v, id, best_val, best_id)) {
            best_val = v;
            best_id = id;
        }
    }
    warp_reduce_argmax_gemv(best_val, best_id);
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kWarps) ? s_val[lane] : -INFINITY;
        int32_t id = (lane < kWarps) ? s_id[lane] : 0x7FFFFFFF;
        warp_reduce_argmax_gemv(v, id);
        if (lane == 0) {
            out_token_ids[rm] = id;
        }
    }
}

// ============================================================================
// Fused Batched LM Head BF16 Projection + Exact Top-K (1 <= M <= 16, 1 <= top_k <= 64)
// ZERO [M, N] logits DRAM write/read; strict FP32 accum; exact descending lower-ID order.
// ============================================================================

__device__ __forceinline__ void bitonic_cmp_swap_tok(
    float* __restrict__ vals, int32_t* __restrict__ ids, int i, int j, bool want_desc) {
    const float vi = vals[i];
    const float vj = vals[j];
    const int32_t ii = ids[i];
    const int32_t ij = ids[j];
    const bool i_better = better_tok(vi, ii, vj, ij);
    if (want_desc ? !i_better : i_better) {
        vals[i] = vj;
        ids[i] = ij;
        vals[j] = vi;
        ids[j] = ii;
    }
}

// One warp (32 lanes) merges vals[0..63] (already sorted descending) with vals[64..127]
// (64 unsorted new candidates) so vals[0..63] holds the exact sorted descending top-64.
// Uses pure power-of-2 bit shifts (ZERO integer division, LOCAL:0 STACK:0).
__device__ __forceinline__ void warp_merge_top64_from_128(
    float* __restrict__ vals, int32_t* __restrict__ ids, int lane) {
    // 1. Sort vals[64..127] into ascending order (bitonic sort, 1 pair/lane per step).
    for (int log_half = 0; log_half < 6; ++log_half) {
        const int half = 1 << log_half;
        const int size = half << 1;
        const int block = lane >> log_half;
        const int pos = lane & (half - 1);
        const int idx0 = 64 + (block << (log_half + 1)) + pos;
        const bool desc = ((block & 1) != 0) && (log_half < 5);
        bitonic_cmp_swap_tok(vals, ids, idx0, idx0 + half, desc);
        __syncwarp();
        for (int ls = log_half - 1; ls >= 0; --ls) {
            const int stride = 1 << ls;
            const int b2 = lane >> ls;
            const int p2 = lane & (stride - 1);
            const int rel = (b2 << (ls + 1)) + p2;
            const bool d2 = ((rel & size) != 0) && (log_half < 5);
            bitonic_cmp_swap_tok(vals, ids, 64 + rel, 64 + rel + stride, d2);
            __syncwarp();
        }
    }
    // 2. [0..63] descending + [64..127] ascending -> 128-element bitonic merge into [0..63].
    bitonic_cmp_swap_tok(vals, ids, lane, lane + 64, true);
    bitonic_cmp_swap_tok(vals, ids, lane + 32, lane + 96, true);
    __syncwarp();
    for (int ls = 5; ls >= 0; --ls) {
        const int stride = 1 << ls;
        const int b = lane >> ls;
        const int p = lane & (stride - 1);
        const int i0 = (b << (ls + 1)) + p;
        bitonic_cmp_swap_tok(vals, ids, i0, i0 + stride, true);
        __syncwarp();
    }
}

// Step 1 (SM120 BF16 Tensor Core fast path: K % 64 == 0, 32B aligned X & W).
// Streams W[N, K] once via ld_na_ef_128b_v8 (128B L2 prefetch on 1.017 GB weights).
// kMTile == 8 uses lean 1xW #pragma unroll 1 + mma4_m8_v8_bf16_f32 (REG <= 80 -> 3 CTAs/SM,
// leaving headroom for immediate PDL co-scheduling of stage2!).
// Emits cudaTriggerProgrammaticLaunchCompletion() after writing block partials.
template <int kMTile>
__global__ __launch_bounds__(256, (kMTile <= 8 ? 3 : 2)) void lm_head_topk_tc_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,   // [m, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids,  // [m, gridDim.x, top_k]
    int m,
    int n,
    int k,
    int top_k) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kMTile][128];
    __shared__ int32_t s_id[kMTile][128];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_vec = k >> 3;

    for (int rm = 0; rm < m; ++rm) {
        if (threadIdx.x < 64) {
            s_val[rm][threadIdx.x] = -INFINITY;
            s_id[rm][threadIdx.x] = n;
        }
    }
    __syncthreads();

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const bool valid_m0 = (g < m);
    const uint4* __restrict__ x0_row = valid_m0 ? (x_base + static_cast<int64_t>(g) * k_vec) : x_base;
    const bool valid_m1 = (kMTile == 16) && (g + 8 < m);
    const uint4* __restrict__ x1_row = valid_m1 ? (x_base + static_cast<int64_t>(g + 8) * k_vec) : x_base;

    const int blk_stride = gridDim.x * 64;
    for (int blk_n = blockIdx.x * 64; blk_n < n; blk_n += blk_stride) {
        const int n_base = blk_n + warp_id * 8;
        float c0 = 0.0f;
        float c1 = 0.0f;
        float c2 = 0.0f;
        float c3 = 0.0f;
        if (n_base < n) {
            const int r = n_base + g;
            const uint4* __restrict__ w_row =
                w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;
            int kv = t * 2;
            if constexpr (kMTile == 16) {
                #pragma unroll 1
                for (; kv + 9 < k_vec; kv += 16) {
                    uint4 wa0, wb0, wa1, wb1;
                    ld_na_ef_128b_v8(w_row + kv, wa0, wb0);
                    ld_na_ef_128b_v8(w_row + kv + 8, wa1, wb1);

                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                    if (valid_m1) ld_el_v8(x1_row + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa0, wb0);

                    if (valid_m0) ld_el_v8(x0_row + kv + 8, x0a, x0b);
                    if (valid_m1) ld_el_v8(x1_row + kv + 8, x1a, x1b);
                    mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa1, wb1);
                }
                if (kv + 1 < k_vec) {
                    uint4 wa, wb;
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    ld_na_ef_128b_v8(w_row + kv, wa, wb);
                    if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                    if (valid_m1) ld_el_v8(x1_row + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb);
                }
            } else {
                // 2xW prefetched loop with mma4_m8_v8_bf16_f32 (eliminates dummy x1 regs):
                // doubles in-flight GDDR7 MLP on 1.017 GB streaming LM-head weights while
                // keeping REG <= 80 (3 CTAs/SM -> leaves full 3rd CTA slot for PDL stage2!).
                #pragma unroll 1
                for (; kv + 9 < k_vec; kv += 16) {
                    uint4 wa0, wb0, wa1, wb1;
                    ld_na_ef_128b_v8(w_row + kv, wa0, wb0);
                    ld_na_ef_128b_v8(w_row + kv + 8, wa1, wb1);

                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                    if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                    mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa0, wb0);

                    if (valid_m0) ld_el_v8(x0_row + kv + 8, x0a, x0b);
                    mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa1, wb1);
                }
                if (kv + 1 < k_vec) {
                    uint4 wa, wb;
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                    ld_na_ef_128b_v8(w_row + kv, wa, wb);
                    if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                    mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
                }
            }
        }

        const int local_col0 = warp_id * 8 + 2 * t;
        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        if (valid_m0) {
            s_val[g][64 + local_col0] =
                (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c0)) : -INFINITY;
            s_id[g][64 + local_col0] = (col0 < n) ? col0 : n;
            s_val[g][64 + local_col0 + 1] =
                (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c1)) : -INFINITY;
            s_id[g][64 + local_col0 + 1] = (col1 < n) ? col1 : n;
        }
        if constexpr (kMTile == 16) {
            if (valid_m1) {
                s_val[g + 8][64 + local_col0] =
                    (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c2)) : -INFINITY;
                s_id[g + 8][64 + local_col0] = (col0 < n) ? col0 : n;
                s_val[g + 8][64 + local_col0 + 1] =
                    (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c3)) : -INFINITY;
                s_id[g + 8][64 + local_col0 + 1] = (col1 < n) ? col1 : n;
            }
        }
        __syncthreads();

        for (int rm = warp_id; rm < m; rm += kWarps) {
            const float kth_val = s_val[rm][top_k - 1];
            const int32_t kth_id = s_id[rm][top_k - 1];
            const bool b0 = better_tok(s_val[rm][64 + lane], s_id[rm][64 + lane], kth_val, kth_id);
            const bool b1 = better_tok(s_val[rm][96 + lane], s_id[rm][96 + lane], kth_val, kth_id);
            if (__any_sync(0xFFFFFFFFu, b0 || b1)) {
                warp_merge_top64_from_128(s_val[rm], s_id[rm], lane);
            }
        }
        __syncthreads();
    }

    for (int rm = 0; rm < m; ++rm) {
        if (threadIdx.x < top_k) {
            const size_t out_idx =
                (static_cast<size_t>(rm) * gridDim.x + blockIdx.x) * top_k + threadIdx.x;
            partial_vals[out_idx] = s_val[rm][threadIdx.x];
            partial_ids[out_idx] = s_id[rm][threadIdx.x];
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// One CTA visits whole 64-token tiles in increasing ID order. At most 512 tiles:
// store the reversed 15-bit local ordinal below the monotone BF16 rank. Give
// +/-0 equal ranks and store the sign below the ordinal for exact recovery.
__device__ __forceinline__ unsigned lm_wide_key(float acc, unsigned ordinal) {
    const unsigned bits = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
    const unsigned rank = (bits & 0x8000u) ? 0x10000u - bits : 0x8000u + bits;
    return (rank << 16) | ((0x7fffu - ordinal) << 1) | (bits >> 15);
}

__device__ __forceinline__ unsigned lm_wide_merge32(
    unsigned best, unsigned a, unsigned b, int lane) {
    // Sort a ascending and b descending, then select the larger half.
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        #pragma unroll
        for (int stride = size >> 1; stride; stride >>= 1) {
            const unsigned ax = __shfl_xor_sync(0xffffffffu, a, stride);
            const unsigned bx = __shfl_xor_sync(0xffffffffu, b, stride);
            const bool hi = ((lane & size) != 0) != ((lane & stride) != 0);
            a = hi ? max(a, ax) : min(a, ax);
            b = hi ? min(b, bx) : max(b, bx);
        }
    }
    unsigned v = max(a, b);
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        const unsigned x = __shfl_xor_sync(0xffffffffu, v, stride);
        v = (lane & stride) ? max(v, x) : min(v, x);
    }
    // The 32 winners ascend opposite the prior descending list.
    best = max(best, v);
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
        const unsigned x = __shfl_xor_sync(0xffffffffu, best, stride);
        best = (lane & stride) ? min(best, x) : max(best, x);
    }
    return best;
}

// Single-pass SM120 BF16 Tensor Core fused LM Head Top-K (Stage 1, M = 17..32).
// Streams W[N, K] ONCE via 2xW prefetched ld_na_ef_128b_v8 and reuses each 128B W chunk across
// both 16-row M-chunks (kMChunks = 2 -> M <= 32). Strict IEEE FP32 mma4_v8_bf16_f32 (NO TF32),
// with a 12 KiB packed Top32 workspace or 32 KiB general Top64 workspace.
template <int kPackedRows>
__global__ __launch_bounds__(256, 2) void lm_head_topk_tc_stage1_wide_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,   // [m, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids,  // [m, gridDim.x, top_k]
    int m,
    int n,
    int k,
    int top_k) {
    static_assert(kPackedRows == 0 || kPackedRows == 24 || kPackedRows == 32);
    constexpr bool kPacked = kPackedRows != 0;
    constexpr int kWarps = 8;
    constexpr int kMChunks = 2;
    __shared__ unsigned keys[32][96];
    __shared__ float s_val[32][128];
    __shared__ int32_t s_id[32][128];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_vec = k >> 3;
    const int64_t stride8 = static_cast<int64_t>(8) * k_vec;

    for (int rm = warp_id; rm < m; rm += kWarps) {
        if constexpr (kPacked) {
            keys[rm][lane] = 0;
            continue;
        }
        s_val[rm][lane] = -INFINITY;
        s_id[rm][lane] = n;
        s_val[rm][lane + 32] = -INFINITY;
        s_id[rm][lane + 32] = n;
    }
    __syncthreads();

    const uint4* __restrict__ x_base_g =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(g) * k_vec;
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    const int blk_stride = gridDim.x * 64;
    unsigned ordinal = 0;
    for (int blk_n = blockIdx.x * 64; blk_n < n; blk_n += blk_stride, ordinal += 64) {
        const int n_base = blk_n + warp_id * 8;
        float c[kMChunks][4];
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            c[mc][0] = 0.0f;
            c[mc][1] = 0.0f;
            c[mc][2] = 0.0f;
            c[mc][3] = 0.0f;
        }

        if constexpr (kPacked) {
            // N and K are multiples of 64, and all 16 leading rows exist.
            // Clamp the last partial group of eight rows. Only valid outputs
            // are emitted and the MMA order of every valid row is unchanged.
            const uint4* const x0 = reinterpret_cast<const uint4*>(x);
            const uint4* const x_lo = x0 + static_cast<int64_t>(g) * k_vec;
            const uint4* const x_hi = x0 + static_cast<int64_t>(min(16 + g, m - 1)) * k_vec;
            const uint4* const w_row = w_base + static_cast<int64_t>(n_base + g) * k_vec;
            int kv = 2 * t;
            #pragma unroll 1
            for (; kv + 9 < k_vec; kv += 16) {
                uint4 wa[2], wb[2];
                ld_na_ef_128b_v8(w_row + kv, wa[0], wb[0]);
                ld_na_ef_128b_v8(w_row + kv + 8, wa[1], wb[1]);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int p = kv + 8 * h;
                    uint4 a, b, d, e;
                    ld_el_v8(x_lo + p, a, b);
                    ld_el_v8(x_lo + stride8 + p, d, e);
                    mma4_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3],
                                     a, b, d, e, wa[h], wb[h]);
                    ld_el_v8(x_hi + p, a, b);
                    if constexpr (kPackedRows == 24) {
                        mma4_m8_v8_bf16_f32(c[1][0], c[1][1], c[1][2], c[1][3],
                                            a, b, wa[h], wb[h]);
                    } else {
                        const uint4* const tail =
                            x0 + static_cast<int64_t>(min(24 + g, m - 1)) * k_vec;
                        ld_el_v8(tail + p, d, e);
                        mma4_v8_bf16_f32(c[1][0], c[1][1], c[1][2], c[1][3],
                                         a, b, d, e, wa[h], wb[h]);
                    }
                }
            }
            if (kv + 1 < k_vec) {
                uint4 wa, wb, a, b, d, e;
                ld_na_ef_128b_v8(w_row + kv, wa, wb);
                ld_el_v8(x_lo + kv, a, b);
                ld_el_v8(x_lo + stride8 + kv, d, e);
                mma4_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3],
                                 a, b, d, e, wa, wb);
                ld_el_v8(x_hi + kv, a, b);
                if constexpr (kPackedRows == 24) {
                    mma4_m8_v8_bf16_f32(c[1][0], c[1][1], c[1][2], c[1][3],
                                        a, b, wa, wb);
                } else {
                    const uint4* const tail =
                        x0 + static_cast<int64_t>(min(24 + g, m - 1)) * k_vec;
                    ld_el_v8(tail + kv, d, e);
                    mma4_v8_bf16_f32(c[1][0], c[1][1], c[1][2], c[1][3],
                                     a, b, d, e, wa, wb);
                }
            }
        } else if (n_base < n) {
            const int r = n_base + g;
            const uint4* __restrict__ w_row =
                w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;
            int kv = t * 2;
            #pragma unroll 1
            for (; kv + 9 < k_vec; kv += 16) {
                uint4 wa0, wb0, wa1, wb1;
                ld_na_ef_128b_v8(w_row + kv, wa0, wb0);
                ld_na_ef_128b_v8(w_row + kv + 8, wa1, wb1);

                const uint4* x_cur0 = x_base_g + kv;
                const uint4* x_cur1 = x_cur0 + 8;
                #pragma unroll
                for (int mc = 0; mc < kMChunks; ++mc) {
                    uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
                    uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
                    if (mc * 16 + g < m) ld_el_v8(x_cur0, x0a, x0b);
                    if (mc * 16 + g + 8 < m) ld_el_v8(x_cur0 + stride8, x1a, x1b);
                    mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                     x0a, x0b, x1a, x1b, wa0, wb0);
                    if (mc * 16 + g < m) ld_el_v8(x_cur1, x0a, x0b);
                    if (mc * 16 + g + 8 < m) ld_el_v8(x_cur1 + stride8, x1a, x1b);
                    mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                     x0a, x0b, x1a, x1b, wa1, wb1);
                    x_cur0 += 2 * stride8;
                    x_cur1 += 2 * stride8;
                }
            }
            if (kv + 1 < k_vec) {
                uint4 wa, wb;
                ld_na_ef_128b_v8(w_row + kv, wa, wb);
                const uint4* x_cur = x_base_g + kv;
                #pragma unroll
                for (int mc = 0; mc < kMChunks; ++mc) {
                    uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
                    uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
                    if (mc * 16 + g < m) ld_el_v8(x_cur, x0a, x0b);
                    x_cur += stride8;
                    if (mc * 16 + g + 8 < m) ld_el_v8(x_cur, x1a, x1b);
                    x_cur += stride8;
                    mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                     x0a, x0b, x1a, x1b, wa, wb);
                }
            }
        }

        const int local_col0 = warp_id * 8 + 2 * t;
        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            const int rm0 = mc * 16 + g;
            const int rm1 = rm0 + 8;
            if constexpr (kPacked) {
                const unsigned i = ordinal + local_col0;
                // A half warp writes 16 adjacent pairs to 16 distinct bank pairs.
                // The ordinal in each key keeps ordering independent of placement.
                const int slot = 32 + (local_col0 ^ ((g & 3) << 3));
                if (mc == 0 || kPackedRows == 32 || rm0 < m) {
                    keys[rm0][slot] = lm_wide_key(c[mc][0], i);
                    keys[rm0][slot + 1] = lm_wide_key(c[mc][1], i + 1);
                }
                if (mc == 0 || (kPackedRows == 32 && rm1 < m)) {
                    keys[rm1][slot] = lm_wide_key(c[mc][2], i);
                    keys[rm1][slot + 1] = lm_wide_key(c[mc][3], i + 1);
                }
                continue;
            }
            if (rm0 < m) {
                s_val[rm0][64 + local_col0] =
                    (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c[mc][0])) : -INFINITY;
                s_id[rm0][64 + local_col0] = (col0 < n) ? col0 : n;
                s_val[rm0][64 + local_col0 + 1] =
                    (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c[mc][1])) : -INFINITY;
                s_id[rm0][64 + local_col0 + 1] = (col1 < n) ? col1 : n;
            }
            if (rm1 < m) {
                s_val[rm1][64 + local_col0] =
                    (col0 < n) ? __bfloat162float(__float2bfloat16_rn(c[mc][2])) : -INFINITY;
                s_id[rm1][64 + local_col0] = (col0 < n) ? col0 : n;
                s_val[rm1][64 + local_col0 + 1] =
                    (col1 < n) ? __bfloat162float(__float2bfloat16_rn(c[mc][3])) : -INFINITY;
                s_id[rm1][64 + local_col0 + 1] = (col1 < n) ? col1 : n;
            }
        }
        __syncthreads();

        for (int rm = warp_id; rm < m; rm += kWarps) {
            if constexpr (kPacked) {
                const unsigned best = keys[rm][lane];
                const unsigned a = keys[rm][32 + lane], b = keys[rm][64 + lane];
                const unsigned kth = __shfl_sync(0xffffffffu, best, top_k - 1);
                if (__any_sync(0xffffffffu, max(a, b) > kth)) {
                    keys[rm][lane] = lm_wide_merge32(best, a, b, lane);
                }
                continue;
            }
            const float kth_val = s_val[rm][top_k - 1];
            const int32_t kth_id = s_id[rm][top_k - 1];
            const bool b0 = better_tok(s_val[rm][64 + lane], s_id[rm][64 + lane], kth_val, kth_id);
            const bool b1 = better_tok(s_val[rm][96 + lane], s_id[rm][96 + lane], kth_val, kth_id);
            if (__any_sync(0xFFFFFFFFu, b0 || b1)) {
                warp_merge_top64_from_128(s_val[rm], s_id[rm], lane);
            }
        }
        __syncthreads();
    }

    for (int rm = warp_id; rm < m; rm += kWarps) {
        if constexpr (kPacked) {
            if (lane < top_k) {
                const size_t out = (static_cast<size_t>(rm) * gridDim.x + blockIdx.x) * top_k + lane;
                const unsigned key = keys[rm][lane], rank = key >> 16;
                const unsigned bits = (key & 1u) ? 0x10000u - rank : rank - 0x8000u;
                const unsigned i = 0x7fffu - ((key >> 1) & 0x7fffu);
                partial_vals[out] = __uint_as_float(bits << 16);
                partial_ids[out] = blockIdx.x * 64 + (i >> 6) * blk_stride + (i & 63u);
            }
            continue;
        }
        if (lane < top_k) {
            const size_t out_idx =
                (static_cast<size_t>(rm) * gridDim.x + blockIdx.x) * top_k + lane;
            partial_vals[out_idx] = s_val[rm][lane];
            partial_ids[out_idx] = s_id[rm][lane];
        }
        if (lane + 32 < top_k) {
            const size_t out_idx =
                (static_cast<size_t>(rm) * gridDim.x + blockIdx.x) * top_k + (lane + 32);
            partial_vals[out_idx] = s_val[rm][lane + 32];
            partial_ids[out_idx] = s_id[rm][lane + 32];
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// Step 1 general fallback (128-bit v4, supports any K % 8 == 0 and 16B-aligned X & W).
template <int kMTile>
__global__ __launch_bounds__(256, 2) void lm_head_topk_v4_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m,
    int n,
    int k,
    int top_k) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kMTile][128];
    __shared__ int32_t s_id[kMTile][128];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_vec = k >> 3;

    for (int rm = 0; rm < m; ++rm) {
        if (threadIdx.x < 64) {
            s_val[rm][threadIdx.x] = -INFINITY;
            s_id[rm][threadIdx.x] = n;
        }
    }
    __syncthreads();

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    const int blk_stride = gridDim.x * 64;
    for (int blk_n = blockIdx.x * 64; blk_n < n; blk_n += blk_stride) {
        for (int sub = 0; sub < 8; ++sub) {
            const int local_col = warp_id * 8 + sub;
            const int col = blk_n + local_col;
            if (col < n) {
                const uint4* __restrict__ w_vec = w_base + static_cast<int64_t>(col) * k_vec;
                for (int rm = 0; rm < m; ++rm) {
                    const uint4* __restrict__ x_vec = x_base + static_cast<int64_t>(rm) * k_vec;
                    float acc = 0.0f;
                    for (int kv = lane; kv < k_vec; kv += 32) {
                        acc = dot_u4_bf16_fp32(ld_cs_uint4(w_vec + kv), ld_ca_uint4(x_vec + kv), acc);
                    }
                    acc = warp_reduce_sum_gemv(acc);
                    if (lane == 0) {
                        s_val[rm][64 + local_col] = __bfloat162float(__float2bfloat16_rn(acc));
                        s_id[rm][64 + local_col] = col;
                    }
                }
            } else if (lane == 0) {
                for (int rm = 0; rm < m; ++rm) {
                    s_val[rm][64 + local_col] = -INFINITY;
                    s_id[rm][64 + local_col] = n;
                }
            }
        }
        __syncthreads();

        for (int rm = warp_id; rm < m; rm += kWarps) {
            const float kth_val = s_val[rm][top_k - 1];
            const int32_t kth_id = s_id[rm][top_k - 1];
            const bool b0 = better_tok(s_val[rm][64 + lane], s_id[rm][64 + lane], kth_val, kth_id);
            const bool b1 = better_tok(s_val[rm][96 + lane], s_id[rm][96 + lane], kth_val, kth_id);
            if (__any_sync(0xFFFFFFFFu, b0 || b1)) {
                warp_merge_top64_from_128(s_val[rm], s_id[rm], lane);
            }
        }
        __syncthreads();
    }

    for (int rm = 0; rm < m; ++rm) {
        if (threadIdx.x < top_k) {
            const size_t out_idx =
                (static_cast<size_t>(rm) * gridDim.x + blockIdx.x) * top_k + threadIdx.x;
            partial_vals[out_idx] = s_val[rm][threadIdx.x];
            partial_ids[out_idx] = s_id[rm][threadIdx.x];
        }
    }
}

// Register-only warp bitonic merge for top_k <= 32 (ZERO shared memory, ZERO __syncwarp() barriers!).
// Input: best sorted descending. Candidates are ascending if kAscending, otherwise unsorted.
// Output: (best_v, best_id) holds the exact sorted descending top-32 of the 64 elements.
template <bool kAscending>
__device__ __forceinline__ void warp_merge_top32_reg(
    float& best_v, int32_t& best_id, float cand_v, int32_t cand_id, int lane) {
    if constexpr (!kAscending) {
        // 1. Sort cand[0..31] ascending in registers (5 bitonic stages, 15 shuffles).
        #pragma unroll
        for (int stage = 0; stage < 5; ++stage) {
            const int size = 1 << (stage + 1);
            const bool desc = ((lane & size) != 0) && (stage < 4);
            #pragma unroll
            for (int sub = stage; sub >= 0; --sub) {
                const int mask = 1 << sub;
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, cand_v, mask);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, cand_id, mask);
                const bool lane_hi = (lane & mask) != 0;
                const bool want_better = (lane_hi != desc);
                const bool o_better = better_tok(ov, oi, cand_v, cand_id);
                if (want_better ? o_better : !o_better) {
                    cand_v = ov;
                    cand_id = oi;
                }
            }
        }
    }
    // 2. Compare best[lane] (descending) vs cand[lane] (ascending): keep better in best.
    if (better_tok(cand_v, cand_id, best_v, best_id)) {
        best_v = cand_v;
        best_id = cand_id;
    }
    // 3. Bitonic merge best[0..31] descending in registers (5 shuffles).
    #pragma unroll
    for (int sub = 4; sub >= 0; --sub) {
        const int mask = 1 << sub;
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, mask);
        const bool lane_hi = (lane & mask) != 0;
        const bool o_better = better_tok(ov, oi, best_v, best_id);
        if (lane_hi ? !o_better : o_better) {
            best_v = ov;
            best_id = oi;
        }
    }
}

// Step 2: 8-warp parallel tree-merge per row m (1 block of 256 threads per row).
// Specializes top_k == 1 (pure register argmax) and top_k <= 32 (register-only bitonic merge,
// ZERO shared-memory merges!) to eliminate Step 2 latency on Qwen4's default top_k=20.
// Supports SM120 PDL (cudaGridDependencySynchronize on ALL paths incl. OOB early return).
template <bool kPdl = false, bool kSorted = false>
__global__ __launch_bounds__(256, 2) void lm_head_topk_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int m,
    int num_partials,
    int top_k) {
    constexpr int kWarps = 8;
    const int rm = blockIdx.x;
    if (rm >= m) {
        if constexpr (kPdl) {
            cudaGridDependencySynchronize();
        }
        return;
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* __restrict__ pv = partial_vals + static_cast<size_t>(rm) * num_partials;
    const int32_t* __restrict__ pi = partial_ids + static_cast<size_t>(rm) * num_partials;

    __shared__ float s_val[kWarps][128];
    __shared__ int32_t s_id[kWarps][128];

    if constexpr (kPdl) {
        cudaGridDependencySynchronize();
    }

    if (top_k == 1) {
        float bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
        for (int i = threadIdx.x; i < num_partials; i += blockDim.x) {
            const float v = ld_ca_f32(pv + i);
            const int32_t id = ld_ca_s32(pi + i);
            if (better_tok(v, id, bv, bi)) {
                bv = v;
                bi = id;
            }
        }
        warp_reduce_argmax_gemv(bv, bi);
        if (lane == 0) {
            s_val[0][warp_id] = bv;
            s_id[0][warp_id] = bi;
        }
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < kWarps) ? s_val[0][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[0][lane] : 0x7FFFFFFF;
            warp_reduce_argmax_gemv(v, id);
            if (lane == 0) {
                out_vals[static_cast<size_t>(rm)] = v;
                out_ids[static_cast<size_t>(rm)] = id;
            }
        }
        return;
    }

    if (top_k <= 32) {
        float best_v = -INFINITY;
        int32_t best_id = 0x7FFFFFFF;
        // Each CTA emits one descending top_k list. Read it in reverse, with
        // padding on the left, to form a bitonic pair with descending best.
        const int width = kSorted ? top_k : 32;
        const int source_lane = kSorted ? 31 - lane : lane;
        for (int base = warp_id * width; base < num_partials; base += kWarps * width) {
            const int idx = base + source_lane;
            const bool valid = kSorted ? source_lane < top_k : idx < num_partials;
            const float cv = valid ? ld_ca_f32(pv + idx) : -INFINITY;
            const int32_t ci = valid ? ld_ca_s32(pi + idx) : 0x7FFFFFFF;
            const float kth_v = __shfl_sync(0xFFFFFFFFu, best_v, top_k - 1);
            const int32_t kth_id = __shfl_sync(0xFFFFFFFFu, best_id, top_k - 1);
            if (__any_sync(0xFFFFFFFFu, better_tok(cv, ci, kth_v, kth_id))) {
                warp_merge_top32_reg<kSorted>(best_v, best_id, cv, ci, lane);
            }
        }
        s_val[warp_id][lane] = best_v;
        s_id[warp_id][lane] = best_id;
        __syncthreads();

        #pragma unroll
        for (int step = 4; step >= 1; step >>= 1) {
            if (warp_id < step) {
                const int partner = warp_id + step;
                const float cv = s_val[partner][source_lane];
                const int32_t ci = s_id[partner][source_lane];
                warp_merge_top32_reg<kSorted>(best_v, best_id, cv, ci, lane);
                if (step > 1) {
                    s_val[warp_id][lane] = best_v;
                    s_id[warp_id][lane] = best_id;
                }
            }
            __syncthreads();
        }
        if (warp_id == 0 && lane < top_k) {
            out_vals[static_cast<size_t>(rm) * top_k + lane] = best_v;
            out_ids[static_cast<size_t>(rm) * top_k + lane] = best_id;
        }
        return;
    }

    s_val[warp_id][lane] = -INFINITY;
    s_id[warp_id][lane] = 0x7FFFFFFF;
    s_val[warp_id][lane + 32] = -INFINITY;
    s_id[warp_id][lane + 32] = 0x7FFFFFFF;
    __syncwarp();

    for (int base = warp_id * 64; base < num_partials; base += kWarps * 64) {
        const int i0 = base + lane;
        const int i1 = base + lane + 32;
        const float v0 = (i0 < num_partials) ? ld_ca_f32(pv + i0) : -INFINITY;
        const int32_t id0 = (i0 < num_partials) ? ld_ca_s32(pi + i0) : 0x7FFFFFFF;
        const float v1 = (i1 < num_partials) ? ld_ca_f32(pv + i1) : -INFINITY;
        const int32_t id1 = (i1 < num_partials) ? ld_ca_s32(pi + i1) : 0x7FFFFFFF;

        const float kth_val = s_val[warp_id][top_k - 1];
        const int32_t kth_id = s_id[warp_id][top_k - 1];
        const bool beats = better_tok(v0, id0, kth_val, kth_id) ||
                           better_tok(v1, id1, kth_val, kth_id);
        if (__any_sync(0xFFFFFFFFu, beats)) {
            s_val[warp_id][64 + lane] = v0;
            s_id[warp_id][64 + lane] = id0;
            s_val[warp_id][96 + lane] = v1;
            s_id[warp_id][96 + lane] = id1;
            __syncwarp();
            warp_merge_top64_from_128(s_val[warp_id], s_id[warp_id], lane);
        }
    }
    __syncthreads();

    // 3-step binary tree merge across 8 warps: 4 -> 2 -> 1.
    #pragma unroll
    for (int step = 4; step >= 1; step >>= 1) {
        if (warp_id < step) {
            const int partner = warp_id + step;
            s_val[warp_id][64 + lane] = s_val[partner][lane];
            s_id[warp_id][64 + lane] = s_id[partner][lane];
            s_val[warp_id][96 + lane] = s_val[partner][lane + 32];
            s_id[warp_id][96 + lane] = s_id[partner][lane + 32];
            __syncwarp();
            warp_merge_top64_from_128(s_val[warp_id], s_id[warp_id], lane);
        }
        __syncthreads();
    }

    if (warp_id == 0) {
        if (lane < top_k) {
            out_vals[static_cast<size_t>(rm) * top_k + lane] = s_val[0][lane];
            out_ids[static_cast<size_t>(rm) * top_k + lane] = s_id[0][lane];
        }
        if (lane + 32 < top_k) {
            out_vals[static_cast<size_t>(rm) * top_k + lane + 32] = s_val[0][lane + 32];
            out_ids[static_cast<size_t>(rm) * top_k + lane + 32] = s_id[0][lane + 32];
        }
    }
}


template <int kMTile>
void launch_lm_head_stage2_pdl(
    const float* partial_vals,
    const int32_t* partial_ids,
    int32_t* out_token_ids,
    int num_partials,
    cudaStream_t stream) {
    launch_pdl_kernel_ex(
        lm_head_greedy_argmax_stage2_kernel<kMTile, true>,
        dim3(static_cast<unsigned int>(kMTile)), dim3(256u), stream,
        partial_vals, partial_ids, out_token_ids, num_partials);
}

void launch_lm_head_stage2_dyn_pdl(
    const float* partial_vals,
    const int32_t* partial_ids,
    int32_t* out_token_ids,
    int m,
    int num_partials,
    cudaStream_t stream) {
    launch_pdl_kernel_ex(
        lm_head_greedy_argmax_stage2_dyn_kernel<true>,
        dim3(static_cast<unsigned int>(m)), dim3(256u), stream,
        partial_vals, partial_ids, out_token_ids, m, num_partials);
}

template <bool kSorted>
void launch_lm_head_topk_stage2_pdl(
    const float* partial_vals,
    const int32_t* partial_ids,
    float* out_vals,
    int32_t* out_ids,
    int m,
    int num_partials,
    int top_k,
    cudaStream_t stream) {
    launch_pdl_kernel_ex(
        lm_head_topk_stage2_kernel<true, kSorted>,
        dim3(static_cast<unsigned int>(m)), dim3(256u), stream,
        partial_vals, partial_ids, out_vals, out_ids, m, num_partials, top_k);
}

template <int kMTile>
void dispatch_lm_head_argmax_m(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* partial_vals,
    int32_t* partial_ids,
    int32_t* out_token_ids,
    const LmHeadArgmaxPlan& plan,
    int num_sms,
    cudaStream_t stream) {
    // M = 1..16 fast path: zero-shuffle SM120 BF16 Tensor Core (strict FP32 accum) with
    // exact 1.0 persistent wave grid (3 blocks/SM for M<=8, 2 blocks/SM for M=9..16) + overlapped-launch Step 2.
    if (plan.k >= 64 && (plan.k & 63) == 0 && ptr_aligned32(x) && ptr_aligned32(w)) {
        const int max_useful_tc = std::max(1, (plan.n + 63) / 64);
        const int occ_mult = (kMTile <= 8) ? 3 : 2;
        const int tc_blocks =
            std::max(1, std::min({plan.grid_blocks, max_useful_tc, num_sms * occ_mult}));
        if constexpr (kMTile <= 8) {
            lm_head_greedy_argmax_tc_stage1_kernel<8>
                <<<tc_blocks, 256, 0, stream>>>(
                    x, w, partial_vals, partial_ids, kMTile, plan.n, plan.k);
        } else {
            lm_head_greedy_argmax_tc_stage1_kernel<16>
                <<<tc_blocks, 256, 0, stream>>>(
                    x, w, partial_vals, partial_ids, kMTile, plan.n, plan.k);
        }
        Q4_CHECK_CUDA_LAUNCH();
        launch_lm_head_stage2_pdl<kMTile>(
            partial_vals, partial_ids, out_token_ids, tc_blocks, stream);
        return;
    }
    if constexpr (kMTile <= 6) {
        const int k_vec = plan.k >> 3;
        if (k_vec <= 256 && (k_vec & 1) == 0 && ptr_aligned32(w)) {
            if constexpr (kMTile <= 3) {
                lm_head_greedy_argmax_stage1_v8_kernel<kMTile>
                    <<<plan.grid_blocks, plan.threads_per_block, 0, stream>>>(
                        x, w, partial_vals, partial_ids, plan.n, plan.k);
            } else {
                lm_head_greedy_argmax_stage1_v8_2row_kernel<kMTile>
                    <<<plan.grid_blocks, plan.threads_per_block, 0, stream>>>(
                        x, w, partial_vals, partial_ids, plan.n, plan.k);
            }
            Q4_CHECK_CUDA_LAUNCH();
            lm_head_greedy_argmax_stage2_kernel<kMTile, false><<<kMTile, 256, 0, stream>>>(
                partial_vals, partial_ids, out_token_ids, plan.grid_blocks);
            Q4_CHECK_CUDA_LAUNCH();
            return;
        }
    }
    lm_head_greedy_argmax_stage1_kernel<kMTile>
        <<<plan.grid_blocks, plan.threads_per_block, 0, stream>>>(
            x, w, partial_vals, partial_ids, plan.n, plan.k);
    Q4_CHECK_CUDA_LAUNCH();
    lm_head_greedy_argmax_stage2_kernel<kMTile, false><<<kMTile, 256, 0, stream>>>(
        partial_vals, partial_ids, out_token_ids, plan.grid_blocks);
    Q4_CHECK_CUDA_LAUNCH();
}



} // namespace

void launch_lm_head_greedy_argmax_batched(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int32_t* out_token_ids,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms) {
    if (m < 1 || m > kLmHeadArgmaxMaxBatchM) {
        throw std::invalid_argument("launch_lm_head_greedy_argmax_batched: M must be in [1, 64]");
    }
    if (n <= 0 || k <= 0 || (k % kGemvVecWidth) != 0) {
        throw std::invalid_argument("launch_lm_head_greedy_argmax_batched: invalid N/K (K must be mult of 8)");
    }
    if (!ptr_aligned16(x) || !ptr_aligned16(w)) {
        throw std::invalid_argument("launch_lm_head_greedy_argmax_batched: x and w must be 16-byte aligned");
    }
    const int eff_sms = num_sms > 0 ? num_sms : lm_head_sms(num_sms, q4_get_device_sm_count());
    const LmHeadArgmaxPlan plan = plan_lm_head_argmax(n, k, eff_sms, m);
    if (workspace == nullptr || workspace_bytes < plan.total_workspace_bytes) {
        throw std::invalid_argument("launch_lm_head_greedy_argmax_batched: insufficient workspace");
    }
    auto* base = static_cast<uint8_t*>(workspace);
    auto* partial_vals = reinterpret_cast<float*>(base);
    auto* partial_ids = reinterpret_cast<int32_t*>(base + plan.partial_vals_bytes);

    if (m > 16) {
        if (plan.k >= 64 && (plan.k & 63) == 0 && ptr_aligned32(x) && ptr_aligned32(w)) {
            if (m <= 32) {
                const int max_useful_tc = std::max(1, (plan.n + 63) / 64);
                const int tc_blocks =
                    std::max(1, std::min({plan.grid_blocks, max_useful_tc, eff_sms * 2}));
                lm_head_greedy_argmax_tc_wide_stage1_kernel<2>
                    <<<tc_blocks, 256, 0, stream>>>(
                        x, w, partial_vals, partial_ids, m, plan.n, plan.k);
                Q4_CHECK_CUDA_LAUNCH();
                launch_lm_head_stage2_dyn_pdl(
                    partial_vals, partial_ids, out_token_ids, m, tc_blocks, stream);
            } else {
                const int max_useful_tc = std::max(1, (plan.n + 31) / 32);
                const int tc_blocks =
                    std::max(1, std::min({plan.grid_blocks, max_useful_tc, eff_sms * 3}));
                lm_head_greedy_argmax_tc_wide2wm_stage1_kernel
                    <<<tc_blocks, 256, 0, stream>>>(
                        x, w, partial_vals, partial_ids, m, plan.n, plan.k);
                Q4_CHECK_CUDA_LAUNCH();
                launch_lm_head_stage2_dyn_pdl(
                    partial_vals, partial_ids, out_token_ids, m, tc_blocks, stream);
            }
            return;
        }
        lm_head_greedy_argmax_stage1_dyn_kernel
            <<<plan.grid_blocks, plan.threads_per_block, 0, stream>>>(
                x, w, partial_vals, partial_ids, m, plan.n, plan.k);
        Q4_CHECK_CUDA_LAUNCH();
        lm_head_greedy_argmax_stage2_dyn_kernel<false><<<m, 256, 0, stream>>>(
            partial_vals, partial_ids, out_token_ids, m, plan.grid_blocks);
        Q4_CHECK_CUDA_LAUNCH();
        return;
    }

    switch (m) {
        case 1:
            dispatch_lm_head_argmax_m<1>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 2:
            dispatch_lm_head_argmax_m<2>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 3:
            dispatch_lm_head_argmax_m<3>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 4:
            dispatch_lm_head_argmax_m<4>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 5:
            dispatch_lm_head_argmax_m<5>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 6:
            dispatch_lm_head_argmax_m<6>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 7:
            dispatch_lm_head_argmax_m<7>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 8:
            dispatch_lm_head_argmax_m<8>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 9:
            dispatch_lm_head_argmax_m<9>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 10:
            dispatch_lm_head_argmax_m<10>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 11:
            dispatch_lm_head_argmax_m<11>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 12:
            dispatch_lm_head_argmax_m<12>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 13:
            dispatch_lm_head_argmax_m<13>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 14:
            dispatch_lm_head_argmax_m<14>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 15:
            dispatch_lm_head_argmax_m<15>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        case 16:
            dispatch_lm_head_argmax_m<16>(x, w, partial_vals, partial_ids, out_token_ids, plan, eff_sms, stream);
            break;
        default:
            throw std::invalid_argument("launch_lm_head_greedy_argmax_batched: M must be in [1, 64]");
    }
}

void launch_lm_head_greedy_argmax(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int32_t* out_token_id,
    void* workspace,
    size_t workspace_bytes,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms) {
    launch_lm_head_greedy_argmax_batched(
        x, w, out_token_id, workspace, workspace_bytes, 1, n, k, stream, num_sms);
}

void launch_lm_head_topk_bf16_batched(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float* out_vals,
    int32_t* out_ids,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    int top_k,
    cudaStream_t stream,
    int num_sms) {
    if (m < 1 || m > kLmHeadMaxBatchM) {
        throw std::invalid_argument("launch_lm_head_topk_bf16_batched: M must be in [1, 32]");
    }
    if (n <= 0 || k <= 0 || (k % kGemvVecWidth) != 0) {
        throw std::invalid_argument(
            "launch_lm_head_topk_bf16_batched: invalid N/K (K must be mult of 8)");
    }
    if (top_k < 1 || top_k > kLmHeadMaxTopK || top_k > n) {
        throw std::invalid_argument(
            "launch_lm_head_topk_bf16_batched: top_k must be in [1, min(64, N)]");
    }
    if (!ptr_aligned16(x) || !ptr_aligned16(w)) {
        throw std::invalid_argument(
            "launch_lm_head_topk_bf16_batched: x and w must be 16-byte aligned");
    }
    const int eff_sms = num_sms > 0 ? num_sms : lm_head_sms(num_sms, q4_get_device_sm_count());
    const LmHeadTopKPlan plan = plan_lm_head_topk(n, k, top_k, m, eff_sms);
    if (workspace == nullptr || workspace_bytes < plan.total_workspace_bytes) {
        throw std::invalid_argument("launch_lm_head_topk_bf16_batched: insufficient workspace");
    }
    auto* base = static_cast<uint8_t*>(workspace);
    auto* partial_vals = reinterpret_cast<float*>(base);
    auto* partial_ids = reinterpret_cast<int32_t*>(base + plan.partial_vals_bytes);

    const bool use_tc = (k >= 64) && ((k & 63) == 0) && ptr_aligned32(x) && ptr_aligned32(w);
    const int num_partials = plan.grid_blocks * top_k;
    if (use_tc) {
        // Any vocabulary with N % 64 == 0 and K % 64 == 0 where each CTA visits at most
        // 512 whole 64-token tiles fits in the 15-bit local ordinal of the 12 KiB packed
        // Top-32 workspace (covers both Qwen4 248320x2048 and Hy4.1 120832x3072).
        const int total_tiles64 = n / 64;
        const int max_tiles_per_cta =
            (total_tiles64 + plan.grid_blocks - 1) / plan.grid_blocks;
        const bool packed_top32 =
            top_k >= 1 && top_k <= 32 &&
            (n % 64) == 0 && (k % 64) == 0 &&
            max_tiles_per_cta <= 512;
        const bool sorted_stage2 = top_k <= 32;
        if (m <= 8) {
            lm_head_topk_tc_stage1_kernel<8><<<plan.grid_blocks, 256, 0, stream>>>(
                x, w, partial_vals, partial_ids, m, n, k, top_k);
        } else if (m <= 16) {
            lm_head_topk_tc_stage1_kernel<16><<<plan.grid_blocks, 256, 0, stream>>>(
                x, w, partial_vals, partial_ids, m, n, k, top_k);
        } else if (packed_top32) {
            if (m <= 24) {
                lm_head_topk_tc_stage1_wide_kernel<24><<<plan.grid_blocks, 256, 0, stream>>>(
                    x, w, partial_vals, partial_ids, m, n, k, top_k);
            } else {
                lm_head_topk_tc_stage1_wide_kernel<32><<<plan.grid_blocks, 256, 0, stream>>>(
                    x, w, partial_vals, partial_ids, m, n, k, top_k);
            }
        } else {
            lm_head_topk_tc_stage1_wide_kernel<0><<<plan.grid_blocks, 256, 0, stream>>>(
                x, w, partial_vals, partial_ids, m, n, k, top_k);
        }
        Q4_CHECK_CUDA_LAUNCH();
        if (sorted_stage2) {
            launch_lm_head_topk_stage2_pdl<true>(
                partial_vals, partial_ids, out_vals, out_ids, m, num_partials, top_k, stream);
        } else {
            launch_lm_head_topk_stage2_pdl<false>(
                partial_vals, partial_ids, out_vals, out_ids, m, num_partials, top_k, stream);
        }
    } else {
        if (m <= 8) {
            lm_head_topk_v4_stage1_kernel<8><<<plan.grid_blocks, 256, 0, stream>>>(
                x, w, partial_vals, partial_ids, m, n, k, top_k);
        } else if (m <= 16) {
            lm_head_topk_v4_stage1_kernel<16><<<plan.grid_blocks, 256, 0, stream>>>(
                x, w, partial_vals, partial_ids, m, n, k, top_k);
        } else {
            lm_head_topk_v4_stage1_kernel<32><<<plan.grid_blocks, 256, 0, stream>>>(
                x, w, partial_vals, partial_ids, m, n, k, top_k);
        }
        Q4_CHECK_CUDA_LAUNCH();
        lm_head_topk_stage2_kernel<false><<<m, 256, 0, stream>>>(
            partial_vals, partial_ids, out_vals, out_ids, m, num_partials, top_k);
        Q4_CHECK_CUDA_LAUNCH();
    }
}



} // namespace q4::engine
