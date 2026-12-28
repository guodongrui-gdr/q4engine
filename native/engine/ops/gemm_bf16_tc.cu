// Focused source file split from gemm.cu: SM120 Small-M BF16 Tensor Core & Cluster GEMM kernels.
// Compiled GPU instruction guarantees: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/gemm_detail.cuh"

#include <cooperative_groups.h>
#include <algorithm>
#include <stdexcept>

namespace q4::engine::gemm_detail {
namespace {

// Single-block cooperative SM120 BF16 Tensor Core GEMM (strict IEEE FP32 accumulation)
// for 1 <= M <= 8, K % 64 == 0, 32B-aligned X and W.
// Lean REG:38..64 design (2-3 blocks/SM = 32-48 warps/SM, LOCAL:0 STACK:0):
// - Streams W via 256-bit L1-bypass/L2-evict-first streaming reads (ld_na_ef_v8) and pins hot X in L1 (ld_el_v8).
// - When kWarpsK == 1: kWarpsN independent N-warps (ZERO shared memory, ZERO __syncthreads()!).
// - Independent SM120 overlapped-launch wait/trigger:
//   * kPdlWait: prefetches first immutable W chunk before waiting on predecessor completion; ZERO reads of X before waiting.
//   * kPdlTrigger: emits programmatic launch completion on ALL exit paths (OOB early return + right before epilogue).
template <int kWarpsN, int kWarpsK, int kMinBlocks, bool kUnroll1 = false,
          bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(kWarpsN * kWarpsK * 32, kMinBlocks)
void gemm_smallm_tc_coop_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    alignas(16) __shared__ float s_red[kWarpsK > 1 ? kWarpsN : 1][kWarpsK > 1 ? kWarpsK : 1][8][8];

    const int cta_n_base = blockIdx.x * (kWarpsN * 8);
    if (cta_n_base >= n) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int wn = (kWarpsN > 1) ? (warp_id / kWarpsK) : 0;
    const int wk = (kWarpsN > 1) ? (warp_id % kWarpsK) : warp_id;
    const int n_base = cta_n_base + wn * 8;
    const bool warp_active = (n_base < n);

    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const bool valid_m0 = warp_active && (g < m);
    const uint4* __restrict__ x0_row = valid_m0 ? (x_base + static_cast<int64_t>(g) * k_vec) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = wk * 8 + t * 2;

    if constexpr (kPdlWait) {
        // Prefetch first immutable weight chunk BEFORE waiting on predecessor launch completion (ZERO reads of X before waiting!).
        uint4 wa{0, 0, 0, 0}, wb{0, 0, 0, 0};
        const bool has_first = warp_active && (kv + 1 < k_vec);
        if (has_first) {
            ld_na_ef_v8(w_row + kv, wa, wb);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
            if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
            mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            kv += kVecStride;
            // Keep post-peel loop unroll-1 so all kPdlWait TC variants stay lean (REG<=40, STACK:0).
            #pragma unroll 1
            for (; kv + 1 < k_vec; kv += kVecStride) {
                ld_na_ef_v8(w_row + kv, wa, wb);
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            }
        }
    } else if (warp_active) {
        if constexpr (kUnroll1) {
            #pragma unroll 1
            for (; kv + 1 < k_vec; kv += kVecStride) {
                uint4 wa, wb;
                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                ld_na_ef_v8(w_row + kv, wa, wb);
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            }
        } else if constexpr (kWarpsK == 16) {
            // Explicit 2x-W prefetch loop with 0-or-1 tail keeps REG <= 64 (2 CTAs/SM) cleanly.
            #pragma unroll 1
            for (; kv + kVecStride + 1 < k_vec; kv += 2 * kVecStride) {
                uint4 wa0, wb0, wa1, wb1;
                ld_na_ef_v8(w_row + kv, wa0, wb0);
                ld_na_ef_v8(w_row + kv + kVecStride, wa1, wb1);
                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa0, wb0);
                if (valid_m0) ld_el_v8(x0_row + kv + kVecStride, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa1, wb1);
            }
            if (kv + 1 < k_vec) {
                uint4 wa, wb;
                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                ld_na_ef_v8(w_row + kv, wa, wb);
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            }
        } else {
            for (; kv + 1 < k_vec; kv += kVecStride) {
                uint4 wa, wb;
                uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
                ld_na_ef_v8(w_row + kv, wa, wb);
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            }
        }
    }

    if constexpr (kWarpsK == 1) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        if (!warp_active) {
            return;
        }
        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        if (g < m) {
            __nv_bfloat16* y_ptr = y + static_cast<int64_t>(g) * n + col0;
            if (col1 < n && ((reinterpret_cast<uintptr_t>(y_ptr) & 3u) == 0u)) {
                *reinterpret_cast<__nv_bfloat162*>(y_ptr) = __floats2bfloat162_rn(c0, c1);
            } else {
                if (col0 < n) y_ptr[0] = __float2bfloat16_rn(c0);
                if (col1 < n) y_ptr[1] = __float2bfloat16_rn(c1);
            }
        }
    } else {
        if (warp_active) {
            s_red[wn][wk][g][2 * t] = c0;
            s_red[wn][wk][g][2 * t + 1] = c1;
        }
        if constexpr (kPdlTrigger) {
            // Trigger downstream PDL right before __syncthreads() once the K-loop has finished
            // so barrier + reduction + epilogue + CTA drain overlap with downstream launch without
            // stealing SM slots during the K-loop.
            cudaTriggerProgrammaticLaunchCompletion();
        }
        __syncthreads();
        if (warp_active) {
            const int group_tid = wk * 32 + lane;
            constexpr int group_threads = kWarpsK * 32;
            for (int idx = group_tid; idx < 64; idx += group_threads) {
                const int rm = idx >> 3;
                const int rn = idx & 7;
                if (rm < m && n_base + rn < n) {
                    float sum = s_red[wn][0][rm][rn];
                    #pragma unroll
                    for (int kw = 1; kw < kWarpsK; ++kw) {
                        sum += s_red[wn][kw][rm][rn];
                    }
                    y[static_cast<int64_t>(rm) * n + (n_base + rn)] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
}

// Qwen4 GDN/QSA projections. Match the AR plan's 16 disjoint K partitions
// and ascending FP32 sum. Keep both verification tiles live through one
// CTA barrier, then let four warps write the 32x8 BF16 epilogue in parallel.
template <int Rows, int K, bool Wait, bool Trigger>
__global__ __launch_bounds__(512, Rows == 8 ? 3 : 2)
void gemm_tc_ar16_projection_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m, int n, int) {
    static_assert((Rows == 8 || Rows == 32) && (K == 2048 || K == 4096));
    __shared__ float2 partial[16][Rows][4];
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int g = (tid >> 2) & 7;
    const int t = tid & 3;
    const int col = blockIdx.x * 8;
    const int k0 = wk * 64 + t * 16;
    float acc[Rows == 8 ? 1 : 2][4]{};
    constexpr int unroll_k = (Rows == 32 && K == 4096) ? 1 : 2;
    #pragma unroll (unroll_k)
    for (int base = 0; base < K; base += 1024) {
        uint4 wa, wb;
        const int offset = base + k0;
        if constexpr (Rows == 8) {
            ld_na_ef_v8(w + (col + g) * K + offset, wa, wb);
        } else {
            ld_na_ef_128b_v8(w + (col + g) * K + offset, wa, wb);
        }
        if constexpr (Wait) {
            if (base == 0) cudaGridDependencySynchronize();
        }
        if constexpr (Rows == 8) {
            uint4 a{}, b{};
            if (g < m) ld_el_v8(x + g * K + offset, a, b);
            mma4_m8_v8_bf16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a, b, wa, wb);
        } else {
            #pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const int r = tile * 16 + g;
                uint4 a{}, b{}, c{}, d{};
                if (tile == 0 || r < m) ld_el_v8(x + r * K + offset, a, b);
                if (tile == 0 || r + 8 < m) ld_el_v8(x + (r + 8) * K + offset, c, d);
                mma4_v8_bf16_f32(acc[tile][0], acc[tile][1], acc[tile][2], acc[tile][3],
                                 a, b, c, d, wa, wb);
            }
        }
    }
    partial[wk][g][t] = make_float2(acc[0][0], acc[0][1]);
    if constexpr (Rows == 32) {
        partial[wk][g + 8][t] = make_float2(acc[0][2], acc[0][3]);
        partial[wk][g + 16][t] = make_float2(acc[1][0], acc[1][1]);
        partial[wk][g + 24][t] = make_float2(acc[1][2], acc[1][3]);
    }
    if constexpr (Trigger) cudaTriggerProgrammaticLaunchCompletion();
    __syncthreads();
    const int r = tid >> 2;
    if (r < m) {
        float2 sum = partial[0][r][t];
        #pragma unroll
        for (int kw = 1; kw < 16; ++kw) {
            const float2 v = partial[kw][r][t];
            sum.x += v.x;
            sum.y += v.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(y + r * n + col + 2 * t) =
            __floats2bfloat162_rn(sum.x, sum.y);
    }
}

// 2D Warp-Tiled Zero-Shuffle single-block SM120 BF16 Tensor Core GEMM for M = 9..64.
// Strict IEEE FP32 accumulation (mma.sync.m16n8k16), split_k = 1, workspace = 0!
// Each warp computes (kWarpMTiles*16) x (kWarpNTiles*8) -> 4..16 FP32 accumulators -> LOCAL:0 STACK:0.
// Thread block computes (kWarpsM*kWarpMTiles*16) x (kWarpsN*kWarpNTiles*8) across kWarpsK cooperating K-warps.
// Uses direct SM120 256-bit PTX cache qualifiers (evict-first L1+L2 / keep-L1 evict-first-L2 / evict-first-L1 keep-L2)
// with zero cache-policy descriptor register overhead. When kWarpsK == 1, ZERO shared memory and ZERO __syncthreads().
// Deadlock-free: block-level early exit is uniform; per-warp OOB guards skip the K loop while
// keeping all warps aligned on __syncthreads().
template <int kWarpsM, int kWarpsN, int kWarpsK, int kWarpMTiles, int kWarpNTiles,
          int kMinBlocks, bool kKeepL2W = false, bool kUnroll1 = true,
          bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(kWarpsM * kWarpsN * kWarpsK * 32, kMinBlocks)
void gemm_tc_2dwarp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    constexpr int kWarpM = kWarpMTiles * 16;
    constexpr int kCtaM = kWarpsM * kWarpM;
    constexpr int kWarpN = kWarpNTiles * 8;
    constexpr int kCtaN = kWarpsN * kWarpN;
    __shared__ alignas(16) float s_red[kWarpsK > 1 ? kWarpsM : 1][kWarpsK > 1 ? kWarpsN : 1]
                                      [kWarpsK > 1 ? kWarpsK : 1][kWarpsK > 1 ? 16 : 1]
                                      [kWarpsK > 1 ? 8 : 1];

    const int cta_n_base = blockIdx.x * kCtaN;
    const int cta_m_base = blockIdx.y * kCtaM;
    if (cta_n_base >= n || cta_m_base >= m) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int wk = warp_id % kWarpsK;
    const int wmn = warp_id / kWarpsK;
    const int wn = wmn % kWarpsN;
    const int wm = wmn / kWarpsN;

    const int n_base = cta_n_base + wn * kWarpN;
    const int m_base = cta_m_base + wm * kWarpM;
    const bool warp_active = (n_base < n && m_base < m);

    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);

    const uint4* x0_rows[kWarpMTiles];
    const uint4* x1_rows[kWarpMTiles];
    bool valid_m0[kWarpMTiles];
    bool valid_m1[kWarpMTiles];
    #pragma unroll
    for (int tm = 0; tm < kWarpMTiles; ++tm) {
        const int r0 = m_base + tm * 16 + g;
        const int r1 = r0 + 8;
        valid_m0[tm] = warp_active && (r0 < m);
        valid_m1[tm] = warp_active && (r1 < m);
        x0_rows[tm] = valid_m0[tm] ? (x_base + static_cast<int64_t>(r0) * k_vec) : x_base;
        x1_rows[tm] = valid_m1[tm] ? (x_base + static_cast<int64_t>(r1) * k_vec) : x_base;
    }

    const uint4* w_rows[kWarpNTiles];
    #pragma unroll
    for (int tn = 0; tn < kWarpNTiles; ++tn) {
        const int rn = n_base + tn * 8 + g;
        w_rows[tn] = w_base + static_cast<int64_t>(rn < n ? rn : (n - 1)) * k_vec;
    }

    auto ld_w = [&](const uint4* ptr, uint4& a, uint4& b) {
        if constexpr (kKeepL2W) {
            if constexpr (kWarpsM > 1) {
                ld_ca_v8(ptr, a, b);
            } else {
                ld_ef_enl2_v8(ptr, a, b);
            }
        } else if constexpr (kWarpsM > 1) {
            ld_en_efl2_128b_v8(ptr, a, b);
        } else {
            ld_na_ef_128b_v8(ptr, a, b);
        }
    };

    auto ld_x = [&](const uint4* ptr, uint4& a, uint4& b) {
        if constexpr (kWarpsM == 1 && !kKeepL2W) {
            ld_el_v8(ptr, a, b);
        } else {
            ld_ca_v8(ptr, a, b);
        }
    };

    float c[kWarpMTiles][kWarpNTiles][4];
    #pragma unroll
    for (int tm = 0; tm < kWarpMTiles; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < kWarpNTiles; ++tn) {
            c[tm][tn][0] = 0.0f;
            c[tm][tn][1] = 0.0f;
            c[tm][tn][2] = 0.0f;
            c[tm][tn][3] = 0.0f;
        }
    }

    constexpr int kVecStride = kWarpsK * 8;
    int kv = wk * 8 + t * 2;

    if constexpr (kPdlWait) {
        // Prefetch first immutable weight chunk BEFORE ACQBULK (ZERO reads of X before ACQBULK!).
        uint4 wa_p[kWarpNTiles], wb_p[kWarpNTiles];
        const bool has_first = warp_active && (kv + 1 < k_vec);
        if (has_first) {
            #pragma unroll
            for (int tn = 0; tn < kWarpNTiles; ++tn) {
                ld_w(w_rows[tn] + kv, wa_p[tn], wb_p[tn]);
            }
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            if constexpr (kWarpMTiles == 1 && kWarpNTiles == 1) {
                // Consume prefetched first W chunk, then execute the exact same 2x-W unrolled loop
                // as non-PDL.
                {
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa_p[0], wb_p[0]);
                }
                kv += kVecStride;
                #pragma unroll 1
                for (; kv + kVecStride + 1 < k_vec; kv += 2 * kVecStride) {
                    uint4 wa0, wb0, wa1, wb1;
                    ld_w(w_rows[0] + kv, wa0, wb0);
                    ld_w(w_rows[0] + kv + kVecStride, wa1, wb1);
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa0, wb0);
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv + kVecStride, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv + kVecStride, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa1, wb1);
                }
                if (kv + 1 < k_vec) {
                    uint4 wa, wb;
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    ld_w(w_rows[0] + kv, wa, wb);
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa, wb);
                }
            } else {
                #pragma unroll
                for (int tm = 0; tm < kWarpMTiles; ++tm) {
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    if (valid_m0[tm]) ld_x(x0_rows[tm] + kv, x0a, x0b);
                    if (valid_m1[tm]) ld_x(x1_rows[tm] + kv, x1a, x1b);
                    #pragma unroll
                    for (int tn = 0; tn < kWarpNTiles; ++tn) {
                        mma4_v8_bf16_f32(c[tm][tn][0], c[tm][tn][1], c[tm][tn][2], c[tm][tn][3],
                                         x0a, x0b, x1a, x1b, wa_p[tn], wb_p[tn]);
                    }
                }
                kv += kVecStride;
                #pragma unroll 1
                for (; kv + 1 < k_vec; kv += kVecStride) {
                    uint4 wa[kWarpNTiles], wb[kWarpNTiles];
                    #pragma unroll
                    for (int tn = 0; tn < kWarpNTiles; ++tn) {
                        ld_w(w_rows[tn] + kv, wa[tn], wb[tn]);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < kWarpMTiles; ++tm) {
                        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                        if (valid_m0[tm]) ld_x(x0_rows[tm] + kv, x0a, x0b);
                        if (valid_m1[tm]) ld_x(x1_rows[tm] + kv, x1a, x1b);
                        #pragma unroll
                        for (int tn = 0; tn < kWarpNTiles; ++tn) {
                            mma4_v8_bf16_f32(c[tm][tn][0], c[tm][tn][1], c[tm][tn][2], c[tm][tn][3],
                                             x0a, x0b, x1a, x1b, wa[tn], wb[tn]);
                        }
                    }
                }
            }
        }
    } else if (warp_active) {
        if constexpr (kWarpMTiles == 1 && kWarpNTiles == 1) {
            if constexpr (kUnroll1) {
                #pragma unroll 1
                for (; kv + kVecStride + 1 < k_vec; kv += 2 * kVecStride) {
                    uint4 wa0, wb0, wa1, wb1;
                    ld_w(w_rows[0] + kv, wa0, wb0);
                    ld_w(w_rows[0] + kv + kVecStride, wa1, wb1);
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa0, wb0);
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv + kVecStride, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv + kVecStride, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa1, wb1);
                }
            } else {
                for (; kv + kVecStride + 1 < k_vec; kv += 2 * kVecStride) {
                    uint4 wa0, wb0, wa1, wb1;
                    ld_w(w_rows[0] + kv, wa0, wb0);
                    ld_w(w_rows[0] + kv + kVecStride, wa1, wb1);
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa0, wb0);
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv + kVecStride, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv + kVecStride, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa1, wb1);
                }
            }
            if constexpr (kMinBlocks == 1) {
                // At 1 CTA/SM (512T <= 188 CTAs), allow full register budget (REG:114) for maximum ILP.
                for (; kv + 1 < k_vec; kv += kVecStride) {
                    uint4 wa, wb;
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    ld_w(w_rows[0] + kv, wa, wb);
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa, wb);
                }
            } else {
                // Loop exits with kv + kVecStride + 1 >= k_vec -> at most ONE remaining K-step!
                // Using `if` instead of `for` keeps REG <= 64 for multi-CTA/SM occupancy.
                if (kv + 1 < k_vec) {
                    uint4 wa, wb;
                    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                    ld_w(w_rows[0] + kv, wa, wb);
                    if (valid_m0[0]) ld_x(x0_rows[0] + kv, x0a, x0b);
                    if (valid_m1[0]) ld_x(x1_rows[0] + kv, x1a, x1b);
                    mma4_v8_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                     x0a, x0b, x1a, x1b, wa, wb);
                }
            }
        } else {
            if constexpr (kUnroll1) {
                #pragma unroll 1
                for (; kv + 1 < k_vec; kv += kVecStride) {
                    uint4 wa[kWarpNTiles], wb[kWarpNTiles];
                    #pragma unroll
                    for (int tn = 0; tn < kWarpNTiles; ++tn) {
                        ld_w(w_rows[tn] + kv, wa[tn], wb[tn]);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < kWarpMTiles; ++tm) {
                        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                        if (valid_m0[tm]) ld_x(x0_rows[tm] + kv, x0a, x0b);
                        if (valid_m1[tm]) ld_x(x1_rows[tm] + kv, x1a, x1b);
                        #pragma unroll
                        for (int tn = 0; tn < kWarpNTiles; ++tn) {
                            mma4_v8_bf16_f32(c[tm][tn][0], c[tm][tn][1], c[tm][tn][2], c[tm][tn][3],
                                             x0a, x0b, x1a, x1b, wa[tn], wb[tn]);
                        }
                    }
                }
            } else {
                for (; kv + 1 < k_vec; kv += kVecStride) {
                    uint4 wa[kWarpNTiles], wb[kWarpNTiles];
                    #pragma unroll
                    for (int tn = 0; tn < kWarpNTiles; ++tn) {
                        ld_w(w_rows[tn] + kv, wa[tn], wb[tn]);
                    }
                    #pragma unroll
                    for (int tm = 0; tm < kWarpMTiles; ++tm) {
                        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
                        if (valid_m0[tm]) ld_x(x0_rows[tm] + kv, x0a, x0b);
                        if (valid_m1[tm]) ld_x(x1_rows[tm] + kv, x1a, x1b);
                        #pragma unroll
                        for (int tn = 0; tn < kWarpNTiles; ++tn) {
                            mma4_v8_bf16_f32(c[tm][tn][0], c[tm][tn][1], c[tm][tn][2], c[tm][tn][3],
                                             x0a, x0b, x1a, x1b, wa[tn], wb[tn]);
                        }
                    }
                }
            }
        }
    }

    if constexpr (kWarpsK == 1) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        if (!warp_active) {
            return;
        }
        #pragma unroll
        for (int tm = 0; tm < kWarpMTiles; ++tm) {
            const int r0 = m_base + tm * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int tn = 0; tn < kWarpNTiles; ++tn) {
                const int col0 = n_base + tn * 8 + 2 * t;
                const int col1 = col0 + 1;
                if (valid_m0[tm] && col0 < n) {
                    __nv_bfloat16* p0 = y + static_cast<int64_t>(r0) * n + col0;
                    if (col1 < n && ((reinterpret_cast<uintptr_t>(p0) & 3u) == 0u)) {
                        *reinterpret_cast<__nv_bfloat162*>(p0) =
                            __floats2bfloat162_rn(c[tm][tn][0], c[tm][tn][1]);
                    } else {
                        p0[0] = __float2bfloat16_rn(c[tm][tn][0]);
                        if (col1 < n) p0[1] = __float2bfloat16_rn(c[tm][tn][1]);
                    }
                }
                if (valid_m1[tm] && col0 < n) {
                    __nv_bfloat16* p1 = y + static_cast<int64_t>(r1) * n + col0;
                    if (col1 < n && ((reinterpret_cast<uintptr_t>(p1) & 3u) == 0u)) {
                        *reinterpret_cast<__nv_bfloat162*>(p1) =
                            __floats2bfloat162_rn(c[tm][tn][2], c[tm][tn][3]);
                    } else {
                        p1[0] = __float2bfloat16_rn(c[tm][tn][2]);
                        if (col1 < n) p1[1] = __float2bfloat16_rn(c[tm][tn][3]);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int tm = 0; tm < kWarpMTiles; ++tm) {
            #pragma unroll
            for (int tn = 0; tn < kWarpNTiles; ++tn) {
                if (tm > 0 || tn > 0) {
                    __syncthreads();
                }
                if (warp_active) {
                    s_red[wm][wn][wk][g][2 * t] = c[tm][tn][0];
                    s_red[wm][wn][wk][g][2 * t + 1] = c[tm][tn][1];
                    s_red[wm][wn][wk][g + 8][2 * t] = c[tm][tn][2];
                    s_red[wm][wn][wk][g + 8][2 * t + 1] = c[tm][tn][3];
                }
                if constexpr (kPdlTrigger) {
                    if (tm == kWarpMTiles - 1 && tn == kWarpNTiles - 1) {
                        cudaTriggerProgrammaticLaunchCompletion();
                    }
                }
                __syncthreads();
                if (warp_active) {
                    const int rm_off = m_base + tm * 16;
                    const int rn_off = n_base + tn * 8;
                    const int group_tid = wk * 32 + lane;
                    if constexpr (kWarpsK <= 8) {
                        // 4-element (uint2 = 8B) vectorized store + bank-conflict-free LDS.128 reduce
                        // (32 quads across 16x8 tile -> 1 warp per (wm, wn) group, 4x fewer STG ops).
                        if (group_tid < 32) {
                            const int rm = group_tid >> 1;
                            const int rn = (group_tid & 1) << 2;
                            const int gm = rm_off + rm;
                            const int gn = rn_off + rn;
                            if (gm < m && gn < n) {
                                float4 sum = *reinterpret_cast<const float4*>(
                                    &s_red[wm][wn][0][rm][rn]);
                                #pragma unroll
                                for (int kw = 1; kw < kWarpsK; ++kw) {
                                    const float4 v = *reinterpret_cast<const float4*>(
                                        &s_red[wm][wn][kw][rm][rn]);
                                    sum.x += v.x;
                                    sum.y += v.y;
                                    sum.z += v.z;
                                    sum.w += v.w;
                                }
                                __nv_bfloat16* y_ptr = y + static_cast<int64_t>(gm) * n + gn;
                                if (gn + 3 < n &&
                                    ((reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u)) {
                                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(sum.x, sum.y);
                                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(sum.z, sum.w);
                                    uint2 packed;
                                    packed.x = *reinterpret_cast<const uint32_t*>(&p0);
                                    packed.y = *reinterpret_cast<const uint32_t*>(&p1);
                                    *reinterpret_cast<uint2*>(y_ptr) = packed;
                                } else {
                                    y_ptr[0] = __float2bfloat16_rn(sum.x);
                                    if (gn + 1 < n) y_ptr[1] = __float2bfloat16_rn(sum.y);
                                    if (gn + 2 < n) y_ptr[2] = __float2bfloat16_rn(sum.z);
                                    if (gn + 3 < n) y_ptr[3] = __float2bfloat16_rn(sum.w);
                                }
                            }
                        }
                    } else {
                        // kWarpsK == 16 (1x1x16): 2-element (bf16x2 = 4B) vectorized store +
                        // LDS.64 reduce across 2 warps (64 pairs -> 2 SMSPs in parallel, 2x fewer STG ops).
                        if (group_tid < 64) {
                            const int rm = group_tid >> 2;
                            const int rn = (group_tid & 3) << 1;
                            const int gm = rm_off + rm;
                            const int gn = rn_off + rn;
                            if (gm < m && gn < n) {
                                float2 sum = *reinterpret_cast<const float2*>(
                                    &s_red[wm][wn][0][rm][rn]);
                                #pragma unroll
                                for (int kw = 1; kw < kWarpsK; ++kw) {
                                    const float2 v = *reinterpret_cast<const float2*>(
                                        &s_red[wm][wn][kw][rm][rn]);
                                    sum.x += v.x;
                                    sum.y += v.y;
                                }
                                __nv_bfloat16* y_ptr = y + static_cast<int64_t>(gm) * n + gn;
                                if (gn + 1 < n &&
                                    ((reinterpret_cast<uintptr_t>(y_ptr) & 3u) == 0u)) {
                                    *reinterpret_cast<__nv_bfloat162*>(y_ptr) =
                                        __floats2bfloat162_rn(sum.x, sum.y);
                                } else {
                                    y_ptr[0] = __float2bfloat16_rn(sum.x);
                                    if (gn + 1 < n) y_ptr[1] = __float2bfloat16_rn(sum.y);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Zero-shuffle 256-bit SM120 BF16 TC + Portable Cluster-DSMEM GEMM for narrow-N huge-K
// (hc_down 272x8192, fhc_down 256x8192) at M=9..16 (C=8, 4w) and M=17..32 (C=8, 2x1x4).
// Strict IEEE FP32 accumulation, ZERO workspace, ZERO splitKreduce launch, 100% deterministic.
// Supports SM120 PDL wait/trigger: prefetches immutable W before cudaGridDependencySynchronize(),
// NEVER reads X before ACQBULK, and emits cudaTriggerProgrammaticLaunchCompletion() on ALL paths.
template <int kCtaM, int kWarpsM, int kWarpsN, int kWarpsK, int kClusterK, int kMinBlocks,
          bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __cluster_dims__(1, kClusterK, 1)
__launch_bounds__(kWarpsM * kWarpsN * kWarpsK * 32, kMinBlocks)
void gemm_tc_cluster_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    constexpr int kCtaN = kWarpsN * 8;
    constexpr int kWarpM = kCtaM / kWarpsM; // 8 or 16
    constexpr int kTotalElems = kCtaM * kCtaN;
    __shared__ float s_red[kWarpsK > 1 ? kWarpsM : 1][kWarpsK > 1 ? kWarpsN : 1]
                          [kWarpsK > 1 ? kWarpsK : 1][kWarpsK > 1 ? kWarpM : 1][kWarpsK > 1 ? 8 : 1];
    __shared__ alignas(16) float s_cta[kCtaM][kCtaN];

    const int cta_n_base = blockIdx.x * kCtaN;
    const int rank = blockIdx.y;
    const int cta_m_base = blockIdx.z * kCtaM;
    if (cta_n_base >= n || cta_m_base >= m) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wk = warp_id % kWarpsK;
    const int wmn = warp_id / kWarpsK;
    const int wn = wmn % kWarpsN;
    const int wm = wmn / kWarpsN;

    const int n_base = cta_n_base + wn * 8;
    const int m_base = cta_m_base + wm * kWarpM;
    const bool warp_active = (n_base < n && m_base < m);

    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const bool valid_m0 = warp_active && (m_base + g < m);
    const bool valid_m1 = (kWarpM == 16) && warp_active && (m_base + g + 8 < m);
    const uint4* __restrict__ x0_row = valid_m0 ? (x_base + static_cast<int64_t>(m_base + g) * k_vec) : x_base;
    const uint4* __restrict__ x1_row = valid_m1 ? (x_base + static_cast<int64_t>(m_base + g + 8) * k_vec) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    const int k_tiles = k_vec >> 3;
    const int kt_begin = (k_tiles * rank) / kClusterK;
    const int kt_end = (k_tiles * (rank + 1)) / kClusterK;
    const int kv_begin = kt_begin * 8;
    const int kv_end = kt_end * 8;
    constexpr int kVecStride = kWarpsK * 8;
    int kv = kv_begin + wk * 8 + t * 2;

    auto ld_w = [&](const uint4* ptr, uint4& a, uint4& b) {
        if constexpr (kWarpsM > 1) {
            ld_en_efl2_v8(ptr, a, b);
        } else {
            ld_na_ef_v8(ptr, a, b);
        }
    };

    if constexpr (kPdlWait) {
        // Prefetch first immutable weight chunk BEFORE ACQBULK (ZERO reads of X before ACQBULK!).
        uint4 wa_p, wb_p;
        const bool has_first = warp_active && (kv + 1 < kv_end);
        if (has_first) {
            ld_w(w_row + kv, wa_p, wb_p);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
            if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
            if constexpr (kWarpM == 16) {
                if (valid_m1) ld_el_v8(x1_row + kv, x1a, x1b);
                mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa_p, wb_p);
            } else {
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa_p, wb_p);
            }
            kv += kVecStride;
        }
    }

    if (warp_active) {
        #pragma unroll 1
        for (; kv + kVecStride + 1 < kv_end; kv += 2 * kVecStride) {
            uint4 wa0, wb0, wa1, wb1;
            ld_w(w_row + kv, wa0, wb0);
            ld_w(w_row + kv + kVecStride, wa1, wb1);
            uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
            if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
            if constexpr (kWarpM == 16) {
                if (valid_m1) ld_el_v8(x1_row + kv, x1a, x1b);
                mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa0, wb0);
            } else {
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa0, wb0);
            }
            if (valid_m0) ld_el_v8(x0_row + kv + kVecStride, x0a, x0b);
            if constexpr (kWarpM == 16) {
                if (valid_m1) ld_el_v8(x1_row + kv + kVecStride, x1a, x1b);
                mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa1, wb1);
            } else {
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa1, wb1);
            }
        }
        if (kv + 1 < kv_end) {
            uint4 wa, wb, x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
            ld_w(w_row + kv, wa, wb);
            if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
            if constexpr (kWarpM == 16) {
                if (valid_m1) ld_el_v8(x1_row + kv, x1a, x1b);
                mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb);
            } else {
                mma4_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, wa, wb);
            }
        }
    }

    if (warp_active) {
        s_red[wm][wn][wk][g][2 * t] = c0;
        s_red[wm][wn][wk][g][2 * t + 1] = c1;
        if constexpr (kWarpM == 16) {
            s_red[wm][wn][wk][g + 8][2 * t] = c2;
            s_red[wm][wn][wk][g + 8][2 * t + 1] = c3;
        }
    }
    __syncthreads();
    if (warp_active) {
        const int group_tid = wk * 32 + lane;
        constexpr int group_threads = kWarpsK * 32;
        constexpr int tile_elems = kWarpM * 8;
        for (int idx = group_tid; idx < tile_elems; idx += group_threads) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            float sum = s_red[wm][wn][0][rm][rn];
            #pragma unroll
            for (int kw = 1; kw < kWarpsK; ++kw) {
                sum += s_red[wm][wn][kw][rm][rn];
            }
            s_cta[wm * kWarpM + rm][wn * 8 + rn] = sum;
        }
    }

    cluster.sync();

    constexpr int kElemsPerRank = (kTotalElems + kClusterK - 1) / kClusterK;
    const int e_begin = rank * kElemsPerRank;
    const int e_end = min(kTotalElems, e_begin + kElemsPerRank);
    const float* local_f = &s_cta[0][0];

    for (int e = e_begin + threadIdx.x; e < e_end; e += blockDim.x) {
        const int rm = e / kCtaN;
        const int rn = e % kCtaN;
        if (cta_m_base + rm < m && cta_n_base + rn < n) {
            float sum = 0.0f;
            #pragma unroll
            for (int r_i = 0; r_i < kClusterK; ++r_i) {
                sum += cluster.map_shared_rank(local_f, r_i)[e];
            }
            y[static_cast<int64_t>(cta_m_base + rm) * n + (cta_n_base + rn)] =
                __float2bfloat16_rn(sum);
        }
    }
    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    cluster.sync();
}

// ============================================================================
// Portable SM120 cp.async + ldmatrix + cross-block shared-memory cooperative BF16 Tensor Core GEMM
// for M = 33..64, narrow-N wide-K (hc_down 272x8192, fhc_down 256x8192, 512x8192).
// - Strict IEEE FP32 accumulation (mma.sync.m16n8k16), zero BF16 partial rounding.
// - Zero workspace, zero splitKreduce launch, zero atomicAdd, 100% deterministic.
// - Portable cluster size (kClusterK <= 8), 0 bank conflicts (swiz8), 0 racecheck hazards,
//   STACK:0 LOCAL:0, zero erroneous evict-first global stores (STG.E.EF).
// ============================================================================

__device__ __forceinline__ uint32_t gemm_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void gemm_cp_async_ca_16(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void gemm_cp_async_cg_16_l128(
    uint32_t smem_addr, const void* gmem_ptr, int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void gemm_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int kPending>
__device__ __forceinline__ void gemm_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending) : "memory");
}

__device__ __forceinline__ void gemm_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
    ldmatrix_x4_b16(r0, r1, r2, r3, smem_addr);
}

__device__ __forceinline__ int gemm_swiz8(int row, int chunk) {
    return chunk ^ (row & 7);
}

template <int kBM, int kBN, int kWarpsM, int kWarpsN, int kStages, int kClusterK, int kMinBlocks>
__global__ __cluster_dims__(1, kClusterK, 1)
__launch_bounds__(kWarpsM * kWarpsN * 32, kMinBlocks)
void gemm_tc_cpasync_cluster_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    constexpr int kChunksK = 8; // BK = 64 BF16 = 128B = 1 full cache line per row
    constexpr int kSubK = 4;    // 64 / 16 = 4 mma.sync.m16n8k16 steps per stage
    constexpr int kWarps = kWarpsM * kWarpsN;
    constexpr int kThreads = kWarps * 32;
    constexpr int kMTiles = kBM / (kWarpsM * 16);
    constexpr int kNTiles = kBN / (kWarpsN * 8);
    constexpr int kTotalVec4 = (kBM * kBN) / 4;
    constexpr int kVec4PerRank = (kTotalVec4 + kClusterK - 1) / kClusterK;
    static_assert(kNTiles % 2 == 0, "kNTiles must be even for ldmatrix.x4 on W");
    static_assert(kVec4PerRank <= 32, "kVec4PerRank must fit in 1 warp");

    __shared__ uint4 sx[kStages][kBM][kChunksK];
    __shared__ uint4 sw[kStages][kBN][kChunksK];
    __shared__ alignas(16) float s_cta[kBM][kBN];
    __shared__ alignas(16) float4 s_part[kWarps][kVec4PerRank];

    const int cta_n_base = blockIdx.x * kBN;
    const int cta_m_base = blockIdx.z * kBM;
    if (cta_n_base >= n || cta_m_base >= m) {
        return;
    }

    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    const int rank = blockIdx.y; // 0 .. kClusterK - 1

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp_id / kWarpsN;
    const int wn = warp_id % kWarpsN;
    const int warp_m0 = wm * (kMTiles * 16);
    const int warp_n0 = wn * (kNTiles * 8);

    const int k_vec = k >> 3;
    const int k_tiles = k >> 6;
    const int kt_begin = (k_tiles * rank) / kClusterK;
    const int kt_end = (k_tiles * (rank + 1)) / kClusterK;
    const int num_kt = kt_end - kt_begin;

    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_u4 = reinterpret_cast<const uint4*>(w);

    constexpr int kXChunks = kBM * kChunksK;
    constexpr int kWChunks = kBN * kChunksK;
    constexpr int kXIters = (kXChunks + kThreads - 1) / kThreads;
    constexpr int kWIters = (kWChunks + kThreads - 1) / kThreads;

    auto issue_stage = [&](int stage, int kt) {
        const int kv_base = kt * kChunksK;
        #pragma unroll
        for (int it = 0; it < kXIters; ++it) {
            const int idx = it * kThreads + tid;
            if (idx < kXChunks) {
                const int r = idx >> 3;
                const int c = idx & 7;
                const uint32_t dst = gemm_smem_u32(&sx[stage][r][gemm_swiz8(r, c)]);
                const int gm = cta_m_base + r;
                const bool valid = (gm < m);
                const void* src =
                    x_u4 + static_cast<int64_t>(valid ? gm : 0) * k_vec + (kv_base + c);
                gemm_cp_async_ca_16(dst, src, valid ? 16 : 0);
            }
        }
        #pragma unroll
        for (int it = 0; it < kWIters; ++it) {
            const int idx = it * kThreads + tid;
            if (idx < kWChunks) {
                const int r = idx >> 3;
                const int c = idx & 7;
                const uint32_t dst = gemm_smem_u32(&sw[stage][r][gemm_swiz8(r, c)]);
                const int gn = cta_n_base + r;
                const bool valid = (gn < n);
                const void* src =
                    w_u4 + static_cast<int64_t>(valid ? gn : 0) * k_vec + (kv_base + c);
                gemm_cp_async_cg_16_l128(dst, src, valid ? 16 : 0);
            }
        }
        gemm_cp_async_commit();
    };

    float acc[kMTiles][kNTiles][4];
    #pragma unroll
    for (int tm = 0; tm < kMTiles; ++tm) {
        #pragma unroll
        for (int tn = 0; tn < kNTiles; ++tn) {
            acc[tm][tn][0] = 0.0f;
            acc[tm][tn][1] = 0.0f;
            acc[tm][tn][2] = 0.0f;
            acc[tm][tn][3] = 0.0f;
        }
    }

    int kt_issue = kt_begin;
    #pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (kt_issue < kt_end) {
            issue_stage(s, kt_issue++);
        } else {
            gemm_cp_async_commit();
        }
    }

    const int a_r_off = lane & 15;
    const int a_c_off = (lane >> 4) & 1;
    const int b_tile_off = (lane >> 4) * 8;
    const int b_r_off = lane & 7;
    const int b_c_off = (lane >> 3) & 1;

    int smem_read = 0;
    int smem_write = kStages - 1;

    #pragma unroll 1
    for (int step = 0; step < num_kt; ++step) {
        gemm_cp_async_wait<kStages - 2>();
        __syncthreads();

        if (kt_issue < kt_end) {
            issue_stage(smem_write, kt_issue++);
        } else {
            gemm_cp_async_commit();
        }

        #pragma unroll
        for (int ks = 0; ks < kSubK; ++ks) {
            uint32_t a_reg[kMTiles][4];
            #pragma unroll
            for (int tm = 0; tm < kMTiles; ++tm) {
                const int r = warp_m0 + tm * 16 + a_r_off;
                const int c = ks * 2 + a_c_off;
                gemm_ldmatrix_x4(a_reg[tm][0], a_reg[tm][1], a_reg[tm][2], a_reg[tm][3],
                                 gemm_smem_u32(&sx[smem_read][r][gemm_swiz8(r, c)]));
            }
            #pragma unroll
            for (int tn = 0; tn < kNTiles; tn += 2) {
                const int r = warp_n0 + tn * 8 + b_tile_off + b_r_off;
                const int c = ks * 2 + b_c_off;
                uint32_t b0, b1, b2, b3;
                gemm_ldmatrix_x4(b0, b1, b2, b3,
                                 gemm_smem_u32(&sw[smem_read][r][gemm_swiz8(r, c)]));
                #pragma unroll
                for (int tm = 0; tm < kMTiles; ++tm) {
                    mma_m16n8k16_bf16_f32(
                        acc[tm][tn][0], acc[tm][tn][1], acc[tm][tn][2], acc[tm][tn][3],
                        a_reg[tm][0], a_reg[tm][1], a_reg[tm][2], a_reg[tm][3], b0, b1);
                    mma_m16n8k16_bf16_f32(
                        acc[tm][tn + 1][0], acc[tm][tn + 1][1], acc[tm][tn + 1][2], acc[tm][tn + 1][3],
                        a_reg[tm][0], a_reg[tm][1], a_reg[tm][2], a_reg[tm][3], b2, b3);
                }
            }
        }
        smem_read = (smem_read + 1 == kStages) ? 0 : (smem_read + 1);
        smem_write = (smem_write + 1 == kStages) ? 0 : (smem_write + 1);
    }

    // Separate s_cta eliminates post-loop cp_async_wait<0> and __syncthreads() before cluster.sync().
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int tm = 0; tm < kMTiles; ++tm) {
        const int r0 = warp_m0 + tm * 16 + g;
        #pragma unroll
        for (int tn = 0; tn < kNTiles; ++tn) {
            const int c0 = warp_n0 + tn * 8 + 2 * t;
            s_cta[r0][c0]         = acc[tm][tn][0];
            s_cta[r0][c0 + 1]     = acc[tm][tn][1];
            s_cta[r0 + 8][c0]     = acc[tm][tn][2];
            s_cta[r0 + 8][c0 + 1] = acc[tm][tn][3];
        }
    }

    // Cluster-wide parallel 128-bit float4 cross-block shared-memory reduction (deterministic fixed rank order 0..kClusterK-1).
    cluster.sync();
    const int v_start = rank * kVec4PerRank;
    const int v_end = min(kTotalVec4, v_start + kVec4PerRank);
    const int v_count = max(0, v_end - v_start);
    const float4* local_v4 = reinterpret_cast<const float4*>(&s_cta[0][0]);

    if (lane < v_count) {
        const int vi = v_start + lane;
        const int r_begin = (kClusterK * warp_id) / kWarps;
        const int r_end = (kClusterK * (warp_id + 1)) / kWarps;
        float4 part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int r = r_begin; r < r_end; ++r) {
            const float4 v = cluster.map_shared_rank(local_v4, r)[vi];
            part.x += v.x;
            part.y += v.y;
            part.z += v.z;
            part.w += v.w;
        }
        s_part[warp_id][lane] = part;
    }
    __syncthreads();
    if (warp_id == 0 && lane < v_count) {
        const int vi = v_start + lane;
        const int elem = vi * 4;
        const int rm = cta_m_base + (elem / kBN);
        const int cn = elem % kBN;
        if (rm < m && cta_n_base + cn < n) {
            float4 sum = s_part[0][lane];
            #pragma unroll
            for (int w_i = 1; w_i < kWarps; ++w_i) {
                const float4 p = s_part[w_i][lane];
                sum.x += p.x;
                sum.y += p.y;
                sum.z += p.z;
                sum.w += p.w;
            }
            const int gn = cta_n_base + cn;
            __nv_bfloat16* y_ptr = y + static_cast<int64_t>(rm) * n + gn;
            const bool aligned8 = ((reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u);
            if (aligned8 && gn + 3 < n) {
                const __nv_bfloat162 p0 = __floats2bfloat162_rn(sum.x, sum.y);
                const __nv_bfloat162 p1 = __floats2bfloat162_rn(sum.z, sum.w);
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&p0);
                packed.y = *reinterpret_cast<const uint32_t*>(&p1);
                *reinterpret_cast<uint2*>(y_ptr) = packed;
            } else {
                y_ptr[0] = __float2bfloat16_rn(sum.x);
                if (gn + 1 < n) y_ptr[1] = __float2bfloat16_rn(sum.y);
                if (gn + 2 < n) y_ptr[2] = __float2bfloat16_rn(sum.z);
                if (gn + 3 < n) y_ptr[3] = __float2bfloat16_rn(sum.w);
            }
        }
    }
    cluster.sync();
}


template <int kClusterK, bool kPdlWait, typename KernelFn>
void launch_tc_cluster_ex(
    KernelFn kernel,
    dim3 grid,
    int block_x,
    cudaStream_t stream,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k) {
    cudaLaunchAttribute attrs[2]{};
    int num_attrs = 0;
    attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
    attrs[num_attrs].val.clusterDim.x = 1;
    attrs[num_attrs].val.clusterDim.y = static_cast<unsigned int>(kClusterK);
    attrs[num_attrs].val.clusterDim.z = 1;
    ++num_attrs;
    if constexpr (kPdlWait) {
        attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++num_attrs;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(static_cast<unsigned int>(block_x));
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = num_attrs;
    Q4_CHECK(cudaLaunchKernelEx(&cfg, kernel, x, w, y, m, n, k));
}

template <bool kPdlWait, bool kPdlTrigger>
void dispatch_smallm_tc_m1_8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    const GemvPlan& plan,
    cudaStream_t stream) {
    auto launch = [&](auto kernel, int grid_x, int block_x) {
        if constexpr (kPdlWait) {
            launch_tc_pdl_ex(
                kernel, dim3(static_cast<unsigned int>(grid_x)), block_x, stream,
                x, w, y, plan.m, plan.n, plan.k);
        } else {
            kernel<<<grid_x, block_x, 0, stream>>>(x, w, y, plan.m, plan.n, plan.k);
            Q4_CHECK_CUDA_LAUNCH();
        }
    };

    if (plan.tc_warps_n == 4 && plan.warps_per_row == 1) {
        const int grid_n = (plan.n + 31) / 32;
        launch(gemm_smallm_tc_coop_kernel<4, 1, 4, false, kPdlWait, kPdlTrigger>, grid_n, 128);
        return;
    }

    const int grid_n = (plan.n + 7) / 8;
    switch (plan.warps_per_row) {
        case 2:
            launch(gemm_smallm_tc_coop_kernel<1, 2, 6, false, kPdlWait, kPdlTrigger>, grid_n, 64);
            return;
        case 4:
            launch(gemm_smallm_tc_coop_kernel<1, 4, 4, false, kPdlWait, kPdlTrigger>, grid_n, 128);
            return;
        case 8:
            launch(gemm_smallm_tc_coop_kernel<1, 8, 3, false, kPdlWait, kPdlTrigger>, grid_n, 256);
            return;
        case 16:
            if constexpr (kPdlWait && kPdlTrigger) {
                if (plan.m >= 5 && (reinterpret_cast<uintptr_t>(y) & 3u) == 0u) {
                    if ((plan.n == 12352 || plan.n == 9856) && plan.k == 2048) {
                        return launch(gemm_tc_ar16_projection_kernel<8, 2048, kPdlWait, kPdlTrigger>, grid_n, 512);
                    }
                    if (plan.n == 2048 && plan.k == 4096) {
                        return launch(gemm_tc_ar16_projection_kernel<8, 4096, kPdlWait, kPdlTrigger>, grid_n, 512);
                    }
                }
            }
            if (plan.n <= 512 && plan.k >= 4096) {
                // Use two warps to hide K=8192 memory latency on hc_down and fhc_down.
                launch(gemm_smallm_tc_coop_kernel<1, 16, 2, false, kPdlWait, kPdlTrigger>, grid_n, 512);
            } else {
                // Unroll-1 REG:38 unlocks 3 CTAs/SM = 48 warps/SM (100% occupancy) and strictly beats
                // REG:64 2x-W across out_proj, sh_gate_up, qsa_idx, router, df2_qkv, qkv, ple_kv, qkvz.
                launch(gemm_smallm_tc_coop_kernel<1, 16, 1, true, kPdlWait, kPdlTrigger>, grid_n, 512);
            }
            return;
        default:
            launch(gemm_smallm_tc_coop_kernel<1, 8, 3, false, kPdlWait, kPdlTrigger>, grid_n, 256);
            return;
    }
}

template <bool kPdlWait, bool kPdlTrigger>
void dispatch_smallm_tc_m9_32(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    const GemvPlan& plan,
    cudaStream_t stream,
    int num_sms = 0) {
    // hc_down / fhc_down (n <= 512, k >= 4096): portable Cluster-DSMEM C=8 WITH full PDL wait/trigger!
    if (plan.m <= 32 && plan.n <= 512 && plan.k >= 4096) {
        const dim3 cgrid((plan.n + 7) / 8, 8, 1);
        if (plan.m <= 16) {
            launch_tc_cluster_ex<8, kPdlWait>(
                gemm_tc_cluster_v8_kernel<16, 1, 1, 4, 8, 4, kPdlWait, kPdlTrigger>,
                cgrid, 128, stream, x, w, y, plan.m, plan.n, plan.k);
        } else {
            launch_tc_cluster_ex<8, kPdlWait>(
                gemm_tc_cluster_v8_kernel<32, 2, 1, 4, 8, 2, kPdlWait, kPdlTrigger>,
                cgrid, 256, stream, x, w, y, plan.m, plan.n, plan.k);
        }
        return;
    }

    auto launch = [&](auto kernel, dim3 grid, int block_x) {
        if constexpr (kPdlWait) {
            launch_tc_pdl_ex(kernel, grid, block_x, stream, x, w, y, plan.m, plan.n, plan.k);
        } else {
            kernel<<<grid, block_x, 0, stream>>>(x, w, y, plan.m, plan.n, plan.k);
            Q4_CHECK_CUDA_LAUNCH();
        }
    };
    const int sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count(kSm120DefaultSms);
    const dim3 grid(plan.grid_n, plan.grid_m);
    const int wm = plan.tc_warps_m;
    const int wn = plan.tc_warps_n;
    const int wk = plan.warps_per_row;
    const int mt = plan.tc_warp_mtiles;
    const int nt = plan.tc_warp_ntiles;
    const int ctas = plan.grid_n * plan.grid_m;
    auto want_occ4 = [sms](int n_ctas) noexcept {
        const int w4 = (n_ctas + 4 * sms - 1) / (4 * sms);
        const int w3 = (n_ctas + 3 * sms - 1) / (3 * sms);
        return w4 < w3;
    };
    if (wm == 1 && wn == 1 && wk == 16 && mt == 1 && nt == 1) {
        if (ctas <= sms) {
            launch(gemm_tc_2dwarp_kernel<1, 1, 16, 1, 1, 1, false, true, kPdlWait, kPdlTrigger>,
                   grid, 512);
        } else {
            launch(gemm_tc_2dwarp_kernel<1, 1, 16, 1, 1, 2, false, true, kPdlWait, kPdlTrigger>,
                   grid, 512);
        }
        return;
    }
    if (wm == 1 && wn == 2 && wk == 8 && mt == 1 && nt == 1) {
        if (ctas <= sms) {
            launch(gemm_tc_2dwarp_kernel<1, 2, 8, 1, 1, 1, false, true, kPdlWait, kPdlTrigger>,
                   grid, 512);
        } else {
            launch(gemm_tc_2dwarp_kernel<1, 2, 8, 1, 1, 2, false, true, kPdlWait, kPdlTrigger>,
                   grid, 512);
        }
        return;
    }
    if (wm == 2 && wn == 2 && wk == 4 && mt == 1 && nt == 1) {
        if (ctas <= sms) {
            launch(gemm_tc_2dwarp_kernel<2, 2, 4, 1, 1, 1, false, true, kPdlWait, kPdlTrigger>,
                   grid, 512);
        } else {
            launch(gemm_tc_2dwarp_kernel<2, 2, 4, 1, 1, 2, false, true, kPdlWait, kPdlTrigger>,
                   grid, 512);
        }
        return;
    }
    if (wm == 1 && wn == 2 && wk == 4 && mt == 1 && nt == 1) {
        if (want_occ4(ctas)) {
            launch(gemm_tc_2dwarp_kernel<1, 2, 4, 1, 1, 4, false, true, kPdlWait, kPdlTrigger>,
                   grid, 256);
        } else {
            launch(gemm_tc_2dwarp_kernel<1, 2, 4, 1, 1, 3, false, true, kPdlWait, kPdlTrigger>,
                   grid, 256);
        }
        return;
    }
    if (wm == 1 && wn == 2 && wk == 4 && mt == 1 && nt == 2) {
        launch(gemm_tc_2dwarp_kernel<1, 2, 4, 1, 2, 2, false, true, kPdlWait, kPdlTrigger>,
               grid, 256);
        return;
    }
    if (wm == 2 && wn == 1 && wk == 4 && mt == 1 && nt == 1) {
        if (want_occ4(ctas)) {
            launch(gemm_tc_2dwarp_kernel<2, 1, 4, 1, 1, 4, false, true, kPdlWait, kPdlTrigger>,
                   grid, 256);
        } else {
            launch(gemm_tc_2dwarp_kernel<2, 1, 4, 1, 1, 3, false, true, kPdlWait, kPdlTrigger>,
                   grid, 256);
        }
        return;
    }
    if (wm == 1 && wn == 4 && wk == 1 && mt == 1 && nt == 1) {
        launch(gemm_tc_2dwarp_kernel<1, 4, 1, 1, 1, 4, false, true, kPdlWait, kPdlTrigger>,
               grid, 128);
        return;
    }
    if (wm == 2 && wn == 2 && wk == 1 && mt == 1 && nt == 2) {
        const dim3 g41((plan.n + 15) / 16, (plan.m + 63) / 64);
        launch(gemm_tc_2dwarp_kernel<4, 1, 1, 1, 2, 3, false, true, kPdlWait, kPdlTrigger>,
               g41, 128);
        return;
    }
    const dim3 fb_grid((plan.n + 15) / 16, (plan.m + 15) / 16);
    launch(gemm_tc_2dwarp_kernel<1, 2, 8, 1, 1, 2, false, true, kPdlWait, kPdlTrigger>,
           fb_grid, 512);
}


} // namespace

void dispatch_smallm_tc_pdl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    const GemvPlan& plan,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    if (plan.m > 8) {
        if (pdl_wait && pdl_trigger) {
            dispatch_smallm_tc_m9_32<true, true>(x, w, y, plan, stream, num_sms);
        } else if (pdl_wait) {
            dispatch_smallm_tc_m9_32<true, false>(x, w, y, plan, stream, num_sms);
        } else if (pdl_trigger) {
            dispatch_smallm_tc_m9_32<false, true>(x, w, y, plan, stream, num_sms);
        } else {
            dispatch_smallm_tc_m9_32<false, false>(x, w, y, plan, stream, num_sms);
        }
        return;
    }
    if (pdl_wait && pdl_trigger) {
        dispatch_smallm_tc_m1_8<true, true>(x, w, y, plan, stream);
    } else if (pdl_wait) {
        dispatch_smallm_tc_m1_8<true, false>(x, w, y, plan, stream);
    } else if (pdl_trigger) {
        dispatch_smallm_tc_m1_8<false, true>(x, w, y, plan, stream);
    } else {
        dispatch_smallm_tc_m1_8<false, false>(x, w, y, plan, stream);
    }
}


void dispatch_smallm_tc(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    const GemvPlan& plan,
    cudaStream_t stream,
    int num_sms) {
    auto launch_tc = [&](auto kernel, dim3 g, int blk) {
        kernel<<<g, blk, 0, stream>>>(x, w, y, plan.m, plan.n, plan.k);
        Q4_CHECK_CUDA_LAUNCH();
    };
    if (plan.tc_cluster_k > 1) {
        const dim3 grid(plan.grid_n, plan.tc_cluster_k, plan.grid_m);
        if (plan.tc_warps_n == 1 && plan.tc_cluster_k == 8) {
            launch_tc(gemm_tc_cpasync_cluster_kernel<32, 16, 2, 1, 5, 8, 2>, grid, 64);
            return;
        }
        if (plan.tc_warps_n == 1 && plan.tc_cluster_k == 4) {
            launch_tc(gemm_tc_cpasync_cluster_kernel<32, 16, 2, 1, 5, 4, 2>, grid, 64);
            return;
        }
        if (plan.tc_warps_n == 2 && plan.tc_cluster_k == 8) {
            launch_tc(gemm_tc_cpasync_cluster_kernel<32, 32, 2, 2, 5, 8, 2>, grid, 128);
            return;
        }
    }
    if (plan.m > 8) {
        // hc_down / fhc_down (n <= 512, k >= 4096): portable Cluster-DSMEM C=8 saturates all 188 SMs!
        if (plan.m <= 32 && plan.n <= 512 && plan.k >= 4096) {
            const dim3 cgrid((plan.n + 7) / 8, 8, 1);
            if (plan.m <= 16) {
                launch_tc(gemm_tc_cluster_v8_kernel<16, 1, 1, 4, 8, 4>, cgrid, 128);
            } else {
                launch_tc(gemm_tc_cluster_v8_kernel<32, 2, 1, 4, 8, 2>, cgrid, 256);
            }
            return;
        }
        const int sms = (num_sms > 0) ? num_sms : q4_get_device_sm_count(kSm120DefaultSms);
        const dim3 grid(plan.grid_n, plan.grid_m);
        const int ctas = plan.grid_n * plan.grid_m;
        auto want_occ4 = [sms](int n_ctas) noexcept {
            const int w4 = (n_ctas + 4 * sms - 1) / (4 * sms);
            const int w3 = (n_ctas + 3 * sms - 1) / (3 * sms);
            return w4 < w3;
        };
        const int wm = plan.tc_warps_m;
        const int wn = plan.tc_warps_n;
        const int wk = plan.warps_per_row;
        const int mt = plan.tc_warp_mtiles;
        const int nt = plan.tc_warp_ntiles;
        const bool l2w = plan.tc_keep_l2_w;
        if (wm == 1 && wn == 1 && wk == 16 && mt == 1 && nt == 1) {
            if (ctas <= sms) {
                launch_tc(gemm_tc_2dwarp_kernel<1, 1, 16, 1, 1, 1, false, true>, grid, 512);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<1, 1, 16, 1, 1, 2, false, true>, grid, 512);
            }
            return;
        }
        if (wm == 1 && wn == 2 && wk == 8 && mt == 1 && nt == 1) {
            if (ctas <= sms) {
                launch_tc(gemm_tc_2dwarp_kernel<1, 2, 8, 1, 1, 1, false, true>, grid, 512);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<1, 2, 8, 1, 1, 2, false, true>, grid, 512);
            }
            return;
        }
        if (wm == 1 && wn == 2 && wk == 8 && mt == 2 && nt == 1 && l2w) {
            launch_tc(gemm_tc_2dwarp_kernel<1, 2, 8, 2, 1, 1, true, true>, grid, 512);
            return;
        }
        if (wm == 2 && wn == 2 && wk == 4 && mt == 1 && nt == 1) {
            if (ctas <= sms) {
                launch_tc(gemm_tc_2dwarp_kernel<2, 2, 4, 1, 1, 1, false, true>, grid, 512);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<2, 2, 4, 1, 1, 2, false, true>, grid, 512);
            }
            return;
        }
        if (wm == 2 && wn == 2 && wk == 4 && mt == 2 && nt == 1) {
            launch_tc(gemm_tc_2dwarp_kernel<2, 2, 4, 2, 1, 1, false, true>, grid, 512);
            return;
        }
        if (wm == 1 && wn == 2 && wk == 4 && mt == 1 && nt == 1) {
            if (want_occ4(ctas)) {
                launch_tc(gemm_tc_2dwarp_kernel<1, 2, 4, 1, 1, 4, false, true>, grid, 256);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<1, 2, 4, 1, 1, 3, false, true>, grid, 256);
            }
            return;
        }
        if (wm == 1 && wn == 2 && wk == 4 && mt == 1 && nt == 2) {
            launch_tc(gemm_tc_2dwarp_kernel<1, 2, 4, 1, 2, 2, false, true>, grid, 256);
            return;
        }
        if (wm == 1 && wn == 2 && wk == 4 && mt == 2 && nt == 2) {
            launch_tc(gemm_tc_2dwarp_kernel<1, 2, 4, 2, 2, 1, false, true>, grid, 256);
            return;
        }
        if (wm == 1 && wn == 4 && wk == 1 && mt == 1 && nt == 1) {
            launch_tc(gemm_tc_2dwarp_kernel<1, 4, 1, 1, 1, 4, false, true>, grid, 128);
            return;
        }
        if (wm == 2 && wn == 2 && wk == 1 && mt == 1 && nt == 2) {
            // Use 4x1x1n2 without shared memory for hc_up (8192x256) at M=17..32.
            const dim3 g41((plan.n + 15) / 16, (plan.m + 63) / 64);
            launch_tc(gemm_tc_2dwarp_kernel<4, 1, 1, 1, 2, 3, false, true>, g41, 128);
            return;
        }
        if (wm == 4 && wn == 2 && wk == 2 && mt == 1 && nt == 1) {
            if (ctas <= sms) {
                launch_tc(gemm_tc_2dwarp_kernel<4, 2, 2, 1, 1, 1, false, true>, grid, 512);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<4, 2, 2, 1, 1, 2, false, true>, grid, 512);
            }
            return;
        }
        if (wm == 2 && wn == 2 && wk == 2 && mt == 1 && nt == 2) {
            launch_tc(gemm_tc_2dwarp_kernel<2, 2, 2, 1, 2, 2, false, false>, grid, 256);
            return;
        }
        if (wm == 2 && wn == 2 && wk == 2 && mt == 2 && nt == 1) {
            launch_tc(gemm_tc_2dwarp_kernel<2, 2, 2, 2, 1, 2, false, true>, grid, 256);
            return;
        }
        if (wm == 2 && wn == 1 && wk == 4 && mt == 1 && nt == 1) {
            if (want_occ4(ctas)) {
                launch_tc(gemm_tc_2dwarp_kernel<2, 1, 4, 1, 1, 4, false, true>, grid, 256);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<2, 1, 4, 1, 1, 3, false, true>, grid, 256);
            }
            return;
        }
        if (wm == 4 && wn == 1 && wk == 2 && mt == 1 && nt == 1) {
            if (want_occ4(ctas)) {
                launch_tc(gemm_tc_2dwarp_kernel<4, 1, 2, 1, 1, 4, false, true>, grid, 256);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<4, 1, 2, 1, 1, 3, false, true>, grid, 256);
            }
            return;
        }
        if (wm == 4 && wn == 2 && wk == 1 && mt == 1 && nt == 1) {
            if (want_occ4(ctas)) {
                launch_tc(gemm_tc_2dwarp_kernel<4, 2, 1, 1, 1, 4, false, true>, grid, 256);
            } else {
                launch_tc(gemm_tc_2dwarp_kernel<4, 2, 1, 1, 1, 3, false, true>, grid, 256);
            }
            return;
        }
        if (wm == 4 && wn == 1 && wk == 1 && mt == 1 && nt == 2) {
            launch_tc(gemm_tc_2dwarp_kernel<4, 1, 1, 1, 2, 3, false, true>, grid, 128);
            return;
        }
        if (wm == 4 && wn == 2 && wk == 1 && mt == 1 && nt == 2) {
            launch_tc(gemm_tc_2dwarp_kernel<4, 2, 1, 1, 2, 2, false, true>, grid, 256);
            return;
        }
        if (wm == 3 && wn == 1 && wk == 2 && mt == 1 && nt == 2) {
            launch_tc(gemm_tc_2dwarp_kernel<3, 1, 2, 1, 2, 2, false, true>, grid, 192);
            return;
        }
        if (wm == 2 && wn == 1 && wk == 2 && mt == 2 && nt == 2) {
            launch_tc(gemm_tc_2dwarp_kernel<2, 1, 2, 2, 2, 2, false, true>, grid, 128);
            return;
        }
        // Safe fallback for custom manual 2D plans.
        const dim3 fb_grid((plan.n + 15) / 16, (plan.m + 15) / 16);
        launch_tc(gemm_tc_2dwarp_kernel<1, 2, 8, 1, 1, 2, false, true>, fb_grid, 512);
        return;
    }

    dispatch_smallm_tc_m1_8<false, false>(x, w, y, plan, stream);
}


void dispatch_tc_ar16_batched_verify(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    int grid_n,
    int eff_sms,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    // Bypass the normal M>8 cluster path for HC down. Its K
    // partition differs even when the plan reports 16 warps.
    // Each warp reuses its W fragment for one or two M tiles.
    auto run = [&]<bool Wait, bool Trigger>() {
        auto launch = [&](auto kernel) {
            if constexpr (Wait) {
                launch_tc_pdl_ex(kernel, dim3(grid_n), 512, stream, x, w, y, m, n, k);
            } else {
                kernel<<<grid_n, 512, 0, stream>>>(x, w, y, m, n, k);
                Q4_CHECK_CUDA_LAUNCH();
            }
        };
        if constexpr (!Wait && !Trigger) {
            if (m >= 20 && (reinterpret_cast<uintptr_t>(y) & 3u) == 0u) {
                if ((n == 12352 || n == 9856) && k == 2048) {
                    return launch(gemm_tc_ar16_projection_kernel<32, 2048, Wait, Trigger>);
                }
                if (n == 2048 && k == 4096) {
                    return launch(gemm_tc_ar16_projection_kernel<32, 4096, Wait, Trigger>);
                }
            }
        }
        if (m > 16) {
            launch(gemm_tc_2dwarp_kernel<1, 1, 16, 2, 1, 1, false, true, Wait, Trigger>);
        } else if (grid_n <= eff_sms) {
            launch(gemm_tc_2dwarp_kernel<1, 1, 16, 1, 1, 1, false, true, Wait, Trigger>);
        } else {
            launch(gemm_tc_2dwarp_kernel<1, 1, 16, 1, 1, 2, false, true, Wait, Trigger>);
        }
    };
    if (pdl_wait && pdl_trigger) return run.template operator()<true, true>();
    if (pdl_wait) return run.template operator()<true, false>();
    if (pdl_trigger) return run.template operator()<false, true>();
    return run.template operator()<false, false>();
}

namespace {

// Fast device SwiGLU matching unfused BF16 GEMM + dense SwiGLU semantics via SFU EX2 + RCP
// (zero external library calls, strict FP32 evaluation after BF16 rounding of gate & up).
__device__ __forceinline__ float swiglu_tc_from_accs(float gate_f32, float up_f32) {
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

// Fused SM120 BF16 Tensor Core Gate+Up + SwiGLU for M = 1..8 (strict FP32 accum, zero TF32).
// Streams w_gate and w_up once via 256-bit ld_na_ef_v8 while reusing hot X in L1 (ld_el_v8),
// eliminating separate up GEMM launch, SwiGLU launch, and [M, 2N] DRAM round-trip.
template <int kWarpsK, int kMinBlocks, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(kWarpsK * 32, kMinBlocks)
void gemm_smallm_tc_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    alignas(16) __shared__ float s_red_g[kWarpsK][8][8];
    alignas(16) __shared__ float s_red_u[kWarpsK][8][8];

    const int n_base = blockIdx.x * 8;
    if (n_base >= n) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int wk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ wg_base = reinterpret_cast<const uint4*>(w_gate);
    const uint4* __restrict__ wu_base = reinterpret_cast<const uint4*>(w_up);

    const bool valid_m0 = (g < m);
    const uint4* __restrict__ x0_row = valid_m0 ? (x_base + static_cast<int64_t>(g) * k_vec) : x_base;
    const int r = n_base + g;
    const int64_t w_off = static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;
    const uint4* __restrict__ wg_row = wg_base + w_off;
    const uint4* __restrict__ wu_row = wu_base + w_off;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = wk * 8 + t * 2;

    if constexpr (kPdlWait) {
        uint4 wga{0, 0, 0, 0}, wgb{0, 0, 0, 0};
        uint4 wua{0, 0, 0, 0}, wub{0, 0, 0, 0};
        const bool has_first = (kv + 1 < k_vec);
        if (has_first) {
            ld_na_ef_v8(wg_row + kv, wga, wgb);
            ld_na_ef_v8(wu_row + kv, wua, wub);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
            if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
            mma4_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, wga, wgb);
            mma4_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, wua, wub);
            kv += kVecStride;
            #pragma unroll 1
            for (; kv + 1 < k_vec; kv += kVecStride) {
                ld_na_ef_v8(wg_row + kv, wga, wgb);
                ld_na_ef_v8(wu_row + kv, wua, wub);
                if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
                mma4_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, wga, wgb);
                mma4_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, wua, wub);
            }
        }
    } else {
        #pragma unroll 1
        for (; kv + 1 < k_vec; kv += kVecStride) {
            uint4 wga, wgb, wua, wub;
            uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
            ld_na_ef_v8(wg_row + kv, wga, wgb);
            ld_na_ef_v8(wu_row + kv, wua, wub);
            if (valid_m0) ld_el_v8(x0_row + kv, x0a, x0b);
            mma4_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, wga, wgb);
            mma4_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, wua, wub);
        }
    }

    s_red_g[wk][g][2 * t] = cg0;
    s_red_g[wk][g][2 * t + 1] = cg1;
    s_red_u[wk][g][2 * t] = cu0;
    s_red_u[wk][g][2 * t + 1] = cu1;

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    const int tid = threadIdx.x;
    if (tid < 64) {
        const int rm = tid >> 3;
        const int rn = tid & 7;
        if (rm < m && n_base + rn < n) {
            float sum_g = s_red_g[0][rm][rn];
            float sum_u = s_red_u[0][rm][rn];
            #pragma unroll
            for (int kw = 1; kw < kWarpsK; ++kw) {
                sum_g += s_red_g[kw][rm][rn];
                sum_u += s_red_u[kw][rm][rn];
            }
            y[static_cast<int64_t>(rm) * n + (n_base + rn)] =
                __float2bfloat16_rn(swiglu_tc_from_accs(sum_g, sum_u));
        }
    }
}

// Fused 2D warp-tiled SM120 BF16 Tensor Core Gate+Up + SwiGLU for M >= 9 (strict FP32 accum).
// Each block computes (kWarpsM * 16) x 8 output elements across kWarpsK cooperating K-warps.
// - M = 9..16:  kWarpsM = 1, kWarpsK = 8 (256 threads, 8 KiB SMEM, 2-3 CTAs/SM).
// - M >= 17:    kWarpsM = 2, kWarpsK = 4 (256 threads, 8 KiB SMEM, 2-3 CTAs/SM, shares W in L1).
template <int kWarpsM, int kWarpsK, int kMinBlocks, bool kPdlWait = false, bool kPdlTrigger = false>
__global__ __launch_bounds__(kWarpsM * kWarpsK * 32, kMinBlocks)
void gemm_tc_2dwarp_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k) {
    constexpr int kCtaM = kWarpsM * 16;
    alignas(16) __shared__ float s_red_g[kWarpsM][kWarpsK][16][8];
    alignas(16) __shared__ float s_red_u[kWarpsM][kWarpsK][16][8];

    const int n_base = blockIdx.x * 8;
    const int cta_m_base = blockIdx.y * kCtaM;
    if (n_base >= n || cta_m_base >= m) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wk = warp_id % kWarpsK;
    const int wm = warp_id / kWarpsK;
    const int m_base = cta_m_base + wm * 16;
    const bool warp_active = (m_base < m);

    const int k_vec = k >> 3;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ wg_base = reinterpret_cast<const uint4*>(w_gate);
    const uint4* __restrict__ wu_base = reinterpret_cast<const uint4*>(w_up);

    const int r0 = m_base + g;
    const int r1 = r0 + 8;
    const bool valid_m0 = warp_active && (r0 < m);
    const bool valid_m1 = warp_active && (r1 < m);
    const uint4* __restrict__ x0_row = valid_m0 ? (x_base + static_cast<int64_t>(r0) * k_vec) : x_base;
    const uint4* __restrict__ x1_row = valid_m1 ? (x_base + static_cast<int64_t>(r1) * k_vec) : x_base;

    const int rn = n_base + g;
    const int64_t w_off = static_cast<int64_t>(rn < n ? rn : (n - 1)) * k_vec;
    const uint4* __restrict__ wg_row = wg_base + w_off;
    const uint4* __restrict__ wu_row = wu_base + w_off;

    auto ld_w = [&](const uint4* ptr, uint4& a, uint4& b) {
        if constexpr (kWarpsM > 1) {
            ld_en_efl2_128b_v8(ptr, a, b);
        } else {
            ld_na_ef_128b_v8(ptr, a, b);
        }
    };
    auto ld_x = [&](const uint4* ptr, uint4& a, uint4& b) {
        if constexpr (kWarpsM == 1) {
            ld_el_v8(ptr, a, b);
        } else {
            ld_ca_v8(ptr, a, b);
        }
    };

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = wk * 8 + t * 2;

    if constexpr (kPdlWait) {
        uint4 wga{0, 0, 0, 0}, wgb{0, 0, 0, 0};
        uint4 wua{0, 0, 0, 0}, wub{0, 0, 0, 0};
        const bool has_first = warp_active && (kv + 1 < k_vec);
        if (has_first) {
            ld_w(wg_row + kv, wga, wgb);
            ld_w(wu_row + kv, wua, wub);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
            if (valid_m0) ld_x(x0_row + kv, x0a, x0b);
            if (valid_m1) ld_x(x1_row + kv, x1a, x1b);
            mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, wga, wgb);
            mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, wua, wub);
            kv += kVecStride;
            #pragma unroll 1
            for (; kv + 1 < k_vec; kv += kVecStride) {
                ld_w(wg_row + kv, wga, wgb);
                ld_w(wu_row + kv, wua, wub);
                if (valid_m0) ld_x(x0_row + kv, x0a, x0b);
                if (valid_m1) ld_x(x1_row + kv, x1a, x1b);
                mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, wga, wgb);
                mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, wua, wub);
            }
        }
    } else if (warp_active) {
        #pragma unroll 1
        for (; kv + 1 < k_vec; kv += kVecStride) {
            uint4 wga, wgb, wua, wub;
            uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
            ld_w(wg_row + kv, wga, wgb);
            ld_w(wu_row + kv, wua, wub);
            if (valid_m0) ld_x(x0_row + kv, x0a, x0b);
            if (valid_m1) ld_x(x1_row + kv, x1a, x1b);
            mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, wga, wgb);
            mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, wua, wub);
        }
    }

    if (warp_active) {
        s_red_g[wm][wk][g][2 * t] = cg0;
        s_red_g[wm][wk][g][2 * t + 1] = cg1;
        s_red_g[wm][wk][g + 8][2 * t] = cg2;
        s_red_g[wm][wk][g + 8][2 * t + 1] = cg3;
        s_red_u[wm][wk][g][2 * t] = cu0;
        s_red_u[wm][wk][g][2 * t + 1] = cu1;
        s_red_u[wm][wk][g + 8][2 * t] = cu2;
        s_red_u[wm][wk][g + 8][2 * t + 1] = cu3;
    }

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    if (warp_active) {
        const int group_tid = wk * 32 + lane;
        if (group_tid < 32) {
            const int rm = group_tid >> 1;
            const int cn = (group_tid & 1) << 2;
            const int gm = m_base + rm;
            const int gn = n_base + cn;
            if (gm < m && gn < n) {
                float4 sg = *reinterpret_cast<const float4*>(&s_red_g[wm][0][rm][cn]);
                float4 su = *reinterpret_cast<const float4*>(&s_red_u[wm][0][rm][cn]);
                #pragma unroll
                for (int kw = 1; kw < kWarpsK; ++kw) {
                    const float4 vg = *reinterpret_cast<const float4*>(&s_red_g[wm][kw][rm][cn]);
                    const float4 vu = *reinterpret_cast<const float4*>(&s_red_u[wm][kw][rm][cn]);
                    sg.x += vg.x; sg.y += vg.y; sg.z += vg.z; sg.w += vg.w;
                    su.x += vu.x; su.y += vu.y; su.z += vu.z; su.w += vu.w;
                }
                const float o0 = swiglu_tc_from_accs(sg.x, su.x);
                const float o1 = swiglu_tc_from_accs(sg.y, su.y);
                const float o2 = swiglu_tc_from_accs(sg.z, su.z);
                const float o3 = swiglu_tc_from_accs(sg.w, su.w);
                __nv_bfloat16* y_ptr = y + static_cast<int64_t>(gm) * n + gn;
                if (gn + 3 < n && ((reinterpret_cast<uintptr_t>(y_ptr) & 7u) == 0u)) {
                    const __nv_bfloat162 p0 = __floats2bfloat162_rn(o0, o1);
                    const __nv_bfloat162 p1 = __floats2bfloat162_rn(o2, o3);
                    uint2 packed;
                    packed.x = *reinterpret_cast<const uint32_t*>(&p0);
                    packed.y = *reinterpret_cast<const uint32_t*>(&p1);
                    *reinterpret_cast<uint2*>(y_ptr) = packed;
                } else {
                    y_ptr[0] = __float2bfloat16_rn(o0);
                    if (gn + 1 < n) y_ptr[1] = __float2bfloat16_rn(o1);
                    if (gn + 2 < n) y_ptr[2] = __float2bfloat16_rn(o2);
                    if (gn + 3 < n) y_ptr[3] = __float2bfloat16_rn(o3);
                }
            }
        }
    }
}

template <bool kPdlWait, bool kPdlTrigger>
void dispatch_gate_up_swiglu_tc_impl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* w_up,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    cudaStream_t stream) {
    auto launch = [&](auto kernel, dim3 grid, int block_x) {
        if constexpr (kPdlWait) {
            launch_pdl_kernel_ex(
                kernel, grid, dim3(static_cast<unsigned int>(block_x)), stream,
                x, w_gate, w_up, y, m, n, k);
        } else {
            kernel<<<grid, block_x, 0, stream>>>(x, w_gate, w_up, y, m, n, k);
            Q4_CHECK_CUDA_LAUNCH();
        }
    };
    const int grid_n = (n + 7) / 8;
    if (m <= 8) {
        if (k < 1024) {
            launch(gemm_smallm_tc_gate_up_swiglu_kernel<4, 4, kPdlWait, kPdlTrigger>,
                   dim3(static_cast<unsigned int>(grid_n)), 128);
        } else {
            launch(gemm_smallm_tc_gate_up_swiglu_kernel<8, 2, kPdlWait, kPdlTrigger>,
                   dim3(static_cast<unsigned int>(grid_n)), 256);
        }
        return;
    }
    if (m <= 16) {
        launch(gemm_tc_2dwarp_gate_up_swiglu_kernel<1, 8, 2, kPdlWait, kPdlTrigger>,
               dim3(static_cast<unsigned int>(grid_n), 1u), 256);
        return;
    }
    const int grid_m = (m + 31) / 32;
    launch(gemm_tc_2dwarp_gate_up_swiglu_kernel<2, 4, 2, kPdlWait, kPdlTrigger>,
           dim3(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m)), 256);
}

} // namespace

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
    bool pdl_trigger) {
    if (pdl_wait && pdl_trigger) {
        dispatch_gate_up_swiglu_tc_impl<true, true>(x, w_gate, w_up, y, m, n, k, stream);
    } else if (pdl_wait) {
        dispatch_gate_up_swiglu_tc_impl<true, false>(x, w_gate, w_up, y, m, n, k, stream);
    } else if (pdl_trigger) {
        dispatch_gate_up_swiglu_tc_impl<false, true>(x, w_gate, w_up, y, m, n, k, stream);
    } else {
        dispatch_gate_up_swiglu_tc_impl<false, false>(x, w_gate, w_up, y, m, n, k, stream);
    }
}

} // namespace q4::engine::gemm_detail
