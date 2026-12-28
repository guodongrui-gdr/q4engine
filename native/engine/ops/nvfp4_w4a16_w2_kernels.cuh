#pragma once

// SM120a NVFP4 W4A16 High-Throughput Kernels:
//   1. Small-M (M=1..16): 16-lane subwarp GEMV (G16), upfront-load TC (F4),
//      packed-X 128B-coalesced TC (pack_x + small_tc P4/P6/T6/D4).
//   2. Fused LM Head Top-K (M=1..128, top_k=1..64): register-only ballot-filtered
//      top-16/top-64 (insert32/insert64 and bitonic finish).
//   3. Medium-M (M=17..64): zero-SMEM-B LDG.256 + cp.async double-buffered X + Split-K (AR32).
//   4. Large-M / Prefill (M=65..8192): cp.async 2-stage 128x64 TC + Split-K (AL128x64)
//      and streaming expand8 with cached strict-FP32 cublasLt BF16 (B8tile).
//
// Included inside `namespace q4::engine::nvfp4_w4a16_detail` from `nvfp4_w4a16_detail.cuh`
// (which includes <cublasLt.h>, <climits>, <mutex>, <unordered_map> at file scope).

namespace w2 {

// -----------------------------------------------------------------------------
// 1. Small-M (M=1..16) Kernels: pack_x, subwarp G16, small_tc, front F4
// -----------------------------------------------------------------------------
struct Chunk64 {
    uint4 a, b;
    uint32_t sc;
    __device__ __forceinline__ void load(const uint4* __restrict__ w,
                                         const uint32_t* __restrict__ s,
                                         int i) {
        ld_na_ef_128b_v8(w + i * 2, a, b);
        sc = ld_cs_u32(s + i);
    }
};

// Repack X[m, k] -> 128B-line-aligned layout so 4 lanes (t=0..3) hit ONE 128B cache line.
// Zero-pads rows [m, m_pad) where m_pad = (m + 15) & ~15. Requires k % 256 == 0, 32B aligned x.
template <bool kPdlWait>
__global__ __launch_bounds__(128, 6)
void nvfp4_w2_pack_x_kernel(
    const uint4* __restrict__ x,
    uint4* __restrict__ dst,
    int m,
    int m_pad,
    int k) {
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    const int k_vec16 = k >> 4;
    const int i = blockIdx.x * 128 + threadIdx.x;
    const int r = i / k_vec16;
    const int j = i - r * k_vec16;
    if (r < m_pad) {
        const int d = (r >> 3) * (k_vec16 << 3) + (j >> 4) * 128 +
                      (j & 3) * 32 + (r & 7) * 4 + ((j >> 2) & 3);
        uint4 a{0u, 0u, 0u, 0u}, b{0u, 0u, 0u, 0u};
        if (r < m) {
            ld_el_v8(x + static_cast<int64_t>(r) * (k_vec16 << 1) + (j << 1), a, b);
        }
        dst[d * 2 + 0] = a;
        dst[d * 2 + 1] = b;
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

template <int kR, bool kPack>
__device__ __forceinline__ void dot64_w2(
    float (&c)[(kR + 15) / 16][4],
    const Chunk64& p,
    const uint4* __restrict__ x,
    int k,
    int i,
    int g,
    int m) {
    constexpr int kC = (kR + 15) / 16;
    if constexpr (!kPack) {
        mma16_nvfp4_chunk64<kC, kR == 8>(c, p.a, p.b, p.sc, x, static_cast<int64_t>(k),
                                         i << 3, 0, g, m);
    } else {
        uint32_t sc[4];
        cvt_e4m3x4_to_scale_u32x4(p.sc, sc[0], sc[1], sc[2], sc[3]);
        const uint32_t w[8] = {
            p.a.x, p.a.y, p.a.z, p.a.w,
            p.b.x, p.b.y, p.b.z, p.b.w
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 u = dequant_fp4_u32_to_bf16_u4(w[2 * j], sc[j]);
            const uint4 v = dequant_fp4_u32_to_bf16_u4(w[2 * j + 1], sc[j]);
            #pragma unroll
            for (int h = 0; h < kC; ++h) {
                const uint4* off = x + (i >> 2) * 256 + 64 * j + 2 * h * k;
                uint4 a, b, d, e;
                ld_el_v8(off, a, b);
                if constexpr (kR == 8) {
                    mma4_m8_v8_bf16_f32(c[h][0], c[h][1], c[h][2], c[h][3], a, b, u, v);
                } else {
                    ld_el_v8(off + k, d, e);
                    mma4_v8_bf16_f32(c[h][0], c[h][1], c[h][2], c[h][3], a, b, d, e, u, v);
                }
            }
        }
    }
}

// 16-lane subwarp GEMV (G16) with 4-accumulator ILP for isolated non-PDL M=1 launches
// (zero workspace, zero SMEM).
__global__ __launch_bounds__(128, 5)
void nvfp4_w2_subwarp16_gemv_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint32_t* __restrict__ s,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k,
    float weight_scale_2) {
    constexpr int kL = 16;
    const int r = blockIdx.x * (128 / kL) + (threadIdx.x >> 4);
    const int l = threadIdx.x & (kL - 1);
    if (r >= n) {
        return;
    }

    const int end = k >> 6;
    const int64_t base = static_cast<int64_t>(r) * end;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};

    #pragma unroll 1
    for (int i = l; i < end; i += kL) {
        Chunk64 p;
        p.load(w, s, static_cast<int>(base + i));
        uint32_t sc[4];
        cvt_e4m3x4_to_scale_u32x4(p.sc, sc[0], sc[1], sc[2], sc[3]);
        const uint32_t a[8] = {
            p.a.x, p.a.y, p.a.z, p.a.w,
            p.b.x, p.b.y, p.b.z, p.b.w
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            accum_fp4_16_1row<1>(a[2 * j], a[2 * j + 1], sc[j], x, k_u4, i * 8 + 2 * j, acc[j]);
        }
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    float v = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
    #pragma unroll
    for (int d = kL >> 1; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, d, kL);
    }
    if (l == 0) {
        y[r] = __float2bfloat16_rn(v * eff_scale);
    }
}

// Persistent 3xSM (564 thread blocks) double-buffered 16-lane subwarp GEMV for M=1 overlapped-launch chains
// to overlap the next layer's weight prefetch.
template <bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(128)
void nvfp4_w4_subwarp16_pdl_gemv_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint32_t* __restrict__ s,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k,
    float weight_scale_2) {
    constexpr int kL = 16;
    constexpr int kRowsPerCta = 128 / kL;
    const int l = threadIdx.x & (kL - 1);
    const int end = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    int r = blockIdx.x * kRowsPerCta + (threadIdx.x >> 4);
    const int stride = gridDim.x * kRowsPerCta;

    Chunk64 p{};
    if (r < n && l < end) {
        p.load(w, s, static_cast<int>(static_cast<int64_t>(r) * end + l));
    }
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
        asm volatile("" ::: "memory");
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    for (; r < n; r += stride) {
        float acc[4][1] = {{0.0f}, {0.0f}, {0.0f}, {0.0f}};
        #pragma unroll 1
        for (int i = l; i < end; i += kL) {
            Chunk64 next{};
            if (i + kL < end) {
                next.load(w, s, static_cast<int>(static_cast<int64_t>(r) * end + i + kL));
            } else if (r + stride < n && l < end) {
                next.load(w, s, static_cast<int>(static_cast<int64_t>(r + stride) * end + l));
            }
            uint32_t sc[4];
            cvt_e4m3x4_to_scale_u32x4(p.sc, sc[0], sc[1], sc[2], sc[3]);
            const uint32_t a[8] = {
                p.a.x, p.a.y, p.a.z, p.a.w,
                p.b.x, p.b.y, p.b.z, p.b.w
            };
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                accum_fp4_16_1row<1>(a[2 * j], a[2 * j + 1], sc[j], x, k_u4, i * 8 + 2 * j, acc[j]);
            }
            p = next;
        }
        if constexpr (kPdlTrigger) {
            if (r + stride >= n) {
                cudaTriggerProgrammaticLaunchCompletion();
            }
        }
        float v = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
        #pragma unroll
        for (int d = kL >> 1; d > 0; d >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, d, kL);
        }
        if (l == 0) {
            y[r] = __float2bfloat16_rn(v * eff_scale);
        }
    }
}

// Pipelined Small-M Tensor Core W4A16 GEMM (P4/P6/T6/D4) for M = 2..32, K % 256 == 0.
template <int kR, int kWK, bool kPack, bool kPipe, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(kWK * 32, (kR == 32 ? (kWK == 4 ? 4 : 2) : (kWK == 4 ? 6 : 3)))
void nvfp4_w2_small_tc_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint32_t* __restrict__ s,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k,
    float weight_scale_2) {
    constexpr int kC = (kR + 15) / 16;
    __shared__ float sums[kWK][kR * 8];
    const int wk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 8;
    if (n0 >= n) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int safe_r = (n0 + g < n) ? (n0 + g) : (n - 1);
    const int end = k >> 6;
    const int64_t off = static_cast<int64_t>(safe_r) * end;
    w += off * 2;
    s += off;
    const uint4* x_ptr = kPack
        ? (x + g * 8 + t * 2)
        : (x + static_cast<int64_t>((g < m) ? g : (m - 1)) * (k >> 3));

    float c[kC][4];
    #pragma unroll
    for (int h = 0; h < kC; ++h) {
        c[h][0] = 0.0f; c[h][1] = 0.0f; c[h][2] = 0.0f; c[h][3] = 0.0f;
    }
    int i = wk * 4 + t;
    constexpr int kStride = kWK * 4;

    if constexpr (kPipe) {
        Chunk64 p{};
        const bool has_first = (i < end);
        if (has_first) {
            p.load(w, s, i);
        }
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if (has_first) {
            #pragma unroll 1
            for (; i + kStride < end; i += kStride) {
                Chunk64 next;
                next.load(w, s, i + kStride);
                dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m);
                p = next;
            }
            dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m);
        }
    } else {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        #pragma unroll 1
        for (; i < end; i += kStride) {
            Chunk64 p;
            p.load(w, s, i);
            dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m);
        }
    }

    #pragma unroll
    for (int h = 0; h < kC; ++h) {
        #pragma unroll
        for (int j = 0; j < ((kR == 8) ? 2 : 4); ++j) {
            sums[wk][h * 128 + (j >> 1) * 64 + lane * 2 + (j & 1)] = c[h][j];
        }
    }
    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    #pragma unroll
    for (int j = 0; j < kR * 8; j += kWK * 32) {
        const int idx = j + threadIdx.x;
        if (idx < kR * 8) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            if (rm < m && (n0 + rn) < n) {
                float a = sums[0][idx];
                #pragma unroll
                for (int q = 1; q < kWK; ++q) {
                    a += sums[q][idx];
                }
                y[static_cast<int64_t>(rm) * n + n0 + rn] = __float2bfloat16_rn(a * eff_scale);
            }
        }
    }
}

// Upfront-load TC kernel (F4) for short-K (K=4096, K=6656): issues ALL weight+scale loads
// before cudaGridDependencySynchronize() & first MMA (zero workspace, zero spills!).
template <int kR, int kWK, int kWidth, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(kWK * 32, 4)
void nvfp4_w2_front_tc_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint32_t* __restrict__ s,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    float weight_scale_2) {
    constexpr int kSteps = (kWidth / 256 + kWK - 1) / kWK;
    constexpr int kLast = kWidth / 256 - (kSteps - 1) * kWK;

    const int lane = threadIdx.x & 31;
    const int wk = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 8;
    if (n0 >= n) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int safe_r = (n0 + g < n) ? (n0 + g) : (n - 1);
    const int start = 4 * wk + t;
    const int64_t base = static_cast<int64_t>(safe_r) * (kWidth / 64) + start;

    Chunk64 p[kSteps];
    #pragma unroll
    for (int j = 0; j < kSteps; ++j) {
        p[j] = {};
        if (j < kSteps - 1 || wk < kLast) {
            p[j].load(w, s, static_cast<int>(base + j * (4 * kWK)));
        }
    }

    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }

    float c[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    const uint4* x_ptr = x + static_cast<int64_t>(g) * (kWidth >> 3);
    #pragma unroll
    for (int j = 0; j < kSteps; ++j) {
        const int i = start + j * (4 * kWK);
        if (j < kSteps - 1 || wk < kLast) {
            mma16_nvfp4_chunk64<1, kR == 8>(
                c, p[j].a, p[j].b, p[j].sc, x_ptr, static_cast<int64_t>(kWidth),
                i << 3, 0, g, m);
        }
    }

    __shared__ float red[kWK][kR * 8];
    #pragma unroll
    for (int j = 0; j < kR / 4; ++j) {
        red[wk][(j >> 1) * 64 + lane * 2 + (j & 1)] = c[0][j];
    }
    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    #pragma unroll
    for (int j = 0; j < kR * 8; j += kWK * 32) {
        const int idx = j + threadIdx.x;
        const int rm = idx >> 3;
        const int rn = idx & 7;
        if (rm < m && (n0 + rn) < n) {
            float a = red[0][idx];
            #pragma unroll
            for (int z = 1; z < kWK; ++z) {
                a += red[z][idx];
            }
            y[static_cast<int64_t>(rm) * n + n0 + rn] = __float2bfloat16_rn(a * eff_scale);
        }
    }
}

// -----------------------------------------------------------------------------
// 2A. Register-Only Fused NVFP4 LM Head Greedy Argmax Step 1 (M=9..128)
//     Zero SMEM & zero __syncthreads() in hot vocab loop; uses pack_x + dot64_w2.
// -----------------------------------------------------------------------------
template <int kR, bool kPack, bool kPipe, bool kPdlWait>
__global__ __launch_bounds__(256, (kR == 8 ? 3 : 2))
void nvfp4_w2_lm_head_argmax_stage1_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint32_t* __restrict__ s,
    float* __restrict__ vals,
    int32_t* __restrict__ ids,
    int m,
    int n,
    int k,
    int groups,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kNC = 64;
    __shared__ float s_val[kR][8];
    __shared__ int32_t s_id[kR][8];

    const int warp = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int g = l >> 2;
    const int t = l & 3;
    const int part = blockIdx.x / groups;
    const int row0 = (blockIdx.x % groups) * kR;
    const int partitions = gridDim.x / groups;
    const int nsub = warp * 8;
    const int m_rem = m - row0;

    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }

    float bv0 = -INFINITY;
    int32_t bi0 = 0x7FFFFFFF;
    float bv1 = -INFINITY;
    int32_t bi1 = 0x7FFFFFFF;

    const int end = k >> 6;
    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    const uint4* x_row0 = x + static_cast<int64_t>(row0) * (k >> 3);
    const uint4* x_ptr = kPack
        ? (x_row0 + g * 8 + t * 2)
        : (x_row0 + static_cast<int64_t>((g < m_rem) ? g : (m_rem - 1)) * (k >> 3));

    for (int col = part * kNC; col < n; col += partitions * kNC) {
        float c[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        const int n_base = col + nsub;
        if (n_base < n && m_rem > 0) {
            const int safe_r = (n_base + g < n) ? (n_base + g) : (n - 1);
            const int64_t off = static_cast<int64_t>(safe_r) * end;
            const uint4* wp = w + off * 2;
            const uint32_t* sp = s + off;
            int i = t;
            if constexpr (kPipe) {
                Chunk64 p;
                p.load(wp, sp, i);
                #pragma unroll 1
                for (; i + 4 < end; i += 4) {
                    Chunk64 next;
                    next.load(wp, sp, i + 4);
                    dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m_rem);
                    p = next;
                }
                dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m_rem);
            } else {
                #pragma unroll 1
                for (; i < end; i += 4) {
                    Chunk64 p;
                    p.load(wp, sp, i);
                    dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m_rem);
                }
            }

            const int col0 = n_base + 2 * t;
            const int col1 = col0 + 1;
            if (g < m_rem) {
                if (col0 < n) {
                    const float v0 = apply_lm_head_epilogue_dev(
                        c[0][0] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                    if (better_tok(v0, col0, bv0, bi0)) {
                        bv0 = v0;
                        bi0 = col0;
                    }
                }
                if (col1 < n) {
                    const float v1 = apply_lm_head_epilogue_dev(
                        c[0][1] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                    if (better_tok(v1, col1, bv0, bi0)) {
                        bv0 = v1;
                        bi0 = col1;
                    }
                }
            }
            if constexpr (kR == 16) {
                if (g + 8 < m_rem) {
                    if (col0 < n) {
                        const float v2 = apply_lm_head_epilogue_dev(
                            c[0][2] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                        if (better_tok(v2, col0, bv1, bi1)) {
                            bv1 = v2;
                            bi1 = col0;
                        }
                    }
                    if (col1 < n) {
                        const float v3 = apply_lm_head_epilogue_dev(
                            c[0][3] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                        if (better_tok(v3, col1, bv1, bi1)) {
                            bv1 = v3;
                            bi1 = col1;
                        }
                    }
                }
            }
        }
    }

    // Reduce across 4 lanes (t=0..3) within each row group g.
    #pragma unroll
    for (int d = 2; d >= 1; d >>= 1) {
        const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, d, 4);
        const int32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, d, 4);
        if (better_tok(ov0, oi0, bv0, bi0)) {
            bv0 = ov0;
            bi0 = oi0;
        }
        if constexpr (kR == 16) {
            const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, d, 4);
            const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, d, 4);
            if (better_tok(ov1, oi1, bv1, bi1)) {
                bv1 = ov1;
                bi1 = oi1;
            }
        }
    }
    if (t == 0) {
        s_val[g][warp] = bv0;
        s_id[g][warp] = bi0;
        if constexpr (kR == 16) {
            s_val[g + 8][warp] = bv1;
            s_id[g + 8][warp] = bi1;
        }
    }
    __syncthreads();

    // Reduce 8 warps per row -> 1 partial per (row, part).
    #pragma unroll
    for (int r_loc = warp; r_loc < kR; r_loc += 8) {
        const int r = row0 + r_loc;
        if (r < m) {
            float v = (l < 8) ? s_val[r_loc][l] : -INFINITY;
            int32_t id = (l < 8) ? s_id[r_loc][l] : 0x7FFFFFFF;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, d, 8);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, d, 8);
                if (better_tok(ov, oi, v, id)) {
                    v = ov;
                    id = oi;
                }
            }
            if (l == 0) {
                const size_t out = static_cast<size_t>(r) * partitions + part;
                vals[out] = v;
                ids[out] = id;
            }
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

// -----------------------------------------------------------------------------
// 2. Register-Only Ballot-Filtered Fused NVFP4 LM Head Top-K (M=1..128)
// -----------------------------------------------------------------------------
struct TokPair {
    float v;
    int32_t id;
};

__device__ __forceinline__ bool tok_wins(TokPair a, TokPair b) {
    return better_tok(a.v, a.id, b.v, b.id);
}

__device__ __forceinline__ TokPair tok_pick(TokPair a, int i) {
    return {__shfl_sync(0xFFFFFFFFu, a.v, i), __shfl_sync(0xFFFFFFFFu, a.id, i)};
}

__device__ __forceinline__ TokPair tok_cmp(TokPair a, int delta, bool take_high) {
    const TokPair b = {
        __shfl_xor_sync(0xFFFFFFFFu, a.v, delta),
        __shfl_xor_sync(0xFFFFFFFFu, a.id, delta)
    };
    return (tok_wins(b, a) == take_high) ? b : a;
}

template <bool kDesc>
__device__ __forceinline__ TokPair tok_bitmerge32(TokPair a, int l) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        a = tok_cmp(a, d, ((l & d) == 0) == kDesc);
    }
    return a;
}

template <bool kDesc>
__device__ __forceinline__ TokPair tok_sort32(TokPair a, int l) {
    #pragma unroll
    for (int w = 2; w <= 32; w <<= 1) {
        #pragma unroll
        for (int d = w >> 1; d > 0; d >>= 1) {
            a = tok_cmp(a, d, (((l & w) == 0) == ((l & d) == 0)) == kDesc);
        }
    }
    return a;
}

__device__ __forceinline__ void tok_insert16(TokPair& a, TokPair p, int l) {
    const TokPair kth = tok_pick(a, 15);
    uint32_t live = __ballot_sync(0xFFFFFFFFu, tok_wins(p, kth));
    if (!live) return;
    if (__popc(live) <= 4) {
        do {
            const TokPair q = tok_pick(p, __ffs(live) - 1);
            const int pos = __popc(__ballot_sync(0xFFFFFFFFu, tok_wins(a, q)));
            const TokPair prev = tok_pick(a, (l + 31) & 31);
            a = (l == pos) ? q : ((l > pos) ? prev : a);
            live &= (live - 1u);
        } while (live);
    } else {
        warp_merge_top32_reg(a.v, a.id, p.v, p.id, l);
    }
}

__device__ __forceinline__ void tok_merge64(
    TokPair& a, TokPair& b, TokPair c, TokPair d, int l) {
    a = tok_wins(c, a) ? c : a;
    b = tok_wins(d, b) ? d : b;
    const bool sw = tok_wins(b, a);
    const TokPair x = sw ? b : a;
    const TokPair y = sw ? a : b;
    a = tok_bitmerge32<true>(x, l);
    b = tok_bitmerge32<true>(y, l);
}

__device__ __forceinline__ void tok_insert64(
    TokPair& a, TokPair& b, TokPair c, TokPair d, int l) {
    const TokPair kth = tok_pick(b, 31);
    if (!__any_sync(0xFFFFFFFFu, tok_wins(c, kth) || tok_wins(d, kth))) return;
    c = tok_sort32<true>(c, l);
    d = tok_sort32<false>(d, l);
    const bool hi = tok_wins(c, d);
    const TokPair lo32 = tok_bitmerge32<false>(hi ? d : c, l);
    const TokPair hi32 = tok_bitmerge32<false>(hi ? c : d, l);
    tok_merge64(a, b, lo32, hi32, l);
}

template <int kR, int kTK, bool kPack, bool kPipe, bool kPdlWait>
__global__ __launch_bounds__(256, (kR == 8 ? 3 : 2))
void nvfp4_w2_lm_head_topk_stage1_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ w,
    const uint32_t* __restrict__ s,
    float* __restrict__ vals,
    int32_t* __restrict__ ids,
    int m,
    int n,
    int k,
    int groups,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kNC = 64;
    constexpr int kLists = kR / 8;
    __shared__ float scores[kR][kNC];

    const int warp = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const int g = l >> 2;
    const int t = l & 3;
    const int part = blockIdx.x / groups;
    const int row0 = (blockIdx.x % groups) * kR;
    const int partitions = gridDim.x / groups;
    const int nsub = warp * 8;
    const int m_rem = m - row0;

    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }

    TokPair a[kLists], b[kLists];
    #pragma unroll
    for (int j = 0; j < kLists; ++j) {
        a[j] = {-INFINITY, INT_MAX};
        b[j] = {-INFINITY, INT_MAX};
    }

    const int end = k >> 6;
    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    const uint4* x_row0 = x + static_cast<int64_t>(row0) * (k >> 3);
    const uint4* x_ptr = kPack
        ? (x_row0 + g * 8 + t * 2)
        : (x_row0 + static_cast<int64_t>((g < m_rem) ? g : (m_rem - 1)) * (k >> 3));

    for (int col = part * kNC; col < n; col += partitions * kNC) {
        float c[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        const int n_base = col + nsub;
        if (n_base < n && m_rem > 0) {
            const int safe_r = (n_base + g < n) ? (n_base + g) : (n - 1);
            const int64_t off = static_cast<int64_t>(safe_r) * end;
            const uint4* wp = w + off * 2;
            const uint32_t* sp = s + off;
            int i = t;
            if constexpr (kPipe) {
                Chunk64 p;
                p.load(wp, sp, i);
                #pragma unroll 1
                for (; i + 4 < end; i += 4) {
                    Chunk64 next;
                    next.load(wp, sp, i + 4);
                    dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m_rem);
                    p = next;
                }
                dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m_rem);
            } else {
                #pragma unroll 1
                for (; i < end; i += 4) {
                    Chunk64 p;
                    p.load(wp, sp, i);
                    dot64_w2<kR, kPack>(c, p, x_ptr, k, i, g, m_rem);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < kR / 4; ++j) {
            const int r_loc = 8 * (j >> 1) + g;
            const int q = nsub + 2 * t + (j & 1);
            const int gc = col + q;
            scores[r_loc][q] = (gc < n && r_loc < m_rem)
                ? apply_lm_head_epilogue_dev(c[0][j] * eff_scale,
                                             output_multiplier, logit_softcap, inv_softcap)
                : -INFINITY;
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < kLists; ++j) {
            const int r_loc = j * 8 + warp;
            if (row0 + r_loc < m) {
                const int c0 = col + l;
                const int c1 = col + l + 32;
                const TokPair p = {scores[r_loc][l], (c0 < n) ? c0 : INT_MAX};
                const TokPair q = {scores[r_loc][l + 32], (c1 < n) ? c1 : INT_MAX};
                if constexpr (kTK == 16) {
                    tok_insert16(a[j], p, l);
                    tok_insert16(a[j], q, l);
                } else {
                    tok_insert64(a[j], b[j], p, q, l);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < kLists; ++j) {
        const int r = row0 + j * 8 + warp;
        if (r < m && l < kTK) {
            const size_t out = (static_cast<size_t>(r) * partitions + part) * kTK + l;
            vals[out] = a[j].v;
            ids[out] = a[j].id;
            if constexpr (kTK == 64) {
                vals[out + 32] = b[j].v;
                ids[out + 32] = b[j].id;
            }
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

template <int kTK>
__global__ __launch_bounds__(256, 2)
void nvfp4_w2_lm_head_topk_stage2_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int parts,
    int top_k) {
    __shared__ TokPair tmp[8][kTK];
    cudaGridDependencySynchronize();
    const int warp = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    TokPair a = {-INFINITY, INT_MAX};
    TokPair b = a;
    const int row = blockIdx.x;

    for (int i = warp; i < parts; i += 8) {
        const size_t idx = (static_cast<size_t>(row) * parts + i) * kTK + (kTK - 1 - l);
        if constexpr (kTK == 64) {
            const TokPair c = {vals[idx], ids[idx]};
            const TokPair d = {vals[idx - 32], ids[idx - 32]};
            const TokPair kth = tok_pick(b, 31);
            if (__any_sync(0xFFFFFFFFu, tok_wins(d, kth))) {
                tok_merge64(a, b, c, d, l);
            }
        } else {
            TokPair c = {-INFINITY, INT_MAX};
            if (l < 16) {
                c = {vals[idx], ids[idx]};
            }
            const TokPair kth = tok_pick(a, 15);
            if (__any_sync(0xFFFFFFFFu, tok_wins(c, kth))) {
                a = tok_wins(c, a) ? c : a;
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) {
                    a = tok_cmp(a, d, (l & d) == 0);
                }
            }
        }
    }

    #pragma unroll
    for (int step = 4; step > 0; step >>= 1) {
        if (warp >= step && warp < 2 * step && l < kTK) {
            tmp[warp][l] = a;
            if constexpr (kTK == 64) {
                tmp[warp][l + 32] = b;
            }
        }
        __syncthreads();
        if (warp < step) {
            if constexpr (kTK == 64) {
                tok_merge64(a, b, tmp[warp + step][63 - l], tmp[warp + step][31 - l], l);
            } else {
                const TokPair c = tmp[warp + step][15 - (l & 15)];
                a = tok_wins(c, a) ? c : a;
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) {
                    a = tok_cmp(a, d, (l & d) == 0);
                }
            }
        }
    }

    if (warp == 0) {
        const size_t base = static_cast<size_t>(row) * top_k;
        if (l < top_k) {
            out_vals[base + l] = a.v;
            out_ids[base + l] = a.id;
        }
        if constexpr (kTK == 64) {
            if (l + 32 < top_k) {
                out_vals[base + l + 32] = b.v;
                out_ids[base + l + 32] = b.id;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Medium/Large-M (M=17..8192): AR32, AL128x64, expand8 + cublasLt BF16
// -----------------------------------------------------------------------------
template <int kBK>
__device__ __forceinline__ int index_x_swz(int r, int v) {
    return r * (kBK >> 3) + (v ^ (r & 7));
}

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, bool valid) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template <int kBM, int kBK, int kThreads>
__device__ __forceinline__ void stage_x_cpasync(
    const __nv_bfloat16* __restrict__ x,
    int m,
    int k,
    uint4* __restrict__ buf,
    int base_m,
    int k_off) {
    constexpr int kVecs = kBK >> 3;
    #pragma unroll
    for (int i = 0; i < kBM * kVecs; i += kThreads) {
        const int idx = i + threadIdx.x;
        const int row = idx / kVecs;
        const int vec = idx - row * kVecs;
        const int gm = base_m + row;
        const int64_t src_off = static_cast<int64_t>(gm < m ? gm : 0) * k + k_off + vec * 8;
        cp_async16_z(buf + index_x_swz<kBK>(row, vec), x + src_off, gm < m);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool kSplit>
__device__ __forceinline__ void emit_pair_w2(
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ parts,
    int m,
    int n,
    float eff_scale,
    int row,
    int col,
    float a,
    float b) {
    if (row >= m || col >= n) return;
    const size_t idx = static_cast<size_t>(row) * n + col;
    if constexpr (kSplit) {
        *reinterpret_cast<float2*>(parts + static_cast<size_t>(blockIdx.z) * m * n + idx) =
            make_float2(a, b);
    } else {
        *reinterpret_cast<__nv_bfloat162*>(y + idx) =
            __floats2bfloat162_rn(a * eff_scale, b * eff_scale);
    }
}

__global__ __launch_bounds__(256, 4)
void nvfp4_w2_reduce_parts_kernel(
    const float* __restrict__ parts,
    __nv_bfloat16* __restrict__ y,
    int64_t total,
    int splits,
    float weight_scale_2) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i >= total) return;
    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    float4 v{0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < splits; ++s) {
        const float4 t = *reinterpret_cast<const float4*>(parts + static_cast<int64_t>(s) * total + i);
        v.x += t.x; v.y += t.y; v.z += t.z; v.w += t.w;
    }
    auto* out = reinterpret_cast<__nv_bfloat162*>(y + i);
    out[0] = __floats2bfloat162_rn(v.x * eff_scale, v.y * eff_scale);
    out[1] = __floats2bfloat162_rn(v.z * eff_scale, v.w * eff_scale);
}

// Medium-M (M=17..64) AR32: zero-SMEM-B LDG.256 + cp.async double-buffered X + Split-K.
// Requires K % 256 == 0, N % 32 == 0, 32B aligned W, 16B aligned X, 4B aligned sf.
template <bool kSplit, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(128, 2)
void nvfp4_w2_reg_b_32x32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ parts,
    int m,
    int n,
    int k,
    float weight_scale_2) {
    constexpr int kBN = 32;
    constexpr int kBK = 256;
    constexpr int kT = 128;
    __shared__ uint4 ax[2][32 * (kBK >> 3)];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * kBN + (tid >> 5) * 8;
    const int m0 = blockIdx.y * 32;
    int ko = blockIdx.z * kBK;
    const int step = gridDim.z * kBK;
    const int64_t wi = static_cast<int64_t>(n0 + g) * k + t * (kBK >> 2);

    auto read_w = [&](int off) -> Chunk64 {
        Chunk64 r;
        const int64_t blk64 = (wi + off) >> 6;
        ld_na_ef_v8(w_data + blk64 * 32, r.a, r.b);
        r.sc = ld_ca_u32(w_scale + blk64 * 4);
        return r;
    };

    Chunk64 pack{};
    if (ko < k) {
        pack = read_w(ko);
    }
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    if (ko < k) {
        stage_x_cpasync<32, kBK, kT>(x, m, k, ax[0], m0, ko);
    }

    float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll 1
    for (int b = 0; ko < k; ko += step, b ^= 1) {
        const int next = ko + step;
        if (next < k) {
            stage_x_cpasync<32, kBK, kT>(x, m, k, ax[b ^ 1], m0, next);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        const Chunk64 cur = pack;
        if (next < k) {
            pack = read_w(next);
        }
        uint32_t sc[4];
        cvt_e4m3x4_to_scale_u32x4(cur.sc, sc[0], sc[1], sc[2], sc[3]);
        const uint32_t z[8] = {
            cur.a.x, cur.a.y, cur.a.z, cur.a.w,
            cur.b.x, cur.b.y, cur.b.z, cur.b.w
        };
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 v = dequant_fp4_u32_to_bf16_u4(z[u], sc[u >> 1]);
            const int vec = t * 8 + u;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint4 a = ax[b][index_x_swz<kBK>(r * 16 + g, vec)];
                const uint4 d = ax[b][index_x_swz<kBK>(r * 16 + g + 8, vec)];
                mma_m16n8k16_bf16_f32(c[r][0], c[r][1], c[r][2], c[r][3],
                                      a.x, d.x, a.y, d.y, v.x, v.y);
                mma_m16n8k16_bf16_f32(c[r][0], c[r][1], c[r][2], c[r][3],
                                      a.z, d.z, a.w, d.w, v.z, v.w);
            }
        }
        __syncthreads();
    }

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        emit_pair_w2<kSplit>(y, parts, m, n, eff_scale, m0 + r * 16 + g, n0 + t * 2,
                             c[r][0], c[r][1]);
        emit_pair_w2<kSplit>(y, parts, m, n, eff_scale, m0 + r * 16 + g + 8, n0 + t * 2,
                             c[r][2], c[r][3]);
    }
}

// Large-M (M=65..1024) AL128x64: 2-stage cp.async X + pipelined SMEM B + Split-K.
// Requires K % 64 == 0, N % 64 == 0, 16B aligned X, 8B aligned W.
template <bool kSplit>
__global__ __launch_bounds__(256, 2)
void nvfp4_w2_smem_b_128x64_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ parts,
    int m,
    int n,
    int k,
    float weight_scale_2) {
    constexpr int kBM = 128;
    constexpr int kBN = 64;
    constexpr int kT = 256;
    constexpr int kWM = 32;
    constexpr int kWN = 32;
    constexpr int kMT = 2;
    constexpr int kNT = 4;

    __shared__ uint4 ax[2][kBM * 8];
    __shared__ uint4 bw[2][kBN * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * kWM;
    const int wn = (warp & 1) * kWN;
    const int m0 = blockIdx.y * kBM;
    const int n0 = blockIdx.x * kBN;

    const int row = tid >> 2;
    const int chunk = (tid & 3) * 2;
    const int64_t wi = static_cast<int64_t>(n0 + row) * (k >> 4) + (tid & 3);
    int ko = blockIdx.z * 64;
    const int step = gridDim.z * 64;

    const uint2* weights = reinterpret_cast<const uint2*>(w_data) + wi;
    uint2 pack{};
    uint8_t sf = 0u;
    if (ko < k) {
        pack = ld_cs_u2(weights + (ko >> 4));
        sf = w_scale[wi + (ko >> 4)];
        stage_x_cpasync<kBM, 64, kT>(x, m, k, ax[0], m0, ko);
    }

    float c[kMT][kNT][4];
    #pragma unroll
    for (int r = 0; r < kMT; ++r) {
        #pragma unroll
        for (int j = 0; j < kNT; ++j) {
            c[r][j][0] = 0.0f; c[r][j][1] = 0.0f; c[r][j][2] = 0.0f; c[r][j][3] = 0.0f;
        }
    }

    #pragma unroll 1
    for (int b = 0; ko < k; ko += step, b ^= 1) {
        const int next = ko + step;
        if (next < k) {
            stage_x_cpasync<kBM, 64, kT>(x, m, k, ax[b ^ 1], m0, next);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        const uint32_t s_u32 = cvt_e4m3_to_scale_u32(sf);
        const uint2 cur = pack;
        if (next < k) {
            pack = ld_cs_u2(weights + (next >> 4));
            sf = w_scale[wi + (next >> 4)];
        }
        bw[b][index_x_swz<64>(row, chunk)] = dequant_fp4_u32_to_bf16_u4(cur.x, s_u32);
        bw[b][index_x_swz<64>(row, chunk + 1)] = dequant_fp4_u32_to_bf16_u4(cur.y, s_u32);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 8; u += 2) {
            uint4 a[kMT];
            #pragma unroll
            for (int r = 0; r < kMT; ++r) {
                ldmatrix_x4_b16(a[r].x, a[r].y, a[r].z, a[r].w,
                                ax[b] + index_x_swz<64>(wm + 16 * r + (lane & 15), u + (lane >> 4)));
            }
            #pragma unroll
            for (int j = 0; j < kNT; j += 2) {
                uint4 v;
                ldmatrix_x4_b16(v.x, v.y, v.z, v.w,
                                bw[b] + index_x_swz<64>(wn + j * 8 + 8 * (lane >> 4) + (lane & 7),
                                                        u + ((lane >> 3) & 1)));
                #pragma unroll
                for (int r = 0; r < kMT; ++r) {
                    mma_m16n8k16_bf16_f32(c[r][j][0], c[r][j][1], c[r][j][2], c[r][j][3],
                                          a[r].x, a[r].y, a[r].z, a[r].w, v.x, v.y);
                    mma_m16n8k16_bf16_f32(c[r][j + 1][0], c[r][j + 1][1], c[r][j + 1][2], c[r][j + 1][3],
                                          a[r].x, a[r].y, a[r].z, a[r].w, v.z, v.w);
                }
            }
        }
        __syncthreads();
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    #pragma unroll
    for (int r = 0; r < kMT; ++r) {
        #pragma unroll
        for (int j = 0; j < kNT; ++j) {
            const int rm = m0 + wm + r * 16 + (lane >> 2);
            const int cn = n0 + wn + j * 8 + (lane & 3) * 2;
            emit_pair_w2<kSplit>(y, parts, m, n, eff_scale, rm, cn, c[r][j][0], c[r][j][1]);
            emit_pair_w2<kSplit>(y, parts, m, n, eff_scale, rm + 8, cn, c[r][j][2], c[r][j][3]);
        }
    }
}

// Coalesced NVFP4 -> BF16 dequantizer for B8tile Prefill (M >= 1024, strict-FP32 cublasLt BF16).
__global__ __launch_bounds__(256, 4)
void nvfp4_w2_expand8_bf16_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t count_vec8) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count_vec8) return;
    const uint32_t v = ld_cs_u32(w_data + i * 4);
    uint4 out = dequant_fp4_u32_to_bf16_u4(v, cvt_e4m3_to_scale_u32(w_scale[i >> 1]));
#if !Q4_NVFP4_HAS_E2M1_CVT
    constexpr uint32_t kScale256Bf16x2 = 0x43804380u; // exact (256.0f, 256.0f) in BF16x2
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(out.x) : "r"(kScale256Bf16x2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(out.y) : "r"(kScale256Bf16x2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(out.z) : "r"(kScale256Bf16x2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(out.w) : "r"(kScale256Bf16x2));
#endif
    reinterpret_cast<uint4*>(dst_bf16)[i] = out;
}

// Thread-safe cached strict-FP32 cublasLtMatmul BF16 plan (CUBLAS_COMPUTE_32F, FAST_ACCUM=0, TF32:0).
struct W2Bf16LtKey {
    int device;
    int m;
    int width;
    int n_ld;
    int k;
    bool operator==(const W2Bf16LtKey&) const = default;
};

struct W2Bf16LtKeyHash {
    size_t operator()(const W2Bf16LtKey& x) const noexcept {
        size_t h = static_cast<size_t>(x.device) * 1315423911u;
        h ^= static_cast<size_t>(x.m) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(x.width) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(x.n_ld) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(x.k) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct W2Bf16LtPlan {
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

inline cublasLtHandle_t w2_bf16_lt_handle() {
    int dev = 0;
    Q4_CHECK(cudaGetDevice(&dev));
    cublasLtHandle_t h = ::q4::engine::get_shared_cublas_lt_handle(dev, /*allow_create=*/true);
    if (h == nullptr) {
        throw std::runtime_error("w2_bf16_lt_handle: cublasLtCreate failed");
    }
    return h;
}

inline bool w2_bf16_lt_algo_eligible(const cublasLtMatmulHeuristicResult_t& r, size_t max_ws) {
    if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > max_ws) return false;
    uint64_t f = 0;
    size_t sz = 0;
    if (cublasLtMatmulAlgoCapGetAttribute(
            &r.algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &f, sizeof(f), &sz) != CUBLAS_STATUS_SUCCESS ||
        sz != sizeof(f)) {
        return false;
    }
    if ((f & CUBLASLT_NUMERICAL_IMPL_FLAGS_OP_INPUT_TYPE_MASK) !=
            CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF ||
        (f & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) !=
            CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) {
        return false;
    }
    int split = 0;
    uint32_t red = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), &sz) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), &sz) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    return (split <= 1)
        ? (red == CUBLASLT_REDUCTION_SCHEME_NONE)
        : (red == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE && r.workspaceSize > 0);
}

inline W2Bf16LtPlan w2_get_bf16_lt_plan(int m, int width, int n_ld, int k, size_t lt_ws_bytes) {
    int dev = 0;
    Q4_CHECK(cudaGetDevice(&dev));
    const W2Bf16LtKey key{dev, m, width, n_ld, k};
    static std::mutex mu;
    static std::unordered_map<W2Bf16LtKey, W2Bf16LtPlan, W2Bf16LtKeyHash> cache;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
    }

    cublasLtHandle_t lt = w2_bf16_lt_handle();
    cublasLtMatmulDescOpaque_t op_desc{};
    cublasLtMatrixLayoutOpaque_t a_desc{}, b_desc{}, c_desc{};
    cublasLtMatmulPreferenceOpaque_t pref{};
    Q4_CHECK(cublasLtMatmulDescInit(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans = CUBLAS_OP_T;
    const int8_t fast_accum = 0;
    Q4_CHECK(cublasLtMatmulDescSetAttribute(&op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    Q4_CHECK(cublasLtMatmulDescSetAttribute(&op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
    Q4_CHECK(cublasLtMatrixLayoutInit(&a_desc, CUDA_R_16BF, k, width, k));
    Q4_CHECK(cublasLtMatrixLayoutInit(&b_desc, CUDA_R_16BF, k, m, k));
    Q4_CHECK(cublasLtMatrixLayoutInit(&c_desc, CUDA_R_16BF, width, m, n_ld));
    Q4_CHECK(cublasLtMatmulPreferenceInit(&pref));
    const uint64_t cap = static_cast<uint64_t>(lt_ws_bytes);
    const uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE | CUBLASLT_REDUCTION_SCHEME_NONE;
    Q4_CHECK(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap, sizeof(cap)));
    Q4_CHECK(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask)));

    cublasLtMatmulHeuristicResult_t results[64]{};
    int returned = 0;
    const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        lt, &op_desc, &a_desc, &b_desc, &c_desc, &c_desc, &pref, 64, results, &returned);

    W2Bf16LtPlan plan{};
    if (st == CUBLAS_STATUS_SUCCESS) {
        // Select a strict-FP32 tile from M and width without runtime tuning.
        const uint32_t pref_tile =
            (m <= 2048 && width >= 6000)
                ? static_cast<uint32_t>(CUBLASLT_MATMUL_TILE_128x128)
                : ((m >= 4096 && width <= 5120)
                       ? static_cast<uint32_t>(CUBLASLT_MATMUL_TILE_128x256)
                       : 0u);
        for (int i = 0; i < returned; ++i) {
            if (!w2_bf16_lt_algo_eligible(results[i], lt_ws_bytes)) continue;
            if (!plan.valid) {
                plan.algo = results[i].algo;
                plan.valid = true;
            }
            if (pref_tile != 0u) {
                uint32_t tid = 0u;
                size_t sz = 0u;
                if (cublasLtMatmulAlgoConfigGetAttribute(
                        &results[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                        &tid, sizeof(tid), &sz) == CUBLAS_STATUS_SUCCESS &&
                    tid == pref_tile) {
                    plan.algo = results[i].algo;
                    break;
                }
            } else {
                break;
            }
        }
    }
    std::lock_guard<std::mutex> lock(mu);
    cache.emplace(key, plan);
    return plan;
}

// Run tiled streaming expand8 + strict-FP32 cublasLtMatmul BF16 inside caller workspace.
// Returns true if executed, false if workspace too small or no eligible Lt algo.
inline bool try_run_w2_b8tile_prefill(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    constexpr size_t kLtWsBytes = size_t{8} << 20;
    if (workspace == nullptr || workspace_bytes < kLtWsBytes + size_t{4} * 1024 * 1024) {
        return false;
    }
    if ((n & 127) != 0 || (k & 63) != 0) {
        return false;
    }

    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = nvfp4_align_up(static_cast<size_t>(raw), 256u);
    const size_t pad = static_cast<size_t>(aligned - raw);
    if (workspace_bytes <= pad + kLtWsBytes) return false;
    const size_t avail_bf16 = std::min<size_t>(workspace_bytes - pad - kLtWsBytes, size_t{56} << 20);
    const int cap_rows = static_cast<int>((avail_bf16 / (static_cast<size_t>(k) * 2u)) & ~size_t{127});
    if (cap_rows < 128) return false;

    const int tiles = (n + cap_rows - 1) / cap_rows;
    const int tile_w = std::min(n, ((n + tiles * 128 - 1) / (tiles * 128)) * 128);
    if (tile_w < 128 || static_cast<size_t>(tile_w) * static_cast<size_t>(k) * 2u > avail_bf16) {
        return false;
    }
    const int tail_w = n % tile_w;

    const W2Bf16LtPlan body_plan = w2_get_bf16_lt_plan(m, tile_w, n, k, kLtWsBytes);
    if (!body_plan.valid) return false;
    W2Bf16LtPlan tail_plan{};
    if (tail_w > 0) {
        tail_plan = w2_get_bf16_lt_plan(m, tail_w, n, k, kLtWsBytes);
        if (!tail_plan.valid) return false;
    }

    auto* base = reinterpret_cast<uint8_t*>(aligned);
    auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(base);
    void* lt_ws = base + nvfp4_align_up(static_cast<size_t>(tile_w) * static_cast<size_t>(k) * 2u, 256u);
    if (static_cast<size_t>(reinterpret_cast<uint8_t*>(lt_ws) - base) + kLtWsBytes > workspace_bytes - pad) {
        return false;
    }

    cublasLtHandle_t lt = w2_bf16_lt_handle();
    cublasLtMatmulDescOpaque_t op_desc{};
    Q4_CHECK(cublasLtMatmulDescInit(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans = CUBLAS_OP_T;
    const int8_t fast_accum = 0;
    Q4_CHECK(cublasLtMatmulDescSetAttribute(&op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    Q4_CHECK(cublasLtMatmulDescSetAttribute(&op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));

    const float alpha = w.weight_scale_2;
    const float beta = 0.0f;
    for (int col0 = 0; col0 < n; col0 += tile_w) {
        const int cur_w = std::min(tile_w, n - col0);
        const W2Bf16LtPlan& plan = (cur_w == tile_w) ? body_plan : tail_plan;
        const int64_t cnt_vec8 = (static_cast<int64_t>(cur_w) * k) >> 3;
        const int blocks = static_cast<int>((cnt_vec8 + 255) / 256);
        nvfp4_w2_expand8_bf16_kernel<<<blocks, 256, 0, stream>>>(
            w.data + static_cast<int64_t>(col0) * (k >> 1),
            w.scale + static_cast<int64_t>(col0) * (k >> 4),
            w_bf16,
            cnt_vec8);
        Q4_CHECK(cudaGetLastError());
        cublasLtMatrixLayoutOpaque_t a_desc{}, b_desc{}, c_desc{};
        Q4_CHECK(cublasLtMatrixLayoutInit(&a_desc, CUDA_R_16BF, k, cur_w, k));
        Q4_CHECK(cublasLtMatrixLayoutInit(&b_desc, CUDA_R_16BF, k, m, k));
        Q4_CHECK(cublasLtMatrixLayoutInit(&c_desc, CUDA_R_16BF, cur_w, m, n));
        Q4_CHECK(cublasLtMatmul(
            lt, &op_desc, &alpha, w_bf16, &a_desc, x, &b_desc, &beta,
            y + col0, &c_desc, y + col0, &c_desc,
            &plan.algo, lt_ws, kLtWsBytes, stream));
    }
    return true;
}

} // namespace w2
