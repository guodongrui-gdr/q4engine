#pragma once

// Internal header included directly inside the anonymous namespace of
// native/engine/models/qwen4/dflash2.cu right after dflash2_lm_head_topk_w8_tc_stage1_kernel.
//
// 仅草稿使用的对称 INT4（G=128，纯 FP32 缩放，零 E8M0/UE8M0）输出词表头量化核函数，
// 以及 SM120 Tensor Core 融合 Top-16 第一步核函数（支持实例化 kMTile = 8、16、32）。
//
// Strictly used ONLY for DFlash2 draft Top-16 proposals; target verify ALWAYS uses BF16 lm_head.

__device__ __forceinline__ uint4 df_ld_cs_uint4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 df_ld_cs_f32x2(const float* ptr) {
    float2 v;
    asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];\n"
                 : "=f"(v.x), "=f"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t df_lop3_nibble_to_bf16_pair(uint32_t shifted) {
    uint32_t out;
    // (shifted & 0x000F000Fu) | 0x43004300u => BF16 pair (128 + lo_nib, 128 + hi_nib),
    // exact for all 4-bit nibbles in [0..15] since BF16 ULP is 1.0 on [128, 255].
    asm("lop3.b32 %0, %1, 0x000F000F, 0x43004300, 0xEA;\n" : "=r"(out) : "r"(shifted));
    return out;
}

__device__ __forceinline__ uint32_t df_sub_bf162_136(uint32_t bf2) {
    const __nv_bfloat162 bias =
        __halves2bfloat162(__ushort_as_bfloat16(0x4308u), __ushort_as_bfloat16(0x4308u));
    const __nv_bfloat162 av = *reinterpret_cast<const __nv_bfloat162*>(&bf2);
    const __nv_bfloat162 rv = __hsub2(av, bias);
    return *reinterpret_cast<const uint32_t*>(&rv);
}

__device__ __forceinline__ void df_w4_mma_pair_u4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t ul, uint32_t uh, uint4 xv) {
    const uint32_t a0 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(ul));
    const uint32_t a1 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(uh));
    const uint32_t a2 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(ul >> 4));
    const uint32_t a3 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(uh >> 4));
    const uint32_t bx00 = __byte_perm(xv.x, xv.z, 0x5410u);
    const uint32_t bx01 = __byte_perm(xv.x, xv.z, 0x7632u);
    df_mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, bx00, bx01);

    const uint32_t b0 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(ul >> 8));
    const uint32_t b1 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(uh >> 8));
    const uint32_t b2 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(ul >> 12));
    const uint32_t b3 = df_sub_bf162_136(df_lop3_nibble_to_bf16_pair(uh >> 12));
    const uint32_t bx10 = __byte_perm(xv.y, xv.w, 0x5410u);
    const uint32_t bx11 = __byte_perm(xv.y, xv.w, 0x7632u);
    df_mma_m16n8k16_bf16_f32(d0, d1, d2, d3, b0, b1, b2, b3, bx10, bx11);
}

// ----------------------------------------------------------------------------
// 0c. One-time W4A16 symmetric INT4 quantization of target_lm_head [N, 2048]
//     Group size G=128 (16 groups/row), q in [-7, +7] stored offset-by-8 in
//     [1..15], 8 nibbles per uint32_t, pure FP32 per-group scales (ZERO E8M0).
//     Matches mtp_quantize_lm_head_int4_kernel layout bit-for-bit:
//       out_packed[row * 256 + grp * 16 + sub_lane], out_scales[row * 16 + grp].
//     Block: 256 threads (16 half-warps -> 16 groups/CTA).
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_quantize_lm_head_w4_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint32_t* __restrict__ out_packed,
    float* __restrict__ out_scales,
    int64_t total_groups) {
    const int tid = static_cast<int>(threadIdx.x);
    const int half_warp = tid >> 4; // 0..15 (16 groups per 256-thread CTA)
    const int sub_lane = tid & 15;  // 0..15 (1 uint4 = 8 BF16 per lane)
    const unsigned half_mask = ((tid & 16) != 0) ? 0xFFFF0000u : 0x0000FFFFu;
    const int64_t grid_groups = static_cast<int64_t>(gridDim.x) * 16LL;

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * 16LL + half_warp;
         g < total_groups;
         g += grid_groups) {
        const uint4* src = reinterpret_cast<const uint4*>(w_bf16 + g * 128LL) + sub_lane;
        const uint4 raw = df_ld_cs_uint4(src);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);

        float vals[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(p[i]);
            vals[2 * i] = f.x;
            vals[2 * i + 1] = f.y;
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }

        // 16-lane butterfly max reduction across the half-warp.
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(half_mask, amax, mask));
        }

        const float scale = (amax > 0.0f) ? __fdiv_rn(amax, 7.0f) : 0.0f;
        const float inv_scale = (amax > 0.0f) ? __fdiv_rn(7.0f, amax) : 0.0f;

        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float scaled = fminf(fmaxf(vals[i] * inv_scale, -7.0f), 7.0f);
            const int q = __float2int_rn(scaled);
            const uint32_t u = static_cast<uint32_t>(q + 8); // [1..15]
            packed |= (u & 0xFu) << (i * 4);
        }

        out_packed[g * 16LL + sub_lane] = packed;
        if (sub_lane == 0) {
            out_scales[g] = scale;
        }
    }
}

inline int dflash2_lm_head_w4_topk_grid_blocks(int n, int num_sms = 188, int m = 8) noexcept {
    // <8> uses 8 warps (128 rows/CTA, 3 CTAs/SM -> 564 CTAs);
    // <16> and <32> use 4 warps (64 rows/CTA, 3 CTAs/SM -> 564 CTAs: 3880/564 = 6.88, 1.7% tail
    // vs 16.3% tail at 376 CTAs, with 128 regs/thread & half SMEM!).
    const int rows_per_cta = (m <= 8) ? 128 : 64;
    const int max_useful = (n + rows_per_cta - 1) / rows_per_cta;
    const int eff_sms = (num_sms > 0) ? num_sms : 188;
    return std::max(1, std::min(max_useful, eff_sms * 3));
}

// ----------------------------------------------------------------------------
// 0d. 仅草稿使用的 W4A16 SM120 Tensor Core 融合输出词表头 Top-16（第一步）
//     只流式读取一次 254.3 MB INT4 权重（显存读取量是 BF16 的 1/4、W8 的 1/2）：
//     - kMTile = 8：256 线程（8 个线程束 x 16 行 = 每线程块 128 行，每 SM 3 个块 -> 564 个块）。
//     - kMTile = 16, 32：128 线程（4 个线程束 x 16 行 = 每线程块 64 行，每 SM 3 个块 -> 564 个块，
//       3880/564 = 6.88 -> 末尾未满波次开销仅 1.7%，每线程 128 寄存器，无栈帧、无本地内存、无寄存器溢出）。
//     - 不使用 s_x 共享内存：通过 256 位 df_ld_el_v8 直接从 L1 读取热激活 X[m, 2048]，
//       再用 __byte_perm 重排以匹配两组 SHFL.BFLY 2 权重排布。
//     - 严格 FP32 累加（零 TF32），使用按组（G=128）纯 FP32 缩放系数（零 E8M0/UE8M0），
//       BF16 舍入后的 logits 与 CPU 参考逐位一致。
// ----------------------------------------------------------------------------
template <int kMTile>
__global__ __launch_bounds__((kMTile <= 8) ? 256 : 128, (kMTile <= 8) ? 3 : 3)
void dflash2_lm_head_topk_w4_tc_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,      // [m, 2048] BF16, 32B aligned
    const uint32_t* __restrict__ w_packed,    // [n, 256] packed INT4 (8 nibbles/u32), 32B aligned
    const float* __restrict__ w_scales,       // [n, 16] FP32 per-group (G=128) scales
    float* __restrict__ partial_vals,         // [m, gridDim.x, 16]
    int32_t* __restrict__ partial_ids,        // [m, gridDim.x, 16]
    int m,
    int n) {
    static_assert(kMTile == 8 || kMTile == 16 || kMTile == 32,
                  "dflash2_lm_head_topk_w4_tc_stage1_kernel requires kMTile in {8, 16, 32}");
    static_assert(kDFlash2HiddenSize == 2048u,
                  "dflash2_lm_head_topk_w4_tc_stage1_kernel assumes K=2048");

    constexpr int kWarps = (kMTile <= 8) ? 8 : 4;
    constexpr int kThreads = kWarps * 32;
    constexpr int kRowsPerCta = kWarps * 16;                       // 128 for <8>, 64 for <16|32>
    constexpr int kCandChunks = kRowsPerCta / 32;                  // 4 for <8>, 2 for <16|32>
    constexpr int kTopK = static_cast<int>(kDFlash2SelectorTopK);  // 16
    constexpr int kNumNChunks = kMTile / 8;                        // 1, 2, or 4
    constexpr int kHalfM = (kMTile <= 16) ? kMTile : 16;           // 8 or 16
    constexpr int kCandStride = kRowsPerCta + 8;                   // 136 or 72 (bank-reduced)
    constexpr int kVecX = static_cast<int>(kDFlash2HiddenSize / 8u); // 256 uint4s per BF16 row

    __shared__ float s_top_val[kMTile][kTopK];
    __shared__ int32_t s_top_id[kMTile][kTopK];
    __shared__ float s_cand_val[kHalfM][kCandStride];
    __shared__ int32_t s_cand_id[kHalfM][kCandStride];

    if (m <= 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int m_eff = (m < kMTile) ? m : kMTile;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int raw_t = (t == 1) ? 2 : ((t == 2) ? 1 : t);
    const bool hi_half = (t >= 2);

    // Pre-ACQBULK parallel init of running Top-16 slots.
    for (int idx = tid; idx < m_eff * kTopK; idx += kThreads) {
        const int rm = idx >> 4;
        const int c = idx & 15;
        s_top_val[rm][c] = -INFINITY;
        s_top_id[rm][c] = n;
    }
    __syncthreads();

    // Wait for preceding RMSNorm / pred_hidden extraction before reading X.
    cudaGridDependencySynchronize();

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const int blk_n0 = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int blk_stride = static_cast<int>(gridDim.x) * kRowsPerCta;

    for (int blk_n = blk_n0; blk_n < n; blk_n += blk_stride) {
        const int rbase = blk_n + warp_id * 16;

        float acc0[kNumNChunks], acc1[kNumNChunks], acc2[kNumNChunks], acc3[kNumNChunks];
        #pragma unroll
        for (int nc = 0; nc < kNumNChunks; ++nc) {
            acc0[nc] = 0.0f;
            acc1[nc] = 0.0f;
            acc2[nc] = 0.0f;
            acc3[nc] = 0.0f;
        }

        if (rbase < n) {
            const int p_lo = (rbase + g < n) ? (rbase + g) : (n - 1);
            const int p_hi = (rbase + g + 8 < n) ? (rbase + g + 8) : (n - 1);
            auto run_group = [&](int grp_idx, const uint32_t wl[4], const uint32_t wh[4],
                                 float scl, float sch) {
                const int x_col_off = grp_idx * 16 + raw_t * 4;
                #pragma unroll
                for (int nc = 0; nc < kNumNChunks; ++nc) {
                    const int b = nc * 8 + g;
                    const uint4* __restrict__ x_row =
                        (b < m_eff) ? (x_base + static_cast<int64_t>(b) * kVecX) : x_base;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    uint4 u0, u1;
                    df_ld_el_v8(x_row + x_col_off, u0, u1);
                    df_w4_mma_pair_u4(d0, d1, d2, d3, wl[0], wh[0], u0);
                    df_w4_mma_pair_u4(d0, d1, d2, d3, wl[1], wh[1], u1);
                    df_ld_el_v8(x_row + x_col_off + 2, u0, u1);
                    df_w4_mma_pair_u4(d0, d1, d2, d3, wl[2], wh[2], u0);
                    df_w4_mma_pair_u4(d0, d1, d2, d3, wl[3], wh[3], u1);
                    acc0[nc] = fmaf(d0, scl, acc0[nc]);
                    acc1[nc] = fmaf(d1, scl, acc1[nc]);
                    acc2[nc] = fmaf(d2, sch, acc2[nc]);
                    acc3[nc] = fmaf(d3, sch, acc3[nc]);
                }
            };

            if constexpr (kMTile <= 16) {
                const uint32_t* __restrict__ wlo_ptr =
                    w_packed + static_cast<size_t>(p_lo) * 256u + static_cast<size_t>(t) * 8u;
                const uint32_t* __restrict__ whi_ptr =
                    w_packed + static_cast<size_t>(p_hi) * 256u + static_cast<size_t>(t) * 8u;
                const float* __restrict__ slo_ptr = w_scales + static_cast<size_t>(p_lo) * 16u;
                const float* __restrict__ shi_ptr = w_scales + static_cast<size_t>(p_hi) * 16u;

                uint4 loa_cur, lob_cur, hia_cur, hib_cur;
                df_ld_na_ef_128b_v8(wlo_ptr, loa_cur, lob_cur);
                df_ld_na_ef_128b_v8(whi_ptr, hia_cur, hib_cur);
                float2 scl_cur = df_ld_cs_f32x2(slo_ptr);
                float2 sch_cur = df_ld_cs_f32x2(shi_ptr);

                #pragma unroll 1
                for (int gp = 0; gp < 8; ++gp) {
                    const uint32_t recv_lo0 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.x : lob_cur.x, 2);
                    const uint32_t recv_lo1 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.y : lob_cur.y, 2);
                    const uint32_t recv_lo2 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.z : lob_cur.z, 2);
                    const uint32_t recv_lo3 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.w : lob_cur.w, 2);
                    const uint32_t recv_hi0 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.x : hib_cur.x, 2);
                    const uint32_t recv_hi1 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.y : hib_cur.y, 2);
                    const uint32_t recv_hi2 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.z : hib_cur.z, 2);
                    const uint32_t recv_hi3 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.w : hib_cur.w, 2);

                    const uint32_t wl0[4] = {
                        hi_half ? recv_lo0 : loa_cur.x, hi_half ? recv_lo1 : loa_cur.y,
                        hi_half ? recv_lo2 : loa_cur.z, hi_half ? recv_lo3 : loa_cur.w
                    };
                    const uint32_t wh0[4] = {
                        hi_half ? recv_hi0 : hia_cur.x, hi_half ? recv_hi1 : hia_cur.y,
                        hi_half ? recv_hi2 : hia_cur.z, hi_half ? recv_hi3 : hia_cur.w
                    };
                    const uint32_t wl1[4] = {
                        hi_half ? lob_cur.x : recv_lo0, hi_half ? lob_cur.y : recv_lo1,
                        hi_half ? lob_cur.z : recv_lo2, hi_half ? lob_cur.w : recv_lo3
                    };
                    const uint32_t wh1[4] = {
                        hi_half ? hib_cur.x : recv_hi0, hi_half ? hib_cur.y : recv_hi1,
                        hi_half ? hib_cur.z : recv_hi2, hi_half ? hib_cur.w : recv_hi3
                    };

                    const float scl1 = scl_cur.y;
                    const float sch1 = sch_cur.y;

                    run_group(2 * gp + 0, wl0, wh0, scl_cur.x, sch_cur.x);

                    if (gp + 1 < 8) {
                        df_ld_na_ef_128b_v8(wlo_ptr + (gp + 1) * 32, loa_cur, lob_cur);
                        df_ld_na_ef_128b_v8(whi_ptr + (gp + 1) * 32, hia_cur, hib_cur);
                        scl_cur = df_ld_cs_f32x2(slo_ptr + (gp + 1) * 2);
                        sch_cur = df_ld_cs_f32x2(shi_ptr + (gp + 1) * 2);
                    }

                    run_group(2 * gp + 1, wl1, wh1, scl1, sch1);
                }
            } else {
                // kMTile == 32: minimal live register footprint (REG <= 128, STACK:0, LDL/STL:0).
                #pragma unroll 1
                for (int gp = 0; gp < 8; ++gp) {
                    uint4 loa_cur, lob_cur, hia_cur, hib_cur;
                    const size_t gp_woff = static_cast<size_t>(gp * 32 + t * 8);
                    df_ld_na_ef_128b_v8(w_packed + static_cast<size_t>(p_lo) * 256u + gp_woff,
                                       loa_cur, lob_cur);
                    df_ld_na_ef_128b_v8(w_packed + static_cast<size_t>(p_hi) * 256u + gp_woff,
                                       hia_cur, hib_cur);
                    const float2 scl_cur =
                        df_ld_cs_f32x2(w_scales + static_cast<size_t>(p_lo) * 16u + gp * 2);
                    const float2 sch_cur =
                        df_ld_cs_f32x2(w_scales + static_cast<size_t>(p_hi) * 16u + gp * 2);

                    const uint32_t recv_lo0 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.x : lob_cur.x, 2);
                    const uint32_t recv_lo1 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.y : lob_cur.y, 2);
                    const uint32_t recv_lo2 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.z : lob_cur.z, 2);
                    const uint32_t recv_lo3 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? loa_cur.w : lob_cur.w, 2);
                    const uint32_t recv_hi0 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.x : hib_cur.x, 2);
                    const uint32_t recv_hi1 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.y : hib_cur.y, 2);
                    const uint32_t recv_hi2 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.z : hib_cur.z, 2);
                    const uint32_t recv_hi3 =
                        __shfl_xor_sync(0xFFFFFFFFu, hi_half ? hia_cur.w : hib_cur.w, 2);

                    uint32_t wl0 = hi_half ? recv_lo0 : loa_cur.x;
                    uint32_t wl1 = hi_half ? recv_lo1 : loa_cur.y;
                    uint32_t wl2 = hi_half ? recv_lo2 : loa_cur.z;
                    uint32_t wl3 = hi_half ? recv_lo3 : loa_cur.w;
                    uint32_t wh0 = hi_half ? recv_hi0 : hia_cur.x;
                    uint32_t wh1 = hi_half ? recv_hi1 : hia_cur.y;
                    uint32_t wh2 = hi_half ? recv_hi2 : hia_cur.z;
                    uint32_t wh3 = hi_half ? recv_hi3 : hia_cur.w;

                    const uint32_t nwl0 = hi_half ? lob_cur.x : recv_lo0;
                    const uint32_t nwl1 = hi_half ? lob_cur.y : recv_lo1;
                    const uint32_t nwl2 = hi_half ? lob_cur.z : recv_lo2;
                    const uint32_t nwl3 = hi_half ? lob_cur.w : recv_lo3;
                    const uint32_t nwh0 = hi_half ? hib_cur.x : recv_hi0;
                    const uint32_t nwh1 = hi_half ? hib_cur.y : recv_hi1;
                    const uint32_t nwh2 = hi_half ? hib_cur.z : recv_hi2;
                    const uint32_t nwh3 = hi_half ? hib_cur.w : recv_hi3;

                    float scl = scl_cur.x;
                    float sch = sch_cur.x;

                    #pragma unroll 1
                    for (int sub = 0; sub < 2; ++sub) {
                        const int x_col_off = (2 * gp + sub) * 16 + raw_t * 4;
                        #pragma unroll
                        for (int nc = 0; nc < 4; ++nc) {
                            const int b = nc * 8 + g;
                            const uint4* __restrict__ x_row =
                                (b < m_eff) ? (x_base + static_cast<int64_t>(b) * kVecX) : x_base;
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            uint4 u0, u1;
                            df_ld_el_v8(x_row + x_col_off, u0, u1);
                            df_w4_mma_pair_u4(d0, d1, d2, d3, wl0, wh0, u0);
                            df_w4_mma_pair_u4(d0, d1, d2, d3, wl1, wh1, u1);
                            df_ld_el_v8(x_row + x_col_off + 2, u0, u1);
                            df_w4_mma_pair_u4(d0, d1, d2, d3, wl2, wh2, u0);
                            df_w4_mma_pair_u4(d0, d1, d2, d3, wl3, wh3, u1);
                            acc0[nc] = fmaf(d0, scl, acc0[nc]);
                            acc1[nc] = fmaf(d1, scl, acc1[nc]);
                            acc2[nc] = fmaf(d2, sch, acc2[nc]);
                            acc3[nc] = fmaf(d3, sch, acc3[nc]);
                        }
                        wl0 = nwl0; wl1 = nwl1; wl2 = nwl2; wl3 = nwl3;
                        wh0 = nwh0; wh1 = nwh1; wh2 = nwh2; wh3 = nwh3;
                        scl = scl_cur.y;
                        sch = sch_cur.y;
                    }
                }
            }
        }

        const int r_lo = rbase + g;
        const int r_hi = rbase + g + 8;
        const bool valid_lo = (r_lo < n);
        const bool valid_hi = (r_hi < n);
        const int cand_lo = warp_id * 16 + g;
        const int cand_hi = cand_lo + 8;

        auto merge_pass_rows = [&](int pass_m0, int pass_m_end) {
            for (int rm = pass_m0 + warp_id; rm < pass_m_end; rm += kWarps) {
                const float kth_v = s_top_val[rm][kTopK - 1];
                const int32_t kth_id = s_top_id[rm][kTopK - 1];
                const int rm_local = rm - pass_m0;

                float best_v = (lane < kTopK) ? s_top_val[rm][lane] : -INFINITY;
                int32_t best_id = (lane < kTopK) ? s_top_id[rm][lane] : n;
                bool updated = false;

                #pragma unroll
                for (int chunk = 0; chunk < kCandChunks; ++chunk) {
                    const float cv = s_cand_val[rm_local][chunk * 32 + lane];
                    const int32_t cid = s_cand_id[rm_local][chunk * 32 + lane];
                    const float cur_v = updated ? __shfl_sync(0xFFFFFFFFu, best_v, kTopK - 1) : kth_v;
                    const int32_t cur_id = updated ? __shfl_sync(0xFFFFFFFFu, best_id, kTopK - 1) : kth_id;
                    if (__any_sync(0xFFFFFFFFu, df_better_tok(cv, cid, cur_v, cur_id))) {
                        df_warp_merge_top32_reg(best_v, best_id, cv, cid, lane);
                        updated = true;
                    }
                }
                if (updated && lane < kTopK) {
                    s_top_val[rm][lane] = best_v;
                    s_top_id[rm][lane] = best_id;
                }
            }
        };

        // Pass 0: batch rows 0..min(m_eff, kHalfM)-1 (nc = 0 for kMTile=8, nc = 0..1 for 16/32).
        constexpr int kPass0Chunks = (kMTile == 8) ? 1 : 2;
        #pragma unroll
        for (int nc = 0; nc < kPass0Chunks; ++nc) {
            const int b0 = nc * 8 + 2 * t;
            const int b1 = b0 + 1;
            if (b0 < m_eff) {
                s_cand_val[b0][cand_lo] =
                    valid_lo ? __bfloat162float(__float2bfloat16_rn(acc0[nc])) : -INFINITY;
                s_cand_id[b0][cand_lo] = valid_lo ? r_lo : n;
                s_cand_val[b0][cand_hi] =
                    valid_hi ? __bfloat162float(__float2bfloat16_rn(acc2[nc])) : -INFINITY;
                s_cand_id[b0][cand_hi] = valid_hi ? r_hi : n;
            }
            if (b1 < m_eff) {
                s_cand_val[b1][cand_lo] =
                    valid_lo ? __bfloat162float(__float2bfloat16_rn(acc1[nc])) : -INFINITY;
                s_cand_id[b1][cand_lo] = valid_lo ? r_lo : n;
                s_cand_val[b1][cand_hi] =
                    valid_hi ? __bfloat162float(__float2bfloat16_rn(acc3[nc])) : -INFINITY;
                s_cand_id[b1][cand_hi] = valid_hi ? r_hi : n;
            }
        }
        __syncthreads();

        const int pass0_end = (m_eff < kHalfM) ? m_eff : kHalfM;
        merge_pass_rows(0, pass0_end);
        __syncthreads();

        // Pass 1 (kMTile == 32 only): batch rows 16..m_eff-1 (nc = 2..3).
        if constexpr (kMTile == 32) {
            if (m_eff > 16) {
                #pragma unroll
                for (int nc = 2; nc < 4; ++nc) {
                    const int b0_local = (nc - 2) * 8 + 2 * t;
                    const int b1_local = b0_local + 1;
                    const int rm0 = 16 + b0_local;
                    const int rm1 = 16 + b1_local;
                    if (rm0 < m_eff) {
                        s_cand_val[b0_local][cand_lo] =
                            valid_lo ? __bfloat162float(__float2bfloat16_rn(acc0[nc])) : -INFINITY;
                        s_cand_id[b0_local][cand_lo] = valid_lo ? r_lo : n;
                        s_cand_val[b0_local][cand_hi] =
                            valid_hi ? __bfloat162float(__float2bfloat16_rn(acc2[nc])) : -INFINITY;
                        s_cand_id[b0_local][cand_hi] = valid_hi ? r_hi : n;
                    }
                    if (rm1 < m_eff) {
                        s_cand_val[b1_local][cand_lo] =
                            valid_lo ? __bfloat162float(__float2bfloat16_rn(acc1[nc])) : -INFINITY;
                        s_cand_id[b1_local][cand_lo] = valid_lo ? r_lo : n;
                        s_cand_val[b1_local][cand_hi] =
                            valid_hi ? __bfloat162float(__float2bfloat16_rn(acc3[nc])) : -INFINITY;
                        s_cand_id[b1_local][cand_hi] = valid_hi ? r_hi : n;
                    }
                }
                __syncthreads();

                merge_pass_rows(16, m_eff);
                __syncthreads();
            }
        }
    }

    // 提前触发第二步归约核函数启动；第二步的 ACQBULK 会等待下面所有局部结果写回完成。
    cudaTriggerProgrammaticLaunchCompletion();

    // Coalesced partial scatter to [m, gridDim.x, 16].
    for (int idx = tid; idx < m_eff * kTopK; idx += kThreads) {
        const int rm = idx >> 4;
        const int c = idx & 15;
        const size_t out_idx =
            (static_cast<size_t>(rm) * gridDim.x + blockIdx.x) * kTopK + static_cast<size_t>(c);
        partial_vals[out_idx] = s_top_val[rm][c];
        partial_ids[out_idx] = s_top_id[rm][c];
    }
}
