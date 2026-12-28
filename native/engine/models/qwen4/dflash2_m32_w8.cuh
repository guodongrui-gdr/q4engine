#pragma once

// ============================================================================
// DFlash2 M in [17, 32] BF16 Fused Kernels + Draft-Only W8A16 INT8 5-Layer
// 融合 Tensor Core 矩阵乘法与 MLP 核函数（SM120，严格 FP32 累加，纯 FP32 按行缩放，
// 零 E8M0，完整支持核函数提前启动衔接）。
//
// Internal header intended to be #included inside the anonymous namespace of
// native/engine/models/qwen4/dflash2.cu right after
// dflash2_mlp_gate_up_swiglu_tc_m16_kernel.
// ============================================================================

// Interleaved 4-INT8 zero-I2F unpack (LOP3+HSUB2) + 2x m16n8k16 HMMA for M in [17, 32]:
// unpacks each 4-byte INT8 word ONCE into 2 BF16x2 regs and reuses across both M-tiles
// ([0..15] -> c0..c3 and [16..31] -> c4..c7) with overlapped X loads.
__device__ __forceinline__ void df_mma4_i8_m32_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    float& c4, float& c5, float& c6, float& c7,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 x2a, uint4 x2b, uint4 x3a, uint4 x3b,
    uint4 i8) {
    uint32_t b0, b1;
    df_unpack_i8x4_to_bf16x4(i8.x, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, b0, b1);
    df_mma_m16n8k16_bf16_f32(c4, c5, c6, c7, x2a.x, x3a.x, x2a.y, x3a.y, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.y, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, b0, b1);
    df_mma_m16n8k16_bf16_f32(c4, c5, c6, c7, x2a.z, x3a.z, x2a.w, x3a.w, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.z, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, b0, b1);
    df_mma_m16n8k16_bf16_f32(c4, c5, c6, c7, x2b.x, x3b.x, x2b.y, x3b.y, b0, b1);
    df_unpack_i8x4_to_bf16x4(i8.w, b0, b1);
    df_mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, b0, b1);
    df_mma_m16n8k16_bf16_f32(c4, c5, c6, c7, x2b.z, x3b.z, x2b.w, x3b.w, b0, b1);
}

struct alignas(16) df_bf16x8 {
    __nv_bfloat162 v0;
    __nv_bfloat162 v1;
    __nv_bfloat162 v2;
    __nv_bfloat162 v3;
};
static_assert(sizeof(df_bf16x8) == 16, "df_bf16x8 must be 16 bytes for LDG.128");

__device__ __forceinline__ uint32_t df_pack_bf16x4_to_i8x4(
    __nv_bfloat162 lo, __nv_bfloat162 hi, float inv_s) {
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    const int q0 = __float2int_rn(fminf(fmaxf(f0.x * inv_s, -127.0f), 127.0f));
    const int q1 = __float2int_rn(fminf(fmaxf(f0.y * inv_s, -127.0f), 127.0f));
    const int q2 = __float2int_rn(fminf(fmaxf(f1.x * inv_s, -127.0f), 127.0f));
    const int q3 = __float2int_rn(fminf(fmaxf(f1.y * inv_s, -127.0f), 127.0f));
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

// ----------------------------------------------------------------------------
// 3i. SM120 单波次 Split-K BF16 Tensor Core 矩阵乘法（M in [17, 32]，严格 FP32 累加，核函数提前启动）
//     2x weight bandwidth reuse across M-tiles [0..15] and [16..31].
// ----------------------------------------------------------------------------
template <int kWarpsK, int kMinBlocks, bool kUse128B>
__global__ __launch_bounds__(kWarpsK * 32, kMinBlocks) void dflash2_gemm_splitk_tc_m32_kernel(
    const __nv_bfloat16* __restrict__ x, // [m, k] BF16, 32B aligned
    const __nv_bfloat16* __restrict__ w, // [n, k] BF16, 32B aligned
    float* __restrict__ partials,        // [split_k, m, n] FP32
    int m,
    int n,
    int k,
    int k_chunk_elems) {
    __shared__ float s_red[kWarpsK][32][8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int split_idx = static_cast<int>(blockIdx.y);
    if (n_base >= n) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int wk = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec = k >> 3;
    const int kv_beg = (split_idx * k_chunk_elems) >> 3;
    const int kv_end = min(k_vec, ((split_idx + 1) * k_chunk_elems) >> 3);

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * k_vec) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * k_vec) : x_base;
    const uint4* __restrict__ x2_row =
        (g + 16 < m) ? (x_base + static_cast<int64_t>(g + 16) * k_vec) : x_base;
    const uint4* __restrict__ x3_row =
        (g + 24 < m) ? (x_base + static_cast<int64_t>(g + 24) * k_vec) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = kv_beg + wk * 8 + t * 2;

    uint4 wa{0, 0, 0, 0}, wb{0, 0, 0, 0};
    const bool has_first = (kv + 1 < kv_end);
    if (has_first) {
        if constexpr (kUse128B) {
            df_ld_na_ef_128b_v8(w_row + kv, wa, wb);
        } else {
            df_ld_na_ef_v8(w_row + kv, wa, wb);
        }
    }
    cudaGridDependencySynchronize();

    if (has_first) {
        #pragma unroll 1
        for (; kv + kVecStride + 1 < kv_end; kv += kVecStride) {
            uint4 nwa, nwb;
            if constexpr (kUse128B) {
                df_ld_na_ef_128b_v8(w_row + kv + kVecStride, nwa, nwb);
            } else {
                df_ld_na_ef_v8(w_row + kv + kVecStride, nwa, nwb);
            }
            uint4 xa0, xb0, xa1, xb1;
            df_ld_el_v8(x0_row + kv, xa0, xb0);
            df_ld_el_v8(x1_row + kv, xa1, xb1);
            df_mma4_v8_bf16_f32(c0, c1, c2, c3, xa0, xb0, xa1, xb1, wa, wb);
            df_ld_el_v8(x2_row + kv, xa0, xb0);
            df_ld_el_v8(x3_row + kv, xa1, xb1);
            df_mma4_v8_bf16_f32(c4, c5, c6, c7, xa0, xb0, xa1, xb1, wa, wb);
            wa = nwa;
            wb = nwb;
        }
        uint4 xa0, xb0, xa1, xb1;
        df_ld_el_v8(x0_row + kv, xa0, xb0);
        df_ld_el_v8(x1_row + kv, xa1, xb1);
        df_mma4_v8_bf16_f32(c0, c1, c2, c3, xa0, xb0, xa1, xb1, wa, wb);
        df_ld_el_v8(x2_row + kv, xa0, xb0);
        df_ld_el_v8(x3_row + kv, xa1, xb1);
        df_mma4_v8_bf16_f32(c4, c5, c6, c7, xa0, xb0, xa1, xb1, wa, wb);
    }

    if constexpr (kWarpsK == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        if ((n_base + 2 * t) < n) {
            const size_t split_base =
                static_cast<size_t>(split_idx) * static_cast<size_t>(m) * static_cast<size_t>(n) +
                static_cast<size_t>(n_base + 2 * t);
            if (g < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g) * static_cast<size_t>(n)) =
                    make_float2(c0, c1);
            }
            if (g + 8 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 8) * static_cast<size_t>(n)) =
                    make_float2(c2, c3);
            }
            if (g + 16 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 16) * static_cast<size_t>(n)) =
                    make_float2(c4, c5);
            }
            if (g + 24 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 24) * static_cast<size_t>(n)) =
                    make_float2(c6, c7);
            }
        }
    } else {
        s_red[wk][g][2 * t] = c0;
        s_red[wk][g][2 * t + 1] = c1;
        s_red[wk][g + 8][2 * t] = c2;
        s_red[wk][g + 8][2 * t + 1] = c3;
        s_red[wk][g + 16][2 * t] = c4;
        s_red[wk][g + 16][2 * t + 1] = c5;
        s_red[wk][g + 24][2 * t] = c6;
        s_red[wk][g + 24][2 * t + 1] = c7;
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();

        const int tid = static_cast<int>(threadIdx.x);
        constexpr int kThreads = kWarpsK * 32;
        #pragma unroll
        for (int idx = tid; idx < 256; idx += kThreads) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            if (rm < m && (n_base + rn) < n) {
                float sum = s_red[0][rm][rn];
                #pragma unroll
                for (int w_i = 1; w_i < kWarpsK; ++w_i) {
                    sum += s_red[w_i][rm][rn];
                }
                partials[(static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                          static_cast<size_t>(rm)) * static_cast<size_t>(n) +
                         static_cast<size_t>(n_base + rn)] = sum;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3j. Fused SM120 MLP Gate+Up BF16 TC + SwiGLU for M in [17, 32]
//     64 线程（2 个 K 线程束，4 KiB 共享内存）-> 每个 SM 可驻留 5 个以上线程块 ->
//     在 188 个 SM 上全部 768 个线程块可单波次完成（消除 768 与 752 的跨波次尾延迟），
//     并启用双缓冲权重预取。
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64, 6) void dflash2_mlp_gate_up_swiglu_tc_m32_kernel(
    const __nv_bfloat16* __restrict__ x,          // [m, 2048] BF16, 32B aligned
    const __nv_bfloat16* __restrict__ w_gate_up,  // [12288, 2048] = [gate(6144); up(6144)]
    __nv_bfloat16* __restrict__ mlp_mid,          // [m, 6144] BF16
    int m) {
    constexpr int kWarpsK = 2;
    constexpr int kInter = static_cast<int>(kDFlash2IntermediateSize); // 6144
    constexpr int kVec = static_cast<int>(kDFlash2HiddenSize / 8u);    // 256 uint4s

    __shared__ float s_g[kWarpsK][32][8];
    __shared__ float s_u[kWarpsK][32][8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    if (n_base >= kInter) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int wk = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_gate_up);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * kVec) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * kVec) : x_base;
    const uint4* __restrict__ x2_row =
        (g + 16 < m) ? (x_base + static_cast<int64_t>(g + 16) * kVec) : x_base;
    const uint4* __restrict__ x3_row =
        (g + 24 < m) ? (x_base + static_cast<int64_t>(g + 24) * kVec) : x_base;
    const uint4* __restrict__ wg_row = w_base + static_cast<int64_t>(n_base + g) * kVec;
    const uint4* __restrict__ wu_row = w_base + static_cast<int64_t>(kInter + n_base + g) * kVec;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cg4 = 0.0f, cg5 = 0.0f, cg6 = 0.0f, cg7 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    float cu4 = 0.0f, cu5 = 0.0f, cu6 = 0.0f, cu7 = 0.0f;

    constexpr int kVecStride = kWarpsK * 8;
    int kv = wk * 8 + t * 2;

    uint4 wga, wgb, wua, wub;
    df_ld_na_ef_128b_v8(wg_row + kv, wga, wgb);
    df_ld_na_ef_128b_v8(wu_row + kv, wua, wub);
    cudaGridDependencySynchronize();

    // Full double-buffered prefetch: issues both next gate & up GDDR7 loads at loop top,
    // hiding DRAM latency across all 16 HMMAs (REG <= 128, STACK:0, 3 CTAs/SM).
    #pragma unroll 1
    for (; kv + kVecStride + 1 < kVec; kv += kVecStride) {
        uint4 nwga, nwgb, nwua, nwub;
        df_ld_na_ef_128b_v8(wg_row + kv + kVecStride, nwga, nwgb);
        df_ld_na_ef_128b_v8(wu_row + kv + kVecStride, nwua, nwub);
        uint4 xa0, xb0, xa1, xb1;
        df_ld_el_v8(x0_row + kv, xa0, xb0);
        df_ld_el_v8(x1_row + kv, xa1, xb1);
        df_mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, xa0, xb0, xa1, xb1, wga, wgb);
        df_mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, xa0, xb0, xa1, xb1, wua, wub);

        df_ld_el_v8(x2_row + kv, xa0, xb0);
        df_ld_el_v8(x3_row + kv, xa1, xb1);
        df_mma4_v8_bf16_f32(cg4, cg5, cg6, cg7, xa0, xb0, xa1, xb1, wga, wgb);
        df_mma4_v8_bf16_f32(cu4, cu5, cu6, cu7, xa0, xb0, xa1, xb1, wua, wub);
        wga = nwga;
        wgb = nwgb;
        wua = nwua;
        wub = nwub;
    }
    {
        uint4 xa0, xb0, xa1, xb1;
        df_ld_el_v8(x0_row + kv, xa0, xb0);
        df_ld_el_v8(x1_row + kv, xa1, xb1);
        df_mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, xa0, xb0, xa1, xb1, wga, wgb);
        df_mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, xa0, xb0, xa1, xb1, wua, wub);

        df_ld_el_v8(x2_row + kv, xa0, xb0);
        df_ld_el_v8(x3_row + kv, xa1, xb1);
        df_mma4_v8_bf16_f32(cg4, cg5, cg6, cg7, xa0, xb0, xa1, xb1, wga, wgb);
        df_mma4_v8_bf16_f32(cu4, cu5, cu6, cu7, xa0, xb0, xa1, xb1, wua, wub);
    }

    s_g[wk][g][2 * t] = cg0;
    s_g[wk][g][2 * t + 1] = cg1;
    s_g[wk][g + 8][2 * t] = cg2;
    s_g[wk][g + 8][2 * t + 1] = cg3;
    s_g[wk][g + 16][2 * t] = cg4;
    s_g[wk][g + 16][2 * t + 1] = cg5;
    s_g[wk][g + 24][2 * t] = cg6;
    s_g[wk][g + 24][2 * t + 1] = cg7;

    s_u[wk][g][2 * t] = cu0;
    s_u[wk][g][2 * t + 1] = cu1;
    s_u[wk][g + 8][2 * t] = cu2;
    s_u[wk][g + 8][2 * t + 1] = cu3;
    s_u[wk][g + 16][2 * t] = cu4;
    s_u[wk][g + 16][2 * t + 1] = cu5;
    s_u[wk][g + 24][2 * t] = cu6;
    s_u[wk][g + 24][2 * t + 1] = cu7;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();

    const int tid = static_cast<int>(threadIdx.x);
    #pragma unroll
    for (int idx = tid; idx < 256; idx += 64) {
        const int rm = idx >> 3;
        const int rn = idx & 7;
        if (rm < m) {
            const float gf = s_g[0][rm][rn] + s_g[1][rm][rn];
            const float uf = s_u[0][rm][rn] + s_u[1][rm][rn];
            const float gb = __bfloat162float(__float2bfloat16_rn(gf));
            const float ub = __bfloat162float(__float2bfloat16_rn(uf));
            const float silu = gb * __frcp_rn(1.0f + __expf(-gb));
            mlp_mid[static_cast<size_t>(rm) * kInter + static_cast<size_t>(n_base + rn)] =
                __float2bfloat16_rn(silu * ub);
        }
    }
}

// ----------------------------------------------------------------------------
// 3k. Draft-Only Per-Row Symmetric INT8 Quantizer for Arbitrary K (mult of 256)
//     Grid: (n + 7) / 8, Block: 256 (8 warps, 1 warp/row).
//     Pure FP32 per-row scale = amax / 127.0f, ZERO E8M0/UE8M0.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void dflash2_quantize_rows_w8_kernel(
    const __nv_bfloat16* __restrict__ w_bf16, // [n, k] BF16, 16B+ aligned
    int8_t* __restrict__ out_w8,              // [n, k] INT8, contiguous
    float* __restrict__ out_scales,           // [n] FP32
    int n,
    int k) {
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 8 + warp_id;
    if (row >= n) return;

    const int k_vec = k >> 3; // 8 BF16 per df_bf16x8, 8 INT8 per uint2
    const df_bf16x8* __restrict__ src = reinterpret_cast<const df_bf16x8*>(
        w_bf16 + static_cast<size_t>(row) * static_cast<size_t>(k));
    uint2* __restrict__ dst = reinterpret_cast<uint2*>(
        out_w8 + static_cast<size_t>(row) * static_cast<size_t>(k));

    float amax = 0.0f;
    for (int v_idx = lane; v_idx < k_vec; v_idx += 32) {
        const df_bf16x8 v = src[v_idx];
        const float2 f0 = __bfloat1622float2(v.v0);
        const float2 f1 = __bfloat1622float2(v.v1);
        const float2 f2 = __bfloat1622float2(v.v2);
        const float2 f3 = __bfloat1622float2(v.v3);
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    amax = dflash2_warp_max(amax);

    const float scale = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        out_scales[row] = scale;
    }

    for (int v_idx = lane; v_idx < k_vec; v_idx += 32) {
        const df_bf16x8 v = src[v_idx];
        const uint32_t w0 = df_pack_bf16x4_to_i8x4(v.v0, v.v1, inv_s);
        const uint32_t w1 = df_pack_bf16x4_to_i8x4(v.v2, v.v3, inv_s);
        dst[v_idx] = make_uint2(w0, w1);
    }
}

// ----------------------------------------------------------------------------
// 3l. 仅草稿使用的 W8A16 Split-K Tensor Core 矩阵乘法（M <= 8，严格 FP32 累加，核函数提前启动）
//     Scales each partial by pure FP32 w_scales[col] before storing into
//     partials[split_idx, rm, col], keeping all fused epilogue consumers
//     100% unchanged.
// ----------------------------------------------------------------------------
template <int kWarpsK, int kMinBlocks, bool kUse128B>
__global__ __launch_bounds__(kWarpsK * 32, kMinBlocks) void dflash2_gemm_splitk_tc_w8_m8_kernel(
    const __nv_bfloat16* __restrict__ x, // [m, k] BF16, 32B aligned
    const int8_t* __restrict__ w_i8,     // [n, k] INT8, 32B aligned
    const float* __restrict__ w_scales,  // [n] FP32
    float* __restrict__ partials,        // [split_k, m, n] FP32
    int m,
    int n,
    int k,
    int k_chunk_elems) {
    __shared__ float s_red[kWarpsK][8][8];
    __shared__ float s_sc[8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int split_idx = static_cast<int>(blockIdx.y);
    if (n_base >= n) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kWarpsK > 1) {
        if (tid < 8) {
            const int col = n_base + tid;
            s_sc[tid] = (col < n) ? w_scales[col] : 0.0f;
        }
    }

    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec_x = k >> 3;
    const int k_vec_w = k >> 4;
    const int wv_beg = (split_idx * k_chunk_elems) >> 4;
    const int wv_end = min(k_vec_w, ((split_idx + 1) * k_chunk_elems) >> 4);

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_i8);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * k_vec_x) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec_w;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    constexpr int kWVecStride = kWarpsK * 8; // kWarpsK * 128 K-elements
    int wv_base = wv_beg + wk * 8;

    uint4 i8a{0, 0, 0, 0}, i8b{0, 0, 0, 0};
    const bool has_first = (wv_base + 8 <= wv_end);
    if (has_first) {
        const int wv = wv_base + t * 2;
        if constexpr (kUse128B) {
            df_ld_na_ef_128b_v8(w_row + wv, i8a, i8b);
        } else {
            df_ld_na_ef_v8(w_row + wv, i8a, i8b);
        }
    }
    cudaGridDependencySynchronize();

    if (has_first) {
        #pragma unroll 1
        for (; wv_base + kWVecStride + 8 <= wv_end; wv_base += kWVecStride) {
            const int wv = wv_base + t * 2;
            uint4 next_i8a, next_i8b;
            if constexpr (kUse128B) {
                df_ld_na_ef_128b_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            } else {
                df_ld_na_ef_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            }
            const int xv = wv * 2;
            uint4 x0a, x0b;
            df_ld_el_v8(x0_row + xv, x0a, x0b);
            df_mma4_i8_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, i8a);
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
            df_mma4_i8_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, i8b);
            i8a = next_i8a;
            i8b = next_i8b;
        }
        const int xv = (wv_base + t * 2) * 2;
        uint4 x0a, x0b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_mma4_i8_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, i8a);
        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_mma4_i8_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, i8b);
        wv_base += kWVecStride;
    }

    // General warp-uniform remainder for non-128-aligned split boundaries.
    if (wv_base < wv_end) {
        const int wv = wv_base + t * 2;
        const int xv = wv * 2;
        const uint4 r_i8a = (wv < wv_end) ? w_row[wv] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 r_i8b = (wv + 1 < wv_end) ? w_row[wv + 1] : make_uint4(0u, 0u, 0u, 0u);
        uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
        if (wv < wv_end) {
            df_ld_el_v8(x0_row + xv, x0a, x0b);
        }
        df_mma4_i8_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, r_i8a);
        x0a = make_uint4(0u, 0u, 0u, 0u);
        x0b = make_uint4(0u, 0u, 0u, 0u);
        if (wv + 1 < wv_end) {
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        }
        df_mma4_i8_m8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, r_i8b);
    }

    if constexpr (kWarpsK == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        const int col0 = n_base + 2 * t;
        if (g < m && col0 < n) {
            const float sc0 = w_scales[col0];
            const float sc1 = (col0 + 1 < n) ? w_scales[col0 + 1] : 0.0f;
            const size_t out_off =
                (static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                 static_cast<size_t>(g)) * static_cast<size_t>(n) +
                static_cast<size_t>(col0);
            *reinterpret_cast<float2*>(partials + out_off) = make_float2(c0 * sc0, c1 * sc1);
        }
    } else {
        s_red[wk][g][2 * t] = c0;
        s_red[wk][g][2 * t + 1] = c1;
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();

        constexpr int kThreads = kWarpsK * 32;
        for (int idx = tid; idx < 64; idx += kThreads) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            if (rm < m && (n_base + rn) < n) {
                float sum = s_red[0][rm][rn];
                #pragma unroll
                for (int w_i = 1; w_i < kWarpsK; ++w_i) {
                    sum += s_red[w_i][rm][rn];
                }
                partials[(static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                          static_cast<size_t>(rm)) * static_cast<size_t>(n) +
                         static_cast<size_t>(n_base + rn)] = sum * s_sc[rn];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3m. 仅草稿使用的 W8A16 Split-K Tensor Core 矩阵乘法（M in [9, 16]，严格 FP32 累加，核函数提前启动）
// ----------------------------------------------------------------------------
template <int kWarpsK, int kMinBlocks, bool kUse128B>
__global__ __launch_bounds__(kWarpsK * 32, kMinBlocks) void dflash2_gemm_splitk_tc_w8_m16_kernel(
    const __nv_bfloat16* __restrict__ x, // [m, k] BF16, 32B aligned
    const int8_t* __restrict__ w_i8,     // [n, k] INT8, 32B aligned
    const float* __restrict__ w_scales,  // [n] FP32
    float* __restrict__ partials,        // [split_k, m, n] FP32
    int m,
    int n,
    int k,
    int k_chunk_elems) {
    __shared__ float s_red[kWarpsK][16][8];
    __shared__ float s_sc[8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int split_idx = static_cast<int>(blockIdx.y);
    if (n_base >= n) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kWarpsK > 1) {
        if (tid < 8) {
            const int col = n_base + tid;
            s_sc[tid] = (col < n) ? w_scales[col] : 0.0f;
        }
    }

    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec_x = k >> 3;
    const int k_vec_w = k >> 4;
    const int wv_beg = (split_idx * k_chunk_elems) >> 4;
    const int wv_end = min(k_vec_w, ((split_idx + 1) * k_chunk_elems) >> 4);

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_i8);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * k_vec_x) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * k_vec_x) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec_w;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    constexpr int kWVecStride = kWarpsK * 8;
    int wv_base = wv_beg + wk * 8;

    uint4 i8a{0, 0, 0, 0}, i8b{0, 0, 0, 0};
    const bool has_first = (wv_base + 8 <= wv_end);
    if (has_first) {
        const int wv = wv_base + t * 2;
        if constexpr (kUse128B) {
            df_ld_na_ef_128b_v8(w_row + wv, i8a, i8b);
        } else {
            df_ld_na_ef_v8(w_row + wv, i8a, i8b);
        }
    }
    cudaGridDependencySynchronize();

    if (has_first) {
        #pragma unroll 1
        for (; wv_base + kWVecStride + 8 <= wv_end; wv_base += kWVecStride) {
            const int wv = wv_base + t * 2;
            uint4 next_i8a, next_i8b;
            if constexpr (kUse128B) {
                df_ld_na_ef_128b_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            } else {
                df_ld_na_ef_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            }
            const int xv = wv * 2;
            uint4 x0a, x0b, x1a, x1b;
            df_ld_el_v8(x0_row + xv, x0a, x0b);
            df_ld_el_v8(x1_row + xv, x1a, x1b);
            df_mma4_i8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, i8a);
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
            df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
            df_mma4_i8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, i8b);
            i8a = next_i8a;
            i8b = next_i8b;
        }
        const int xv = (wv_base + t * 2) * 2;
        uint4 x0a, x0b, x1a, x1b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_ld_el_v8(x1_row + xv, x1a, x1b);
        df_mma4_i8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, i8a);
        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        df_mma4_i8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, i8b);
        wv_base += kWVecStride;
    }

    if (wv_base < wv_end) {
        const int wv = wv_base + t * 2;
        const int xv = wv * 2;
        const uint4 r_i8a = (wv < wv_end) ? w_row[wv] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 r_i8b = (wv + 1 < wv_end) ? w_row[wv + 1] : make_uint4(0u, 0u, 0u, 0u);
        uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1a = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
        if (wv < wv_end) {
            df_ld_el_v8(x0_row + xv, x0a, x0b);
            df_ld_el_v8(x1_row + xv, x1a, x1b);
        }
        df_mma4_i8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, r_i8a);
        x0a = make_uint4(0u, 0u, 0u, 0u);
        x0b = make_uint4(0u, 0u, 0u, 0u);
        x1a = make_uint4(0u, 0u, 0u, 0u);
        x1b = make_uint4(0u, 0u, 0u, 0u);
        if (wv + 1 < wv_end) {
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
            df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        }
        df_mma4_i8_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, r_i8b);
    }

    if constexpr (kWarpsK == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        const int col0 = n_base + 2 * t;
        if (col0 < n) {
            const float sc0 = w_scales[col0];
            const float sc1 = (col0 + 1 < n) ? w_scales[col0 + 1] : 0.0f;
            const size_t split_base =
                static_cast<size_t>(split_idx) * static_cast<size_t>(m) * static_cast<size_t>(n) +
                static_cast<size_t>(col0);
            if (g < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g) * static_cast<size_t>(n)) =
                    make_float2(c0 * sc0, c1 * sc1);
            }
            if (g + 8 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 8) * static_cast<size_t>(n)) =
                    make_float2(c2 * sc0, c3 * sc1);
            }
        }
    } else {
        s_red[wk][g][2 * t] = c0;
        s_red[wk][g][2 * t + 1] = c1;
        s_red[wk][g + 8][2 * t] = c2;
        s_red[wk][g + 8][2 * t + 1] = c3;
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();

        constexpr int kThreads = kWarpsK * 32;
        #pragma unroll
        for (int idx = tid; idx < 128; idx += kThreads) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            if (rm < m && (n_base + rn) < n) {
                float sum = s_red[0][rm][rn];
                #pragma unroll
                for (int w_i = 1; w_i < kWarpsK; ++w_i) {
                    sum += s_red[w_i][rm][rn];
                }
                partials[(static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                          static_cast<size_t>(rm)) * static_cast<size_t>(n) +
                         static_cast<size_t>(n_base + rn)] = sum * s_sc[rn];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3n. 仅草稿使用的 W8A16 Split-K Tensor Core 矩阵乘法（M in [17, 32]，严格 FP32 累加，核函数提前启动）
//     Unpacks each INT8 weight word once across both M-tiles [0..15] & [16..31].
// ----------------------------------------------------------------------------
template <int kWarpsK, int kMinBlocks, bool kUse128B>
__global__ __launch_bounds__(kWarpsK * 32, kMinBlocks) void dflash2_gemm_splitk_tc_w8_m32_kernel(
    const __nv_bfloat16* __restrict__ x, // [m, k] BF16, 32B aligned
    const int8_t* __restrict__ w_i8,     // [n, k] INT8, 32B aligned
    const float* __restrict__ w_scales,  // [n] FP32
    float* __restrict__ partials,        // [split_k, m, n] FP32
    int m,
    int n,
    int k,
    int k_chunk_elems) {
    __shared__ float s_red[kWarpsK][32][8];
    __shared__ float s_sc[8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    const int split_idx = static_cast<int>(blockIdx.y);
    if (n_base >= n) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kWarpsK > 1) {
        if (tid < 8) {
            const int col = n_base + tid;
            s_sc[tid] = (col < n) ? w_scales[col] : 0.0f;
        }
    }

    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec_x = k >> 3;
    const int k_vec_w = k >> 4;
    const int wv_beg = (split_idx * k_chunk_elems) >> 4;
    const int wv_end = min(k_vec_w, ((split_idx + 1) * k_chunk_elems) >> 4);

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_i8);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * k_vec_x) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * k_vec_x) : x_base;
    const uint4* __restrict__ x2_row =
        (g + 16 < m) ? (x_base + static_cast<int64_t>(g + 16) * k_vec_x) : x_base;
    const uint4* __restrict__ x3_row =
        (g + 24 < m) ? (x_base + static_cast<int64_t>(g + 24) * k_vec_x) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec_w;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

    constexpr int kWVecStride = kWarpsK * 8;
    int wv_base = wv_beg + wk * 8;

    uint4 i8a{0, 0, 0, 0}, i8b{0, 0, 0, 0};
    const bool has_first = (wv_base + 8 <= wv_end);
    if (has_first) {
        const int wv = wv_base + t * 2;
        if constexpr (kUse128B) {
            df_ld_na_ef_128b_v8(w_row + wv, i8a, i8b);
        } else {
            df_ld_na_ef_v8(w_row + wv, i8a, i8b);
        }
    }
    cudaGridDependencySynchronize();

    if (has_first) {
        #pragma unroll 1
        for (; wv_base + kWVecStride + 8 <= wv_end; wv_base += kWVecStride) {
            const int wv = wv_base + t * 2;
            uint4 next_i8a, next_i8b;
            if constexpr (kUse128B) {
                df_ld_na_ef_128b_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            } else {
                df_ld_na_ef_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            }
            const int xv = wv * 2;
            uint4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
            df_ld_el_v8(x0_row + xv, x0a, x0b);
            df_ld_el_v8(x1_row + xv, x1a, x1b);
            df_ld_el_v8(x2_row + xv, x2a, x2b);
            df_ld_el_v8(x3_row + xv, x3a, x3b);
            df_mma4_i8_m32_v8_bf16_f32(
                c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8a);
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
            df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
            df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
            df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
            df_mma4_i8_m32_v8_bf16_f32(
                c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8b);
            i8a = next_i8a;
            i8b = next_i8b;
        }
        const int xv = (wv_base + t * 2) * 2;
        uint4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_ld_el_v8(x1_row + xv, x1a, x1b);
        df_ld_el_v8(x2_row + xv, x2a, x2b);
        df_ld_el_v8(x3_row + xv, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8a);
        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
        df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8b);
        wv_base += kWVecStride;
    }

    if (wv_base < wv_end) {
        const int wv = wv_base + t * 2;
        const int xv = wv * 2;
        const bool v0 = (wv < wv_end);
        const bool v1 = (wv + 1 < wv_end);
        const uint4 r_i8a = v0 ? w_row[wv] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 r_i8b = v1 ? w_row[wv + 1] : make_uint4(0u, 0u, 0u, 0u);
        uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1a = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x2a = make_uint4(0u, 0u, 0u, 0u), x2b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x3a = make_uint4(0u, 0u, 0u, 0u), x3b = make_uint4(0u, 0u, 0u, 0u);
        if (v0) {
            df_ld_el_v8(x0_row + xv, x0a, x0b);
            df_ld_el_v8(x1_row + xv, x1a, x1b);
            df_ld_el_v8(x2_row + xv, x2a, x2b);
            df_ld_el_v8(x3_row + xv, x3a, x3b);
        }
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, r_i8a);
        if (v1) {
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
            df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
            df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
            df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
        }
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, r_i8b);
    }

    if constexpr (kWarpsK == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        const int col0 = n_base + 2 * t;
        if (col0 < n) {
            const float sc0 = w_scales[col0];
            const float sc1 = (col0 + 1 < n) ? w_scales[col0 + 1] : 0.0f;
            const size_t split_base =
                static_cast<size_t>(split_idx) * static_cast<size_t>(m) * static_cast<size_t>(n) +
                static_cast<size_t>(col0);
            if (g < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g) * static_cast<size_t>(n)) =
                    make_float2(c0 * sc0, c1 * sc1);
            }
            if (g + 8 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 8) * static_cast<size_t>(n)) =
                    make_float2(c2 * sc0, c3 * sc1);
            }
            if (g + 16 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 16) * static_cast<size_t>(n)) =
                    make_float2(c4 * sc0, c5 * sc1);
            }
            if (g + 24 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 24) * static_cast<size_t>(n)) =
                    make_float2(c6 * sc0, c7 * sc1);
            }
        }
    } else {
        s_red[wk][g][2 * t] = c0;
        s_red[wk][g][2 * t + 1] = c1;
        s_red[wk][g + 8][2 * t] = c2;
        s_red[wk][g + 8][2 * t + 1] = c3;
        s_red[wk][g + 16][2 * t] = c4;
        s_red[wk][g + 16][2 * t + 1] = c5;
        s_red[wk][g + 24][2 * t] = c6;
        s_red[wk][g + 24][2 * t + 1] = c7;
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();

        constexpr int kThreads = kWarpsK * 32;
        #pragma unroll
        for (int idx = tid; idx < 256; idx += kThreads) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            if (rm < m && (n_base + rn) < n) {
                float sum = s_red[0][rm][rn];
                #pragma unroll
                for (int w_i = 1; w_i < kWarpsK; ++w_i) {
                    sum += s_red[w_i][rm][rn];
                }
                partials[(static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                          static_cast<size_t>(rm)) * static_cast<size_t>(n) +
                         static_cast<size_t>(n_base + rn)] = sum * s_sc[rn];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3n2. 仅草稿使用的 W8A16 N16 分块 Split-K Tensor Core 矩阵乘法（M in [17, 32]，严格 FP32 累加，核函数提前启动）
//      kWarpsN=2 warps march through the same K-offset in lockstep inside each CTA,
//      sharing X rows in L1 cache -> 2x less L2 X-read traffic for M=17..32 W8A16!
//      kWarpsK=1 (64T) has zero SMEM reduction & zero __syncthreads()!
// ----------------------------------------------------------------------------
template <int kWarpsK, int kMinBlocks, bool kUse128B>
__global__ __launch_bounds__(kWarpsK * 64, kMinBlocks) void dflash2_gemm_splitk_tc_w8_n16_m32_kernel(
    const __nv_bfloat16* __restrict__ x, // [m, k] BF16, 32B aligned
    const int8_t* __restrict__ w_i8,     // [n, k] INT8, 32B aligned
    const float* __restrict__ w_scales,  // [n] FP32
    float* __restrict__ partials,        // [split_k, m, n] FP32
    int m,
    int n,
    int k,
    int k_chunk_elems) {
    constexpr int kSmemM = (kWarpsK > 1) ? 32 : 1;
    __shared__ float s_red[kWarpsK][kSmemM][16];
    __shared__ float s_sc[16];

    const int n_cta = static_cast<int>(blockIdx.x) * 16;
    const int split_idx = static_cast<int>(blockIdx.y);
    if (n_cta >= n) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (kWarpsK > 1) {
        if (tid < 16) {
            const int col = n_cta + tid;
            s_sc[tid] = (col < n) ? w_scales[col] : 0.0f;
        }
    }

    const int warp_id = tid >> 5;
    const int wn = warp_id & 1;  // 0..1 (two N8 tiles sharing L1 X loads!)
    const int wk = warp_id >> 1; // 0..kWarpsK-1
    const int n_base = n_cta + wn * 8;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int k_vec_x = k >> 3;
    const int k_vec_w = k >> 4;
    const int wv_beg = (split_idx * k_chunk_elems) >> 4;
    const int wv_end = min(k_vec_w, ((split_idx + 1) * k_chunk_elems) >> 4);

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_i8);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * k_vec_x) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * k_vec_x) : x_base;
    const uint4* __restrict__ x2_row =
        (g + 16 < m) ? (x_base + static_cast<int64_t>(g + 16) * k_vec_x) : x_base;
    const uint4* __restrict__ x3_row =
        (g + 24 < m) ? (x_base + static_cast<int64_t>(g + 24) * k_vec_x) : x_base;
    const int r = n_base + g;
    const uint4* __restrict__ w_row =
        w_base + static_cast<int64_t>(r < n ? r : (n - 1)) * k_vec_w;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

    constexpr int kWVecStride = kWarpsK * 8;
    int wv_base = wv_beg + wk * 8;

    uint4 i8a{0, 0, 0, 0}, i8b{0, 0, 0, 0};
    const bool has_first = (wv_base + 8 <= wv_end);
    if (has_first) {
        const int wv = wv_base + t * 2;
        if constexpr (kUse128B) {
            df_ld_na_ef_128b_v8(w_row + wv, i8a, i8b);
        } else {
            df_ld_na_ef_v8(w_row + wv, i8a, i8b);
        }
    }
    cudaGridDependencySynchronize();

    if (has_first) {
        #pragma unroll 1
        for (; wv_base + kWVecStride + 8 <= wv_end; wv_base += kWVecStride) {
            const int wv = wv_base + t * 2;
            uint4 next_i8a, next_i8b;
            if constexpr (kUse128B) {
                df_ld_na_ef_128b_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            } else {
                df_ld_na_ef_v8(w_row + wv + kWVecStride, next_i8a, next_i8b);
            }
            const int xv = wv * 2;
            uint4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
            df_ld_el_v8(x0_row + xv, x0a, x0b);
            df_ld_el_v8(x1_row + xv, x1a, x1b);
            df_ld_el_v8(x2_row + xv, x2a, x2b);
            df_ld_el_v8(x3_row + xv, x3a, x3b);
            df_mma4_i8_m32_v8_bf16_f32(
                c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8a);
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
            df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
            df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
            df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
            df_mma4_i8_m32_v8_bf16_f32(
                c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8b);
            i8a = next_i8a;
            i8b = next_i8b;
        }
        const int xv = (wv_base + t * 2) * 2;
        uint4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_ld_el_v8(x1_row + xv, x1a, x1b);
        df_ld_el_v8(x2_row + xv, x2a, x2b);
        df_ld_el_v8(x3_row + xv, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8a);
        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
        df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, i8b);
        wv_base += kWVecStride;
    }

    if (wv_base < wv_end) {
        const int wv = wv_base + t * 2;
        const int xv = wv * 2;
        const bool v0 = (wv < wv_end);
        const bool v1 = (wv + 1 < wv_end);
        const uint4 r_i8a = v0 ? w_row[wv] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 r_i8b = v1 ? w_row[wv + 1] : make_uint4(0u, 0u, 0u, 0u);
        uint4 x0a = make_uint4(0u, 0u, 0u, 0u), x0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1a = make_uint4(0u, 0u, 0u, 0u), x1b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x2a = make_uint4(0u, 0u, 0u, 0u), x2b = make_uint4(0u, 0u, 0u, 0u);
        uint4 x3a = make_uint4(0u, 0u, 0u, 0u), x3b = make_uint4(0u, 0u, 0u, 0u);
        if (v0) {
            df_ld_el_v8(x0_row + xv, x0a, x0b);
            df_ld_el_v8(x1_row + xv, x1a, x1b);
            df_ld_el_v8(x2_row + xv, x2a, x2b);
            df_ld_el_v8(x3_row + xv, x3a, x3b);
        }
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, r_i8a);
        if (v1) {
            df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
            df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
            df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
            df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
        }
        df_mma4_i8_m32_v8_bf16_f32(
            c0, c1, c2, c3, c4, c5, c6, c7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, r_i8b);
    }

    if constexpr (kWarpsK == 1) {
        cudaTriggerProgrammaticLaunchCompletion();
        const int col0 = n_base + 2 * t;
        if (col0 < n) {
            const float sc0 = w_scales[col0];
            const float sc1 = (col0 + 1 < n) ? w_scales[col0 + 1] : 0.0f;
            const size_t split_base =
                static_cast<size_t>(split_idx) * static_cast<size_t>(m) * static_cast<size_t>(n) +
                static_cast<size_t>(col0);
            if (g < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g) * static_cast<size_t>(n)) =
                    make_float2(c0 * sc0, c1 * sc1);
            }
            if (g + 8 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 8) * static_cast<size_t>(n)) =
                    make_float2(c2 * sc0, c3 * sc1);
            }
            if (g + 16 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 16) * static_cast<size_t>(n)) =
                    make_float2(c4 * sc0, c5 * sc1);
            }
            if (g + 24 < m) {
                *reinterpret_cast<float2*>(partials + split_base +
                                           static_cast<size_t>(g + 24) * static_cast<size_t>(n)) =
                    make_float2(c6 * sc0, c7 * sc1);
            }
        }
    } else {
        const int col_loc = wn * 8 + 2 * t;
        s_red[wk][g][col_loc] = c0;
        s_red[wk][g][col_loc + 1] = c1;
        s_red[wk][g + 8][col_loc] = c2;
        s_red[wk][g + 8][col_loc + 1] = c3;
        s_red[wk][g + 16][col_loc] = c4;
        s_red[wk][g + 16][col_loc + 1] = c5;
        s_red[wk][g + 24][col_loc] = c6;
        s_red[wk][g + 24][col_loc + 1] = c7;
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();

        constexpr int kThreads = kWarpsK * 64;
        #pragma unroll
        for (int idx = tid; idx < 512; idx += kThreads) {
            const int rm = idx >> 4;
            const int rn = idx & 15;
            if (rm < m && (n_cta + rn) < n) {
                float sum = s_red[0][rm][rn];
                #pragma unroll
                for (int w_i = 1; w_i < kWarpsK; ++w_i) {
                    sum += s_red[w_i][rm][rn];
                }
                partials[(static_cast<size_t>(split_idx) * static_cast<size_t>(m) +
                          static_cast<size_t>(rm)) * static_cast<size_t>(n) +
                         static_cast<size_t>(n_cta + rn)] = sum * s_sc[rn];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3o. Draft-Only W8A16 Fused MLP Gate+Up TC + SwiGLU for M <= 8
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void dflash2_mlp_gate_up_swiglu_tc_w8_m8_kernel(
    const __nv_bfloat16* __restrict__ x,               // [m, 2048] BF16, 32B aligned
    const int8_t* __restrict__ w_gate_up_i8,           // [12288, 2048] INT8
    const float* __restrict__ w_gate_up_scales,        // [12288] FP32
    __nv_bfloat16* __restrict__ mlp_mid,               // [m, 6144] BF16
    int m) {
    constexpr int kWarpsK = 4;
    constexpr int kInter = static_cast<int>(kDFlash2IntermediateSize); // 6144
    constexpr int kVecX = static_cast<int>(kDFlash2HiddenSize / 8u);   // 256 uint4s
    constexpr int kVecW = static_cast<int>(kDFlash2HiddenSize / 16u);  // 128 uint4s

    __shared__ float s_g[kWarpsK][8][8];
    __shared__ float s_u[kWarpsK][8][8];
    __shared__ float s_sc_g[8];
    __shared__ float s_sc_u[8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    if (n_base >= kInter) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 8) {
        s_sc_g[tid] = w_gate_up_scales[n_base + tid];
    } else if (tid < 16) {
        s_sc_u[tid - 8] = w_gate_up_scales[kInter + n_base + (tid - 8)];
    }

    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_gate_up_i8);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * kVecX) : x_base;
    const uint4* __restrict__ wg_row = w_base + static_cast<int64_t>(n_base + g) * kVecW;
    const uint4* __restrict__ wu_row = w_base + static_cast<int64_t>(kInter + n_base + g) * kVecW;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    constexpr int kWVecStride = kWarpsK * 8; // 32 uint4s = 512 K-elements/step (4 iters)
    int wv = wk * 8 + t * 2;

    uint4 ig_a, ig_b, iu_a, iu_b;
    df_ld_na_ef_128b_v8(wg_row + wv, ig_a, ig_b);
    df_ld_na_ef_128b_v8(wu_row + wv, iu_a, iu_b);
    cudaGridDependencySynchronize();

    #pragma unroll 1
    for (; wv + kWVecStride + 1 < kVecW; wv += kWVecStride) {
        const int xv = wv * 2;
        uint4 x0a, x0b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_mma4_i8_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, ig_a);
        df_mma4_i8_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, iu_a);

        uint4 nig_a, nig_b;
        df_ld_na_ef_128b_v8(wg_row + wv + kWVecStride, nig_a, nig_b);

        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_mma4_i8_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, ig_b);
        ig_a = nig_a;
        ig_b = nig_b;

        uint4 niu_a, niu_b;
        df_ld_na_ef_128b_v8(wu_row + wv + kWVecStride, niu_a, niu_b);
        df_mma4_i8_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, iu_b);
        iu_a = niu_a;
        iu_b = niu_b;
    }
    {
        const int xv = wv * 2;
        uint4 x0a, x0b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_mma4_i8_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, ig_a);
        df_mma4_i8_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, iu_a);

        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_mma4_i8_m8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, ig_b);
        df_mma4_i8_m8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, iu_b);
    }

    s_g[wk][g][2 * t] = cg0;
    s_g[wk][g][2 * t + 1] = cg1;
    s_u[wk][g][2 * t] = cu0;
    s_u[wk][g][2 * t + 1] = cu1;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();

    if (tid < 64) {
        const int rm = tid >> 3;
        const int rn = tid & 7;
        if (rm < m) {
            const float gf =
                (s_g[0][rm][rn] + s_g[1][rm][rn] + s_g[2][rm][rn] + s_g[3][rm][rn]) * s_sc_g[rn];
            const float uf =
                (s_u[0][rm][rn] + s_u[1][rm][rn] + s_u[2][rm][rn] + s_u[3][rm][rn]) * s_sc_u[rn];
            const float gb = __bfloat162float(__float2bfloat16_rn(gf));
            const float ub = __bfloat162float(__float2bfloat16_rn(uf));
            const float silu = gb * __frcp_rn(1.0f + __expf(-gb));
            mlp_mid[static_cast<size_t>(rm) * kInter + static_cast<size_t>(n_base + rn)] =
                __float2bfloat16_rn(silu * ub);
        }
    }
}

// ----------------------------------------------------------------------------
// 3p. Draft-Only W8A16 Fused MLP Gate+Up TC + SwiGLU for M in [9, 16]
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4) void dflash2_mlp_gate_up_swiglu_tc_w8_m16_kernel(
    const __nv_bfloat16* __restrict__ x,               // [m, 2048] BF16, 32B aligned
    const int8_t* __restrict__ w_gate_up_i8,           // [12288, 2048] INT8
    const float* __restrict__ w_gate_up_scales,        // [12288] FP32
    __nv_bfloat16* __restrict__ mlp_mid,               // [m, 6144] BF16
    int m) {
    constexpr int kWarpsK = 4;
    constexpr int kInter = static_cast<int>(kDFlash2IntermediateSize); // 6144
    constexpr int kVecX = static_cast<int>(kDFlash2HiddenSize / 8u);   // 256 uint4s
    constexpr int kVecW = static_cast<int>(kDFlash2HiddenSize / 16u);  // 128 uint4s

    __shared__ float s_g[kWarpsK][16][8];
    __shared__ float s_u[kWarpsK][16][8];
    __shared__ float s_sc_g[8];
    __shared__ float s_sc_u[8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    if (n_base >= kInter) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 8) {
        s_sc_g[tid] = w_gate_up_scales[n_base + tid];
    } else if (tid < 16) {
        s_sc_u[tid - 8] = w_gate_up_scales[kInter + n_base + (tid - 8)];
    }

    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_gate_up_i8);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * kVecX) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * kVecX) : x_base;
    const uint4* __restrict__ wg_row = w_base + static_cast<int64_t>(n_base + g) * kVecW;
    const uint4* __restrict__ wu_row = w_base + static_cast<int64_t>(kInter + n_base + g) * kVecW;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

    constexpr int kWVecStride = kWarpsK * 8;
    int wv = wk * 8 + t * 2;

    uint4 ig_a, ig_b, iu_a, iu_b;
    df_ld_na_ef_128b_v8(wg_row + wv, ig_a, ig_b);
    df_ld_na_ef_128b_v8(wu_row + wv, iu_a, iu_b);
    cudaGridDependencySynchronize();

    #pragma unroll 1
    for (; wv + kWVecStride + 1 < kVecW; wv += kWVecStride) {
        const int xv = wv * 2;
        uint4 x0a, x0b, x1a, x1b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_ld_el_v8(x1_row + xv, x1a, x1b);
        df_mma4_i8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, ig_a);
        df_mma4_i8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, iu_a);

        uint4 nig_a, nig_b;
        df_ld_na_ef_128b_v8(wg_row + wv + kWVecStride, nig_a, nig_b);

        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        df_mma4_i8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, ig_b);
        ig_a = nig_a;
        ig_b = nig_b;

        uint4 niu_a, niu_b;
        df_ld_na_ef_128b_v8(wu_row + wv + kWVecStride, niu_a, niu_b);
        df_mma4_i8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, iu_b);
        iu_a = niu_a;
        iu_b = niu_b;
    }
    {
        const int xv = wv * 2;
        uint4 x0a, x0b, x1a, x1b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_ld_el_v8(x1_row + xv, x1a, x1b);
        df_mma4_i8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, ig_a);
        df_mma4_i8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, iu_a);

        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        df_mma4_i8_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, ig_b);
        df_mma4_i8_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, iu_b);
    }

    s_g[wk][g][2 * t] = cg0;
    s_g[wk][g][2 * t + 1] = cg1;
    s_g[wk][g + 8][2 * t] = cg2;
    s_g[wk][g + 8][2 * t + 1] = cg3;
    s_u[wk][g][2 * t] = cu0;
    s_u[wk][g][2 * t + 1] = cu1;
    s_u[wk][g + 8][2 * t] = cu2;
    s_u[wk][g + 8][2 * t + 1] = cu3;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();

    const int rm = tid >> 3;
    const int rn = tid & 7;
    if (rm < m) {
        const float gf =
            (s_g[0][rm][rn] + s_g[1][rm][rn] + s_g[2][rm][rn] + s_g[3][rm][rn]) * s_sc_g[rn];
        const float uf =
            (s_u[0][rm][rn] + s_u[1][rm][rn] + s_u[2][rm][rn] + s_u[3][rm][rn]) * s_sc_u[rn];
        const float gb = __bfloat162float(__float2bfloat16_rn(gf));
        const float ub = __bfloat162float(__float2bfloat16_rn(uf));
        const float silu = gb * __frcp_rn(1.0f + __expf(-gb));
        mlp_mid[static_cast<size_t>(rm) * kInter + static_cast<size_t>(n_base + rn)] =
            __float2bfloat16_rn(silu * ub);
    }
}

// ----------------------------------------------------------------------------
// 3q. Draft-Only W8A16 Fused MLP Gate+Up TC + SwiGLU for M in [17, 32]
//     64 线程（2 个 K 线程束，4 KiB 共享内存）-> 每个 SM 可驻留 6 个以上线程块 ->
//     全部 768 个线程块单波次完成！
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64, 5) void dflash2_mlp_gate_up_swiglu_tc_w8_m32_kernel(
    const __nv_bfloat16* __restrict__ x,               // [m, 2048] BF16, 32B aligned
    const int8_t* __restrict__ w_gate_up_i8,           // [12288, 2048] INT8
    const float* __restrict__ w_gate_up_scales,        // [12288] FP32
    __nv_bfloat16* __restrict__ mlp_mid,               // [m, 6144] BF16
    int m) {
    constexpr int kWarpsK = 2;
    constexpr int kInter = static_cast<int>(kDFlash2IntermediateSize); // 6144
    constexpr int kVecX = static_cast<int>(kDFlash2HiddenSize / 8u);   // 256 uint4s
    constexpr int kVecW = static_cast<int>(kDFlash2HiddenSize / 16u);  // 128 uint4s

    __shared__ float s_g[kWarpsK][32][8];
    __shared__ float s_u[kWarpsK][32][8];
    __shared__ float s_sc_g[8];
    __shared__ float s_sc_u[8];

    const int n_base = static_cast<int>(blockIdx.x) * 8;
    if (n_base >= kInter) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 8) {
        s_sc_g[tid] = w_gate_up_scales[n_base + tid];
    } else if (tid < 16) {
        s_sc_u[tid - 8] = w_gate_up_scales[kInter + n_base + (tid - 8)];
    }

    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_gate_up_i8);
    const uint4* __restrict__ x0_row =
        (g < m) ? (x_base + static_cast<int64_t>(g) * kVecX) : x_base;
    const uint4* __restrict__ x1_row =
        (g + 8 < m) ? (x_base + static_cast<int64_t>(g + 8) * kVecX) : x_base;
    const uint4* __restrict__ x2_row =
        (g + 16 < m) ? (x_base + static_cast<int64_t>(g + 16) * kVecX) : x_base;
    const uint4* __restrict__ x3_row =
        (g + 24 < m) ? (x_base + static_cast<int64_t>(g + 24) * kVecX) : x_base;
    const uint4* __restrict__ wg_row = w_base + static_cast<int64_t>(n_base + g) * kVecW;
    const uint4* __restrict__ wu_row = w_base + static_cast<int64_t>(kInter + n_base + g) * kVecW;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cg4 = 0.0f, cg5 = 0.0f, cg6 = 0.0f, cg7 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    float cu4 = 0.0f, cu5 = 0.0f, cu6 = 0.0f, cu7 = 0.0f;

    constexpr int kWVecStride = kWarpsK * 8;
    int wv = wk * 8 + t * 2;

    uint4 ig_a, ig_b, iu_a, iu_b;
    df_ld_na_ef_128b_v8(wg_row + wv, ig_a, ig_b);
    df_ld_na_ef_128b_v8(wu_row + wv, iu_a, iu_b);
    cudaGridDependencySynchronize();

    #pragma unroll 1
    for (; wv + kWVecStride + 1 < kVecW; wv += kWVecStride) {
        uint4 nig_a, nig_b, niu_a, niu_b;
        df_ld_na_ef_128b_v8(wg_row + wv + kWVecStride, nig_a, nig_b);
        df_ld_na_ef_128b_v8(wu_row + wv + kWVecStride, niu_a, niu_b);

        const int xv = wv * 2;
        uint4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_ld_el_v8(x1_row + xv, x1a, x1b);
        df_ld_el_v8(x2_row + xv, x2a, x2b);
        df_ld_el_v8(x3_row + xv, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            cg0, cg1, cg2, cg3, cg4, cg5, cg6, cg7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, ig_a);
        df_mma4_i8_m32_v8_bf16_f32(
            cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, iu_a);

        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
        df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            cg0, cg1, cg2, cg3, cg4, cg5, cg6, cg7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, ig_b);
        df_mma4_i8_m32_v8_bf16_f32(
            cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, iu_b);
        ig_a = nig_a;
        ig_b = nig_b;
        iu_a = niu_a;
        iu_b = niu_b;
    }
    {
        const int xv = wv * 2;
        uint4 x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b;
        df_ld_el_v8(x0_row + xv, x0a, x0b);
        df_ld_el_v8(x1_row + xv, x1a, x1b);
        df_ld_el_v8(x2_row + xv, x2a, x2b);
        df_ld_el_v8(x3_row + xv, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            cg0, cg1, cg2, cg3, cg4, cg5, cg6, cg7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, ig_a);
        df_mma4_i8_m32_v8_bf16_f32(
            cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, iu_a);

        df_ld_el_v8(x0_row + xv + 2, x0a, x0b);
        df_ld_el_v8(x1_row + xv + 2, x1a, x1b);
        df_ld_el_v8(x2_row + xv + 2, x2a, x2b);
        df_ld_el_v8(x3_row + xv + 2, x3a, x3b);
        df_mma4_i8_m32_v8_bf16_f32(
            cg0, cg1, cg2, cg3, cg4, cg5, cg6, cg7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, ig_b);
        df_mma4_i8_m32_v8_bf16_f32(
            cu0, cu1, cu2, cu3, cu4, cu5, cu6, cu7, x0a, x0b, x1a, x1b, x2a, x2b, x3a, x3b, iu_b);
    }

    s_g[wk][g][2 * t] = cg0;
    s_g[wk][g][2 * t + 1] = cg1;
    s_g[wk][g + 8][2 * t] = cg2;
    s_g[wk][g + 8][2 * t + 1] = cg3;
    s_g[wk][g + 16][2 * t] = cg4;
    s_g[wk][g + 16][2 * t + 1] = cg5;
    s_g[wk][g + 24][2 * t] = cg6;
    s_g[wk][g + 24][2 * t + 1] = cg7;

    s_u[wk][g][2 * t] = cu0;
    s_u[wk][g][2 * t + 1] = cu1;
    s_u[wk][g + 8][2 * t] = cu2;
    s_u[wk][g + 8][2 * t + 1] = cu3;
    s_u[wk][g + 16][2 * t] = cu4;
    s_u[wk][g + 16][2 * t + 1] = cu5;
    s_u[wk][g + 24][2 * t] = cu6;
    s_u[wk][g + 24][2 * t + 1] = cu7;
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();

    #pragma unroll
    for (int idx = tid; idx < 256; idx += 64) {
        const int rm = idx >> 3;
        const int rn = idx & 7;
        if (rm < m) {
            const float gf = (s_g[0][rm][rn] + s_g[1][rm][rn]) * s_sc_g[rn];
            const float uf = (s_u[0][rm][rn] + s_u[1][rm][rn]) * s_sc_u[rn];
            const float gb = __bfloat162float(__float2bfloat16_rn(gf));
            const float ub = __bfloat162float(__float2bfloat16_rn(uf));
            const float silu = gb * __frcp_rn(1.0f + __expf(-gb));
            mlp_mid[static_cast<size_t>(rm) * kInter + static_cast<size_t>(n_base + rn)] =
                __float2bfloat16_rn(silu * ub);
        }
    }
}
