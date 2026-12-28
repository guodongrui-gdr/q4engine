#pragma once

// ============================================================================
// SM120 Blackwell CUDA Kernels for Muse Glimmer 1.5 30B NVFP4 DFlash2-16
//
// Included at file scope by native/engine/models/muse/dflash2.cu (after dflash2.hpp).
// Target: NVIDIA RTX PRO 6000 Blackwell (SM120 / 120-real, 188 SMs, CUDA 13.0).
//
// SASS / Precision Invariants:
//   - STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0
//   - Strict IEEE FP32 accumulation on every MMA, reduction, RMSNorm, and softmax
//   - Exact BF16 rounding boundaries matching CPU reference in muse/dflash2.hpp
//   - Full Programmatic Dependent Launch (PDL) chaining across kernel pipeline
// ============================================================================

namespace q4::engine {
namespace muse_df_detail {

// ----------------------------------------------------------------------------
// 1. PDL Launch, Warp/Row Reductions, PTX Intrinsics, RoPE, and Split-K Helpers
// ----------------------------------------------------------------------------
template <typename Kernel, typename... Args>
inline void muse_df_launch_pdl(
    dim3 grid, dim3 block, cudaStream_t stream, Kernel kernel, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    Q4_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

__device__ __forceinline__ float muse_df_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// 4-lane row reductions across t = lane & 3 (0..3) sharing row g = lane >> 2.
__device__ __forceinline__ float muse_df_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float muse_df_row4_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

// XOR bank-conflict-free swizzle for 128-BF16 (256-byte) rows indexed by 8-BF16 (16-byte) chunks.
__device__ __forceinline__ int muse_df_swz_c8(int row, int c8) {
    return c8 ^ (row & 7);
}

__device__ __forceinline__ void muse_df_ldmatrix_m8n8_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void muse_df_ldmatrix_m8n8_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void muse_df_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// SM120 256-bit coherent streaming load: bypasses L1 while keeping KV hot in L2 with 128B prefetch.
__device__ __forceinline__ void muse_df_ld_na_en_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_normal.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Register-only packed BF16x2 <-> float2 helpers (eliminates local array indexing -> LOCAL:0).
__device__ __forceinline__ float2 muse_df_u32_to_f2(uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

__device__ __forceinline__ uint32_t muse_df_f2_to_u32_bf16(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Precomputed inv_freq[i] = 500000.0f^(-2*i / 128.0f) for i in 0..63 (kMuseDFlash2RopeTheta=500000, D=128).
// Avoids libdevice powf/sincosf stack frames (guarantees STACK:0, LOCAL:0, LDL/STL:0).
static __constant__ float kMuseDfInvFreq[64] = {
    1.000000000e+00f, 8.146172166e-01f, 6.636012197e-01f, 5.405809879e-01f,
    4.403665960e-01f, 3.587302268e-01f, 2.922278345e-01f, 2.380538136e-01f,
    1.939227432e-01f, 1.579728127e-01f, 1.286873668e-01f, 1.048309505e-01f,
    8.539710194e-02f, 6.956595182e-02f, 5.666962266e-02f, 4.616405070e-02f,
    3.760603070e-02f, 3.063452058e-02f, 2.495540865e-02f, 2.032910660e-02f,
    1.656044088e-02f, 1.349041983e-02f, 1.098952815e-02f, 8.952259086e-03f,
    7.292664610e-03f, 5.940730218e-03f, 4.839421250e-03f, 3.942275885e-03f,
    3.211446106e-03f, 2.616099315e-03f, 2.131119603e-03f, 1.736046746e-03f,
    1.414213562e-03f, 1.152042765e-03f, 9.384738514e-04f, 7.644969737e-04f,
    6.227724371e-04f, 5.073211505e-04f, 4.132725589e-04f, 3.366589372e-04f,
    2.742481884e-04f, 2.234072890e-04f, 1.819914323e-04f, 1.482533553e-04f,
    1.207697351e-04f, 9.838111146e-05f, 8.014294872e-05f, 6.528582890e-05f,
    5.318295734e-05f, 4.332375465e-05f, 3.529227615e-05f, 2.874969687e-05f,
    2.341999971e-05f, 1.907833393e-05f, 1.554154005e-05f, 1.266040636e-05f,
    1.031338525e-05f, 8.401461855e-06f, 6.843975370e-06f, 5.575220257e-06f,
    4.541670478e-06f, 3.699723038e-06f, 3.013858077e-06f, 2.455140702e-06f,
};

__device__ __forceinline__ void muse_df_rope_sincos(int pos, int i, float& sin_a, float& cos_a) {
    // FP64 range reduction into [-pi, pi] followed by SM120 SFU __sincosf:
    // high precision across full 1M context with ZERO libdevice stack frames.
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    const double angle = static_cast<double>(static_cast<float>(pos) * kMuseDfInvFreq[i]);
    const double k = rint(angle * kInvTwoPi);
    const float r = static_cast<float>(angle - k * kTwoPi);
    __sincosf(r, &sin_a, &cos_a);
}

// ----------------------------------------------------------------------------
// 2. Capture Layer Kernel: copies hidden [M, 6656] -> target_aux [M, 33280]
//    Grid: num_tokens, Block: 416 threads (13 warps, 2 uint4s/thread = 6656 EXACT)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(416) void muse_df_capture_layer_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ target_aux,
    int num_tokens,
    int capture_slot) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_tokens) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..415 (416 * 16 = 6656 exact)
    const uint4* src = reinterpret_cast<const uint4*>(
        hidden + static_cast<size_t>(row) * kMuseDFlash2Hidden);
    uint4* dst = reinterpret_cast<uint4*>(
        target_aux + static_cast<size_t>(row) * kMuseDFlash2FcInDim +
        static_cast<size_t>(capture_slot) * kMuseDFlash2Hidden);
    dst[tid] = src[tid];
    dst[tid + 416] = src[tid + 416];
}

// ----------------------------------------------------------------------------
// 3. Standard RMSNorm (H = 6656, PDL-chained, in-place safe)
//    Grid: num_rows, Block: 416 threads (13 warps, 2 uint4s/thread = 16 BF16)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(416) void muse_df_rms_norm_6656_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_rows,
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= num_rows) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..415
    const int warp_id = tid >> 5;                  // 0..12
    const int lane = tid & 31;

    // Prefetch immutable norm weight (100% coalesced across warps) before waiting on producer.
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
    const uint4 w0_vec = w_u4[tid];
    const uint4 w1_vec = w_u4[tid + 416];
    cudaGridDependencySynchronize();

    const uint4* x_u4 = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(row) * kMuseDFlash2Hidden);
    const uint4 x0_vec = x_u4[tid];
    const uint4 x1_vec = x_u4[tid + 416];

    const float2 x00 = muse_df_u32_to_f2(x0_vec.x);
    const float2 x01 = muse_df_u32_to_f2(x0_vec.y);
    const float2 x02 = muse_df_u32_to_f2(x0_vec.z);
    const float2 x03 = muse_df_u32_to_f2(x0_vec.w);
    const float2 x10 = muse_df_u32_to_f2(x1_vec.x);
    const float2 x11 = muse_df_u32_to_f2(x1_vec.y);
    const float2 x12 = muse_df_u32_to_f2(x1_vec.z);
    const float2 x13 = muse_df_u32_to_f2(x1_vec.w);

    float sq = 0.0f;
    sq = fmaf(x00.x, x00.x, sq); sq = fmaf(x00.y, x00.y, sq);
    sq = fmaf(x01.x, x01.x, sq); sq = fmaf(x01.y, x01.y, sq);
    sq = fmaf(x02.x, x02.x, sq); sq = fmaf(x02.y, x02.y, sq);
    sq = fmaf(x03.x, x03.x, sq); sq = fmaf(x03.y, x03.y, sq);
    sq = fmaf(x10.x, x10.x, sq); sq = fmaf(x10.y, x10.y, sq);
    sq = fmaf(x11.x, x11.x, sq); sq = fmaf(x11.y, x11.y, sq);
    sq = fmaf(x12.x, x12.x, sq); sq = fmaf(x12.y, x12.y, sq);
    sq = fmaf(x13.x, x13.x, sq); sq = fmaf(x13.y, x13.y, sq);

    sq = muse_df_warp_sum(sq);
    __shared__ float s_warp_sq[13];
    if (lane == 0) s_warp_sq[warp_id] = sq;
    __syncthreads();

    const float tot_sq =
        ((s_warp_sq[0] + s_warp_sq[1]) + (s_warp_sq[2] + s_warp_sq[3])) +
        ((s_warp_sq[4] + s_warp_sq[5]) + (s_warp_sq[6] + s_warp_sq[7])) +
        ((s_warp_sq[8] + s_warp_sq[9]) + (s_warp_sq[10] + s_warp_sq[11])) +
        s_warp_sq[12];
    const float rstd = rsqrtf(tot_sq * (1.0f / 6656.0f) + eps);
    cudaTriggerProgrammaticLaunchCompletion();

    const float2 w00 = muse_df_u32_to_f2(w0_vec.x);
    const float2 w01 = muse_df_u32_to_f2(w0_vec.y);
    const float2 w02 = muse_df_u32_to_f2(w0_vec.z);
    const float2 w03 = muse_df_u32_to_f2(w0_vec.w);
    const float2 w10 = muse_df_u32_to_f2(w1_vec.x);
    const float2 w11 = muse_df_u32_to_f2(w1_vec.y);
    const float2 w12 = muse_df_u32_to_f2(w1_vec.z);
    const float2 w13 = muse_df_u32_to_f2(w1_vec.w);

    const uint4 o0_vec = make_uint4(
        muse_df_f2_to_u32_bf16(x00.x * rstd * w00.x, x00.y * rstd * w00.y),
        muse_df_f2_to_u32_bf16(x01.x * rstd * w01.x, x01.y * rstd * w01.y),
        muse_df_f2_to_u32_bf16(x02.x * rstd * w02.x, x02.y * rstd * w02.y),
        muse_df_f2_to_u32_bf16(x03.x * rstd * w03.x, x03.y * rstd * w03.y));
    const uint4 o1_vec = make_uint4(
        muse_df_f2_to_u32_bf16(x10.x * rstd * w10.x, x10.y * rstd * w10.y),
        muse_df_f2_to_u32_bf16(x11.x * rstd * w11.x, x11.y * rstd * w11.y),
        muse_df_f2_to_u32_bf16(x12.x * rstd * w12.x, x12.y * rstd * w12.y),
        muse_df_f2_to_u32_bf16(x13.x * rstd * w13.x, x13.y * rstd * w13.y));

    uint4* out_u4 = reinterpret_cast<uint4*>(
        out + static_cast<size_t>(row) * kMuseDFlash2Hidden);
    out_u4[tid] = o0_vec;
    out_u4[tid + 416] = o1_vec;
}

// ----------------------------------------------------------------------------
// 4. Block Token-ID Builder Kernel (feeds nvfp4_embed_tokens_gather)
//    Grid: 1, Block: 256. Waits on preceding PDL kernel; does NOT trigger PDL
//    so nvfp4_embed_tokens_gather observes all completed block token IDs.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void muse_df_build_block_token_ids_kernel(
    const int32_t* __restrict__ anchor_token_ids,
    int32_t* __restrict__ out_block_token_ids,
    int batch_size,
    int block_size,
    int32_t mask_token_id) {
    cudaGridDependencySynchronize();
    const int total = batch_size * block_size;
    for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += static_cast<int>(blockDim.x)) {
        const int b = idx / block_size;
        const int m = idx - b * block_size;
        out_block_token_ids[idx] = (m == 0) ? anchor_token_ids[b] : mask_token_id;
    }
}

// ----------------------------------------------------------------------------
// 5a. SM120 High-Occupancy Grouped Dynamic Causal Conv side=0 (H=6656, PDL)
//     Grid: (13, M), Block: 64 threads (13 CTAs/token, 2 threads per 16-ch group,
//     208 CTAs at B=1 saturating all 188 SMs!).
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void muse_df_grouped_conv_in_sm120_kernel(
    const __nv_bfloat16* __restrict__ u,         // [M, 6656]
    const __nv_bfloat16* __restrict__ delta_all, // [M, 1664] = [M, 2(side), 2(tap), 416]
    const __nv_bfloat16* __restrict__ base_all,  // [2(side), 2(tap), 6656]
    __nv_bfloat16* __restrict__ out,             // [M, 6656]
    int block_size) {
    constexpr int kVecsPerRow = static_cast<int>(kMuseDFlash2Hidden / 8u); // 832 = 13 * 64
    constexpr int kGroups = static_cast<int>(kMuseDFlash2ConvGroups);      // 416
    const int t = static_cast<int>(blockIdx.y);
    const int vec = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const size_t row_vec = static_cast<size_t>(t) * static_cast<size_t>(kVecsPerRow) +
                           static_cast<size_t>(vec);
    const size_t delta_idx = static_cast<size_t>(t) * kMuseDFlash2ConvProjRows +
                             static_cast<size_t>(vec >> 1);
    const bool has_prev = (t % block_size) != 0;

    // Prefetch immutable base weights before PDL acquire.
    const uint4* bp = reinterpret_cast<const uint4*>(base_all);
    const uint4 b0 = bp[vec];
    const uint4 b1 = has_prev ? bp[vec + kVecsPerRow] : make_uint4(0u, 0u, 0u, 0u);
    cudaGridDependencySynchronize();

    const float d0 = __bfloat162float(delta_all[delta_idx]);
    const float d1 = has_prev ? __bfloat162float(delta_all[delta_idx + kGroups]) : 0.0f;

    const uint4* up = reinterpret_cast<const uint4*>(u);
    const uint4 h0 = up[row_vec];
    const uint4 h1 = has_prev ? up[row_vec - static_cast<size_t>(kVecsPerRow)]
                              : make_uint4(0u, 0u, 0u, 0u);

    auto combine = [&](uint32_t bu0, uint32_t bu1, uint32_t hu0, uint32_t hu1) {
        const float2 a = muse_df_u32_to_f2(bu0);
        const float2 b = muse_df_u32_to_f2(bu1);
        const float2 x = muse_df_u32_to_f2(hu0);
        const float2 y = muse_df_u32_to_f2(hu1);
        float p = (a.x + d0) * x.x;
        float q = (a.y + d0) * x.y;
        if (has_prev) {
            p = fmaf(b.x + d1, y.x, p);
            q = fmaf(b.y + d1, y.y, q);
        }
        return muse_df_f2_to_u32_bf16(p, q);
    };

    const uint4 res = make_uint4(
        combine(b0.x, b1.x, h0.x, h1.x),
        combine(b0.y, b1.y, h0.y, h1.y),
        combine(b0.z, b1.z, h0.z, h1.z),
        combine(b0.w, b1.w, h0.w, h1.w));
    cudaTriggerProgrammaticLaunchCompletion();
    reinterpret_cast<uint4*>(out)[row_vec] = res;
}

// ----------------------------------------------------------------------------
// 5b. Fused Grouped Dynamic Conv side=1 + Residual Add + Next RMSNorm (H=6656, PDL)
//     Grid: M, Block: 416 threads (13 warps, 1 thread per conv group = 16 channels).
//     Exact BF16 rounding boundaries matching CPU: conv->BF16 + res->BF16 -> RMSNorm->BF16.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(416) void muse_df_grouped_conv_residual_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ u,           // [M, 6656]
    const __nv_bfloat16* __restrict__ delta_all,   // [M, 1664]
    const __nv_bfloat16* __restrict__ base_all,    // [2, 2, 6656]
    __nv_bfloat16* __restrict__ residual_io,       // [M, 6656]
    const __nv_bfloat16* __restrict__ next_norm_w, // [6656]
    __nv_bfloat16* __restrict__ out_normed,        // [M, 6656]
    int num_tokens,
    int block_size,
    bool write_residual,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int tid = static_cast<int>(threadIdx.x); // 0..415 (g = tid)
    const int warp_id = tid >> 5;                  // 0..12
    const int lane = tid & 31;
    const int g = tid;
    const int m = t % block_size;
    const int u4_idx = g * 2;

    // Prefetch immutable conv base (side=1) + next_norm_w before waiting on producer.
    constexpr size_t kBaseSide1 = 2u * kMuseDFlash2Hidden;
    const uint4* base0_u4 = reinterpret_cast<const uint4*>(base_all + kBaseSide1);
    const uint4 b0_lo = base0_u4[u4_idx];
    const uint4 b0_hi = base0_u4[u4_idx + 1];
    uint4 b1_lo = make_uint4(0u, 0u, 0u, 0u);
    uint4 b1_hi = make_uint4(0u, 0u, 0u, 0u);
    if (m >= 1) {
        const uint4* base1_u4 = reinterpret_cast<const uint4*>(
            base_all + kBaseSide1 + kMuseDFlash2Hidden);
        b1_lo = base1_u4[u4_idx];
        b1_hi = base1_u4[u4_idx + 1];
    }
    const uint4* nw_u4 = reinterpret_cast<const uint4*>(next_norm_w);
    const uint4 nw_lo = nw_u4[u4_idx];
    const uint4 nw_hi = nw_u4[u4_idx + 1];
    cudaGridDependencySynchronize();

    const size_t delta_off =
        static_cast<size_t>(t) * kMuseDFlash2ConvProjRows + 2u * kMuseDFlash2ConvGroups;
    const float d0 = __bfloat162float(delta_all[delta_off + static_cast<size_t>(g)]);

    const uint4* u0_u4 = reinterpret_cast<const uint4*>(
        u + static_cast<size_t>(t) * kMuseDFlash2Hidden);
    const uint4 u0_lo = u0_u4[u4_idx];
    const uint4 u0_hi = u0_u4[u4_idx + 1];

    const float2 u00 = muse_df_u32_to_f2(u0_lo.x);
    const float2 u01 = muse_df_u32_to_f2(u0_lo.y);
    const float2 u02 = muse_df_u32_to_f2(u0_lo.z);
    const float2 u03 = muse_df_u32_to_f2(u0_lo.w);
    const float2 u04 = muse_df_u32_to_f2(u0_hi.x);
    const float2 u05 = muse_df_u32_to_f2(u0_hi.y);
    const float2 u06 = muse_df_u32_to_f2(u0_hi.z);
    const float2 u07 = muse_df_u32_to_f2(u0_hi.w);

    const float2 b00 = muse_df_u32_to_f2(b0_lo.x);
    const float2 b01 = muse_df_u32_to_f2(b0_lo.y);
    const float2 b02 = muse_df_u32_to_f2(b0_lo.z);
    const float2 b03 = muse_df_u32_to_f2(b0_lo.w);
    const float2 b04 = muse_df_u32_to_f2(b0_hi.x);
    const float2 b05 = muse_df_u32_to_f2(b0_hi.y);
    const float2 b06 = muse_df_u32_to_f2(b0_hi.z);
    const float2 b07 = muse_df_u32_to_f2(b0_hi.w);

    float2 a0 = make_float2((b00.x + d0) * u00.x, (b00.y + d0) * u00.y);
    float2 a1 = make_float2((b01.x + d0) * u01.x, (b01.y + d0) * u01.y);
    float2 a2 = make_float2((b02.x + d0) * u02.x, (b02.y + d0) * u02.y);
    float2 a3 = make_float2((b03.x + d0) * u03.x, (b03.y + d0) * u03.y);
    float2 a4 = make_float2((b04.x + d0) * u04.x, (b04.y + d0) * u04.y);
    float2 a5 = make_float2((b05.x + d0) * u05.x, (b05.y + d0) * u05.y);
    float2 a6 = make_float2((b06.x + d0) * u06.x, (b06.y + d0) * u06.y);
    float2 a7 = make_float2((b07.x + d0) * u07.x, (b07.y + d0) * u07.y);

    if (m >= 1) {
        const float d1 = __bfloat162float(
            delta_all[delta_off + kMuseDFlash2ConvGroups + static_cast<size_t>(g)]);
        const uint4* u1_u4 = reinterpret_cast<const uint4*>(
            u + static_cast<size_t>(t - 1) * kMuseDFlash2Hidden);
        const uint4 u1_lo = u1_u4[u4_idx];
        const uint4 u1_hi = u1_u4[u4_idx + 1];

        const float2 u10 = muse_df_u32_to_f2(u1_lo.x);
        const float2 u11 = muse_df_u32_to_f2(u1_lo.y);
        const float2 u12 = muse_df_u32_to_f2(u1_lo.z);
        const float2 u13 = muse_df_u32_to_f2(u1_lo.w);
        const float2 u14 = muse_df_u32_to_f2(u1_hi.x);
        const float2 u15 = muse_df_u32_to_f2(u1_hi.y);
        const float2 u16 = muse_df_u32_to_f2(u1_hi.z);
        const float2 u17 = muse_df_u32_to_f2(u1_hi.w);

        const float2 b10 = muse_df_u32_to_f2(b1_lo.x);
        const float2 b11 = muse_df_u32_to_f2(b1_lo.y);
        const float2 b12 = muse_df_u32_to_f2(b1_lo.z);
        const float2 b13 = muse_df_u32_to_f2(b1_lo.w);
        const float2 b14 = muse_df_u32_to_f2(b1_hi.x);
        const float2 b15 = muse_df_u32_to_f2(b1_hi.y);
        const float2 b16 = muse_df_u32_to_f2(b1_hi.z);
        const float2 b17 = muse_df_u32_to_f2(b1_hi.w);

        a0.x = fmaf(b10.x + d1, u10.x, a0.x); a0.y = fmaf(b10.y + d1, u10.y, a0.y);
        a1.x = fmaf(b11.x + d1, u11.x, a1.x); a1.y = fmaf(b11.y + d1, u11.y, a1.y);
        a2.x = fmaf(b12.x + d1, u12.x, a2.x); a2.y = fmaf(b12.y + d1, u12.y, a2.y);
        a3.x = fmaf(b13.x + d1, u13.x, a3.x); a3.y = fmaf(b13.y + d1, u13.y, a3.y);
        a4.x = fmaf(b14.x + d1, u14.x, a4.x); a4.y = fmaf(b14.y + d1, u14.y, a4.y);
        a5.x = fmaf(b15.x + d1, u15.x, a5.x); a5.y = fmaf(b15.y + d1, u15.y, a5.y);
        a6.x = fmaf(b16.x + d1, u16.x, a6.x); a6.y = fmaf(b16.y + d1, u16.y, a6.y);
        a7.x = fmaf(b17.x + d1, u17.x, a7.x); a7.y = fmaf(b17.y + d1, u17.y, a7.y);
    }

    uint4* res_u4 = reinterpret_cast<uint4*>(
        residual_io + static_cast<size_t>(t) * kMuseDFlash2Hidden);
    const uint4 res_lo = res_u4[u4_idx];
    const uint4 res_hi = res_u4[u4_idx + 1];

    // Exact BF16 rounding boundaries: conv_bf16 = BF16(acc), x_new = BF16(res + conv_bf16).
    auto add_res_pair = [](uint32_t res_u32, float2 conv_f2, uint32_t& out_u32, float& sq_acc) -> float2 {
        const float2 r = muse_df_u32_to_f2(res_u32);
        const float2 c = __bfloat1622float2(__floats2bfloat162_rn(conv_f2.x, conv_f2.y));
        const __nv_bfloat162 xn_bf2 = __floats2bfloat162_rn(r.x + c.x, r.y + c.y);
        out_u32 = *reinterpret_cast<const uint32_t*>(&xn_bf2);
        const float2 xn = __bfloat1622float2(xn_bf2);
        sq_acc = fmaf(xn.x, xn.x, sq_acc);
        sq_acc = fmaf(xn.y, xn.y, sq_acc);
        return xn;
    };

    uint4 new_res_lo, new_res_hi;
    float sq = 0.0f;
    const float2 x0 = add_res_pair(res_lo.x, a0, new_res_lo.x, sq);
    const float2 x1 = add_res_pair(res_lo.y, a1, new_res_lo.y, sq);
    const float2 x2 = add_res_pair(res_lo.z, a2, new_res_lo.z, sq);
    const float2 x3 = add_res_pair(res_lo.w, a3, new_res_lo.w, sq);
    const float2 x4 = add_res_pair(res_hi.x, a4, new_res_hi.x, sq);
    const float2 x5 = add_res_pair(res_hi.y, a5, new_res_hi.y, sq);
    const float2 x6 = add_res_pair(res_hi.z, a6, new_res_hi.z, sq);
    const float2 x7 = add_res_pair(res_hi.w, a7, new_res_hi.w, sq);

    if (write_residual) {
        res_u4[u4_idx] = new_res_lo;
        res_u4[u4_idx + 1] = new_res_hi;
    }

    sq = muse_df_warp_sum(sq);
    __shared__ float s_warp_sq[13];
    if (lane == 0) s_warp_sq[warp_id] = sq;
    __syncthreads();

    const float tot_sq =
        ((s_warp_sq[0] + s_warp_sq[1]) + (s_warp_sq[2] + s_warp_sq[3])) +
        ((s_warp_sq[4] + s_warp_sq[5]) + (s_warp_sq[6] + s_warp_sq[7])) +
        ((s_warp_sq[8] + s_warp_sq[9]) + (s_warp_sq[10] + s_warp_sq[11])) +
        s_warp_sq[12];
    const float rstd = rsqrtf(tot_sq * (1.0f / 6656.0f) + eps);
    cudaTriggerProgrammaticLaunchCompletion();

    const float2 n0 = muse_df_u32_to_f2(nw_lo.x);
    const float2 n1 = muse_df_u32_to_f2(nw_lo.y);
    const float2 n2 = muse_df_u32_to_f2(nw_lo.z);
    const float2 n3 = muse_df_u32_to_f2(nw_lo.w);
    const float2 n4 = muse_df_u32_to_f2(nw_hi.x);
    const float2 n5 = muse_df_u32_to_f2(nw_hi.y);
    const float2 n6 = muse_df_u32_to_f2(nw_hi.z);
    const float2 n7 = muse_df_u32_to_f2(nw_hi.w);

    const uint4 o_lo = make_uint4(
        muse_df_f2_to_u32_bf16(x0.x * rstd * n0.x, x0.y * rstd * n0.y),
        muse_df_f2_to_u32_bf16(x1.x * rstd * n1.x, x1.y * rstd * n1.y),
        muse_df_f2_to_u32_bf16(x2.x * rstd * n2.x, x2.y * rstd * n2.y),
        muse_df_f2_to_u32_bf16(x3.x * rstd * n3.x, x3.y * rstd * n3.y));
    const uint4 o_hi = make_uint4(
        muse_df_f2_to_u32_bf16(x4.x * rstd * n4.x, x4.y * rstd * n4.y),
        muse_df_f2_to_u32_bf16(x5.x * rstd * n5.x, x5.y * rstd * n5.y),
        muse_df_f2_to_u32_bf16(x6.x * rstd * n6.x, x6.y * rstd * n6.y),
        muse_df_f2_to_u32_bf16(x7.x * rstd * n7.x, x7.y * rstd * n7.y));

    uint4* out_u4 = reinterpret_cast<uint4*>(
        out_normed + static_cast<size_t>(t) * kMuseDFlash2Hidden);
    out_u4[u4_idx] = o_lo;
    out_u4[u4_idx + 1] = o_hi;
}

// ----------------------------------------------------------------------------
// Shared device helpers for QK/K-Norm + NeoX RoPE and staging -> KV ring copy
// ----------------------------------------------------------------------------
__device__ __forceinline__ void muse_df_norm_rope_pair(
    const __nv_bfloat16* __restrict__ src_row,
    float wn1, float wn2,
    int pos, int i, float eps, float* s_w,
    __nv_bfloat16& r1, __nv_bfloat16& r2) {
    const float x1 = __bfloat162float(src_row[i]);
    const float x2 = __bfloat162float(src_row[i + 64]);
    const float sq = muse_df_warp_sum(fmaf(x1, x1, x2 * x2));
    if ((i & 31) == 0) s_w[i >> 5] = sq;
    __syncthreads();
    const float rstd = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);
    const float xn1 = __bfloat162float(__float2bfloat16_rn(x1 * rstd * wn1));
    const float xn2 = __bfloat162float(__float2bfloat16_rn(x2 * rstd * wn2));
    float sin_a, cos_a;
    muse_df_rope_sincos(pos, i, sin_a, cos_a);
    r1 = __float2bfloat16_rn(xn1 * cos_a - xn2 * sin_a);
    r2 = __float2bfloat16_rn(xn2 * cos_a + xn1 * sin_a);
}

__device__ __forceinline__ void muse_df_scatter_kv_pair(
    const __nv_bfloat16* __restrict__ kv_proj_out,
    int row, int kvh,
    float wn1, float wn2,
    int pos, int i, float eps, float* s_w,
    __nv_bfloat16* __restrict__ dst_k,
    __nv_bfloat16* __restrict__ dst_v) {
    const __nv_bfloat16* k_row =
        kv_proj_out + static_cast<size_t>(row) * kMuseDFlash2KvFusedRows +
        static_cast<size_t>(kvh) * 128u;
    const __nv_bfloat16* v_row = k_row + kMuseDFlash2KvRows;
    __nv_bfloat16 kr1, kr2;
    muse_df_norm_rope_pair(k_row, wn1, wn2, pos, i, eps, s_w, kr1, kr2);
    dst_k[i] = kr1;
    dst_k[i + 64] = kr2;
    dst_v[i] = v_row[i];
    dst_v[i + 64] = v_row[i + 64];
}

__device__ __forceinline__ void muse_df_copy_staged_kv_to_ring(
    const __nv_bfloat16* __restrict__ staging,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int row, int l, int kv_slot, int pos, int tid) {
    const int is_v = tid >> 7; // 0=K, 1=V
    const int sub = tid & 127; // 0..127
    const int kvh = sub >> 4;  // 0..7
    const int vec8 = sub & 15; // 0..15 (x8 BF16 = 128)
    const size_t src_off =
        (static_cast<size_t>(row) * kMuseDFlash2Layers + static_cast<size_t>(l)) *
            kMuseDFlash2KvFusedRows +
        static_cast<size_t>(is_v) * kMuseDFlash2KvRows +
        static_cast<size_t>(kvh) * 128u +
        static_cast<size_t>(vec8) * 8u;
    const size_t ring_idx = static_cast<size_t>(pos) & (kMuseDFlash2SlidingWindow - 1u);
    const size_t dst_off =
        static_cast<size_t>(kv_slot) * kMuseDFlash2KvHalfSlotElems +
        (static_cast<size_t>(l) * kMuseDFlash2KvHeads + static_cast<size_t>(kvh)) *
            kMuseDFlash2SlidingWindow * kMuseDFlash2HeadDim +
        ring_idx * kMuseDFlash2HeadDim +
        static_cast<size_t>(vec8) * 8u;
    const uint4 v = *reinterpret_cast<const uint4*>(staging + src_off);
    __nv_bfloat16* dst = (is_v == 0) ? k_cache : v_cache;
    *reinterpret_cast<uint4*>(dst + dst_off) = v;
}

// ----------------------------------------------------------------------------
// 6. Fused Draft QKV Split + QK-Norm + NeoX RoPE (PDL)
//    qkv_raw: [M, 6144] = [Q(32*128=4096), K(8*128=1024), V(8*128=1024)]
//    Grid: (M, 48 heads: 0..31=Q, 32..39=K, 40..47=V), Block: 64 threads (pairs (i, i+64))
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void muse_df_qkv_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_raw,  // [M, 6144]
    const __nv_bfloat16* __restrict__ q_norm_w, // [128]
    const __nv_bfloat16* __restrict__ k_norm_w, // [128]
    const int32_t* __restrict__ prefix_lens,    // [B]
    __nv_bfloat16* __restrict__ q_rot,          // [M, 32, 128]
    __nv_bfloat16* __restrict__ k_rot,          // [M, 8, 128]
    __nv_bfloat16* __restrict__ v_self,         // [M, 8, 128]
    int num_tokens,
    int block_size,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); // 0..63
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    const __nv_bfloat16* norm_w = (h < 32) ? q_norm_w : k_norm_w;
    float wn1 = 0.0f, wn2 = 0.0f;
    if (h < 40) {
        wn1 = __bfloat162float(norm_w[i]);
        wn2 = __bfloat162float(norm_w[i + 64]);
    }
    cudaGridDependencySynchronize();

    const __nv_bfloat16* src_row =
        qkv_raw + static_cast<size_t>(t) * kMuseDFlash2QkvRows + static_cast<size_t>(h) * 128u;

    if (h >= 40) {
        const int kvh = h - 40;
        __nv_bfloat16* dst =
            v_self + (static_cast<size_t>(t) * kMuseDFlash2KvHeads + static_cast<size_t>(kvh)) * 128u;
        dst[i] = src_row[i];
        dst[i + 64] = src_row[i + 64];
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    __shared__ float s_w[2];
    const int b = t / block_size;
    const int pos = prefix_lens[b] + (t - b * block_size);
    __nv_bfloat16 r1, r2;
    muse_df_norm_rope_pair(src_row, wn1, wn2, pos, i, eps, s_w, r1, r2);

    __nv_bfloat16* dst = (h < 32)
        ? (q_rot + (static_cast<size_t>(t) * kMuseDFlash2QHeads + static_cast<size_t>(h)) * 128u)
        : (k_rot + (static_cast<size_t>(t) * kMuseDFlash2KvHeads + static_cast<size_t>(h - 32)) * 128u);
    cudaTriggerProgrammaticLaunchCompletion();
    dst[i] = r1;
    dst[i + 64] = r2;
}

// ----------------------------------------------------------------------------
// 7a. Context KV K-Norm + NeoX RoPE + Ring Scatter (eager & device-arg B=1, PDL)
//     Grid: (max_tokens, 8 KV heads), Block: 64 threads (pairs (i, i + 64))
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void muse_df_commit_kv_scatter_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [max_tokens, 2048] = [k(8*128), v(8*128)]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
    __nv_bfloat16* __restrict__ k_cache,           // [max_slots, 5, 8, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,           // [max_slots, 5, 8, 2048, 128]
    int layer_idx,
    int max_kv_slots,
    int host_num_tokens,
    int host_kv_slot,
    int host_start_pos,
    const int32_t* __restrict__ num_tokens_dev,
    const int32_t* __restrict__ kv_slot_dev,
    const int32_t* __restrict__ start_pos_dev,
    float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x); // 0..63

    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    const int num_tokens = num_tokens_dev ? *num_tokens_dev : host_num_tokens;
    const int kv_slot = kv_slot_dev ? *kv_slot_dev : host_kv_slot;
    const int start_pos = start_pos_dev ? *start_pos_dev : host_start_pos;

    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos + t < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;
    const size_t ring_idx = static_cast<size_t>(pos) & (kMuseDFlash2SlidingWindow - 1u);
    const size_t dst_base =
        (static_cast<size_t>(kv_slot) * kMuseDFlash2KvHalfSlotElems) +
        (static_cast<size_t>(layer_idx) * kMuseDFlash2KvHeads + static_cast<size_t>(kvh)) *
            kMuseDFlash2SlidingWindow * kMuseDFlash2HeadDim +
        ring_idx * kMuseDFlash2HeadDim;
    __shared__ float s_w[2];
    muse_df_scatter_kv_pair(kv_proj_out, t, kvh, wn1, wn2, pos, i, eps, s_w,
                            k_cache + dst_base, v_cache + dst_base);
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 7b. Batched Step-Major Context KV K-Norm + NeoX RoPE + Ring Scatter (PDL)
//     Input kv_proj_out is step-major [max_steps, B, 2048] (row = t * B + b).
//     Grid: (max_steps * B, 8 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void muse_df_commit_kv_scatter_batch_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [max_steps * B, 2048]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
    __nv_bfloat16* __restrict__ k_cache,           // [max_slots, 5, 8, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,           // [max_slots, 5, 8, 2048, 128]
    int layer_idx,
    int max_kv_slots,
    int batch_size,
    int max_steps,
    const int32_t* __restrict__ num_tokens_dev,    // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,      // [B]
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= batch_size * max_steps) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int t = row / batch_size;
    const int b = row - t * batch_size;

    const int num_tokens = num_tokens_dev ? num_tokens_dev[b] : max_steps;
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;
    const size_t ring_idx = static_cast<size_t>(pos) & (kMuseDFlash2SlidingWindow - 1u);
    const size_t dst_base =
        (static_cast<size_t>(kv_slot) * kMuseDFlash2KvHalfSlotElems) +
        (static_cast<size_t>(layer_idx) * kMuseDFlash2KvHeads + static_cast<size_t>(kvh)) *
            kMuseDFlash2SlidingWindow * kMuseDFlash2HeadDim +
        ring_idx * kMuseDFlash2HeadDim;
    __shared__ float s_w[2];
    muse_df_scatter_kv_pair(kv_proj_out, row, kvh, wn1, wn2, pos, i, eps, s_w,
                            k_cache + dst_base, v_cache + dst_base);
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 7c. Post-Layer-49 Async Pre-Commit Stage Kernel (Step 1 of 2 / 第一步, step-major, overlapped launch)
//     Writes staging [row, 5, 2(K/V), 8(kvh), 128] BF16. Zero Draft KV mutation!
//     Grid: (B * blk, 8 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void muse_df_precompute_kv_stage_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [B * blk, 2048]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
    __nv_bfloat16* __restrict__ staging,           // [max_tok, 5, 2, 8, 128]
    int layer_idx,
    int batch_size,
    int block_size,
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= batch_size * block_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int t = row / batch_size;
    const int b = row - t * batch_size;
    const int start_pos = start_pos_dev[b];
    if (start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const size_t base_l =
        (static_cast<size_t>(row) * kMuseDFlash2Layers + static_cast<size_t>(layer_idx)) *
        kMuseDFlash2KvFusedRows;
    __nv_bfloat16* dst_k = staging + base_l + static_cast<size_t>(kvh) * 128u;
    __shared__ float s_w[2];
    muse_df_scatter_kv_pair(kv_proj_out, row, kvh, wn1, wn2, start_pos + t, i, eps, s_w,
                            dst_k, dst_k + kMuseDFlash2KvRows);
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 7d. Post-Verify Speculative KV Scatter Kernel (Step 2 of 2 / 第二步, step-major, overlapped launch)
//     Copies accepted rows 0 .. num_tokens_dev[b]-1 from staging [row, 5, 2, 8, 128]
//     into Draft KV ring in EXACTLY 1 uint4/thread!
//     Grid: (B * blk, 5 layers), Block: 256 threads (2 K/V * 8 kvh * 16 uint4s = 256)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void muse_df_scatter_precomputed_kv_kernel(
    const __nv_bfloat16* __restrict__ staging, // [max_tok, 5, 2, 8, 128]
    __nv_bfloat16* __restrict__ k_cache,       // [max_slots, 5, 8, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,       // [max_slots, 5, 8, 2048, 128]
    int max_kv_slots,
    int batch_size,
    int block_size,
    const int32_t* __restrict__ num_tokens_dev, // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,   // [B]
    const int32_t* __restrict__ start_pos_dev)  // [B]
{
    const int row = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    if (row >= batch_size * block_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    cudaGridDependencySynchronize();

    const int t = row / batch_size;
    const int b = row - t * batch_size;
    const int num_tokens = num_tokens_dev ? num_tokens_dev[b] : block_size;
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    muse_df_copy_staged_kv_to_ring(staging, k_cache, v_cache, row, l, kv_slot,
                                    start_pos + t, static_cast<int>(threadIdx.x));
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 7e. Ragged Flat Seq-Major Context KV K-Norm + NeoX RoPE + Ring Scatter (PDL)
//     Grid: (total_tokens, 8 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void muse_df_commit_kv_scatter_ragged_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [total_tokens, 2048]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
    __nv_bfloat16* __restrict__ k_cache,           // [max_slots, 5, 8, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,           // [max_slots, 5, 8, 2048, 128]
    int layer_idx,
    int max_kv_slots,
    int total_tokens,
    int batch_size,
    const int32_t* __restrict__ cu_seqlens_q_dev,  // [B + 1]
    const int32_t* __restrict__ seq_ids_dev,       // [total_tokens]
    const int32_t* __restrict__ num_tokens_dev,    // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,      // [B]
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= total_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int b = seq_ids_dev[row];
    if (b < 0 || b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int row_start = cu_seqlens_q_dev[b];
    const int t = row - row_start;
    if (t < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int num_tokens = num_tokens_dev
        ? num_tokens_dev[b]
        : (cu_seqlens_q_dev[b + 1] - row_start);
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int pos = start_pos + t;
    const size_t ring_idx = static_cast<size_t>(pos) & (kMuseDFlash2SlidingWindow - 1u);
    const size_t dst_base =
        (static_cast<size_t>(kv_slot) * kMuseDFlash2KvHalfSlotElems) +
        (static_cast<size_t>(layer_idx) * kMuseDFlash2KvHeads + static_cast<size_t>(kvh)) *
            kMuseDFlash2SlidingWindow * kMuseDFlash2HeadDim +
        ring_idx * kMuseDFlash2HeadDim;
    __shared__ float s_w[2];
    muse_df_scatter_kv_pair(kv_proj_out, row, kvh, wn1, wn2, pos, i, eps, s_w,
                            k_cache + dst_base, v_cache + dst_base);
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 7f. Ragged Flat Seq-Major Post-Layer-49 Async Pre-Commit Stage Kernel (PDL)
//     Grid: (total_tokens, 8 KV heads), Block: 64 threads.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64) void muse_df_precompute_kv_stage_ragged_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out, // [total_tokens, 2048]
    const __nv_bfloat16* __restrict__ k_norm_w,    // [128]
    __nv_bfloat16* __restrict__ staging,           // [max_tok, 5, 2, 8, 128]
    int layer_idx,
    int total_tokens,
    int batch_size,
    const int32_t* __restrict__ cu_seqlens_q_dev,  // [B + 1]
    const int32_t* __restrict__ seq_ids_dev,       // [total_tokens]
    const int32_t* __restrict__ start_pos_dev,     // [B]
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);

    const float wn1 = __bfloat162float(k_norm_w[i]);
    const float wn2 = __bfloat162float(k_norm_w[i + 64]);
    cudaGridDependencySynchronize();

    if (row >= total_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int b = seq_ids_dev[row];
    if (b < 0 || b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int t = row - cu_seqlens_q_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t < 0 || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const size_t base_l =
        (static_cast<size_t>(row) * kMuseDFlash2Layers + static_cast<size_t>(layer_idx)) *
        kMuseDFlash2KvFusedRows;
    __nv_bfloat16* dst_k = staging + base_l + static_cast<size_t>(kvh) * 128u;
    __shared__ float s_w[2];
    muse_df_scatter_kv_pair(kv_proj_out, row, kvh, wn1, wn2, start_pos + t, i, eps, s_w,
                            dst_k, dst_k + kMuseDFlash2KvRows);
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// 7g. Ragged Flat Seq-Major Post-Verify Speculative KV Scatter Kernel (PDL)
//     Grid: (total_tokens, 5 layers), Block: 256 threads (1 uint4/thread exact)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void muse_df_scatter_precomputed_kv_ragged_kernel(
    const __nv_bfloat16* __restrict__ staging,    // [max_tok, 5, 2, 8, 128]
    __nv_bfloat16* __restrict__ k_cache,          // [max_slots, 5, 8, 2048, 128]
    __nv_bfloat16* __restrict__ v_cache,          // [max_slots, 5, 8, 2048, 128]
    int max_kv_slots,
    int total_tokens,
    int batch_size,
    const int32_t* __restrict__ cu_seqlens_q_dev, // [B + 1]
    const int32_t* __restrict__ seq_ids_dev,      // [total_tokens]
    const int32_t* __restrict__ num_tokens_dev,   // nullable [B]
    const int32_t* __restrict__ kv_slots_dev,     // [B]
    const int32_t* __restrict__ start_pos_dev)    // [B]
{
    const int row = static_cast<int>(blockIdx.x);
    const int l = static_cast<int>(blockIdx.y);
    if (row >= total_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    cudaGridDependencySynchronize();

    const int b = seq_ids_dev[row];
    if (b < 0 || b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int row_start = cu_seqlens_q_dev[b];
    const int t = row - row_start;
    if (t < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int num_tokens = num_tokens_dev
        ? num_tokens_dev[b]
        : (cu_seqlens_q_dev[b + 1] - row_start);
    const int kv_slot = kv_slots_dev[b];
    const int start_pos = start_pos_dev[b];
    if (t >= num_tokens || kv_slot < 0 || kv_slot >= max_kv_slots || start_pos < 0) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    muse_df_copy_staged_kv_to_ring(staging, k_cache, v_cache, row, l, kv_slot,
                                    start_pos + t, static_cast<int>(threadIdx.x));
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// ----------------------------------------------------------------------------
// Sliding-window GQA for B=1..8. Partitioning into groups of 16-key
// tiles depends only on the active span. Keep BF16 rounding and the FP32
// merge tree identical when a request moves between batch sizes.
// B=1..2: two Q heads/CTA, up to twelve independent partials.
// B=3..8: four Q heads/CTA, merge each group locally into one of four
// partials to stay within the existing temporary memory pool. Each warp owns all D=128.
__device__ __forceinline__ int muse_df_gqa_group_size(int tiles) {
    return tiles < 8 ? 1 : (tiles < 64 ? 2 : 3);
}

__device__ __forceinline__ void muse_df_gqa_copy(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                    "l"(src), "r"(bytes) : "memory");
}

template<int Bc>
__device__ __forceinline__ void muse_df_gqa_prefetch(
    __nv_bfloat16* dst, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
    const __nv_bfloat16* ks, const __nv_bfloat16* vs,
    int lo, int nctx, int base, int end) {
    const int r = int(threadIdx.x) >> 4;
    constexpr int rows_per_step = Bc / 4;
    const int col = (int(threadIdx.x) & 15) * 8;
    const int ring = (lo + base) & 2047;
    if (base + Bc <= min(nctx, end) && ring + Bc <= 2048) {
        // Whole stage contiguous. All addresses differ by constant offsets.
        const int src = (ring + r) * 128 + col;
        #pragma unroll
        for (int j = 0; j < Bc; j += rows_per_step) {
            const int sw = col ^ (((r + j) & 7) * 8);
            muse_df_gqa_copy(dst + (r + j) * 128 + sw, kc + src + j * 128);
            muse_df_gqa_copy(dst + (Bc + r + j) * 128 + sw, vc + src + j * 128);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < Bc; j += rows_per_step) {
            const int sw = col ^ (((r + j) & 7) * 8);
            const int idx = base + r + j;
            const bool ctx = idx < nctx;
            const int row = ctx ? ((lo + idx) & 2047) : ((idx - nctx) * 8);
            const int src = (idx < end ? row : 0) * 128 + col;
            const int bytes = idx < end ? 16 : 0;
            muse_df_gqa_copy(dst + (r + j) * 128 + sw, (ctx ? kc : ks) + src, bytes);
            muse_df_gqa_copy(dst + (Bc + r + j) * 128 + sw, (ctx ? vc : vs) + src, bytes);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Keep the baseline 16-key BF16 probability rounding and denominator order.
// An all-masked split emits (-inf, 0, 0) even when it contains only self keys.
__device__ __forceinline__ float muse_df_gqa_update(
    float x, float y, float z, float w, float& m, float& l, uint32_t& p, uint32_t& q) {
    const float n = fmaxf(m, muse_df_row4_max(fmaxf(fmaxf(x, y), fmaxf(z, w))));
    const float ref = (n == -INFINITY) ? 0.f : n;
    const float alpha = exp2f(m - ref);
    p = muse_df_f2_to_u32_bf16(exp2f(x - ref), exp2f(y - ref));
    q = muse_df_f2_to_u32_bf16(exp2f(z - ref), exp2f(w - ref));
    const float2 a = muse_df_u32_to_f2(p), b = muse_df_u32_to_f2(q);
    l = fmaf(l, alpha, muse_df_row4_sum((a.x + a.y) + (b.x + b.y)));
    m = n;
    return alpha;
}

template<bool Causal, bool Small>
__global__ __launch_bounds__(Small ? 64 : 128, Small ? 4 : 2) void muse_df_gqa_stage_w3(
    const __nv_bfloat16* __restrict__ q_rot, const __nv_bfloat16* __restrict__ k_self,
    const __nv_bfloat16* __restrict__ v_self, const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ kv_slots,
    const int32_t* __restrict__ prefix_lens, const int32_t* __restrict__ kv_valid_starts,
    float* __restrict__ partial_acc, float* __restrict__ partial_m, float* __restrict__ partial_l,
    int layer_idx, int batch_size, int block_size, int split_k, __nv_bfloat16* __restrict__ out) {
    constexpr int Bc = Small ? 16 : 32;
    constexpr int heads = Small ? 2 : 4;
    __shared__ __align__(128) __nv_bfloat16 slab[4 * Bc * 128];
    const int b = int(blockIdx.x) / (32 / heads);
    const int qh_base = (int(blockIdx.x) * heads) & 31;
    const int kvh = qh_base >> 2;
    const int sid = int(blockIdx.y);
    cudaGridDependencySynchronize();
    if (b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int prefix = prefix_lens[b];
    const int start = kv_valid_starts ? kv_valid_starts[b] : 0;
    const int lo = max(start, max(0, prefix - 2047));
    const int nctx = max(0, prefix - lo);
    const int total = nctx + block_size;
    const int nt = (total + 15) >> 4;
    const int logical = min(nt, 4) * muse_df_gqa_group_size(nt);
    const int fold = Small ? 1 : muse_df_gqa_group_size(nt);
    const int first_sid = sid * fold;
    if (first_sid >= logical) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int per = nt / logical, extra = nt - per * logical;
    const int begin = (first_sid * per + min(first_sid, extra)) * 16;
    const int last = first_sid + fold;
    const int end = min(total, (last * per + min(last, extra)) * 16);
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int qh = qh_base + warp;
    constexpr int stride = 2 * Bc * 128;
    auto* sq = slab + stride + warp * 16 * 128;
    const auto* qbase = q_rot + (b * block_size * 32 + qh) * 128;
    #pragma unroll
    for (int j = 0; j < 16; j += 2) {
        const int r = j + (lane >> 4), col = lane & 15;
        muse_df_gqa_copy(sq + r * 128 + muse_df_swz_c8(r, col) * 8,
                 qbase + (r < block_size ? r : 0) * 4096 + col * 8, r < block_size ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const size_t cache_off = size_t(kv_slots[b]) * kMuseDFlash2KvHalfSlotElems
                           + size_t(layer_idx * 8 + kvh) * 2048 * 128;
    const int self_off = (b * block_size * 8 + kvh) * 128;
    const auto* kc = k_cache + cache_off;
    const auto* vc = v_cache + cache_off;
    const auto* ks = k_self + self_off;
    const auto* vs = v_self + self_off;
    muse_df_gqa_prefetch<Bc>(slab, kc, vc, ks, vs, lo, nctx, begin, end);

    // One warp both produces and consumes its own Q. K/V traffic may
    // continue while it moves Q into the A fragments.
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
    uint4 q[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = lane & 15, sw = muse_df_swz_c8(r, j * 2 + (lane >> 4));
        muse_df_ldmatrix_m8n8_x4(q[j].x, q[j].y, q[j].z, q[j].w, sq + r * 128 + sw * 8);
    }

    float4 o[16] = {};
    int boundary = begin + (per + int(first_sid < extra)) * 16;
    float4 prev[16] = {};
    float pm0 = -INFINITY, pm1 = -INFINITY, pl0 = 0.f, pl1 = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    const int row = lane >> 2, pair = lane & 3;
    const int lower = nctx + row - 2047;
    const int upper0 = Causal ? min(end, nctx + row + 1) : end;
    const int upper1 = Causal ? min(end, nctx + row + 9) : end;
    int stage = 0;
    #pragma unroll 1
    for (int base = begin; base < end; base += Bc) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads(); // current stage ready and all readers of opposite stage finished
        const auto* sk = slab + stage;
        stage ^= stride;
        if (base + Bc < end)
            muse_df_gqa_prefetch<Bc>(slab + stage, kc, vc, ks, vs, lo, nctx, base + Bc, end);
        #pragma unroll 1
        for (int off = 0; off < Bc && base + off < end; off += 16) {
            const int first = base + off;
            float4 x{}, y{};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = (lane & 7) + ((lane & 16) >> 1);
                const int sw = muse_df_swz_c8(r, j * 2 + ((lane >> 3) & 1));
                uint4 k;
                muse_df_ldmatrix_m8n8_x4(k.x, k.y, k.z, k.w, sk + (off + r) * 128 + sw * 8);
                const uint4 a = q[j];
                muse_df_mma_m16n8k16_bf16_f32(x.x,x.y,x.z,x.w, a.x,a.y,a.z,a.w, k.x,k.y);
                muse_df_mma_m16n8k16_bf16_f32(y.x,y.y,y.z,y.w, a.x,a.y,a.z,a.w, k.z,k.w);
            }
            constexpr float scale = kMuseDFlash2AttnScale * 1.4426950408889634074f;
            x.x *= scale; x.y *= scale; x.z *= scale; x.w *= scale;
            y.x *= scale; y.y *= scale; y.z *= scale; y.w *= scale;
            // A context or self key is visible exactly on one contiguous
            // interval per query row. Unused Q rows are never written.
            if (first < nctx + 15 - 2047 || first + 16 > (Causal ? min(end, nctx + 1) : end)) {
                const int i = first + pair * 2;
                if (i     < lower || i     >= upper0) x.x = -INFINITY;
                if (i + 1 < lower || i + 1 >= upper0) x.y = -INFINITY;
                if (i + 8 < lower || i + 8 >= upper0) y.x = -INFINITY;
                if (i + 9 < lower || i + 9 >= upper0) y.y = -INFINITY;
                if (i     < lower + 8 || i     >= upper1) x.z = -INFINITY;
                if (i + 1 < lower + 8 || i + 1 >= upper1) x.w = -INFINITY;
                if (i + 8 < lower + 8 || i + 8 >= upper1) y.z = -INFINITY;
                if (i + 9 < lower + 8 || i + 9 >= upper1) y.w = -INFINITY;
            }
            uint4 p;
            const float a0 = muse_df_gqa_update(x.x, x.y, y.x, y.y, m0, l0, p.x, p.z);
            const float a1 = muse_df_gqa_update(x.z, x.w, y.z, y.w, m1, l1, p.y, p.w);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = lane & 15, sw = muse_df_swz_c8(r, j * 2 + (lane >> 4));
                uint4 v;
                muse_df_ldmatrix_m8n8_x4_trans(v.x,v.y,v.z,v.w,
                                               sk + (Bc + off + r) * 128 + sw * 8);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float4& a = o[2 * j + h];
                    a.x *= a0; a.y *= a0; a.z *= a1; a.w *= a1;
                    muse_df_mma_m16n8k16_bf16_f32(a.x,a.y,a.z,a.w, p.x,p.y,p.z,p.w,
                                                h ? v.z : v.x, h ? v.w : v.y);
                }
            }
            // Last tile of a logical partition. Fold left to right, including
            // the padded final tile, then reset before the next partition.
            if (!Small && first + 16 == boundary && fold > 1) {
                const bool initial = boundary == begin + (per + int(first_sid < extra)) * 16;
                if (!initial) {
                    const float n0 = fmaxf(pm0, m0), n1 = fmaxf(pm1, m1);
                    const float u0 = pl0 > 0.f ? exp2f(pm0 - n0) : 0.f;
                    const float u1 = pl1 > 0.f ? exp2f(pm1 - n1) : 0.f;
                    const float v0 = l0 > 0.f ? exp2f(m0 - n0) : 0.f;
                    const float v1 = l1 > 0.f ? exp2f(m1 - n1) : 0.f;
                    l0 = fmaf(l0, v0, pl0 * u0);
                    l1 = fmaf(l1, v1, pl1 * u1);
                    m0 = n0;
                    m1 = n1;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        o[j].x = fmaf(o[j].x, v0, prev[j].x * u0);
                        o[j].y = fmaf(o[j].y, v0, prev[j].y * u0);
                        o[j].z = fmaf(o[j].z, v1, prev[j].z * u1);
                        o[j].w = fmaf(o[j].w, v1, prev[j].w * u1);
                    }
                }
                if (boundary < end) {
                    const int next_sid = first_sid + (initial ? 1 : 2);
                    boundary += (per + int(next_sid < extra)) * 16;
                    pm0 = m0; pm1 = m1; pl0 = l0; pl1 = l1;
                    m0 = m1 = -INFINITY;
                    l0 = l1 = 0.f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        prev[j] = o[j];
                        o[j] = {};
                    }
                }
            }
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = row + h * 8;
        if (m < block_size) {
            const int head = (b * block_size + m) * 32 + qh;
            const int idx = head * split_k + sid;
            const float l = h ? l1 : l0;
            if (nt == 1) {
                const float inv_l = l > 0.f ? 1.f / l : 0.f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float x = h ? o[j].z : o[j].x, y = h ? o[j].w : o[j].y;
                    *reinterpret_cast<uint32_t*>(out + head * 128 + j * 8 + 2 * pair) =
                        muse_df_f2_to_u32_bf16(x * inv_l, y * inv_l);
                }
            } else {
                if (!pair) {
                    partial_m[idx] = h ? m1 : m0;
                    partial_l[idx] = l;
                }
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    *reinterpret_cast<float2*>(partial_acc + idx * 128 + j * 8 + 2 * pair) =
                        make_float2(h ? o[j].z : o[j].x, h ? o[j].w : o[j].y);
                }
            }
        }
    }
}

// Four Q heads per CTA. Each warp merges one row, broadcasts weights
// from lanes 0..3 and stores four contiguous BF16 elements per lane.
// Small batches perform the same within-group fold as the large-batch
// producer before the final four-way reduction.
template<bool Small>
__global__ __launch_bounds__(128) void muse_df_gqa_reduce_w3(
    const float* __restrict__ acc_in, const float* __restrict__ max_in,
    const float* __restrict__ len_in, const int* __restrict__ prefix,
    const int* __restrict__ starts, __nv_bfloat16* __restrict__ out,
    int blk, int sk) {
    const int b = blockIdx.y;
    const int idx = (b * blk * 8 + int(blockIdx.x)) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int base = idx * sk;
    cudaGridDependencySynchronize();
    const int ctx = max(0, min(2047, prefix[b] - (starts ? max(0, starts[b]) : 0)));
    const int nt = (ctx + blk + 15) >> 4;
    if (nt == 1) {
        // Stage 1 already wrote attn_out for this batch lane.
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int groups = min(nt, 4);
    const int fold = Small ? muse_df_gqa_group_size(nt) : 1;
    const int row = base + lane * fold;
    float len = lane < groups ? len_in[row] : 0.f;
    float peak = lane < groups ? max_in[row] : -INFINITY;
    float left[2], right[2];
    #pragma unroll
    for (int k = 1; k < (Small ? 3 : 1); ++k) {
        const bool active = lane < groups && k < fold;
        const float next = active ? max_in[row + k] : -INFINITY;
        const float add = active ? len_in[row + k] : 0.f;
        const float top = fmaxf(peak, next);
        left[k - 1] = len > 0.f ? exp2f(peak - top) : 0.f;
        right[k - 1] = add > 0.f ? exp2f(next - top) : 0.f;
        len = fmaf(add, right[k - 1], len * left[k - 1]);
        peak = top;
    }
    const float top = muse_df_row4_max(peak);
    const float scale = len > 0.f ? exp2f(peak - top) : 0.f;
    const float den = __shfl_sync(0xffffffffu, muse_df_row4_sum(len * scale), 0);
    float4 acc{};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < groups) {
            const auto* ptr = reinterpret_cast<const float4*>(acc_in) + (base + i * fold) * 32 + lane;
            float4 v = ptr[0];
            #pragma unroll
            for (int k = 1; k < (Small ? 3 : 1); ++k) {
                if (k < fold) {
                    const float4 t = ptr[k * 32];
                    const float x = __shfl_sync(0xffffffffu, left[k - 1], i);
                    const float y = __shfl_sync(0xffffffffu, right[k - 1], i);
                    v.x = fmaf(t.x, y, v.x * x);
                    v.y = fmaf(t.y, y, v.y * x);
                    v.z = fmaf(t.z, y, v.z * x);
                    v.w = fmaf(t.w, y, v.w * x);
                }
            }
            const float w = __shfl_sync(0xffffffffu, scale, i);
            acc.x = fmaf(v.x, w, acc.x);
            acc.y = fmaf(v.y, w, acc.y);
            acc.z = fmaf(v.z, w, acc.z);
            acc.w = fmaf(v.w, w, acc.w);
        }
    }
    cudaTriggerProgrammaticLaunchCompletion();
    const float inv = den > 0.f ? 1.f / den : 0.f;
    reinterpret_cast<uint2*>(out)[idx * 32 + lane] = make_uint2(
        muse_df_f2_to_u32_bf16(acc.x * inv, acc.y * inv),
        muse_df_f2_to_u32_bf16(acc.z * inv, acc.w * inv));
}

inline void muse_df_launch_gqa_w3(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* kc, const __nv_bfloat16* vc,
    const int32_t* slots, const int32_t* prefix, const int32_t* starts,
    float* acc, float* m, float* l, __nv_bfloat16* out,
    int layer, int batch, int blk, int sk, bool causal, cudaStream_t stream) {
    auto launch = [&]<bool Small>() {
        auto stage = causal ? muse_df_gqa_stage_w3<true, Small> : muse_df_gqa_stage_w3<false, Small>;
        muse_df_launch_pdl(dim3(batch * (Small ? 16 : 8), sk), dim3(Small ? 64 : 128), stream,
                           stage, q, k, v, kc, vc, slots, prefix, starts,
                           acc, m, l, layer, batch, blk, sk, out);
        muse_df_launch_pdl(dim3(blk * 8, batch), dim3(128), stream, muse_df_gqa_reduce_w3<Small>,
                           acc, m, l, prefix, starts, out, blk, sk);
    };
    if (batch <= 2) launch.template operator()<true>();
    else launch.template operator()<false>();
}

// ----------------------------------------------------------------------------
// 8. Compact pred_hidden [B, block_size - 1, 6656] from final_hidden [B, block_size, 6656] (PDL)
//     Grid: B * (block_size - 1), Block: 416 threads (2 uint4s/thread = 6656 exact)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(416) void muse_df_extract_pred_hidden_kernel(
    const __nv_bfloat16* __restrict__ final_hidden,
    __nv_bfloat16* __restrict__ pred_hidden,
    int batch_size,
    int block_size) {
    const int gamma = block_size - 1;
    const int dst_row = static_cast<int>(blockIdx.x);
    if (dst_row >= batch_size * gamma) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    cudaGridDependencySynchronize();
    const int b = dst_row / gamma;
    const int e = dst_row - b * gamma;
    const int src_row = b * block_size + (e + 1);
    const int tid = static_cast<int>(threadIdx.x); // 0..415

    const uint4* src = reinterpret_cast<const uint4*>(
        final_hidden + static_cast<size_t>(src_row) * kMuseDFlash2Hidden);
    uint4* dst = reinterpret_cast<uint4*>(
        pred_hidden + static_cast<size_t>(dst_row) * kMuseDFlash2Hidden);
    const uint4 v0 = src[tid];
    const uint4 v1 = src[tid + 416];
    cudaTriggerProgrammaticLaunchCompletion();
    dst[tid] = v0;
    dst[tid + 416] = v1;
}

// ----------------------------------------------------------------------------
// 9b. Low-Rank Candidate Path Selector (R=256, K=16, gamma<=15, V=202048, PDL)
//     Grid: B, Block: 256 threads (16 cands x 16 lanes, 2 uint4s/lane).
//     Upfront L2 prefetch of ALL gamma*16 random succ_codebook rows, pred+succ load
//     overlap, exact BF16 rounding boundaries matching muse_dflash2_candidate_selector_cpu,
//     parallel 16-lane greedy argmax + stochastic softmax/top_p/uniform draw + optional
//     out_expected_accept. #pragma unroll 1 guarantees STACK:0, LOCAL:0, LDL/STL:0!
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256) void muse_df_candidate_selector_kernel(
    const __nv_bfloat16* __restrict__ hp,            // [B, gamma, 256]
    const int32_t* __restrict__ cand_ids,            // [B, gamma, 16]
    const float* __restrict__ unary_vals,            // [B, gamma, 16]
    const __nv_bfloat16* __restrict__ pred_codebook, // [202048, 256]
    const __nv_bfloat16* __restrict__ succ_codebook, // [202048, 256]
    const int32_t* __restrict__ anchor_token_ids,    // [B]
    bool greedy,
    const float* __restrict__ temperatures,          // nullable [B]
    const float* __restrict__ top_ps,                // nullable [B]
    const double* __restrict__ selector_uniforms,    // nullable [B, gamma]
    int32_t* __restrict__ out_draft_tokens,          // [B, gamma]
    float* __restrict__ out_draft_probs,             // nullable [B, gamma, 16]
    float* __restrict__ out_expected_accept,         // nullable [B]
    int batch_size,
    int gamma) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }

    cudaGridDependencySynchronize();

    const int tid = static_cast<int>(threadIdx.x); // 0..255
    const int cand = tid >> 4;                      // 0..15
    const int lane16 = tid & 15;                    // 0..15 (16 of 256 rank dims)

    __shared__ float s_ctx[256];
    __shared__ float s_scores[16];
    __shared__ double s_probs[16];
    __shared__ int s_order[16];
    __shared__ int32_t s_prev_tok;

    if (tid == 0) {
        s_prev_tok = anchor_token_ids[b];
    }

    // Upfront GDDR7 -> L2 prefetch of ALL gamma * 16 random succ_codebook rows
    // (4x 128B cache lines per 256-BF16 row) before step 0 runs.
    if ((lane16 & 3) == 0) {
        #pragma unroll 1
        for (int pe = 0; pe < gamma; ++pe) {
            const size_t cb = (static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                               static_cast<size_t>(pe)) * kMuseDFlash2SelectorTopK;
            const int32_t pcid = cand_ids[cb + static_cast<size_t>(cand)];
            const void* addr = succ_codebook + static_cast<size_t>(pcid) * kMuseDFlash2SelectorRank +
                               static_cast<size_t>(lane16) * 16u;
            asm volatile("prefetch.global.L2 [%0];\n" :: "l"(addr));
        }
    }
    __syncthreads();

    const float temp = (temperatures != nullptr) ? temperatures[b] : 0.0f;
    const float top_p = (top_ps != nullptr) ? top_ps[b] : 1.0f;
    const bool use_greedy = greedy || !(temp > 0.0f);
    double running_prod = 1.0;
    double exp_acc = 0.0;

    #pragma unroll 1
    for (int e = 0; e < gamma; ++e) {
        const int32_t prev_tok = s_prev_tok;
        const size_t hp_base = (static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                static_cast<size_t>(e)) * kMuseDFlash2SelectorRank;
        const size_t cand_base = (static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                  static_cast<size_t>(e)) * kMuseDFlash2SelectorTopK;
        const int32_t cid = cand_ids[cand_base + static_cast<size_t>(cand)];
        const __nv_bfloat16* succ_row =
            succ_codebook + static_cast<size_t>(cid) * kMuseDFlash2SelectorRank +
            static_cast<size_t>(lane16) * 16u;

        // Overlap succ_codebook[cid] loads IN PARALLEL with pred_codebook[prev_tok] before barrier.
        const uint4 s0_u4 = reinterpret_cast<const uint4*>(succ_row)[0];
        const uint4 s1_u4 = reinterpret_cast<const uint4*>(succ_row)[1];

        // Exact BF16 rounding match to muse_dflash2_candidate_selector_cpu:
        //   ctx[r] = round_bf16(pred_cb[prev_tok, r] * hp[e, r])
        const float p_val = __bfloat162float(
            pred_codebook[static_cast<size_t>(prev_tok) * kMuseDFlash2SelectorRank +
                          static_cast<size_t>(tid)]);
        const float h_val = __bfloat162float(hp[hp_base + static_cast<size_t>(tid)]);
        s_ctx[tid] = __bfloat162float(__float2bfloat16_rn(p_val * h_val));
        __syncthreads();

        const int r0 = lane16 * 16;
        const float2 f0 = muse_df_u32_to_f2(s0_u4.x);
        const float2 f1 = muse_df_u32_to_f2(s0_u4.y);
        const float2 f2 = muse_df_u32_to_f2(s0_u4.z);
        const float2 f3 = muse_df_u32_to_f2(s0_u4.w);
        const float2 f4 = muse_df_u32_to_f2(s1_u4.x);
        const float2 f5 = muse_df_u32_to_f2(s1_u4.y);
        const float2 f6 = muse_df_u32_to_f2(s1_u4.z);
        const float2 f7 = muse_df_u32_to_f2(s1_u4.w);

        float dot = 0.0f;
        dot = fmaf(s_ctx[r0 + 0],  f0.x, dot);
        dot = fmaf(s_ctx[r0 + 1],  f0.y, dot);
        dot = fmaf(s_ctx[r0 + 2],  f1.x, dot);
        dot = fmaf(s_ctx[r0 + 3],  f1.y, dot);
        dot = fmaf(s_ctx[r0 + 4],  f2.x, dot);
        dot = fmaf(s_ctx[r0 + 5],  f2.y, dot);
        dot = fmaf(s_ctx[r0 + 6],  f3.x, dot);
        dot = fmaf(s_ctx[r0 + 7],  f3.y, dot);
        dot = fmaf(s_ctx[r0 + 8],  f4.x, dot);
        dot = fmaf(s_ctx[r0 + 9],  f4.y, dot);
        dot = fmaf(s_ctx[r0 + 10], f5.x, dot);
        dot = fmaf(s_ctx[r0 + 11], f5.y, dot);
        dot = fmaf(s_ctx[r0 + 12], f6.x, dot);
        dot = fmaf(s_ctx[r0 + 13], f6.y, dot);
        dot = fmaf(s_ctx[r0 + 14], f7.x, dot);
        dot = fmaf(s_ctx[r0 + 15], f7.y, dot);

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane16 == 0) {
            const float trans_bf16 = __bfloat162float(__float2bfloat16_rn(dot));
            s_scores[cand] = unary_vals[cand_base + static_cast<size_t>(cand)] + trans_bf16;
        }
        __syncthreads();

        if (use_greedy) {
            // Parallel 16-lane warp-0 argmax + optional expected_accept (4 shfls, tie-break lower c).
            if (tid < 16) {
                const float my_sc = s_scores[tid];
                float best = my_sc;
                int chosen = tid;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float osc = __shfl_xor_sync(0xFFFFu, best, off);
                    const int oc = __shfl_xor_sync(0xFFFFu, chosen, off);
                    if (osc > best || (osc == best && oc < chosen)) {
                        best = osc;
                        chosen = oc;
                    }
                }
                if (out_draft_probs != nullptr) {
                    out_draft_probs[cand_base + static_cast<size_t>(tid)] =
                        (tid == chosen) ? 1.0f : 0.0f;
                }
                double sum_e = 0.0;
                if (out_expected_accept != nullptr) {
                    sum_e = exp(static_cast<double>(my_sc) - static_cast<double>(best));
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        sum_e += __shfl_xor_sync(0xFFFFu, sum_e, off);
                    }
                }
                if (tid == 0) {
                    if (out_expected_accept != nullptr) {
                        const double step_conf = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                        running_prod *= step_conf;
                        exp_acc += running_prod;
                    }
                    const int32_t next_tok = cand_ids[cand_base + static_cast<size_t>(chosen)];
                    out_draft_tokens[static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                     static_cast<size_t>(e)] = next_tok;
                    s_prev_tok = next_tok;
                }
            }
        } else if (tid == 0) {
            int chosen = 0;
            const double inv_t = 1.0 / static_cast<double>(fmaxf(temp, 1.0e-5f));
            double max_sc = static_cast<double>(s_scores[0]);
            #pragma unroll 1
            for (int c = 1; c < 16; ++c) {
                max_sc = fmax(max_sc, static_cast<double>(s_scores[c]));
            }
            double sum_p = 0.0;
            #pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                s_probs[c] = exp((static_cast<double>(s_scores[c]) - max_sc) * inv_t);
                sum_p += s_probs[c];
            }
            const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
            #pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                s_probs[c] *= inv_sum;
            }

            // Nucleus top_p truncation (sort s_order[0..15] desc by prob, tie-break lower c).
            if (top_p > 0.0f && top_p < 1.0f) {
                #pragma unroll 1
                for (int c = 0; c < 16; ++c) s_order[c] = c;
                #pragma unroll 1
                for (int i = 1; i < 16; ++i) {
                    const int key = s_order[i];
                    const double kp = s_probs[key];
                    int j = i - 1;
                    #pragma unroll 1
                    while (j >= 0) {
                        const int cj = s_order[j];
                        const double jp = s_probs[cj];
                        if (jp < kp || (jp == kp && cj > key)) {
                            s_order[j + 1] = cj;
                            --j;
                        } else {
                            break;
                        }
                    }
                    s_order[j + 1] = key;
                }
                double cum = 0.0;
                double kept = 0.0;
                const double tp = static_cast<double>(top_p);
                #pragma unroll 1
                for (int r = 0; r < 16; ++r) {
                    const int c = s_order[r];
                    if (r == 0 || cum < tp) {
                        cum += s_probs[c];
                        kept += s_probs[c];
                    } else {
                        s_probs[c] = 0.0;
                    }
                }
                if (kept > 0.0) {
                    const double inv_kept = 1.0 / kept;
                    #pragma unroll 1
                    for (int c = 0; c < 16; ++c) {
                        s_probs[c] *= inv_kept;
                    }
                }
            }

            if (out_draft_probs != nullptr) {
                #pragma unroll 1
                for (int c = 0; c < 16; ++c) {
                    out_draft_probs[cand_base + static_cast<size_t>(c)] =
                        static_cast<float>(s_probs[c]);
                }
            }

            double u = (selector_uniforms != nullptr)
                           ? selector_uniforms[static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                                               static_cast<size_t>(e)]
                           : 0.0;
            if (!(u >= 0.0)) u = 0.0;
            if (u >= 1.0) u = 0.99999999999999989;
            double cdf = 0.0;
            int last_nz = 0;
            bool picked = false;
            #pragma unroll 1
            for (int c = 0; c < 16; ++c) {
                if (s_probs[c] <= 0.0) continue;
                last_nz = c;
                cdf += s_probs[c];
                if (!picked && cdf > u) {
                    chosen = c;
                    picked = true;
                }
            }
            if (!picked) chosen = last_nz;
            const double step_conf = s_probs[chosen];

            if (out_expected_accept != nullptr) {
                running_prod *= step_conf;
                exp_acc += running_prod;
            }
            const int32_t next_tok = cand_ids[cand_base + static_cast<size_t>(chosen)];
            out_draft_tokens[static_cast<size_t>(b) * static_cast<size_t>(gamma) +
                             static_cast<size_t>(e)] = next_tok;
            s_prev_tok = next_tok;
        }
        __syncthreads();
    }

    if (tid == 0 && out_expected_accept != nullptr) {
        out_expected_accept[b] = static_cast<float>(exp_acc);
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

// Precompute the original FP64 range reduction once per token and pair.
// The selector's 256 KiB aux workspace is idle until after the layer loop.
__global__ __launch_bounds__(64) void muse_df_prepare_rope_w4_kernel(
    const int32_t* __restrict__ prefix_lens, float2* __restrict__ table, int block_size) {
    const int t = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    const int b = t / block_size;
    cudaGridDependencySynchronize();
    const int pos = prefix_lens[b] + (t - b * block_size);
    float sn, cs;
    muse_df_rope_sincos(pos, i, sn, cs);
    cudaTriggerProgrammaticLaunchCompletion();
    table[t * 64 + i] = make_float2(sn, cs);
}

inline void muse_df_prepare_rope_w4(const int32_t* prefix_lens, void* aux_ws,
                                   int m, int block_size, cudaStream_t stream) {
    muse_df_launch_pdl(dim3(m), dim3(64), stream, muse_df_prepare_rope_w4_kernel,
                       prefix_lens, static_cast<float2*>(aux_ws), block_size);
}

// Each warp covers one head. Lanes 0..31 from each of the two warps
// retain their original XOR reduction order, with no cross-warp barrier.
__global__ __launch_bounds__(128) void muse_df_qkv_w4_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const float2* __restrict__ table,
    __nv_bfloat16* __restrict__ q_rot,
    __nv_bfloat16* __restrict__ k_rot,
    __nv_bfloat16* __restrict__ v_self,
    float eps) {
    const int t = static_cast<int>(blockIdx.y);
    const int head = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int i = threadIdx.x & 31;
    const __nv_bfloat16* src = qkv + (t * 48 + head) * 128;
    if (head >= 40) {
        __nv_bfloat16* dst = v_self + (t * 8 + head - 40) * 128;
        cudaGridDependencySynchronize();
        const uint2 v = reinterpret_cast<const uint2*>(src)[i];
        cudaTriggerProgrammaticLaunchCompletion();
        reinterpret_cast<uint2*>(dst)[i] = v;
        return;
    }

    const __nv_bfloat16* w = head < 32 ? q_weight : k_weight;
    const float w0 = __bfloat162float(w[i]);
    const float w1 = __bfloat162float(w[i + 32]);
    const float w2 = __bfloat162float(w[i + 64]);
    const float w3 = __bfloat162float(w[i + 96]);
    const float2 a = table[t * 64 + i];
    const float2 b = table[t * 64 + i + 32];
    cudaGridDependencySynchronize();
    const float x0 = __bfloat162float(src[i]);
    const float x1 = __bfloat162float(src[i + 32]);
    const float x2 = __bfloat162float(src[i + 64]);
    const float x3 = __bfloat162float(src[i + 96]);
    const float sq0 = muse_df_warp_sum(fmaf(x0, x0, x2 * x2));
    const float sq1 = muse_df_warp_sum(fmaf(x1, x1, x3 * x3));
    const float rstd = rsqrtf((sq0 + sq1) * (1.0f / 128.0f) + eps);
    const float y0 = __bfloat162float(__float2bfloat16_rn(x0 * rstd * w0));
    const float y1 = __bfloat162float(__float2bfloat16_rn(x1 * rstd * w1));
    const float y2 = __bfloat162float(__float2bfloat16_rn(x2 * rstd * w2));
    const float y3 = __bfloat162float(__float2bfloat16_rn(x3 * rstd * w3));
    const __nv_bfloat16 r0 = __float2bfloat16_rn(y0 * a.y - y2 * a.x);
    const __nv_bfloat16 r1 = __float2bfloat16_rn(y1 * b.y - y3 * b.x);
    const __nv_bfloat16 r2 = __float2bfloat16_rn(y2 * a.y + y0 * a.x);
    const __nv_bfloat16 r3 = __float2bfloat16_rn(y3 * b.y + y1 * b.x);
    __nv_bfloat16* dst = head < 32 ? q_rot + (t * 32 + head) * 128
                                   : k_rot + (t * 8 + head - 32) * 128;
    cudaTriggerProgrammaticLaunchCompletion();
    dst[i] = r0;
    dst[i + 32] = r1;
    dst[i + 64] = r2;
    dst[i + 96] = r3;
}

inline void muse_df_qkv_w4(const __nv_bfloat16* qkv, const __nv_bfloat16* q_weight,
                          const __nv_bfloat16* k_weight, const void* aux_ws,
                          __nv_bfloat16* q_rot, __nv_bfloat16* k_rot, __nv_bfloat16* v_self,
                          int m, float eps, cudaStream_t stream) {
    muse_df_launch_pdl(dim3(12, m), dim3(128), stream, muse_df_qkv_w4_kernel,
                       qkv, q_weight, k_weight, static_cast<const float2*>(aux_ws),
                       q_rot, k_rot, v_self, eps);
}

// Stage one contiguous K=64 block. Each 128-byte row has eight 16-byte
// segments, permuted by row to give ldmatrix conflict-free 8x8 reads.
template<int Rows, int Threads>
__device__ __forceinline__ void muse_df_w4_stage(
    __nv_bfloat16* dst, const __nv_bfloat16* src, int k) {
    static_assert((Rows * 8) % Threads == 0);
    const int c = int(threadIdx.x) & 7;
    #pragma unroll
    for (int i = 0; i < Rows; i += Threads / 8) {
        const int r = (int(threadIdx.x) >> 3) + i;
        muse_df_gqa_copy(dst + r * 64 + (c ^ (r & 7)) * 8, src + r * 6656 + k + c * 8);
    }
}

// 26 N tiles x (one or two) M tiles x 6 K partitions. For BM=64
// use 8 warps per CTA with one 16x32 output fragment per warp.
__global__ __launch_bounds__(256) void muse_df_w4_conv_proj_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partial) {
    constexpr int BM = 64, T = 256, S = 6, N = 1664;
    constexpr int Stage = (BM + 64) * 64;
    constexpr int WN = (T / 32) / (BM / 16);
    constexpr int NT = 64 / WN / 16;
    __shared__ __align__(128) __nv_bfloat16 sm[3 * Stage];
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int rm = (warp / WN) * 16;
    const int rn = (warp % WN) * NT * 16;
    const int m0 = int(blockIdx.y) * BM;
    const int n0 = int(blockIdx.x) * 64;
    const int s = int(blockIdx.z);
    const int first = s * 104 / S;
    const int last = (s + 1) * 104 / S;
    x += m0 * 6656;
    w += n0 * 6656;
    muse_df_w4_stage<64,T>(sm + BM * 64, w, first * 64);
    cudaGridDependencySynchronize();
    muse_df_w4_stage<BM,T>(sm, x, first * 64);
    asm volatile("cp.async.commit_group;" ::: "memory");
    muse_df_w4_stage<64,T>(sm + Stage + BM * 64, w, (first + 1) * 64);
    muse_df_w4_stage<BM,T>(sm + Stage, x, (first + 1) * 64);
    asm volatile("cp.async.commit_group;" ::: "memory");

    float d[NT][2][4] = {};
    int read = 0, write = Stage * 2;
    #pragma unroll 1
    for (int t = first; t < last; ++t) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (t + 2 < last) {
            muse_df_w4_stage<64,T>(sm + write + BM * 64, w, (t + 2) * 64);
            muse_df_w4_stage<BM,T>(sm + write, x, (t + 2) * 64);
        }
        // Empty groups in the drain keep the same wait distance.
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int off = read + (lane & 15) * 64 + (((lane >> 4) + 2 * k) ^ (lane & 7)) * 8;
            uint4 a;
            muse_df_ldmatrix_m8n8_x4(a.x, a.y, a.z, a.w, sm + off + rm * 64);
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint4 b;
                muse_df_ldmatrix_m8n8_x4(b.x, b.y, b.z, b.w, sm + off + (BM + rn + j * 16) * 64);
                muse_df_mma_m16n8k16_bf16_f32(d[j][0][0], d[j][0][1], d[j][0][2], d[j][0][3],
                                              a.x, a.y, a.z, a.w, b.x, b.z);
                muse_df_mma_m16n8k16_bf16_f32(d[j][1][0], d[j][1][1], d[j][1][2], d[j][1][3],
                                              a.x, a.y, a.z, a.w, b.y, b.w);
            }
        }
        write = read;
        read = read == 2 * Stage ? 0 : read + Stage;
    }
    cudaTriggerProgrammaticLaunchCompletion();
    const int row = (s * int(gridDim.y) * BM) + m0 + rm + (lane >> 2);
    const int col = n0 + rn + (lane & 3) * 2;
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            auto* dst = partial + row * N + col + j * 16 + p * 8;
            *reinterpret_cast<float2*>(dst) = make_float2(d[j][p][0], d[j][p][1]);
            *reinterpret_cast<float2*>(dst + 8 * N) = make_float2(d[j][p][2], d[j][p][3]);
        }
    }
}

__global__ __launch_bounds__(128) void muse_df_w4_reduce_proj_kernel(
    const float2* __restrict__ partial, __nv_bfloat162* __restrict__ y) {
    constexpr int S = 6;
    const int i = int(blockIdx.x) * 128 + int(threadIdx.x);
    const int stride = int(gridDim.x) * 128;
    cudaGridDependencySynchronize();
    float2 v = partial[i];
    #pragma unroll
    for (int s = 1; s < S; ++s) {
        float2 z = partial[i + s * stride];
        v.x += z.x;
        v.y += z.y;
    }
    cudaTriggerProgrammaticLaunchCompletion();
    y[i] = __floats2bfloat162_rn(v.x, v.y);
}

inline void muse_df_w4_conv_proj(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                 __nv_bfloat16* y, int m, void* workspace, cudaStream_t stream) {
    // FP32 partials use at most 6 * 128 * 1664 * 4 bytes of the 40 MiB workspace.
    muse_df_launch_pdl(dim3(26, m / 64, 6), dim3(256), stream,
                       muse_df_w4_conv_proj_kernel, x, w, static_cast<float*>(workspace));
    muse_df_launch_pdl(dim3(m * 1664 / 256), dim3(128), stream,
                       muse_df_w4_reduce_proj_kernel, static_cast<const float2*>(workspace),
                       reinterpret_cast<__nv_bfloat162*>(y));
}

__device__ __forceinline__ uint32_t muse_df_pack_fp4x8(const float* v, float inv) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__))
    uint32_t word;
    asm("{ .reg .b8 b0,b1,b2,b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0,b1,b2,b3}; }"
        : "=r"(word)
        : "f"(v[0] * inv), "f"(v[1] * inv), "f"(v[2] * inv), "f"(v[3] * inv),
          "f"(v[4] * inv), "f"(v[5] * inv), "f"(v[6] * inv), "f"(v[7] * inv));
    return word;
#else
    // E2M1, saturating nearest-even, preserving negative zero.
    uint32_t word = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = v[i] * inv;
        const float a = fabsf(x);
        const uint32_t mag = (a > .25f) + (a >= .75f) + (a > 1.25f) +
                             (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
        const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
        word |= (isnan(x) ? 7u : (sign | mag)) << (4 * i);
    }
    return word;
#endif
}

template <bool kSwizzled>
__global__ __launch_bounds__(416) void muse_df_grouped_conv_in_to_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ u,
    const __nv_bfloat16* __restrict__ delta_all,
    const __nv_bfloat16* __restrict__ base_all,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    float* __restrict__ out_gscale,
    int block_size) {
    constexpr int groups = kMuseDFlash2ConvGroups;
    static_assert(groups == 416 && kMuseDFlash2Hidden == groups * kNvfp4BlockSize);
    const int t = blockIdx.x;
    const int g = threadIdx.x;
    const int b = t * groups + g;
    const int d = t * kMuseDFlash2ConvProjRows + g;
    const bool prev = t % block_size != 0;

    // Prefetch immutable side-0 weights before acquiring the projection.
    uint4 b0l, b0h, b1l{}, b1h{};
    muse_df_ld_na_en_v8(base_all + 16 * g, b0l, b0h);
    if (prev) muse_df_ld_na_en_v8(base_all + 16 * (groups + g), b1l, b1h);
    cudaGridDependencySynchronize();

    // Keep both dependent loads after ACQBULK. Plain const __restrict__
    // reads can be hoisted above the acquire by ptxas.
    auto delta = [](const __nv_bfloat16* ptr) {
        uint16_t bits;
        asm volatile("ld.global.u16 %0, [%1];" : "=h"(bits) : "l"(ptr) : "memory");
        return __bfloat162float(__ushort_as_bfloat16(bits));
    };
    const float d0 = delta(delta_all + d);
    const float d1 = prev ? delta(delta_all + d + groups) : 0.f;
    uint4 x0l, x0h, x1l{}, x1h{};
    muse_df_ld_na_en_v8(u + 16 * b, x0l, x0h);
    if (prev) muse_df_ld_na_en_v8(u + 16 * (b - groups), x1l, x1h);

    // Match the SM120 kernel's mul -> optional FMA -> BF16 boundary.
    auto pair = [&](uint32_t a, uint32_t c, uint32_t x, uint32_t y) {
        const float2 p = muse_df_u32_to_f2(a), q = muse_df_u32_to_f2(c);
        const float2 r = muse_df_u32_to_f2(x), s = muse_df_u32_to_f2(y);
        float lo = (p.x + d0) * r.x;
        float hi = (p.y + d0) * r.y;
        if (prev) {
            lo = fmaf(q.x + d1, s.x, lo);
            hi = fmaf(q.y + d1, s.y, hi);
        }
        return __bfloat1622float2(__floats2bfloat162_rn(lo, hi));
    };
    const float2 channels[8] = {
        pair(b0l.x, b1l.x, x0l.x, x1l.x), pair(b0l.y, b1l.y, x0l.y, x1l.y),
        pair(b0l.z, b1l.z, x0l.z, x1l.z), pair(b0l.w, b1l.w, x0l.w, x1l.w),
        pair(b0h.x, b1h.x, x0h.x, x1h.x), pair(b0h.y, b1h.y, x0h.y, x1h.y),
        pair(b0h.z, b1h.z, x0h.z, x1h.z), pair(b0h.w, b1h.w, x0h.w, x1h.w)};
    float v[16];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i] = channels[i].x;
        v[2 * i + 1] = channels[i].y;
        amax = fmaxf(amax, fmaxf(fabsf(channels[i].x), fabsf(channels[i].y)));
    }

    // The unsigned bit patterns of nonnegative floats preserve order. REDUX
    // broadcasts the row max within every warp without a second CTA barrier.
    __shared__ uint32_t maxima[13];
    const int lane = g & 31;
    const uint32_t hi = __reduce_max_sync(0xffffffffu, __float_as_uint(amax));
    if (lane == 0) maxima[g >> 5] = hi;
    __syncthreads();
    const uint32_t row_bits = __reduce_max_sync(0xffffffffu, lane < 13 ? maxima[lane] : 0u);
    const float gs = __uint_as_float(row_bits) / kNvfp4GlobalScaleNum;
    const float safe = gs > 1.e-30f ? gs : 1.e-12f / kNvfp4GlobalScaleNum;

    uint16_t sf = 0;
    float inv = 0.f;
    if (amax > 0.f) {
        const float raw = fminf(fmaxf(amax / (kNvfp4MaxVal * safe), kNvfp4MinBlockScale),
                                kNvfp8E4M3MaxVal);
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(sf) : "f"(raw), "f"(0.f));
        uint32_t halfs;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halfs) : "h"(sf));
        float decoded;
        asm("cvt.f32.f16 %0, %1;" : "=f"(decoded) : "h"(static_cast<uint16_t>(halfs)));
        if (decoded > 0.f) inv = 1.f / (decoded * safe);
    }

    const uint64_t bits = muse_df_pack_fp4x8(v, inv) |
                          (uint64_t{muse_df_pack_fp4x8(v + 8, inv)} << 32);
    cudaTriggerProgrammaticLaunchCompletion();
    reinterpret_cast<uint64_t*>(out_fp4)[b] = bits;
    if (g == 0) out_gscale[t] = gs;
    if constexpr (kSwizzled) {
        auto offset = [=](int row) {
            return (row & ~127) * groups + (g >> 2) * 512 + (row & 31) * 16 +
                   ((row >> 5) & 3) * 4 + (g & 3);
        };
        out_sf[offset(t)] = static_cast<uint8_t>(sf);
        // Assign each padding row to exactly one live CTA. At M=64 the
        // padding byte is in the same 16-byte sector as this thread's SF.
        const int m = gridDim.x;
        for (int r = t + m; r < ((m + 127) & ~127); r += m) out_sf[offset(r)] = 0;
    } else {
        out_sf[b] = static_cast<uint8_t>(sf);
    }
}

inline void muse_df_launch_conv_in_to_nvfp4(
    const __nv_bfloat16* h, const __nv_bfloat16* delta, const __nv_bfloat16* base,
    uint8_t* fp4, uint8_t* sf, float* gscale, int m, int block_size, cudaStream_t stream) {
    if (m <= 0) return;
    const auto kernel = m > 32 ? muse_df_grouped_conv_in_to_nvfp4_kernel<true>
                               : muse_df_grouped_conv_in_to_nvfp4_kernel<false>;
    muse_df_launch_pdl(dim3(static_cast<unsigned>(m)), dim3(416u), stream, kernel,
                       h, delta, base, fp4, sf, gscale, block_size);
}

struct alignas(32) MuseDfConvVec {
    uint32_t v[8];
};

__device__ __forceinline__ MuseDfConvVec muse_df_conv_load(const __nv_bfloat16* p) {
    MuseDfConvVec x;
    asm volatile("ld.global.L1::evict_normal.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(x.v[0]), "=r"(x.v[1]), "=r"(x.v[2]), "=r"(x.v[3]),
          "=r"(x.v[4]), "=r"(x.v[5]), "=r"(x.v[6]), "=r"(x.v[7]) : "l"(p));
    return x;
}

__device__ __forceinline__ void muse_df_conv_store(__nv_bfloat16* p, const MuseDfConvVec& x) {
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(p), "r"(x.v[0]), "r"(x.v[1]), "r"(x.v[2]), "r"(x.v[3]),
           "r"(x.v[4]), "r"(x.v[5]), "r"(x.v[6]), "r"(x.v[7]) : "memory");
}

__global__ __launch_bounds__(416) void muse_df_grouped_conv_residual_rmsnorm_w4_kernel(
    const __nv_bfloat16* __restrict__ u,
    const __nv_bfloat16* __restrict__ delta_all,
    const __nv_bfloat16* __restrict__ base_all,
    __nv_bfloat16* __restrict__ residual_io,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_normed,
    int num_tokens, int block_size, bool write_residual, float eps) {
    constexpr int H = kMuseDFlash2Hidden;
    constexpr int G = kMuseDFlash2ConvGroups;
    static_assert(G == 416 && H == 16 * G);
    const int t = blockIdx.x;
    if (t >= num_tokens) {
        cudaTriggerProgrammaticLaunchCompletion();
        return;
    }
    const int g = threadIdx.x;
    const bool prev = t % block_size != 0;
    const int off = t * H + 16 * g;
    const int d = t * kMuseDFlash2ConvProjRows + 2 * G + g;

    const auto b0 = muse_df_conv_load(base_all + 2 * H + 16 * g);
    const auto b1 = prev ? muse_df_conv_load(base_all + 3 * H + 16 * g) : MuseDfConvVec{};
    const auto nw = muse_df_conv_load(next_norm_w + 16 * g);
    cudaGridDependencySynchronize();

    const auto x0 = muse_df_conv_load(u + off);
    const auto x1 = prev ? muse_df_conv_load(u + off - H) : MuseDfConvVec{};
    const auto res = muse_df_conv_load(residual_io + off);
    const float d0 = __bfloat162float(delta_all[d]);
    const float d1 = prev ? __bfloat162float(delta_all[d + G]) : 0.f;

    MuseDfConvVec updated;
    float sq = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 a = muse_df_u32_to_f2(b0.v[i]), x = muse_df_u32_to_f2(x0.v[i]);
        float lo = (a.x + d0) * x.x;
        float hi = (a.y + d0) * x.y;
        if (prev) {
            const float2 b = muse_df_u32_to_f2(b1.v[i]), y = muse_df_u32_to_f2(x1.v[i]);
            lo = fmaf(b.x + d1, y.x, lo);
            hi = fmaf(b.y + d1, y.y, hi);
        }
        const float2 conv = __bfloat1622float2(__floats2bfloat162_rn(lo, hi));
        const float2 r = muse_df_u32_to_f2(res.v[i]);
        updated.v[i] = muse_df_f2_to_u32_bf16(r.x + conv.x, r.y + conv.y);
        const float2 v = muse_df_u32_to_f2(updated.v[i]);
        sq = fmaf(v.x, v.x, sq);
        sq = fmaf(v.y, v.y, sq);
    }
    if (write_residual) muse_df_conv_store(residual_io + off, updated);

    // Keep the order of all 16 FMAs, warp XORs and 13 partial sums unchanged.
    sq = muse_df_warp_sum(sq);
    __shared__ float s[13];
    if ((g & 31) == 0) s[g >> 5] = sq;
    __syncthreads();
    const float total = ((s[0] + s[1]) + (s[2] + s[3])) +
                        ((s[4] + s[5]) + (s[6] + s[7])) +
                        ((s[8] + s[9]) + (s[10] + s[11])) + s[12];
    const float rstd = rsqrtf(total * (1.0f / 6656.0f) + eps);
    cudaTriggerProgrammaticLaunchCompletion();

    MuseDfConvVec result;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 n = muse_df_u32_to_f2(nw.v[i]);
        const float2 v = muse_df_u32_to_f2(updated.v[i]);
        result.v[i] = muse_df_f2_to_u32_bf16(v.x * rstd * n.x, v.y * rstd * n.y);
    }
    // The last layer can write a caller-supplied, only 16B-aligned buffer.
    if ((reinterpret_cast<uintptr_t>(out_normed) & 31u) == 0) {
        muse_df_conv_store(out_normed + off, result);
    } else {
        auto* dst = reinterpret_cast<uint4*>(out_normed + off);
        dst[0] = make_uint4(result.v[0], result.v[1], result.v[2], result.v[3]);
        dst[1] = make_uint4(result.v[4], result.v[5], result.v[6], result.v[7]);
    }
}

} // namespace muse_df_detail

// Expose PDL launch helper directly in q4::engine for ergonomic host calls.
using muse_df_detail::muse_df_launch_pdl;

} // namespace q4::engine
