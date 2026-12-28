#pragma once

// =============================================================================
// Internal shared SM120 BF16 GEMM/GEMV/LM-Head device primitives and cross-file
// host dispatch declarations for the split BF16 GEMM source files:
//   - gemm_bf16.cu          (BF16 GEMV/AR-verify kernels, cuBLASLt plan cache,
//                            public gemm_bf16* & launch_gemv_bf16_splitk)
//   - gemm_bf16_tc.cu       (Small-M SM120 BF16 Tensor Core & Cluster kernels)
//   - gemm_lmhead_fused.cu  (Fused BF16 LM Head greedy argmax & exact Top-K)
//
// All device helpers here are `__device__ __forceinline__` so CUDA separable
// compilation (`-rdc=true`) is NOT required.
// =============================================================================

#include "engine/ops/gemm.hpp"
#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace q4::engine::gemm_detail {

__device__ __forceinline__ float warp_reduce_sum_gemv(float v) {
    return warp_reduce_sum_f32(v);
}

__device__ __forceinline__ float halfwarp_reduce_sum_gemv(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Coherent L1/L2 global reads (avoid non-coherent read-only texture cache and strong-sync memory ops).
__device__ __forceinline__ int32_t ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm("ld.global.L1::evict_normal.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_ca_f32(const float* ptr) {
    float v;
    asm("ld.global.L1::evict_normal.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_uint4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Cache-streaming 128-bit load for large read-once weight matrices (avoids thrashing L2).
__device__ __forceinline__ uint4 ld_cs_uint4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

// Blackwell SM120 256-bit (32-byte = 16 BF16) streaming load for read-once weight matrices
// (requires 32-byte aligned address). Bypasses L1 and evicts first in L2 so streaming W
// never evicts hot activations X.
__device__ __forceinline__ void ld_na_ef_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Blackwell SM120 256-bit streaming load with L2::128B prefetch hint
// (LDG.E.NA.EFL2.LTC128B.256) for long sequential weight streams (e.g. 248320x2048 LM Head).
__device__ __forceinline__ void ld_na_ef_128b_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Blackwell SM120 256-bit load for CTA-shared weights (L1::evict_normal so cooperating M-warps
// hit in L1, paired with L2::evict_first).
__device__ __forceinline__ void ld_en_efl2_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_normal.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Blackwell SM120 256-bit load for CTA-shared weights with L2::128B prefetch (used by wide LM Head).
__device__ __forceinline__ void ld_en_efl2_128b_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_normal.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Blackwell SM120 256-bit load for small W reused across grid_m > 1 M-CTAs in L2
// (L1::evict_first + L2::evict_normal).
__device__ __forceinline__ void ld_ef_enl2_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_normal.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Coherent L1/L2 256-bit global load for reused activation rows X[m, K] (requires 32B alignment,
// without strong-sync memory ops or read-only texture cache).
__device__ __forceinline__ void ld_ca_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_normal.v8.u32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Reuse canonical SM120 L1::evict_last 256-bit load from sm120_primitives.cuh.
using ::q4::engine::ld_el_v8;

// Zero-shuffle 64-K step (4x mma.sync.m16n8k16) from matching 256-bit X and W loads.
// Because dot products are permutation-invariant across K, pairing lane (g, t)'s contiguous
// 16-BF16 chunk [k_base + t*16 .. +15] directly across both A (X) and B (W) avoids all
// matrix-B shuffles and shared-memory staging while keeping 100% coalesced 128B cache-line loads.
__device__ __forceinline__ void mma4_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 wa, uint4 wb) {
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, wa.x, wa.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, wa.z, wa.w);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, wb.x, wb.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, wb.z, wb.w);
}

// Zero-shuffle 64-K step specialized for M <= 8 (rows 8..15 zeroed in A -> eliminates x1 registers).
__device__ __forceinline__ void mma4_m8_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b,
    uint4 wa, uint4 wb) {
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, 0u, x0a.y, 0u, wa.x, wa.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, 0u, x0a.w, 0u, wa.z, wa.w);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, 0u, x0b.y, 0u, wb.x, wb.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, 0u, x0b.w, 0u, wb.z, wb.w);
}

__device__ __forceinline__ float dot_u4_bf16_fp32(uint4 wv, uint4 xv, float acc) {
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(wp[i]);
        const float2 xf = __bfloat1622float2(xp[i]);
        acc = fmaf(xf.x, wf.x, acc);
        acc = fmaf(xf.y, wf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ void dot_u4_bf16_fp32_dual(
    uint4 wv, uint4 xv, float& acc0, float& acc1) {
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(wp[i]);
        const float2 xf = __bfloat1622float2(xp[i]);
        acc0 = fmaf(xf.x, wf.x, acc0);
        acc1 = fmaf(xf.y, wf.y, acc1);
    }
}

// Strict FP32 accumulation of 2 weight rows (wa, wb) against all kMTile activation rows,
// loading and unpacking each x[m, kv] ONCE across both weight rows.
template <int kMTile>
__device__ __forceinline__ void accum_u4_2rows_fp32(
    uint4 wa,
    uint4 wb,
    const uint4* __restrict__ x_base,
    int64_t k_vec,
    int kv,
    float (&acc0)[kMTile],
    float (&acc1)[kMTile]) {
    const __nv_bfloat162* wpa = reinterpret_cast<const __nv_bfloat162*>(&wa);
    const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wb);
    const float2 wa0 = __bfloat1622float2(wpa[0]);
    const float2 wa1 = __bfloat1622float2(wpa[1]);
    const float2 wa2 = __bfloat1622float2(wpa[2]);
    const float2 wa3 = __bfloat1622float2(wpa[3]);
    const float2 wb0 = __bfloat1622float2(wpb[0]);
    const float2 wb1 = __bfloat1622float2(wpb[1]);
    const float2 wb2 = __bfloat1622float2(wpb[2]);
    const float2 wb3 = __bfloat1622float2(wpb[3]);
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const uint4 xv = ld_ca_uint4(x_base + static_cast<int64_t>(m) * k_vec + kv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]);
        const float2 x3 = __bfloat1622float2(xp[3]);
        float a0 = acc0[m];
        float a1 = acc1[m];
        a0 = fmaf(x0.x, wa0.x, a0); a1 = fmaf(x0.x, wb0.x, a1);
        a0 = fmaf(x0.y, wa0.y, a0); a1 = fmaf(x0.y, wb0.y, a1);
        a0 = fmaf(x1.x, wa1.x, a0); a1 = fmaf(x1.x, wb1.x, a1);
        a0 = fmaf(x1.y, wa1.y, a0); a1 = fmaf(x1.y, wb1.y, a1);
        a0 = fmaf(x2.x, wa2.x, a0); a1 = fmaf(x2.x, wb2.x, a1);
        a0 = fmaf(x2.y, wa2.y, a0); a1 = fmaf(x2.y, wb2.y, a1);
        a0 = fmaf(x3.x, wa3.x, a0); a1 = fmaf(x3.x, wb3.x, a1);
        a0 = fmaf(x3.y, wa3.y, a0); a1 = fmaf(x3.y, wb3.y, a1);
        acc0[m] = a0;
        acc1[m] = a1;
    }
}

template <int kMTile>
__device__ __forceinline__ void accum_u4_smem_2rows_fp32(
    uint4 wa,
    uint4 wb,
    const uint4 (&s_x)[kMTile][256],
    int kv,
    float (&acc0)[kMTile],
    float (&acc1)[kMTile]) {
    const __nv_bfloat162* wpa = reinterpret_cast<const __nv_bfloat162*>(&wa);
    const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wb);
    const float2 wa0 = __bfloat1622float2(wpa[0]);
    const float2 wa1 = __bfloat1622float2(wpa[1]);
    const float2 wa2 = __bfloat1622float2(wpa[2]);
    const float2 wa3 = __bfloat1622float2(wpa[3]);
    const float2 wb0 = __bfloat1622float2(wpb[0]);
    const float2 wb1 = __bfloat1622float2(wpb[1]);
    const float2 wb2 = __bfloat1622float2(wpb[2]);
    const float2 wb3 = __bfloat1622float2(wpb[3]);
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const uint4 xv = s_x[m][kv];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]);
        const float2 x3 = __bfloat1622float2(xp[3]);
        float a0 = acc0[m];
        float a1 = acc1[m];
        a0 = fmaf(x0.x, wa0.x, a0); a1 = fmaf(x0.x, wb0.x, a1);
        a0 = fmaf(x0.y, wa0.y, a0); a1 = fmaf(x0.y, wb0.y, a1);
        a0 = fmaf(x1.x, wa1.x, a0); a1 = fmaf(x1.x, wb1.x, a1);
        a0 = fmaf(x1.y, wa1.y, a0); a1 = fmaf(x1.y, wb1.y, a1);
        a0 = fmaf(x2.x, wa2.x, a0); a1 = fmaf(x2.x, wb2.x, a1);
        a0 = fmaf(x2.y, wa2.y, a0); a1 = fmaf(x2.y, wb2.y, a1);
        a0 = fmaf(x3.x, wa3.x, a0); a1 = fmaf(x3.x, wb3.x, a1);
        a0 = fmaf(x3.y, wa3.y, a0); a1 = fmaf(x3.y, wb3.y, a1);
        acc0[m] = a0;
        acc1[m] = a1;
    }
}

__device__ __forceinline__ bool better_tok(float a_val, int32_t a_id,
                                           float b_val, int32_t b_id) {
    return (a_val > b_val) || (a_val == b_val && a_id < b_id);
}

__device__ __forceinline__ void warp_reduce_argmax_gemv(float& val, int32_t& id) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_val = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t o_id = __shfl_xor_sync(0xFFFFFFFFu, id, offset);
        if (better_tok(o_val, o_id, val, id)) {
            val = o_val;
            id = o_id;
        }
    }
}


inline bool ptr_aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool ptr_aligned32(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
}

template <typename KernelFn>
inline void launch_tc_pdl_ex(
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
    launch_pdl_kernel_ex(
        kernel, grid, dim3(static_cast<unsigned int>(block_x)), stream,
        x, w, y, m, n, k);
}

// Cross-file host dispatchers implemented in gemm_bf16_tc.cu.
void dispatch_smallm_tc(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    const GemvPlan& plan,
    cudaStream_t stream,
    int num_sms = 0);

void dispatch_smallm_tc_pdl(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    const GemvPlan& plan,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms = 0);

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
    bool pdl_trigger);

} // namespace q4::engine::gemm_detail
