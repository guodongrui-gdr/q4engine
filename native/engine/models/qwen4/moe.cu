// SM120 on-device MoE pipeline for Qwen4-35B-A3B-FP8 (TP=1).
//
// Accuracy contracts (PLAN.md):
// - Routed experts stay native FP8 E4M3 with original FP32 128x128 block scale_inv.
//   ZERO E8M0 requantization.
// - Router, shared expert, and output boundaries stay BF16 with FP32 accumulation.
// - Zero host syncs and zero cudaMalloc inside execution paths (CUDA-Graph safe).
//
// SM120 performance design (188 SMs, 1792 GB/s GDDR7):
// - Native SM120 256-bit streaming loads (`ld.global.nc.L1::evict_first.L2::evict_first.L2::128B.v8.u32`)
//   + in-register quad transpose for FP8 E4M3 weights feeding `mma.sync.aligned.m16n8k32`.
// - Decode (M == 1): direct Top-8 512-thread gate/up-split + SiLU-mul + 128-block FP8
//   requant and 256-bit vector load down + deterministic Top-8 FP32->BF16 reduction (zero atomics).
// - Deduplicated small-M & Prefill (M >= 2): single-CTA fused parallel-scan bucketing
//   (M <= 32) + 512-thread tile8 (M=2..6) / tile16 (M=7..255) / tile32 / tile64 grouped
//   GEMM + vectorized inverse-map FP32->BF16 unpermute-reduce.
// - Optional dual-stream fork/join overlapping BF16 shared expert with routed FP8.
#include "engine/models/qwen4/moe.hpp"

#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdlib>
#include <math_constants.h>
#include <mutex>

namespace q4::engine {
namespace {

namespace cg = cooperative_groups;
using Word = unsigned int;

// ============================================================================
// Device primitives
// ============================================================================

__device__ __forceinline__ float warp_reduce_max(float v) {
    return warp_reduce_max_f32(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// 128-bit streaming global load (cache-streaming hint for one-shot expert weights).
__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* __restrict__ ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// 256-bit streaming global load (native SM120 256-bit load: 4-lane quad reads a full
// 128-byte L2 cache line = one complete FP8 K-group in a single instruction).
struct alignas(32) u32x8 {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ u32x8 ld_global_cs_v8(const void* __restrict__ ptr) {
    u32x8 v;
    // SM120 L1::evict_first.L2::evict_first.L2::128B keeps FP8 expert weights shared in L1
    // across M-split warp halves while prefetching 128B GDDR7 sectors and protecting L2 activations.
    asm volatile("ld.global.nc.L1::evict_first.L2::evict_first.L2::128B.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
}

// 256-bit immutable weight load evicting L1 while preserving 128 MB L2 reuse across
// sibling prefill tiles of the same expert (tile64 grouped GEMMs).
__device__ __forceinline__ u32x8 ld_global_nc_l1ef_v8(const void* __restrict__ ptr) {
    u32x8 v;
    asm volatile("ld.global.nc.L1::evict_first.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
}

// 256-bit L1+L2 cached read-only global load (for small reused immutable weights).
__device__ __forceinline__ u32x8 ld_global_nc_v8(const void* __restrict__ ptr) {
    u32x8 v;
    asm volatile("ld.global.nc.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
}

// Coherent 256-bit streaming global load for mutable workspace buffers (no read-only cache / __ldg).
__device__ __forceinline__ u32x8 ld_global_cs_coh_v8(const void* __restrict__ ptr) {
    u32x8 v;
    asm volatile("ld.global.cs.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
}

// Coherent 256-bit streaming global load evicting both L1 and L2 (L1+L2 evict-first 256-bit load;
// no read-only cache / __ldg). Prevents DRAM misses on one-shot reads of large mutable
// buffers (e.g. down_sorted) from evicting still-unread L2-resident rows.
__device__ __forceinline__ u32x8 ld_global_ef_l2ef_v8(const void* __restrict__ ptr) {
    u32x8 v;
    asm volatile("ld.global.L1::evict_first.L2::evict_first.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
}

// Coherent 256-bit cached global load for mutable activation buffers (no read-only cache / __ldg).
__device__ __forceinline__ u32x8 ld_global_ca_v8(const void* __restrict__ ptr) {
    u32x8 v;
    asm volatile("ld.global.ca.v8.u32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
                   "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(ptr));
    return v;
}

// SM120 256-bit streaming load bypassing L1 allocation, evicting L2 first, with 128B L2
// sector prefetch (for read-once BF16 dense & FP8 routed weight matrices: router, shared_*, w13, w2).
__device__ __forceinline__ void ld_na_ef_v8(const void* __restrict__ ptr, uint4& a, uint4& b) {
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr));
}

__device__ __forceinline__ u32x8 ld_na_ef_v8_struct(const void* __restrict__ ptr) {
    u32x8 v;
    ld_na_ef_v8(ptr, v.lo, v.hi);
    return v;
}

// SM120 256-bit load bypassing L1 allocation while RETAINING L2 (L1::no_allocate.L2::evict_normal.L2::128B)
// for weights shared across concurrent sibling CTAs in M=2..8 decode (e.g., w2 in decode_down_reduce).
__device__ __forceinline__ void ld_na_en_v8(const void* __restrict__ ptr, uint4& a, uint4& b) {
    asm volatile("ld.global.L1::no_allocate.L2::evict_normal.L2::128B.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr));
}

// Coherent L1/L2 256-bit global load into two uint4 registers (for mutable BF16 activations).
__device__ __forceinline__ void ld_ca_v8_pair(const void* __restrict__ ptr, uint4& a, uint4& b) {
    asm volatile("ld.global.ca.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr));
}

// Coherent L1::evict_last 256-bit load (non-strong, pins hot small-M activations in L1).
__device__ __forceinline__ void ld_el_v8_pair(const void* __restrict__ ptr, uint4& a, uint4& b) {
    asm volatile("ld.global.L1::evict_last.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr)
                 : "memory");
}

// Coherent L1::evict_normal 256-bit load (non-strong, memory-clobbered to stay post-ACQBULK).
__device__ __forceinline__ void ld_en_v8_pair(const void* __restrict__ ptr, uint4& a, uint4& b) {
    asm volatile("ld.global.L1::evict_normal.v8.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
                   "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(ptr)
                 : "memory");
}

// PTX SM90+/SM120 cluster-scope split-phase barriers (zero MEMBAR.ALL.GPU / zero CCTL.IVALL).
__device__ __forceinline__ void cluster_arrive_relaxed() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void cluster_wait_relaxed() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void cluster_arrive_release() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void cluster_wait_acquire() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

// Zero-shuffle 64-K step (4x BF16 Tensor Core MMA) from matching 256-bit X and W loads.
__device__ __forceinline__ void mma4_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 wa, uint4 wb) {
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, wa.x, wa.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, wa.z, wa.w);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, wb.x, wb.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, wb.z, wb.w);
}

__device__ __forceinline__ float dot_u4_bf16_fp32(uint4 wv, uint4 xv, float acc) {
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 wf = __bfloat1622float2(wp[i]);
        const float2 xf = __bfloat1622float2(xp[i]);
        acc = __fmaf_rn(xf.x, wf.x, acc);
        acc = __fmaf_rn(xf.y, wf.y, acc);
    }
    return acc;
}

// 256-bit global store (native SM120 256-bit store = 16 BF16 per instruction).
__device__ __forceinline__ void st_global_v8(void* __restrict__ ptr, const u32x8& v) {
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(v.lo.x), "r"(v.lo.y), "r"(v.lo.z), "r"(v.lo.w),
                    "r"(v.hi.x), "r"(v.hi.y), "r"(v.hi.z), "r"(v.hi.w)
                 : "memory");
}

// SM120 hardware warp-wide unsigned 32-bit maximum (1 instruction vs 10 SHFL + 15 cmp/sel).
__device__ __forceinline__ uint32_t warp_redux_max_u32(uint32_t v) {
    uint32_t out;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(v));
    return out;
}

// 128-bit read-only cached global load (for reused immutable data).
__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* __restrict__ ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Coherent L1+L2 loads for mutable activation/metadata buffers (no read-only cache / __ldg).
__device__ __forceinline__ int32_t ld_global_ca_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_global_ca_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 ld_global_ca_bf16(const __nv_bfloat16* ptr) {
    uint16_t v;
    asm volatile("ld.global.ca.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return *reinterpret_cast<const __nv_bfloat16*>(&v);
}

__device__ __forceinline__ uint2 ld_global_ca_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// 4-lane butterfly transpose of 4x4 uint32_t words loaded via 128-bit uint4.
// Before: quad lane q holds words [quad+0, quad+1, quad+2, quad+3] (16 contiguous bytes).
// After:  quad lane q holds words [q+0, q+4, q+8, q+12] (exact m16n8k32 A layout
//         for two consecutive k=32 MMA steps: s_even -> (x,y), s_odd -> (z,w)).
__device__ __forceinline__ uint4 quad_transpose_u4(uint4 v, int tid) {
    const bool odd = (tid & 1) != 0;
    const bool hi = (tid & 2) != 0;
    Word a, b;

    // Step 1: xor 1 butterfly.
    a = odd ? v.x : v.y;
    b = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
    if (odd) v.x = b; else v.y = b;

    a = odd ? v.z : v.w;
    b = __shfl_xor_sync(0xFFFFFFFFu, a, 1);
    if (odd) v.z = b; else v.w = b;

    // Step 2: xor 2 butterfly.
    a = hi ? v.x : v.z;
    b = __shfl_xor_sync(0xFFFFFFFFu, a, 2);
    if (hi) v.x = b; else v.z = b;

    a = hi ? v.y : v.w;
    b = __shfl_xor_sync(0xFFFFFFFFu, a, 2);
    if (hi) v.y = b; else v.w = b;

    return v;
}

// Asynchronous 16B global->shared copy bypassing L1 (coherent at L2, no read-only cache / __ldg).
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, int src_size) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

// SM120 dependent-kernel early launch helpers (`pdl_trigger_launch`, `pdl_wait_primary`, `launch_pdl_kernel_ex`)
// are provided by "engine/ops/sm120_primitives.cuh".

// Fast IEEE-friendly reciprocal for denominators guaranteed >= 1.0f or strictly positive
// prior to saturating E4M3FN encoding (avoids 72 slow FCHK+CALL __fdiv_rn subroutines).
__device__ __forceinline__ float fast_rcp_f32(float x) {
    float y;
    asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float silu_f32_tile64(float x) {
    // 1.0f + expf(-x) >= 1.0f for all finite x; fast_rcp avoids software __fdiv_rn CALL.
    return __fmul_rn(x, fast_rcp_f32(__fadd_rn(1.0f, expf(-x))));
}

// Pack 4 FP32 values into little-endian E4M3FNx4 using SM120 saturating RNE PTX.
__device__ __forceinline__ uint32_t f32x4_to_e4m3fn_x4(float v0, float v1, float v2, float v3) {
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo16) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi16) : "f"(v3), "f"(v2));
    return static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);
}

__device__ __forceinline__ void mma_e4m3_m16n8k32_reg(
    Word a0, Word a1, Word a2, Word a3,
    Word b0, Word b1,
    float& d0, float& d1, float& d2, float& d3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Zero-shuffle 128-element K-group FP8 MMA (4x mma.sync.aligned.m16n8k32) directly from
// 256-bit weight loads (w0, w1) and XOR-swizzled SMEM s_x[col][su4*4] (kH in {1, 2}).
// Each h-tile uses two bank-conflict-free LDS.128 loads.
template <int kH>
__device__ __forceinline__ void run_kgroup_mma_v8_noshuf(
    const Word (&sx_kg)[kH * 8][32],
    const u32x8& w0,
    const u32x8& w1,
    int group_id,
    int tid,
    float (&d)[kH][4]) {
    const int su4_lo = (tid * 2 + 0) ^ group_id;
    const int su4_hi = (tid * 2 + 1) ^ group_id;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        const uint4 bx_lo = *reinterpret_cast<const uint4*>(&sx_kg[h * 8 + group_id][su4_lo * 4]);
        const uint4 bx_hi = *reinterpret_cast<const uint4*>(&sx_kg[h * 8 + group_id][su4_hi * 4]);
        mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, bx_lo.x, bx_hi.x,
                              d[h][0], d[h][1], d[h][2], d[h][3]);
        mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, bx_lo.y, bx_hi.y,
                              d[h][0], d[h][1], d[h][2], d[h][3]);
        mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, bx_lo.z, bx_hi.z,
                              d[h][0], d[h][1], d[h][2], d[h][3]);
        mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, bx_lo.w, bx_hi.w,
                              d[h][0], d[h][1], d[h][2], d[h][3]);
    }
}

__device__ __forceinline__ void run_kgroup_mma_v8_noshuf_c1(
    const uint4* s_x_u4,
    int ig,
    const u32x8& w0,
    const u32x8& w1,
    int tid,
    float& d0, float& d1, float& d2, float& d3) {
    const uint4 bx_lo = s_x_u4[ig * 8 + tid * 2 + 0];
    const uint4 bx_hi = s_x_u4[ig * 8 + tid * 2 + 1];
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, bx_lo.x, bx_hi.x, d0, d1, d2, d3);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, bx_lo.y, bx_hi.y, d0, d1, d2, d3);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, bx_lo.z, bx_hi.z, d0, d1, d2, d3);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, bx_lo.w, bx_hi.w, d0, d1, d2, d3);
}

// Bank-conflict-free SM120 ldmatrix.x4 (`ldmatrix_x4_b16` from sm120_primitives.cuh)
// for XOR-swizzled 128B-aligned s_x[64][32].
// Loads (b0, b1) for two consecutive 8-token MMA B tiles (16 tokens) in 1 LDSM instruction.
__device__ __forceinline__ uint32_t ldmatrix_sx_lane_off_s0(int lane) {
    const int mat = lane >> 3;   // 0..3: (h_pair_bit << 1) | u4_lo_bit
    const int row8 = lane & 7;   // 0..7
    const int col = ((mat >> 1) << 3) + row8;
    const int su4 = (mat & 1) ^ row8;
    return uint32_t(col * 128 + su4 * 16);
}

// Run 4 h-tiles (32 tokens) across all 4 k=32 steps with double-buffered ldmatrix.x4
// (hides every ldmatrix.x4 latency behind 2 QGMMA instructions across all 4 k-steps!).
__device__ __forceinline__ void run_kgroup_mma_v8_ldsm4_dbl(
    uint32_t sx_base_lane_s0,
    const u32x8& w0,
    const u32x8& w1,
    uint32_t half_byte_off,
    float (&d)[4][4]) {
    const uint32_t base = sx_base_lane_s0 + half_byte_off;
    Word b0, b1, b2, b3, n0, n1, n2, n3;
    ldmatrix_x4_b16(b0, b1, b2, b3, base);
    ldmatrix_x4_b16(n0, n1, n2, n3, base + 2048u);

    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(b0, b1, b2, b3, base ^ 32u);
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, n0, n1, d[2][0], d[2][1], d[2][2], d[2][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, n2, n3, d[3][0], d[3][1], d[3][2], d[3][3]);
    ldmatrix_x4_b16(n0, n1, n2, n3, (base ^ 32u) + 2048u);

    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(b0, b1, b2, b3, base ^ 64u);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, n0, n1, d[2][0], d[2][1], d[2][2], d[2][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, n2, n3, d[3][0], d[3][1], d[3][2], d[3][3]);
    ldmatrix_x4_b16(n0, n1, n2, n3, (base ^ 64u) + 2048u);

    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(b0, b1, b2, b3, base ^ 96u);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, n0, n1, d[2][0], d[2][1], d[2][2], d[2][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, n2, n3, d[3][0], d[3][1], d[3][2], d[3][3]);
    ldmatrix_x4_b16(n0, n1, n2, n3, (base ^ 96u) + 2048u);

    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, n0, n1, d[2][0], d[2][1], d[2][2], d[2][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, n2, n3, d[3][0], d[3][1], d[3][2], d[3][3]);
}

// Run 2 h-tiles (16 tokens) across all 4 k=32 steps with lean 4-reg ldmatrix.x4
// (saves 4 regs vs double-buffered ldsm2_dbl -> fits 2 CTAs/SM in tile32_gate_up
// and 4 CTAs/SM in tile32_down at REG<=64, STACK:0, LOCAL:0!).
__device__ __forceinline__ void run_kgroup_mma_v8_ldsm2_lean(
    uint32_t sx_base_lane_s0,
    const u32x8& w0,
    const u32x8& w1,
    uint32_t hh_byte_off,
    float (&d)[2][4]) {
    const uint32_t base = sx_base_lane_s0 + hh_byte_off;
    Word b0, b1, b2, b3;
    ldmatrix_x4_b16(b0, b1, b2, b3, base);
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(b0, b1, b2, b3, base ^ 32u);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(b0, b1, b2, b3, base ^ 64u);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(b0, b1, b2, b3, base ^ 96u);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
}

// Run 2 h-tiles (16 tokens) across all 4 k=32 steps with double-buffered ldmatrix.x4
// (only 8 accumulator regs d[2][4] -> fits 3 CTAs/SM at REG<=80 in down_tile64!).
__device__ __forceinline__ void run_kgroup_mma_v8_ldsm2_dbl(
    uint32_t sx_base_lane_s0,
    const u32x8& w0,
    const u32x8& w1,
    uint32_t hh_byte_off,
    float (&d)[2][4]) {
    const uint32_t base = sx_base_lane_s0 + hh_byte_off;
    Word b0, b1, b2, b3, n0, n1, n2, n3;
    ldmatrix_x4_b16(b0, b1, b2, b3, base);
    ldmatrix_x4_b16(n0, n1, n2, n3, base ^ 32u);
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(b0, b1, b2, b3, base ^ 64u);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, n0, n1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y, n2, n3, d[1][0], d[1][1], d[1][2], d[1][3]);
    ldmatrix_x4_b16(n0, n1, n2, n3, base ^ 96u);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, b0, b1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z, b2, b3, d[1][0], d[1][1], d[1][2], d[1][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, n0, n1, d[0][0], d[0][1], d[0][2], d[0][3]);
    mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w, n2, n3, d[1][0], d[1][1], d[1][2], d[1][3]);
}

// ============================================================================
// 1. Router Top-8 Softmax + Renormalize Kernel
//    [M, 256] BF16 -> top_ids [M, 8] int32, top_weights [M, 8] FP32
//    Optional margins [M] FP32 (score[7] - score[8]).
//    Exact stable tie-break: higher score wins; equal score -> lower expert ID.
//    SM120 optimization: packs order-preserving BF16 ord16 + (255 - id) into u32
//    for single-instruction hardware `redux.sync.max.u32` + warp-parallel 8-lane
//    softmax + coalesced 32B stores (REG<=30, STACK:0, no read-only cache on mutable buffers).
// ============================================================================

template <bool kWriteMargins>
__global__ __launch_bounds__(128) void moe_router_topk_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int m,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    float* __restrict__ margins) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    constexpr int K = MoeConfig::kTopK;        // 8
    constexpr int kElemsPerLane = E / 32;      // 8

    const int warp_in_block = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp_in_block;
    if (row >= m) return;

    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* row_logits = logits + size_t(row) * E;
    const int e_base = lane * kElemsPerLane;

    const uint4 raw = ld_global_ca_u4(reinterpret_cast<const uint4*>(row_logits + e_base));
    const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&raw);

    uint32_t keys[kElemsPerLane];
    #pragma unroll
    for (int j = 0; j < kElemsPerLane; ++j) {
        uint32_t b = uint32_t(h16[j]);
        if (b == 0x8000u) b = 0u;  // normalize -0.0 to +0.0 for exact tie-break
        const uint32_t ord16 = (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
        keys[j] = (ord16 << 8) | uint32_t(255 - (e_base + j));
    }

    uint32_t my_chosen_key = 0u;
    uint32_t max_key = 0u;
    uint32_t eighth_key = 0u;
    uint32_t ninth_key = 0u;

    constexpr int n_pick = kWriteMargins ? (K + 1) : K;
    #pragma unroll
    for (int r = 0; r < n_pick; ++r) {
        const uint32_t m0 = max(keys[0], keys[1]);
        const uint32_t m1 = max(keys[2], keys[3]);
        const uint32_t m2 = max(keys[4], keys[5]);
        const uint32_t m3 = max(keys[6], keys[7]);
        const uint32_t local_max = max(max(m0, m1), max(m2, m3));
        const uint32_t best = warp_redux_max_u32(local_max);

        #pragma unroll
        for (int j = 0; j < kElemsPerLane; ++j) {
            if (keys[j] == best) keys[j] = 0u;
        }
        if (r == 0) max_key = best;
        if (r < K) {
            if (lane == r) my_chosen_key = best;
            if constexpr (kWriteMargins) {
                if (r == K - 1) eighth_key = best;
            }
        } else {
            ninth_key = best;
        }
    }

    auto key_to_f32 = [](uint32_t key) -> float {
        const uint32_t ord16 = key >> 8;
        const uint32_t b = (ord16 & 0x8000u) ? (ord16 & 0x7FFFu) : (~ord16 & 0xFFFFu);
        return __uint_as_float(b << 16);
    };

    if (lane < K) {
        const float max_v = key_to_f32(max_key);
        const float my_v = key_to_f32(my_chosen_key);
        const float my_exp = expf(my_v - max_v);
        float sum = my_exp;
        sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 4));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 2));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 1));
        const float inv_sum = fast_rcp_f32(sum);
        const size_t base = size_t(row) * K + lane;
        top_ids[base] = 255 - int32_t(my_chosen_key & 0xFFu);
        top_weights[base] = __fmul_rn(my_exp, inv_sum);
        if constexpr (kWriteMargins) {
            if (lane == 0) {
                margins[row] = key_to_f32(eighth_key) - key_to_f32(ninth_key);
            }
        }
    }
}

// ============================================================================
// 2. Dynamic 128-element per-block FP8 E4M3 Activation Quantization Kernel
//    Matches fused mode in q4engine/reference/moe.py:
//      scale = max(max_abs, 1e-10) / 448, q = sat_rne_e4m3(x * rcp(scale)).
//    SM120 fast path (32B-aligned): 8 lanes/block (4 blocks/warp) with coherent
//    256-bit loads (1024B/warp) + packed BF16 __habs2/__hmax2 + 3-step
//    sub-warp shuffle + fast_rcp_f32 (0 CALL/FCHK) + 128-bit stores (512B/warp).
//    16B-aligned v4 fallback (16 lanes/block, 128-bit load + 64-bit store) and unaligned
//    u2 fallback preserve full generality.
// ============================================================================

__global__ __launch_bounds__(128) void moe_quant_fp8_128_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int total_groups,
    uint8_t* __restrict__ q,
    float* __restrict__ scales) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int global_group = tid >> 3;  // 8 lanes per 128-element block
    if (global_group >= total_groups) return;

    const u32x8 xv = ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(x) + tid);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);

    const __nv_bfloat162 m0 = __hmax2(__habs2(xp[0]), __habs2(xp[1]));
    const __nv_bfloat162 m1 = __hmax2(__habs2(xp[2]), __habs2(xp[3]));
    const __nv_bfloat162 m2 = __hmax2(__habs2(xp[4]), __habs2(xp[5]));
    const __nv_bfloat162 m3 = __hmax2(__habs2(xp[6]), __habs2(xp[7]));
    const float2 mf = __bfloat1622float2(__hmax2(__hmax2(m0, m1), __hmax2(m2, m3)));
    const uint32_t mask = 0xFFu << (tid & 24);
    float amax = fmaxf(mf.x, mf.y);
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

    constexpr float kInvE4M3Max = 1.0f / MoeConfig::kE4M3Max;
    const float scale = __fmul_rn(fmaxf(amax, MoeConfig::kQuantFloorInput), kInvE4M3Max);
    const float inv_scale = fast_rcp_f32(scale);

    if ((tid & 7) == 0) {
        scales[global_group] = scale;
    }

    auto pack4 = [&](int p0, int p1) -> uint32_t {
        const float2 a = __bfloat1622float2(xp[p0]);
        const float2 b = __bfloat1622float2(xp[p1]);
        return f32x4_to_e4m3fn_x4(
            __fmul_rn(a.x, inv_scale), __fmul_rn(a.y, inv_scale),
            __fmul_rn(b.x, inv_scale), __fmul_rn(b.y, inv_scale));
    };
    reinterpret_cast<uint4*>(q)[tid] =
        make_uint4(pack4(0, 1), pack4(2, 3), pack4(4, 5), pack4(6, 7));
}

__global__ __launch_bounds__(128) void moe_quant_fp8_128_v4_kernel(
    const __nv_bfloat16* __restrict__ x,
    int total_groups,
    uint8_t* __restrict__ q,
    float* __restrict__ scales) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int global_group = tid >> 4;  // 16 lanes per 128-element block (8 BF16/lane)
    if (global_group >= total_groups) return;

    const uint4 xv = ld_global_ca_u4(reinterpret_cast<const uint4*>(x) + tid);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);

    const __nv_bfloat162 m0 = __hmax2(__habs2(xp[0]), __habs2(xp[1]));
    const __nv_bfloat162 m1 = __hmax2(__habs2(xp[2]), __habs2(xp[3]));
    const float2 mf = __bfloat1622float2(__hmax2(m0, m1));
    const uint32_t mask = 0xFFFFu << (tid & 16);
    float amax = fmaxf(mf.x, mf.y);
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

    constexpr float kInvE4M3Max = 1.0f / MoeConfig::kE4M3Max;
    const float scale = __fmul_rn(fmaxf(amax, MoeConfig::kQuantFloorInput), kInvE4M3Max);
    const float inv_scale = fast_rcp_f32(scale);

    if ((tid & 15) == 0) {
        scales[global_group] = scale;
    }

    const float2 a0 = __bfloat1622float2(xp[0]);
    const float2 a1 = __bfloat1622float2(xp[1]);
    const float2 a2 = __bfloat1622float2(xp[2]);
    const float2 a3 = __bfloat1622float2(xp[3]);
    uint2 out_q;
    out_q.x = f32x4_to_e4m3fn_x4(
        __fmul_rn(a0.x, inv_scale), __fmul_rn(a0.y, inv_scale),
        __fmul_rn(a1.x, inv_scale), __fmul_rn(a1.y, inv_scale));
    out_q.y = f32x4_to_e4m3fn_x4(
        __fmul_rn(a2.x, inv_scale), __fmul_rn(a2.y, inv_scale),
        __fmul_rn(a3.x, inv_scale), __fmul_rn(a3.y, inv_scale));
    reinterpret_cast<uint2*>(q)[tid] = out_q;
}

__global__ __launch_bounds__(128) void moe_quant_fp8_128_kernel(
    const __nv_bfloat16* __restrict__ x,
    int m, int k,
    uint8_t* __restrict__ q,
    float* __restrict__ scales) {
    const int groups = k / MoeConfig::kBlockSize;
    const int total_groups = m * groups;
    const int warp_in_block = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_group = blockIdx.x * warps_per_block + warp_in_block;
    if (global_group >= total_groups) return;

    const int lane = threadIdx.x & 31;
    const size_t base = size_t(global_group) * MoeConfig::kBlockSize + size_t(lane) * 4;

    const uint2 raw = ld_global_ca_u2(reinterpret_cast<const uint2*>(x + base));
    const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float v0 = __bfloat162float(b01.x);
    const float v1 = __bfloat162float(b01.y);
    const float v2 = __bfloat162float(b23.x);
    const float v3 = __bfloat162float(b23.y);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = warp_reduce_max(amax);

    constexpr float kInvE4M3Max = 1.0f / MoeConfig::kE4M3Max;
    const float scale = __fmul_rn(fmaxf(amax, MoeConfig::kQuantFloorInput), kInvE4M3Max);
    const float inv_scale = fast_rcp_f32(scale);

    if (lane == 0) {
        scales[global_group] = scale;
    }
    const uint32_t packed = f32x4_to_e4m3fn_x4(
        __fmul_rn(v0, inv_scale), __fmul_rn(v1, inv_scale),
        __fmul_rn(v2, inv_scale), __fmul_rn(v3, inv_scale));
    *reinterpret_cast<uint32_t*>(q + base) = packed;
}

// ============================================================================
// 3. Low-Latency Decode Path (M <= 16)
//    Direct Top-8 addressing using SM120 mma.sync.aligned.m16n8k32,
//    128-bit streaming weight loads (ld.global.cs.v4.u32) + quad transpose.
//    - Kernel A: Fused gate+up (contiguous gate stream then up stream, REG<=64,
//      4 CTAs/SM) + SiLU-mul + 128B FP8 quant.
//    - Kernel B: Down projection + deterministic weighted FP32->BF16 reduction.
// ============================================================================

// M=1 uses four CTAs per expert and 128-channel group. Each rank reads
// four K groups, transposes W13 through 32 KiB of warp-private storage,
// and sends its FP32 partials to rank 0. Warps 0..7 compute gate, 8..15 up.
template <bool kPdlWait>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 2)
void moe_decode_gate_up_silu_quant_m1_c4_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ top_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kQuarterGroups = kGroups / 4;           // 4
    constexpr int kQuarterU4 = kQuarterGroups * 8;        // 32 uint4 = 512 B
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    auto cluster = cg::this_cluster();
    const int rank = int(cluster.block_rank());           // 0..3
    const int g = blockIdx.x >> 2;                        // intermediate 128-block [0..3]
    const int path = blockIdx.y;                          // rank [0..7]
    const int expert_id = ld_global_ca_i32(top_ids + path);

    const uint8_t* w13_e = w13 + size_t(expert_id) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(expert_id) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    const int warp = threadIdx.x >> 5;     // 0..15
    const int is_up = warp >> 3;           // 0 = gate, 1 = up
    const int sub_warp = warp & 7;         // 0..7 (16 rows/warp = 128 rows)
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;        // 0..7
    const int tid = lane & 3;              // 0..3
    const int grp_base = rank * kQuarterGroups;

    __shared__ __align__(16) uint4 s_x_u4[kQuarterU4];   // 512 B
    __shared__ float s_sx[kQuarterGroups];                // 16 B
    __shared__ float s_sw[2][kQuarterGroups];             // 32 B
    __shared__ __align__(16) float s_part[4][2][128];     // 4096 B (1-sided DSMEM push target on rank 0)

    // Split-phase relaxed arrive at entry so rank 0's SMEM is guaranteed live by end of K-loop.
    cluster_arrive_relaxed();

    const uint4* gx_u4 = reinterpret_cast<const uint4*>(a1_q) + rank * kQuarterU4;
    if (threadIdx.x < kQuarterU4) {
        s_x_u4[threadIdx.x] = ld_global_ca_u4(gx_u4 + threadIdx.x);
    } else if (threadIdx.x < kQuarterU4 + kQuarterGroups) {
        const int idx = threadIdx.x - kQuarterU4;
        const int grp = grp_base + idx;
        s_sx[idx] = ld_global_ca_f32(a1_scales + grp);
        s_sw[0][idx] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g * kGroups + grp);
        s_sw[1][idx] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g * kGroups + grp);
    }

    const int local_r = sub_warp * 16 + group_id;
    const int r = g * 128 + local_r;
    const uint4* ap = reinterpret_cast<const uint4*>(
                          w13_e + (is_up ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                         : MoeExpertSoaLayout::kW13GateOffsetBytes))
                      + size_t(r) * kU4PerRow + rank * kQuarterU4 + tid * 2;

    u32x8 cur0 = ld_na_ef_v8_struct(ap);
    u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);
    __syncthreads();

    const Word* s_x = reinterpret_cast<const Word*>(s_x_u4);
    const float* s_sw_my = s_sw[is_up];

    float y0 = 0.0f, y1 = 0.0f;
    #pragma unroll 1
    for (int ig = 0; ig < kQuarterGroups; ++ig, ap += 8) {
        u32x8 nxt0{}, nxt1{};
        if (ig + 1 < kQuarterGroups) {
            nxt0 = ld_na_ef_v8_struct(ap + 8);
            nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            // After issuing the last W13 reads, let down prefetch W2.
            // It waits for all A2 stores before consuming activations.
            if (ig == kQuarterGroups - 2) pdl_trigger_launch();
        }

        // Each plane holds eight rows of four uint4s. The column XOR
        // scatters the eight addresses for a matrix across all banks.
        // LDSM.x4 yields the same four words as quad_transpose_u4.
        __shared__ __align__(128) uint4 tiles[16][4][32];
        const int dst = lane ^ (group_id >> 1);
        const int row8 = lane & 7;
        const int src = row8 * 4 + ((lane >> 3) ^ (row8 >> 1));
        const uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&tiles[warp][0][src]));
        tiles[warp][0][dst] = cur0.lo;
        tiles[warp][1][dst] = cur0.hi;
        tiles[warp][2][dst] = cur1.lo;
        tiles[warp][3][dst] = cur1.hi;
        __syncwarp();
        auto fetch = [](uint32_t a) {
            uint4 v;
            ldmatrix_x4_b16(v.x, v.y, v.z, v.w, a);
            return v;
        };
        cur0.lo = fetch(addr);
        cur0.hi = fetch(addr + 512u);
        cur1.lo = fetch(addr + 1024u);
        cur1.hi = fetch(addr + 1536u);
        __syncwarp();  // Release all four planes for the next K group.

        const int w_off = ig * 32 + tid;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_e4m3_m16n8k32_reg(cur0.lo.x, cur1.lo.x, cur0.hi.x, cur1.hi.x,
                              s_x[w_off +  0], s_x[w_off +  4], d0, d1, d2, d3);
        mma_e4m3_m16n8k32_reg(cur0.lo.y, cur1.lo.y, cur0.hi.y, cur1.hi.y,
                              s_x[w_off +  8], s_x[w_off + 12], d0, d1, d2, d3);
        mma_e4m3_m16n8k32_reg(cur0.lo.z, cur1.lo.z, cur0.hi.z, cur1.hi.z,
                              s_x[w_off + 16], s_x[w_off + 20], d0, d1, d2, d3);
        mma_e4m3_m16n8k32_reg(cur0.lo.w, cur1.lo.w, cur0.hi.w, cur1.hi.w,
                              s_x[w_off + 24], s_x[w_off + 28], d0, d1, d2, d3);

        const float sx = s_sx[ig];
        const float sw = s_sw_my[ig];
        y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sx), sw));
        y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sx), sw));

        cur0 = nxt0;
        cur1 = nxt1;
    }

    // 1-sided DSMEM push directly into rank 0's s_part[rank] (0 MEMBAR.ALL.GPU, 0 CCTL.IVALL,
    // 0 second cluster sync; ranks 1..3 exit immediately after cluster_wait_acquire + PREEXIT!).
    cluster_wait_relaxed();
    if (tid == 0) {
        float* dst_p = (rank == 0)
                           ? &s_part[0][is_up][0]
                           : cluster.map_shared_rank(&s_part[rank][is_up][0], 0);
        dst_p[local_r] = y0;
        dst_p[local_r + 8] = y1;
    }
    cluster_arrive_release();
    cluster_wait_acquire();

    if (rank == 0 && warp == 0) {
        const int base_idx = lane * 4;
        const float4 g0 = *reinterpret_cast<const float4*>(&s_part[0][0][base_idx]);
        const float4 u0 = *reinterpret_cast<const float4*>(&s_part[0][1][base_idx]);
        const float4 g1 = *reinterpret_cast<const float4*>(&s_part[1][0][base_idx]);
        const float4 u1 = *reinterpret_cast<const float4*>(&s_part[1][1][base_idx]);
        const float4 g2 = *reinterpret_cast<const float4*>(&s_part[2][0][base_idx]);
        const float4 u2 = *reinterpret_cast<const float4*>(&s_part[2][1][base_idx]);
        const float4 g3 = *reinterpret_cast<const float4*>(&s_part[3][0][base_idx]);
        const float4 u3 = *reinterpret_cast<const float4*>(&s_part[3][1][base_idx]);
        const float4 gt = make_float4(
            __fadd_rn(__fadd_rn(g0.x, g1.x), __fadd_rn(g2.x, g3.x)),
            __fadd_rn(__fadd_rn(g0.y, g1.y), __fadd_rn(g2.y, g3.y)),
            __fadd_rn(__fadd_rn(g0.z, g1.z), __fadd_rn(g2.z, g3.z)),
            __fadd_rn(__fadd_rn(g0.w, g1.w), __fadd_rn(g2.w, g3.w)));
        const float4 ut = make_float4(
            __fadd_rn(__fadd_rn(u0.x, u1.x), __fadd_rn(u2.x, u3.x)),
            __fadd_rn(__fadd_rn(u0.y, u1.y), __fadd_rn(u2.y, u3.y)),
            __fadd_rn(__fadd_rn(u0.z, u1.z), __fadd_rn(u2.z, u3.z)),
            __fadd_rn(__fadd_rn(u0.w, u1.w), __fadd_rn(u2.w, u3.w)));
        const float h0 = __fmul_rn(silu_f32_tile64(gt.x), ut.x);
        const float h1 = __fmul_rn(silu_f32_tile64(gt.y), ut.y);
        const float h2 = __fmul_rn(silu_f32_tile64(gt.z), ut.z);
        const float h3 = __fmul_rn(silu_f32_tile64(gt.w), ut.w);
        float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
        amax = warp_reduce_max(amax);
        const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
        const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
        const float inv_scale = fast_rcp_f32(scale);
        if (lane == 0) {
            a2_scales[size_t(path) * kInterGroups + g] = scale;
        }
        const uint32_t packed = f32x4_to_e4m3fn_x4(
            __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
            __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
        *reinterpret_cast<uint32_t*>(a2_q + size_t(path) * kInter + size_t(g) * 128 + base_idx) = packed;
    }
}

// Batched decode (M >= 2) gate+up + SiLU-mul + 128-block FP8 quant.
// Grid: (4, M * 8). Block: 512 threads (16 warps: warps 0..7 = gate, warps 8..15 = up).
// 2 CTAs/SM keeps duplicate experts co-resident in the 96 MB L2 across concurrent CTAs
// while keeping REG <= 64 (STACK:0, LOCAL:0).
__global__ __launch_bounds__(512, 2) void moe_decode_gate_up_silu_quant_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ top_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    const int g = blockIdx.x;       // intermediate 128-block [0..3]
    const int path = blockIdx.y;    // token * 8 + rank
    const int token = path / MoeConfig::kTopK;
    const int expert_id = ld_global_ca_i32(top_ids + path);

    const uint8_t* w13_e = w13 + size_t(expert_id) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(expert_id) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    const int warp = threadIdx.x >> 5;   // 0..15
    const int is_up = warp >> 3;         // 0 = gate, 1 = up
    const int sub_warp = warp & 7;       // 0..7 (16 rows/warp = 128 rows)
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;      // 0..7
    const int tid = lane & 3;            // 0..3

    __shared__ __align__(16) uint4 s_x_u4[kU4PerRow];  // 2048 B
    __shared__ float s_sx[kGroups];
    __shared__ float s_sw[2][kGroups];
    __shared__ float s_gate[128];
    __shared__ float s_up[128];

    const uint4* gx_u4 = reinterpret_cast<const uint4*>(a1_q + size_t(token) * K);
    if (threadIdx.x < kU4PerRow) {
        s_x_u4[threadIdx.x] = ld_global_ca_u4(gx_u4 + threadIdx.x);
    } else if (threadIdx.x < kU4PerRow + kGroups) {
        const int idx = threadIdx.x - kU4PerRow;
        s_sx[idx] = ld_global_ca_f32(a1_scales + size_t(token) * kGroups + idx);
        s_sw[0][idx] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g * kGroups + idx);
        s_sw[1][idx] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g * kGroups + idx);
    }

    const int local_r = sub_warp * 16 + group_id;
    const int r = g * 128 + local_r;
    const uint4* ap = reinterpret_cast<const uint4*>(
                          w13_e + (is_up ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                         : MoeExpertSoaLayout::kW13GateOffsetBytes))
                      + size_t(r) * kU4PerRow + tid * 2;

    u32x8 cur0 = ld_global_cs_v8(ap);
    u32x8 cur1 = ld_global_cs_v8(ap + 8 * kU4PerRow);
    __syncthreads();

    const Word* s_x = reinterpret_cast<const Word*>(s_x_u4);
    const float* s_sw_my = s_sw[is_up];

    float y0 = 0.0f, y1 = 0.0f;
    #pragma unroll 1
    for (int grp = 0; grp < kGroups; ++grp, ap += 8) {
        u32x8 nxt0, nxt1;
        if (grp + 1 < kGroups) {
            nxt0 = ld_global_cs_v8(ap + 8);
            nxt1 = ld_global_cs_v8(ap + 8 * kU4PerRow + 8);
        }

        cur0.lo = quad_transpose_u4(cur0.lo, tid);
        cur0.hi = quad_transpose_u4(cur0.hi, tid);
        cur1.lo = quad_transpose_u4(cur1.lo, tid);
        cur1.hi = quad_transpose_u4(cur1.hi, tid);

        const int w_off = grp * 32 + tid;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_e4m3_m16n8k32_reg(cur0.lo.x, cur1.lo.x, cur0.hi.x, cur1.hi.x,
                              s_x[w_off +  0], s_x[w_off +  4], d0, d1, d2, d3);
        mma_e4m3_m16n8k32_reg(cur0.lo.y, cur1.lo.y, cur0.hi.y, cur1.hi.y,
                              s_x[w_off +  8], s_x[w_off + 12], d0, d1, d2, d3);
        mma_e4m3_m16n8k32_reg(cur0.lo.z, cur1.lo.z, cur0.hi.z, cur1.hi.z,
                              s_x[w_off + 16], s_x[w_off + 20], d0, d1, d2, d3);
        mma_e4m3_m16n8k32_reg(cur0.lo.w, cur1.lo.w, cur0.hi.w, cur1.hi.w,
                              s_x[w_off + 24], s_x[w_off + 28], d0, d1, d2, d3);

        const float sx = s_sx[grp];
        const float sw = s_sw_my[grp];
        y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sx), sw));
        y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sx), sw));

        cur0 = nxt0;
        cur1 = nxt1;
    }

    if (tid == 0) {
        float* dst = is_up ? s_up : s_gate;
        dst[local_r] = y0;
        dst[local_r + 8] = y1;
    }
    __syncthreads();
    pdl_trigger_launch();

    if (warp == 0) {
        const int base_idx = lane * 4;
        const float4 gv = *reinterpret_cast<const float4*>(&s_gate[base_idx]);
        const float4 uv = *reinterpret_cast<const float4*>(&s_up[base_idx]);
        const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
        const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
        const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
        const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
        float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
        amax = warp_reduce_max(amax);
        const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
        const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
        const float inv_scale = fast_rcp_f32(scale);
        if (lane == 0) {
            a2_scales[size_t(path) * kInterGroups + g] = scale;
        }
        const uint32_t packed = f32x4_to_e4m3fn_x4(
            __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
            __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
        *reinterpret_cast<uint32_t*>(a2_q + size_t(path) * kInter + size_t(g) * 128 + base_idx) = packed;
    }
}

// Grid: (2048 / 16, M). Block: 256 threads (8 warps, warp = rank 0..7).
// Native SM120 256-bit streaming loads (`ld_global_cs_v8`) with immediate 2-group lookahead
// prefetch (6 x 256-bit loads overlapped across K-groups 0..3) + direct L2-cached a2_q/scale
// loads (REG<=64, STACK:0, LOCAL:0).
// For kSingleToken == false (M = 2..8), launched with swapped grid dim3(m, 128) so all M
// tokens sharing the same 16 output columns run concurrently and reuse w2 in L2.
// Zero global atomics: warps write weighted FP32 to shared memory, warp 0 reduces to BF16.
template <bool kSingleToken>
__global__ __launch_bounds__(256, 4) void moe_decode_down_reduce_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ routed_out) {
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const int col_blk = kSingleToken ? blockIdx.x : blockIdx.y;
    const int tok = kSingleToken ? 0 : blockIdx.x;
    const int col_base = col_blk * 16;  // always inside a single 128-row scale block
    const int rank = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;     // 0..7
    const int tid = lane & 3;           // 0..3

    const int path = kSingleToken ? rank : (tok * MoeConfig::kTopK + rank);
    const int expert_id = ld_global_ca_i32(top_ids + path);
    const uint8_t* w2_e = w2 + size_t(expert_id) * MoeExpertSoaLayout::kW2ExpertBytes;
    const float* s2_e = w2_scale_inv + size_t(expert_id) * MoeExpertSoaLayout::kW2ScaleExpertElems;

    const int r0 = col_base + group_id;
    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e) + size_t(r0) * kU4PerRow + tid * 2;

    // Issue BOTH K-group 0 and K-group 1 256-bit loads immediately (4 in flight per warp)
    // BEFORE pdl_wait_primary() so immutable w2 HBM latency overlaps gate_up epilogue!
    // M=1 uses ld_na_ef_v8 (L1::no_allocate.L2::evict_first.L2::128B, zero L1/L2 pollution);
    // M=2..8 uses ld_na_en_v8 (L1::no_allocate.L2::evict_normal.L2::128B) so duplicate experts
    // shared across concurrent tokens in M=2..8 stay hot in the 128 MiB L2!
    auto load_w2_v8 = [](const uint4* p) -> u32x8 {
        u32x8 v;
        if constexpr (kSingleToken) {
            ld_na_ef_v8(p, v.lo, v.hi);
        } else {
            ld_na_en_v8(p, v.lo, v.hi);
        }
        return v;
    };
    u32x8 w0_0 = load_w2_v8(a_r0 + 0);
    u32x8 w1_0 = load_w2_v8(a_r0 + 8 * kU4PerRow + 0);

    // Stage each warp's routing weight (finalized by router before gate_up) pre-sync,
    // then wait for primary gate_up grid completion (early launch wait) before reading a2_q/a2_scales.
    __shared__ __align__(16) uint4 s_x_u4[MoeConfig::kTopK][kU4PerRow];
    __shared__ float s_wt[MoeConfig::kTopK];
    __shared__ float s_sc[MoeConfig::kTopK][kGroups];
    if (lane == 0) {
        s_wt[rank] = ld_global_ca_f32(top_weights + path);
    }
    const float* sw = s2_e + (col_base >> 7) * kGroups;

    pdl_wait_primary();

    s_x_u4[rank][lane] = ld_global_ca_u4(
        reinterpret_cast<const uint4*>(a2_q + size_t(path) * K) + lane);
    if (lane < kGroups) {
        s_sc[rank][lane] = ld_global_ca_f32(a2_scales + size_t(path) * kGroups + lane);
    }
    __syncwarp();

    float y0 = 0.0f, y1 = 0.0f;

    u32x8 cur0 = w0_0;
    u32x8 cur1 = w1_0;
    #pragma unroll 1
    for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
        u32x8 nxt0, nxt1;
        if (grp + 1 < kGroups) {
            nxt0 = load_w2_v8(a_r0 + 8);
            nxt1 = load_w2_v8(a_r0 + 8 * kU4PerRow + 8);
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        run_kgroup_mma_v8_noshuf_c1(s_x_u4[rank], grp, cur0, cur1, tid, d0, d1, d2, d3);
        const float sxg = s_sc[rank][grp];
        const float swg = __ldg(sw + grp);
        y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sxg), swg));
        y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sxg), swg));
        cur0 = nxt0;
        cur1 = nxt1;
    }

    __shared__ float s_contrib[MoeConfig::kTopK][16];
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int ep_rank = ep_tx >> 5;
    const int ep_lane = ep_tx & 31;
    const int ep_gid = ep_lane >> 2;
    const int ep_tid = ep_lane & 3;
    if (ep_tid == 0) {
        const float weight = s_wt[ep_rank];
        s_contrib[ep_rank][ep_gid] = __fmul_rn(y0, weight);
        s_contrib[ep_rank][ep_gid + 8] = __fmul_rn(y1, weight);
    }
    __syncthreads();
    pdl_trigger_launch();

    if (ep_rank == 0 && ep_lane < 16) {
        float acc = s_contrib[0][ep_lane];
        #pragma unroll
        for (int r = 1; r < MoeConfig::kTopK; ++r) {
            acc = __fadd_rn(acc, s_contrib[r][ep_lane]);
        }
        const size_t out_off = kSingleToken ? size_t(blockIdx.x * 16 + ep_lane)
                                            : (size_t(blockIdx.x) * N + blockIdx.y * 16 + ep_lane);
        routed_out[out_off] = __float2bfloat16_rn(acc);
    }
}

// 32-column batched decode down + deterministic Top-8 FP32->BF16 reduction for M = 6..8.
// Grid: dim3(M, 64) -> 512 CTAs at M=8 (0.68 waves vs 1,024 CTAs = 1.36 waves for 16-col!),
// Block: 256 threads (8 warps, 4 CTAs/SM, REG<=64, STACK:0, LOCAL:0).
// Each warp processes 2 consecutive 16-row tiles inside the SAME 128-row scale block,
// reusing s_x_u4[8][32] and s2_e across both tiles while pipelining Tile 1's w2 K-group 0/1
// prefetch during Tile 0's K-groups 2/3, and writing all 32 lanes (64B coalesced) in epilogue.
__global__ __launch_bounds__(256, 4) void moe_decode_down_reduce_32col_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ routed_out) {
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const int tok = blockIdx.x;
    const int col_base = blockIdx.y * 32;  // always inside a single 128-row scale block
    const int rank = threadIdx.x >> 5;     // 0..7
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;        // 0..7
    const int tid = lane & 3;              // 0..3

    const int path = tok * MoeConfig::kTopK + rank;
    const int expert_id = ld_global_ca_i32(top_ids + path);
    const uint8_t* w2_e = w2 + size_t(expert_id) * MoeExpertSoaLayout::kW2ExpertBytes;
    const float* s2_e = w2_scale_inv + size_t(expert_id) * MoeExpertSoaLayout::kW2ScaleExpertElems;

    const int r0 = col_base + group_id;
    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e) + size_t(r0) * kU4PerRow + tid * 2;
    const uint4* a_r1 = a_r0 + size_t(16) * kU4PerRow;

    auto load_w2 = [](const uint4* p) -> u32x8 {
        u32x8 v;
        ld_na_en_v8(p, v.lo, v.hi);
        return v;
    };
    // Prefetch Tile 0 K-group 0 BEFORE pdl_wait_primary().
    u32x8 w0_0 = load_w2(a_r0 + 0);
    u32x8 w1_0 = load_w2(a_r0 + 8 * kU4PerRow + 0);

    __shared__ __align__(16) uint4 s_x_u4[MoeConfig::kTopK][kU4PerRow];  // 4,096 B
    __shared__ float s_wt[MoeConfig::kTopK];                             // 32 B
    __shared__ float s_sc[MoeConfig::kTopK][kGroups];                    // 128 B
    __shared__ float s_contrib[MoeConfig::kTopK][32];                    // 1,024 B
    if (lane == 0) {
        s_wt[rank] = ld_global_ca_f32(top_weights + path);
    }
    const float* sw = s2_e + (col_base >> 7) * kGroups;

    pdl_wait_primary();

    s_x_u4[rank][lane] = ld_global_ca_u4(
        reinterpret_cast<const uint4*>(a2_q + size_t(path) * K) + lane);
    if (lane < kGroups) {
        s_sc[rank][lane] = ld_global_ca_f32(a2_scales + size_t(path) * kGroups + lane);
    }
    __syncwarp();

    auto run_grp = [&](const u32x8& cur0, const u32x8& cur1, int grp, float& y0, float& y1) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        run_kgroup_mma_v8_noshuf_c1(s_x_u4[rank], grp, cur0, cur1, tid, d0, d1, d2, d3);
        const float sxg = s_sc[rank][grp];
        const float swg = __ldg(sw + grp);
        y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sxg), swg));
        y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sxg), swg));
    };

    // Tile 0 (cols 0..15), pipelining Tile 1 K-group 0 during Tile 0 K-group 3.
    float y0 = 0.0f, y1 = 0.0f;
    u32x8 w0_1 = load_w2(a_r0 + 8);
    u32x8 w1_1 = load_w2(a_r0 + 8 * kU4PerRow + 8);
    run_grp(w0_0, w1_0, 0, y0, y1);
    u32x8 w0_2 = load_w2(a_r0 + 16);
    u32x8 w1_2 = load_w2(a_r0 + 8 * kU4PerRow + 16);
    run_grp(w0_1, w1_1, 1, y0, y1);
    u32x8 w0_3 = load_w2(a_r0 + 24);
    u32x8 w1_3 = load_w2(a_r0 + 8 * kU4PerRow + 24);
    run_grp(w0_2, w1_2, 2, y0, y1);
    w0_0 = load_w2(a_r1 + 0);
    w1_0 = load_w2(a_r1 + 8 * kU4PerRow + 0);
    run_grp(w0_3, w1_3, 3, y0, y1);
    if (tid == 0) {
        const float weight = s_wt[rank];
        s_contrib[rank][group_id] = __fmul_rn(y0, weight);
        s_contrib[rank][group_id + 8] = __fmul_rn(y1, weight);
    }

    // Tile 1 (cols 16..31), reusing s_x_u4, s_sc, and sw.
    y0 = 0.0f;
    y1 = 0.0f;
    w0_1 = load_w2(a_r1 + 8);
    w1_1 = load_w2(a_r1 + 8 * kU4PerRow + 8);
    run_grp(w0_0, w1_0, 0, y0, y1);
    w0_2 = load_w2(a_r1 + 16);
    w1_2 = load_w2(a_r1 + 8 * kU4PerRow + 16);
    run_grp(w0_1, w1_1, 1, y0, y1);
    w0_3 = load_w2(a_r1 + 24);
    w1_3 = load_w2(a_r1 + 8 * kU4PerRow + 24);
    run_grp(w0_2, w1_2, 2, y0, y1);
    run_grp(w0_3, w1_3, 3, y0, y1);

    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int ep_rank = ep_tx >> 5;
    const int ep_lane = ep_tx & 31;
    const int ep_gid = ep_lane >> 2;
    const int ep_tid = ep_lane & 3;
    if (ep_tid == 0) {
        const float weight = s_wt[ep_rank];
        s_contrib[ep_rank][16 + ep_gid] = __fmul_rn(y0, weight);
        s_contrib[ep_rank][24 + ep_gid] = __fmul_rn(y1, weight);
    }
    __syncthreads();
    pdl_trigger_launch();

    if (ep_rank == 0) {
        float acc = s_contrib[0][ep_lane];
        #pragma unroll
        for (int r = 1; r < MoeConfig::kTopK; ++r) {
            acc = __fadd_rn(acc, s_contrib[r][ep_lane]);
        }
        routed_out[size_t(blockIdx.x) * N + blockIdx.y * 32 + ep_lane] = __float2bfloat16_rn(acc);
    }
}

// ============================================================================
// 4. Batched / Prefill Path (M > 8)
//    On-device bucketing + double-buffered tiled SM120 m16n8k32 grouped GEMM
//    with 256-bit streaming weight loads + deterministic FP32->BF16 reduce.
// ============================================================================

// Single-CTA fused count + parallel warp-scan prefix-sum + tile emit + permute
// for small/medium M (total_assignments = M * 8 <= 512, i.e., M <= 64).
// A single CTA clears the buffers and scans the assignments.
template <bool kPdlWait>
__global__ __launch_bounds__(256, 1) void moe_fused_bucket_permute_kernel(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    int total_assignments,
    int tile_shift,
    int32_t* __restrict__ num_tiles,
    MoeTile* __restrict__ tiles,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_m = 1 << tile_shift;

    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_offsets[E];
    __shared__ int32_t s_cursors[E];
    __shared__ int32_t s_warp_c[8];
    __shared__ int32_t s_warp_t[8];

    s_counts[tid] = 0;
    s_cursors[tid] = 0;
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    __syncthreads();

    int32_t my_e0 = -1, my_e1 = -1;
    float my_w0 = 0.0f, my_w1 = 0.0f;
    if (tid < total_assignments) {
        my_e0 = ld_global_ca_i32(top_ids + tid);
        my_w0 = ld_global_ca_f32(top_weights + tid);
        atomicAdd(&s_counts[my_e0], 1);
    }
    const int p1 = tid + E;
    if (p1 < total_assignments) {
        my_e1 = ld_global_ca_i32(top_ids + p1);
        my_w1 = ld_global_ca_f32(top_weights + p1);
        atomicAdd(&s_counts[my_e1], 1);
    }
    __syncthreads();

    const int32_t c = s_counts[tid];
    const int32_t nt = (c > 0) ? ((c + tile_m - 1) >> tile_shift) : 0;

    int32_t wc = c;
    int32_t wt = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
        const int32_t pt = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) {
            wc += pc;
            wt += pt;
        }
    }
    if (lane == 31) {
        s_warp_c[warp] = wc;
        s_warp_t[warp] = wt;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bc = (lane < 8) ? s_warp_c[lane] : 0;
        int32_t bt = (lane < 8) ? s_warp_t[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t pbc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
            const int32_t pbt = __shfl_up_sync(0xFFFFFFFFu, bt, off);
            if (lane >= off) {
                bc += pbc;
                bt += pbt;
            }
        }
        if (lane < 8) {
            s_warp_c[lane] = bc;
            s_warp_t[lane] = bt;
        }
    }
    __syncthreads();

    const int32_t warp_c_base = (warp > 0) ? s_warp_c[warp - 1] : 0;
    const int32_t warp_t_base = (warp > 0) ? s_warp_t[warp - 1] : 0;
    const int32_t my_off = warp_c_base + wc - c;
    const int32_t my_toff = warp_t_base + wt - nt;

    s_offsets[tid] = my_off;
    if (tid == E - 1) {
        *num_tiles = warp_t_base + wt;
    }
    for (int t = 0; t < nt; ++t) {
        const int start_rel = t << tile_shift;
        const int rem = c - start_rel;
        tiles[my_toff + t] = MoeTile{tid, my_off + start_rel, (rem < tile_m) ? rem : tile_m};
    }
    __syncthreads();

    if (tid < total_assignments) {
        const int pos = atomicAdd(&s_cursors[my_e0], 1);
        const int dst = s_offsets[my_e0] + pos;
        sorted_tok_ids[dst] = tid >> 3;
        sorted_weights[dst] = my_w0;
        inverse_map[tid] = dst;
    }
    if (p1 < total_assignments) {
        const int pos = atomicAdd(&s_cursors[my_e1], 1);
        const int dst = s_offsets[my_e1] + pos;
        sorted_tok_ids[dst] = p1 >> 3;
        sorted_weights[dst] = my_w1;
        inverse_map[p1] = dst;
    }
    __syncthreads();
    pdl_trigger_launch();
}

// Coherent 256-bit (256-bit load = 8 expert IDs/token) 4-bank SMEM-privatized expert counter.
// When gridDim.x == 1 (m <= 1536), overwrites expert_counts directly with ZERO global atomics
// and ZERO cudaMemsetAsync; for larger M, flushes <= gridDim.x * 256 coalesced global atomics.
__global__ __launch_bounds__(256) void moe_count_experts_v8_kernel(
    const int32_t* __restrict__ top_ids,
    int num_tokens,
    int32_t* __restrict__ expert_counts) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    __shared__ int32_t s_c[4][E];
    const int tid = threadIdx.x;
    s_c[0][tid] = 0;
    s_c[1][tid] = 0;
    s_c[2][tid] = 0;
    s_c[3][tid] = 0;
    __syncthreads();

    const int bank = (tid >> 5) & 3;
    const int stride = gridDim.x * blockDim.x;
    const u32x8* src = reinterpret_cast<const u32x8*>(top_ids);
    for (int t = blockIdx.x * blockDim.x + tid; t < num_tokens; t += stride) {
        const u32x8 v = ld_global_cs_coh_v8(src + t);
        atomicAdd(&s_c[bank][v.lo.x], 1);
        atomicAdd(&s_c[bank][v.lo.y], 1);
        atomicAdd(&s_c[bank][v.lo.z], 1);
        atomicAdd(&s_c[bank][v.lo.w], 1);
        atomicAdd(&s_c[bank][v.hi.x], 1);
        atomicAdd(&s_c[bank][v.hi.y], 1);
        atomicAdd(&s_c[bank][v.hi.z], 1);
        atomicAdd(&s_c[bank][v.hi.w], 1);
    }
    __syncthreads();

    const int32_t sum = s_c[0][tid] + s_c[1][tid] + s_c[2][tid] + s_c[3][tid];
    if (gridDim.x == 1) {
        expert_counts[tid] = sum;
    } else if (sum > 0) {
        atomicAdd(&expert_counts[tid], sum);
    }
}

// 16B-aligned v4 fallback (128-bit load = 4 expert IDs/load) with 4-bank SMEM privatization.
__global__ __launch_bounds__(256) void moe_count_experts_v4_kernel(
    const int32_t* __restrict__ top_ids,
    int num_u4,
    int32_t* __restrict__ expert_counts) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    __shared__ int32_t s_c[4][E];
    const int tid = threadIdx.x;
    s_c[0][tid] = 0;
    s_c[1][tid] = 0;
    s_c[2][tid] = 0;
    s_c[3][tid] = 0;
    __syncthreads();

    const int bank = (tid >> 5) & 3;
    const int stride = gridDim.x * blockDim.x;
    const uint4* src = reinterpret_cast<const uint4*>(top_ids);
    for (int i = blockIdx.x * blockDim.x + tid; i < num_u4; i += stride) {
        const uint4 v = ld_global_ca_u4(src + i);
        atomicAdd(&s_c[bank][v.x], 1);
        atomicAdd(&s_c[bank][v.y], 1);
        atomicAdd(&s_c[bank][v.z], 1);
        atomicAdd(&s_c[bank][v.w], 1);
    }
    __syncthreads();

    const int32_t sum = s_c[0][tid] + s_c[1][tid] + s_c[2][tid] + s_c[3][tid];
    if (gridDim.x == 1) {
        expert_counts[tid] = sum;
    } else if (sum > 0) {
        atomicAdd(&expert_counts[tid], sum);
    }
}

// Unaligned scalar fallback with 4-bank SMEM privatization.
__global__ __launch_bounds__(256) void moe_count_experts_kernel(
    const int32_t* __restrict__ top_ids,
    int total_assignments,
    int32_t* __restrict__ expert_counts) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    __shared__ int32_t s_c[4][E];
    const int tid = threadIdx.x;
    s_c[0][tid] = 0;
    s_c[1][tid] = 0;
    s_c[2][tid] = 0;
    s_c[3][tid] = 0;
    __syncthreads();

    const int bank = (tid >> 5) & 3;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < total_assignments; idx += stride) {
        atomicAdd(&s_c[bank][ld_global_ca_i32(top_ids + idx)], 1);
    }
    __syncthreads();

    const int32_t sum = s_c[0][tid] + s_c[1][tid] + s_c[2][tid] + s_c[3][tid];
    if (gridDim.x == 1) {
        expert_counts[tid] = sum;
    } else if (sum > 0) {
        atomicAdd(&expert_counts[tid], sum);
    }
}

__global__ void moe_bucket_prefix_sum_kernel(const int32_t* __restrict__ expert_counts,
                                             int tile_m,
                                             int32_t* __restrict__ expert_offsets,
                                             int32_t* __restrict__ expert_cursors,
                                             int32_t* __restrict__ num_tiles,
                                             MoeTile* __restrict__ tiles) {
    constexpr int E = MoeConfig::kNumExperts;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_warp_c[8];
    __shared__ int32_t s_warp_t[8];

    const int32_t c = ld_global_ca_i32(expert_counts + tid);
    const int32_t nt = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;
    expert_cursors[tid] = 0;

    int32_t wc = c;
    int32_t wt = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
        const int32_t pt = __shfl_up_sync(0xFFFFFFFFu, wt, off);
        if (lane >= off) {
            wc += pc;
            wt += pt;
        }
    }
    if (lane == 31) {
        s_warp_c[warp] = wc;
        s_warp_t[warp] = wt;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bc = (lane < 8) ? s_warp_c[lane] : 0;
        int32_t bt = (lane < 8) ? s_warp_t[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t pbc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
            const int32_t pbt = __shfl_up_sync(0xFFFFFFFFu, bt, off);
            if (lane >= off) {
                bc += pbc;
                bt += pbt;
            }
        }
        if (lane < 8) {
            s_warp_c[lane] = bc;
            s_warp_t[lane] = bt;
        }
    }
    __syncthreads();

    const int32_t warp_c_base = (warp > 0) ? s_warp_c[warp - 1] : 0;
    const int32_t warp_t_base = (warp > 0) ? s_warp_t[warp - 1] : 0;
    const int32_t my_off = warp_c_base + wc - c;
    const int32_t my_toff = warp_t_base + wt - nt;

    expert_offsets[tid] = my_off;
    if (tid == E - 1) {
        expert_offsets[E] = warp_c_base + wc;
        *num_tiles = warp_t_base + wt;
    }

    for (int t = 0; t < nt; ++t) {
        const int start_rel = t * tile_m;
        const int rem = c - start_rel;
        tiles[my_toff + t] = MoeTile{tid, my_off + start_rel, (rem < tile_m) ? rem : tile_m};
    }
}

// Coherent 256-bit (256-bit load top_ids/top_weights + warp-shuffle 256-bit store inverse_map)
// CTA SMEM-privatized token permutation (256 threads = 32 tokens/CTA):
// - 1 SMEM atomic per assignment, at most 1 coalesced global atomic per non-zero expert/CTA
//   (0 global atomics when gridDim.x == 1), cutting global atomics by up to 8x-32x.
// - Warp-shuffle 8-lane pack emits 256-bit store for inverse_map with ZERO extra __syncthreads().
__global__ __launch_bounds__(256) void moe_permute_tokens_v8_kernel(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ expert_offsets,
    int total_assignments,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_base[E];
    __shared__ __align__(32) int32_t s_ids[256];
    __shared__ __align__(32) float s_w[256];

    const int tid = threadIdx.x;
    const int base_p = blockIdx.x * 256;
    const int p = base_p + tid;

    s_counts[tid] = 0;
    if (tid < 32) {
        const int tok = (base_p >> 3) + tid;
        if (tok * 8 < total_assignments) {
            const u32x8 ev = ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(top_ids) + tok);
            const u32x8 wv = ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(top_weights) + tok);
            reinterpret_cast<uint4*>(s_ids)[tid * 2 + 0] = ev.lo;
            reinterpret_cast<uint4*>(s_ids)[tid * 2 + 1] = ev.hi;
            reinterpret_cast<uint4*>(s_w)[tid * 2 + 0] = wv.lo;
            reinterpret_cast<uint4*>(s_w)[tid * 2 + 1] = wv.hi;
        }
    }
    __syncthreads();

    int32_t e = -1;
    int32_t lpos = 0;
    if (p < total_assignments) {
        e = s_ids[tid];
        lpos = atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    const int32_t c = s_counts[tid];
    if (c > 0) {
        const int32_t off_e = ld_global_ca_i32(expert_offsets + tid);
        const int32_t gbase = (gridDim.x > 1) ? atomicAdd(&expert_cursors[tid], c) : 0;
        s_base[tid] = off_e + gbase;
    }
    __syncthreads();

    int32_t dst = 0;
    if (p < total_assignments) {
        dst = s_base[e] + lpos;
        sorted_tok_ids[dst] = p >> 3;
        sorted_weights[dst] = s_w[tid];
    }

    // Collect 8 contiguous lanes (1 token) into lane (sub==0) via warp shuffle -> 256-bit store.
    const int lane = tid & 31;
    const int grp_base = lane & ~7;
    const int32_t d0 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 0);
    const int32_t d1 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 1);
    const int32_t d2 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 2);
    const int32_t d3 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 3);
    const int32_t d4 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 4);
    const int32_t d5 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 5);
    const int32_t d6 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 6);
    const int32_t d7 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 7);
    if ((lane & 7) == 0 && p < total_assignments) {
        u32x8 inv;
        inv.lo = make_uint4(d0, d1, d2, d3);
        inv.hi = make_uint4(d4, d5, d6, d7);
        st_global_v8(reinterpret_cast<u32x8*>(inverse_map) + (p >> 3), inv);
    }
}

// 16B-aligned v4 fallback (128-bit load top_ids/top_weights + warp-shuffle 128-bit store inverse_map)
// with identical CTA SMEM privatization.
__global__ __launch_bounds__(256) void moe_permute_tokens_v4_kernel(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ expert_offsets,
    int total_assignments,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_base[E];
    __shared__ __align__(16) int32_t s_ids[256];
    __shared__ __align__(16) float s_w[256];

    const int tid = threadIdx.x;
    const int base_p = blockIdx.x * 256;
    const int p = base_p + tid;

    s_counts[tid] = 0;
    if (tid < 64) {
        const int u4_idx = (base_p >> 2) + tid;
        if (u4_idx * 4 < total_assignments) {
            reinterpret_cast<uint4*>(s_ids)[tid] =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(top_ids) + u4_idx);
            reinterpret_cast<uint4*>(s_w)[tid] =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(top_weights) + u4_idx);
        }
    }
    __syncthreads();

    int32_t e = -1;
    int32_t lpos = 0;
    if (p < total_assignments) {
        e = s_ids[tid];
        lpos = atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    const int32_t c = s_counts[tid];
    if (c > 0) {
        const int32_t off_e = ld_global_ca_i32(expert_offsets + tid);
        const int32_t gbase = (gridDim.x > 1) ? atomicAdd(&expert_cursors[tid], c) : 0;
        s_base[tid] = off_e + gbase;
    }
    __syncthreads();

    int32_t dst = 0;
    if (p < total_assignments) {
        dst = s_base[e] + lpos;
        sorted_tok_ids[dst] = p >> 3;
        sorted_weights[dst] = s_w[tid];
    }

    const int lane = tid & 31;
    const int grp_base = lane & ~3;
    const int32_t d0 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 0);
    const int32_t d1 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 1);
    const int32_t d2 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 2);
    const int32_t d3 = __shfl_sync(0xFFFFFFFFu, dst, grp_base + 3);
    if ((lane & 3) == 0 && p < total_assignments) {
        reinterpret_cast<uint4*>(inverse_map)[p >> 2] = make_uint4(d0, d1, d2, d3);
    }
}

// Unaligned scalar fallback with CTA SMEM privatization.
__global__ __launch_bounds__(256) void moe_permute_tokens_kernel(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ expert_offsets,
    int total_assignments,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_base[E];

    const int tid = threadIdx.x;
    const int p = blockIdx.x * 256 + tid;
    s_counts[tid] = 0;
    __syncthreads();

    int32_t e = -1;
    int32_t lpos = 0;
    if (p < total_assignments) {
        e = ld_global_ca_i32(top_ids + p);
        lpos = atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    const int32_t c = s_counts[tid];
    if (c > 0) {
        const int32_t off_e = ld_global_ca_i32(expert_offsets + tid);
        const int32_t gbase = (gridDim.x > 1) ? atomicAdd(&expert_cursors[tid], c) : 0;
        s_base[tid] = off_e + gbase;
    }
    __syncthreads();

    if (p < total_assignments) {
        const int dst = s_base[e] + lpos;
        sorted_tok_ids[dst] = p / MoeConfig::kTopK;
        sorted_weights[dst] = ld_global_ca_f32(top_weights + p);
        inverse_map[p] = dst;
    }
}

// Run one complete 128-element K-group (4 steps of m16n8k32) from 256-bit weight loads.
// Transposes w0/w1 in place to avoid holding 16 extra live registers across MMA steps.
template <int kH>
__device__ __forceinline__ void run_kgroup_mma_v8(
    const Word* sx_cur,
    u32x8& w0,
    u32x8& w1,
    int group_id,
    int tid,
    float (&d)[kH][4]) {
    w0.lo = quad_transpose_u4(w0.lo, tid);
    w0.hi = quad_transpose_u4(w0.hi, tid);
    w1.lo = quad_transpose_u4(w1.lo, tid);
    w1.hi = quad_transpose_u4(w1.hi, tid);
    const Word* sr = sx_cur + group_id * 32 + tid;

    const int o0 = (0 ^ group_id) << 2;
    const int o1 = (1 ^ group_id) << 2;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        mma_e4m3_m16n8k32_reg(w0.lo.x, w1.lo.x, w0.hi.x, w1.hi.x,
                              sr[h * 256 + o0], sr[h * 256 + o1],
                              d[h][0], d[h][1], d[h][2], d[h][3]);
    }
    const int o2 = (2 ^ group_id) << 2;
    const int o3 = (3 ^ group_id) << 2;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        mma_e4m3_m16n8k32_reg(w0.lo.y, w1.lo.y, w0.hi.y, w1.hi.y,
                              sr[h * 256 + o2], sr[h * 256 + o3],
                              d[h][0], d[h][1], d[h][2], d[h][3]);
    }
    const int o4 = (4 ^ group_id) << 2;
    const int o5 = (5 ^ group_id) << 2;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        mma_e4m3_m16n8k32_reg(w0.lo.z, w1.lo.z, w0.hi.z, w1.hi.z,
                              sr[h * 256 + o4], sr[h * 256 + o5],
                              d[h][0], d[h][1], d[h][2], d[h][3]);
    }
    const int o6 = (6 ^ group_id) << 2;
    const int o7 = (7 ^ group_id) << 2;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        mma_e4m3_m16n8k32_reg(w0.lo.w, w1.lo.w, w0.hi.w, w1.hi.w,
                              sr[h * 256 + o6], sr[h * 256 + o7],
                              d[h][0], d[h][1], d[h][2], d[h][3]);
    }
}

// ============================================================================
// 3b. Zero-Permute Deduplicated Small-M Decode Path (M = 2..16)
//     100% deterministic (ZERO atomics), zero permutation of a2_q / down_buf:
//     - moe_dedup_m2_16_kernel: 1-block (32T M<=4, 64T M=5..8, 128T M=9..16) MATCH.ANY
//       compaction of M*8 <= 128 assignments into U <= 128 16B MoeDedupEntry structs
//       (16-bit tok_mask + 4-bit per-token k_slot) stored in ws.expert_counts..expert_offsets
//       (2,304 B >= 2,048 B; zero layout change) + U in ws.num_tiles.
//     - moe_dedup_gate_up_silu_quant_c2_kernel: 512T Cluster-2 Split-K (2 CTAs/SM),
//       LDG.E.NA.EFL2.256, count==1 / count=2..8 / count=9..16 (LDSM.x4), writes a2_q[path_id].
//     - moe_dedup_down_kernel: 256T (4 CTAs/SM), LDG.E.NA.EFL2.256, count==1 / 2..8 / 9..16,
//       writes L2-resident [M, 8, 2048] FP32 (<= 1 MiB) directly at ws.down_sorted[path_id].
//     - moe_dedup_reduce_v8_kernel: deterministic rank 0..7 FP32->BF16 reduction
//       over 8 contiguous L2-resident rows (0-ULP bit-exact, zero inverse_map, zero atomics).
// ============================================================================

__device__ __forceinline__ int dedup_tok_from_mask(uint32_t tok_mask, int col) {
    return __fns(tok_mask, 0, col + 1);
}

// Device helper for 1-block deterministic zero-atomic dedup of M*8 <= 128 assignments.
// kWarps == 1 (M <= 4, total <= 32): only lanes 0..31 execute (0 SMEM, 0 syncs).
// kWarps == 2 (M = 5..8, total <= 64) or kWarps == 4 (M = 9..16, total <= 128):
// ALL threads in the CTA must call this helper (uses 2 __syncthreads(); threads 0..kWarps*32-1 work).
template <int kWarps, bool kFromSmem = false>
__device__ __forceinline__ void dedup_m2_16_block_impl(
    const int32_t* __restrict__ src_top_ids,
    int total_assignments,
    int32_t* __restrict__ num_tiles,
    MoeDedupEntry* __restrict__ entries) {
    if constexpr (kWarps == 1) {
        if (threadIdx.x < 32) {
            const int lane = threadIdx.x;  // 0..31
            const bool active = (lane < total_assignments);
            const int32_t e = active
                                  ? (kFromSmem ? src_top_ids[lane] : ld_global_ca_i32(src_top_ids + lane))
                                  : -(lane + 1);
            const uint32_t tok_lane_mask = 0xFFu << (lane & 24);
            const uint32_t same_in_tok = __match_any_sync(0xFFFFFFFFu, e) & tok_lane_mask;
            const int dup_rank = __popc(same_in_tok & ((1u << lane) - 1u));
            const int32_t key = active ? ((dup_rank << 8) | e) : -(lane + 1);
            uint32_t mask = __match_any_sync(0xFFFFFFFFu, key);
            if (!active) mask = 0u;
            const uint32_t below = mask & ((1u << lane) - 1u);
            const bool is_leader = active && (below == 0u);
            const uint32_t leaders = __ballot_sync(0xFFFFFFFFu, is_leader);
            if (lane == 0) {
                *num_tiles = __popc(leaders);
            }
            if (is_leader) {
                const int u = __popc(leaders & ((1u << lane) - 1u));
                uint32_t rem = mask;
                uint32_t tok_mask = 0u, slots_lo = 0u;
                int cnt = 0;
                while (rem != 0u) {
                    const int bit = __ffs(static_cast<int>(rem)) - 1;
                    rem &= (rem - 1u);
                    const int tok = bit >> 3;
                    const int slot = bit & 7;
                    tok_mask |= (1u << tok);
                    slots_lo |= uint32_t(slot) << (tok * 4);
                    ++cnt;
                }
                reinterpret_cast<uint4*>(entries)[u] =
                    make_uint4(uint32_t(e) | (uint32_t(cnt) << 16), tok_mask, slots_lo, 0u);
            }
        }
    } else {
        constexpr int kN = kWarps * 32;  // 64 or 128
        __shared__ __align__(16) int32_t s_key[kN];
        __shared__ uint32_t s_wl[kWarps];

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        int32_t e = -(tid + 1);
        int32_t key = -(tid + 1);
        if (tid < kN) {
            const bool active = (tid < total_assignments);
            if (active) {
                e = kFromSmem ? src_top_ids[tid] : ld_global_ca_i32(src_top_ids + tid);
            }
            const uint32_t tok_lane_mask = 0xFFu << (lane & 24);
            const uint32_t same_in_tok = __match_any_sync(0xFFFFFFFFu, e) & tok_lane_mask;
            const int dup_rank = __popc(same_in_tok & ((1u << lane) - 1u));
            if (active) {
                key = (dup_rank << 8) | e;
            }
            s_key[tid] = key;
        }
        __syncthreads();

        uint32_t mw[kWarps];
        bool is_leader = false;
        uint32_t wl = 0u;
        if (tid < kN) {
            const bool active = (tid < total_assignments);
            const int4* s_key4 = reinterpret_cast<const int4*>(s_key);
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                mw[w] = 0u;
            }
            const uint32_t self_m = __match_any_sync(0xFFFFFFFFu, key);
            if (active) {
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    if (w == warp) {
                        mw[w] = self_m;
                    } else {
                        uint32_t m_other = 0u;
                        const int base_q = w * 8;
                        #pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const int4 v = s_key4[base_q + q];
                            const int sh = q * 4;
                            if (v.x == key) m_other |= (1u << (sh + 0));
                            if (v.y == key) m_other |= (1u << (sh + 1));
                            if (v.z == key) m_other |= (1u << (sh + 2));
                            if (v.w == key) m_other |= (1u << (sh + 3));
                        }
                        mw[w] = m_other;
                    }
                }
                uint32_t prior = self_m & ((1u << lane) - 1u);
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    if (w < warp) prior |= mw[w];
                }
                is_leader = (prior == 0u);
            }
            wl = __ballot_sync(0xFFFFFFFFu, is_leader);
            if (lane == 0) {
                s_wl[warp] = wl;
            }
        }
        __syncthreads();

        if (tid < kN) {
            if (tid == 0) {
                int total_u = 0;
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) total_u += __popc(s_wl[w]);
                *num_tiles = total_u;
            }
            if (is_leader) {
                int u = __popc(wl & ((1u << lane) - 1u));
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    if (w < warp) u += __popc(s_wl[w]);
                }
                uint32_t tok_mask = 0u, slots_lo = 0u, slots_hi = 0u;
                int cnt = 0;
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    uint32_t rem = mw[w];
                    while (rem != 0u) {
                        const int bit = __ffs(static_cast<int>(rem)) - 1;
                        rem &= (rem - 1u);
                        const int p = w * 32 + bit;
                        const int tok = p >> 3;
                        const int slot = p & 7;
                        tok_mask |= (1u << tok);
                        if (tok < 8) slots_lo |= uint32_t(slot) << (tok * 4);
                        else         slots_hi |= uint32_t(slot) << ((tok - 8) * 4);
                        ++cnt;
                    }
                }
                reinterpret_cast<uint4*>(entries)[u] =
                    make_uint4(uint32_t(e) | (uint32_t(cnt) << 16), tok_mask, slots_lo, slots_hi);
            }
        }
    }
}

template <int kWarps>
__global__ __launch_bounds__(kWarps * 32, 1) void moe_dedup_m2_16_kernel(
    const int32_t* __restrict__ top_ids,
    int total_assignments,
    int32_t* __restrict__ num_tiles,
    MoeDedupEntry* __restrict__ entries) {
    dedup_m2_16_block_impl<kWarps, false>(top_ids, total_assignments, num_tiles, entries);
}

// Fused activation quantization (32B-aligned 256-bit) + 1-CTA parallel M=2..16 dedup.
// Deduplicate assignments in moe_forward without a separate launch.
// Grid: quant_blocks + 1, Block: 128 threads.
template <int kWarps>
__global__ __launch_bounds__(128) void moe_quant_fp8_128_and_dedup_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int total_groups,
    uint8_t* __restrict__ q,
    float* __restrict__ scales,
    const int32_t* __restrict__ top_ids,
    int total_assignments,
    int32_t* __restrict__ num_tiles,
    MoeDedupEntry* __restrict__ entries) {
    if (blockIdx.x == gridDim.x - 1) {
        dedup_m2_16_block_impl<kWarps, false>(top_ids, total_assignments, num_tiles, entries);
        return;
    }

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int global_group = tid >> 3;  // 8 lanes per 128-element block
    if (global_group >= total_groups) return;

    const u32x8 xv = ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(x) + tid);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);

    const __nv_bfloat162 m0 = __hmax2(__habs2(xp[0]), __habs2(xp[1]));
    const __nv_bfloat162 m1 = __hmax2(__habs2(xp[2]), __habs2(xp[3]));
    const __nv_bfloat162 m2 = __hmax2(__habs2(xp[4]), __habs2(xp[5]));
    const __nv_bfloat162 m3 = __hmax2(__habs2(xp[6]), __habs2(xp[7]));
    const float2 mf = __bfloat1622float2(__hmax2(__hmax2(m0, m1), __hmax2(m2, m3)));
    const uint32_t mask = 0xFFu << (tid & 24);
    float amax = fmaxf(mf.x, mf.y);
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

    constexpr float kInvE4M3Max = 1.0f / MoeConfig::kE4M3Max;
    const float scale = __fmul_rn(fmaxf(amax, MoeConfig::kQuantFloorInput), kInvE4M3Max);
    const float inv_scale = fast_rcp_f32(scale);

    if ((tid & 7) == 0) {
        scales[global_group] = scale;
    }

    auto pack4 = [&](int p0, int p1) -> uint32_t {
        const float2 a = __bfloat1622float2(xp[p0]);
        const float2 b = __bfloat1622float2(xp[p1]);
        return f32x4_to_e4m3fn_x4(
            __fmul_rn(a.x, inv_scale), __fmul_rn(a.y, inv_scale),
            __fmul_rn(b.x, inv_scale), __fmul_rn(b.y, inv_scale));
    };
    reinterpret_cast<uint4*>(q)[tid] =
        make_uint4(pack4(0, 1), pack4(2, 3), pack4(4, 5), pack4(6, 7));
}

// Zero-permute deduplicated gate+up + SiLU-mul + 128-block FP8 quant for M = 2..16
// via portable SM120 Cluster-2 Split-K (__cluster_dims__(2, 1, 1), 512T, 2 CTAs/SM).
// Grid: (4 * 2, M * 8) -> 2x active CTAs on SM120's 188 SMs!
// - Rank 0 handles K-groups 0..7, rank 1 handles K-groups 8..15 -> SMEM ~25.8 KiB -> 2 CTAs/SM
//   WITHOUT MaxShared carveout (leaves ~36 KiB L1 per SM!).
// - Three specialized tiers: count == 1 (broadcast LDS), count = 2..8 (kH=1), count = 9..16
//   (kH=2 bank-free ldmatrix.x4 + 2-pass DSMEM push over unioned s_part).
// - L1::no_allocate.L2::evict_first 256-bit w13 loads (`ld_na_ef_v8_struct`) eliminate L1 pollution.
// - REG <= 64, STACK:0, LOCAL:0.
template <bool kPdlWait, bool kEarlyTrigger = false, bool kTwoTiles = false, bool kPacked32 = false>
__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(512, 2)
void moe_dedup_gate_up_silu_quant_c2_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeDedupEntry* __restrict__ entries,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    // Each router CTA produces a local 16-bit token mask. Encode the
    // second group in the high bit of the destination path (32 * 8 = 256).
    // Keeping A2 pointers uniform avoids carrying two extra addresses
    // across the FP8 accumulation loop.
    constexpr int stride = MoeConfig::kDecodeThreshold * MoeConfig::kTopK;
    static_assert(stride == 128);
    const int path_base = kTwoTiles ? (blockIdx.y & stride) : 0;
    int tile_idx = blockIdx.y;
    if constexpr (kTwoTiles) {
        const int page = tile_idx / stride;
        const int offset = page * stride;
        tile_idx -= offset;
        num_tiles += page;
        entries += offset;
        a1_q += (offset / MoeConfig::kTopK) * MoeConfig::kHiddenSize;
        a1_scales += (offset / MoeConfig::kTopK) * MoeConfig::kHiddenBlocks;
    }
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int kMaxTileM = 16;
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kHalfGroups = kGroups / 2;              // 8
    constexpr int kHalfU4 = kHalfGroups * 8;              // 64 uint4 = 1024 B
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    auto cluster = cg::this_cluster();
    const int kh_k = int(cluster.block_rank());           // 0 = grps 0..7, 1 = grps 8..15
    const int g_blk = blockIdx.x >> 1;                    // intermediate 128-block [0..3]
    const int grp_base = kh_k * kHalfGroups;

    const uint4 ent = ld_global_ca_u4(reinterpret_cast<const uint4*>(entries) + tile_idx);
    const int tile_expert = int(ent.x & 0xFFFFu);
    const int tile_count_init = int(ent.x >> 16);
    const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    // For count <= 8, smem.half.x8 and smem.half.s_part do not overlap, so relaxed arrive at entry
    // suffices (0 extra cluster syncs). For count 9..16, s_x_full16 unions with s_part -> sync post-K.
    if (tile_count_init <= 8) {
        cluster_arrive_relaxed();
    }

    const int warp_k = threadIdx.x >> 5;     // 0..15
    const int is_up_k = warp_k >> 3;         // 0 = gate, 1 = up
    const int sub_warp_k = warp_k & 7;       // 0..7
    const uint4* ap = reinterpret_cast<const uint4*>(
                          w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                           : MoeExpertSoaLayout::kW13GateOffsetBytes))
                      + size_t(g_blk * 128 + sub_warp_k * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                      + kh_k * kHalfU4 + (threadIdx.x & 3) * 2;
    u32x8 cur0 = ld_na_ef_v8_struct(ap + 0);
    u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 0);

    __shared__ uint8_t s_path[kMaxTileM];
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[kMaxTileM][kHalfGroups + 1];    // +1 pad eliminates bank conflicts (576 B)
    __shared__ float s_sw[2][kHalfGroups];                // 64 B
    __shared__ __align__(128) union {
        struct {
            union {
                uint4 s_x_u4[kHalfU4];                    //  1,024 B (count == 1)
                Word s_x_full8[kHalfGroups][8][32];       //  8,192 B (count 2..8)
            } x8;
            float s_part[2][2][8][132];                   // 16,896 B (un-unioned with x8!)
        } half;
        Word s_x_full16[kHalfGroups][16][32];             // 16,384 B (count 9..16)
    } smem;

    if (threadIdx.x == 0) {
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 128;
    if (sw_tid >= 0 && sw_tid < kHalfGroups) {
        const int grp = grp_base + sw_tid;
        s_sw[0][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g_blk * kGroups + grp);
        s_sw[1][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g_blk * kGroups + grp);
    }

    if (tile_count_init == 1) {
        const int tok0 = __ffs(static_cast<int>(ent.y)) - 1;
        if (threadIdx.x == 0) {
            const uint32_t sw0 = (kPacked32 || tok0 < 8) ? ent.z : ent.w;
            const int slot0 = int((sw0 >> (kPacked32 ? 0 : ((tok0 & 7) * 4))) & 7u);
            s_path[0] = uint8_t(path_base | (tok0 << 3) | slot0);
        }
        if (threadIdx.x < kHalfU4) {
            smem.half.x8.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a1_q + uint32_t(tok0) * uint32_t(K)) +
                kh_k * kHalfU4 + threadIdx.x);
        } else if (threadIdx.x < kHalfU4 + kHalfGroups) {
            const int idx = threadIdx.x - kHalfU4;
            s_sx[0][idx] = ld_global_ca_f32(
                a1_scales + uint32_t(tok0) * uint32_t(kGroups) + uint32_t(grp_base + idx));
        }
        __syncthreads();

        const int lane_tid = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        #pragma unroll 1
        for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
            // The down projection can stage router metadata and W2 while
            // the last K group completes. Its A2 reads still wait for us.
            if constexpr (kEarlyTrigger) {
                if (ig == kHalfGroups - 1) pdl_trigger_launch();
            }
            u32x8 nxt0, nxt1;
            if (ig + 1 < kHalfGroups) {
                nxt0 = ld_na_ef_v8_struct(ap + 8);
                nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            run_kgroup_mma_v8_noshuf_c1(smem.half.x8.s_x_u4, ig, cur0, cur1, lane_tid, d0, d1, d2, d3);

            const float sx = s_sx[0][ig];
            const float sw = s_sw[threadIdx.x >> 8][ig];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sx), sw));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sx), sw));

            cur0 = nxt0;
            cur1 = nxt1;
        }

        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int g = blockIdx.x >> 1;
        const int ep_kh = blockIdx.x & 1;
        const int warp = ep_tx >> 5;
        const int is_up = warp >> 3;
        const int sub_warp = warp & 7;
        const int lane = ep_tx & 31;
        const int group_id = (lane >> 2) & 7;
        const int tid = lane & 3;
        const int local_r = sub_warp * 16 + group_id;

        cluster_wait_relaxed();
        if (tid == 0) {
            float* dst_p = (ep_kh == 0)
                               ? &smem.half.s_part[0][is_up][0][0]
                               : cluster.map_shared_rank(&smem.half.s_part[1][is_up][0][0], 0);
            dst_p[local_r] = y0;
            dst_p[local_r + 8] = y1;
        }
        cluster_arrive_release();
        cluster_wait_acquire();
        if constexpr (!kEarlyTrigger) pdl_trigger_launch();

        if (ep_kh == 0 && warp == 0) {
            const int base_idx = lane * 4;
            const float4 g0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][0][0][base_idx]);
            const float4 u0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][1][0][base_idx]);
            const float4 g1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][0][0][base_idx]);
            const float4 u1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][1][0][base_idx]);
            const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
            const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
            const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
            const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            amax = warp_reduce_max(amax);
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
            const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
            const float inv_scale = fast_rcp_f32(scale);
            const int dst_path = int(s_path[0]);
            if (lane == 0) {
                a2_scales[uint32_t(dst_path) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
            }
            const uint32_t packed = f32x4_to_e4m3fn_x4(
                __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
            *reinterpret_cast<uint32_t*>(
                a2_q + uint32_t(dst_path) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
        }
        return;
    }

    // Decode active path_ids[0..tile_count-1] into SMEM for epilogue.
    if (threadIdx.x < (kPacked32 ? 32 : 16) && ((ent.y >> threadIdx.x) & 1u)) {
        const int col = __popc(ent.y & ((1u << threadIdx.x) - 1u));
        const int field = kPacked32 ? col : int(threadIdx.x);
        const uint32_t sw = (field < 8) ? ent.z : ent.w;
        const int slot = int((sw >> ((field & 7) * 4)) & 7u);
        s_path[col] = uint8_t(path_base | (threadIdx.x << 3) | slot);
    }

    if (tile_count_init <= 8) {
        const int sx_tid = threadIdx.x - 160;
        if (sx_tid >= 0 && sx_tid < 8 * kHalfGroups) {
            const int col = sx_tid >> 3;
            const int ig = sx_tid & 7;
            if (col < tile_count_init) {
                const int tok = dedup_tok_from_mask(ent.y, col);
                s_sx[col][ig] = ld_global_ca_f32(
                    a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp_base + ig));
            } else {
                s_sx[col][ig] = 0.0f;
            }
        }
        if (threadIdx.x < tile_count_init * kHalfU4) {
            const int col = threadIdx.x >> 6;          // 0..tile_count-1 (64 uint4/row)
            const int ig = (threadIdx.x >> 3) & 7;     // 0..7
            const int u4_idx = threadIdx.x & 7;        // 0..7
            const int su4 = u4_idx ^ col;
            const int tok = dedup_tok_from_mask(ent.y, col);
            *reinterpret_cast<uint4*>(&smem.half.x8.s_x_full8[ig][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    a1_q + uint32_t(tok) * uint32_t(K) + uint32_t(grp_base + ig) * 128u + uint32_t(u4_idx) * 16u));
        }
        __syncthreads();

        float y_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll 1
        for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
            // The down projection can stage router metadata and W2 while
            // the last K group completes. Its A2 reads still wait for us.
            if constexpr (kEarlyTrigger) {
                if (ig == kHalfGroups - 1) pdl_trigger_launch();
            }
            u32x8 nxt0, nxt1;
            if (ig + 1 < kHalfGroups) {
                nxt0 = ld_na_ef_v8_struct(ap + 8);
                nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            }
            const int lane_tid = threadIdx.x & 3;
            const int group_id_k = (threadIdx.x >> 2) & 7;
            float d[1][4] = {{0}};
            run_kgroup_mma_v8_noshuf<1>(smem.half.x8.s_x_full8[ig], cur0, cur1, group_id_k, lane_tid, d);

            const float sw = s_sw[threadIdx.x >> 8][ig];
            const float sx0 = s_sx[2 * lane_tid][ig];
            const float sx1 = s_sx[2 * lane_tid + 1][ig];
            y_reg[0] = __fadd_rn(y_reg[0], __fmul_rn(__fmul_rn(d[0][0], sx0), sw));
            y_reg[1] = __fadd_rn(y_reg[1], __fmul_rn(__fmul_rn(d[0][1], sx1), sw));
            y_reg[2] = __fadd_rn(y_reg[2], __fmul_rn(__fmul_rn(d[0][2], sx0), sw));
            y_reg[3] = __fadd_rn(y_reg[3], __fmul_rn(__fmul_rn(d[0][3], sx1), sw));

            cur0 = nxt0;
            cur1 = nxt1;
        }

        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int g = blockIdx.x >> 1;
        const int ep_kh = blockIdx.x & 1;
        const int warp = ep_tx >> 5;
        const int is_up = warp >> 3;
        const int sub_warp = warp & 7;
        const int lane = ep_tx & 31;
        const int group_id = (lane >> 2) & 7;
        const int tid = lane & 3;
        const int local_r = sub_warp * 16 + group_id;
        const int tile_count = s_tile_count;

        cluster_wait_relaxed();
        const int c0 = 2 * tid;
        const int c1 = c0 + 1;
        float (*dst_p)[132] = (ep_kh == 0)
                                  ? &smem.half.s_part[0][is_up][0]
                                  : reinterpret_cast<float (*)[132]>(
                                        cluster.map_shared_rank(&smem.half.s_part[1][is_up][0][0], 0));
        if (c0 < tile_count) {
            dst_p[c0][local_r] = y_reg[0];
            dst_p[c0][local_r + 8] = y_reg[2];
        }
        if (c1 < tile_count) {
            dst_p[c1][local_r] = y_reg[1];
            dst_p[c1][local_r + 8] = y_reg[3];
        }
        cluster_arrive_release();
        cluster_wait_acquire();
        if constexpr (!kEarlyTrigger) pdl_trigger_launch();

        if (ep_kh == 0 && warp < tile_count) {
            const int base_idx = lane * 4;
            const float4 g0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][0][warp][base_idx]);
            const float4 u0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][1][warp][base_idx]);
            const float4 g1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][0][warp][base_idx]);
            const float4 u1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][1][warp][base_idx]);
            const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
            const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
            const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
            const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            amax = warp_reduce_max(amax);
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
            const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
            const float inv_scale = fast_rcp_f32(scale);
            const int dst_path = int(s_path[warp]);
            if (lane == 0) {
                a2_scales[uint32_t(dst_path) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
            }
            const uint32_t packed = f32x4_to_e4m3fn_x4(
                __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
            *reinterpret_cast<uint32_t*>(
                a2_q + uint32_t(dst_path) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
        }
        return;
    }

    // Full-tile path (count = 9..16): 16 KiB s_x_full16 + bank-free ldmatrix.x4 (kH = 2).
    const int sx_tid = threadIdx.x - 160;
    if (sx_tid >= 0 && sx_tid < 16 * kHalfGroups) {
        const int col = sx_tid >> 3;
        const int ig = sx_tid & 7;
        if (col < tile_count_init) {
            const int tok = dedup_tok_from_mask(ent.y, col);
            s_sx[col][ig] = ld_global_ca_f32(
                a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp_base + ig));
        } else {
            s_sx[col][ig] = 0.0f;
        }
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = threadIdx.x + it * 512;
        const int col = idx >> 6;          // 0..15 (64 uint4/row)
        const int ig = (idx >> 3) & 7;     // 0..7
        const int u4_idx = idx & 7;        // 0..7
        const int su4 = u4_idx ^ (col & 7);
        if (col < tile_count_init) {
            const int tok = dedup_tok_from_mask(ent.y, col);
            *reinterpret_cast<uint4*>(&smem.s_x_full16[ig][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    a1_q + uint32_t(tok) * uint32_t(K) + uint32_t(grp_base + ig) * 128u + uint32_t(u4_idx) * 16u));
        } else {
            *reinterpret_cast<uint4*>(&smem.s_x_full16[ig][col][su4 * 4]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float y[2][4] = {{0}};

    #pragma unroll 1
    for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
        u32x8 nxt0, nxt1;
        if (ig + 1 < kHalfGroups) {
            nxt0 = ld_na_ef_v8_struct(ap + 8);
            nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
        }
        const int tid_k = threadIdx.x & 3;
        const int group_id_k = (threadIdx.x >> 2) & 7;
        float d[2][4] = {{0}};
        run_kgroup_mma_v8_noshuf<2>(smem.s_x_full16[ig], cur0, cur1, group_id_k, tid_k, d);
        const float sw = s_sw[threadIdx.x >> 8][ig];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float sx0 = s_sx[h * 8 + 2 * tid_k][ig];
            const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][ig];
            y[h][0] = __fadd_rn(y[h][0], __fmul_rn(__fmul_rn(d[h][0], sx0), sw));
            y[h][1] = __fadd_rn(y[h][1], __fmul_rn(__fmul_rn(d[h][1], sx1), sw));
            y[h][2] = __fadd_rn(y[h][2], __fmul_rn(__fmul_rn(d[h][2], sx0), sw));
            y[h][3] = __fadd_rn(y[h][3], __fmul_rn(__fmul_rn(d[h][3], sx1), sw));
        }
        cur0 = nxt0;
        cur1 = nxt1;
    }

    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int g = blockIdx.x >> 1;
    const int ep_kh = blockIdx.x & 1;
    const int warp = ep_tx >> 5;
    const int is_up = warp >> 3;
    const int sub_warp = warp & 7;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = sub_warp * 16 + group_id;
    const int tile_count = s_tile_count;
    const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);

    float (*dst_p)[132] = (ep_kh == 0)
                              ? &smem.half.s_part[0][is_up][0]
                              : reinterpret_cast<float (*)[132]>(
                                    cluster.map_shared_rank(&smem.half.s_part[1][is_up][0][0], 0));

    // Ensure BOTH ranks finished reading unioned smem.s_x_full16 before writing smem.half.s_part.
    cluster_arrive_relaxed();
    cluster_wait_relaxed();

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (h == 1) {
            cluster_arrive_relaxed();
            cluster_wait_relaxed();
        }
        const int c0 = 2 * tid;
        const int c1 = c0 + 1;
        if (h * 8 + c0 < tile_count) {
            dst_p[c0][local_r] = y[h][0];
            dst_p[c0][local_r + 8] = y[h][2];
        }
        if (h * 8 + c1 < tile_count) {
            dst_p[c1][local_r] = y[h][1];
            dst_p[c1][local_r + 8] = y[h][3];
        }
        cluster_arrive_release();
        cluster_wait_acquire();
        if (h == 1) {
            pdl_trigger_launch();
        }
        if (ep_kh == 0 && warp < 8) {
            const int col = h * 8 + warp;
            if (col < tile_count) {
                const int base_idx = lane * 4;
                const float4 g0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][0][warp][base_idx]);
                const float4 u0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][1][warp][base_idx]);
                const float4 g1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][0][warp][base_idx]);
                const float4 u1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][1][warp][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
                const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
                const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
                const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_path = int(s_path[col]);
                if (lane == 0) {
                    a2_scales[uint32_t(dst_path) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + uint32_t(dst_path) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
            }
        }
    }
}

// A complete 128-channel quantization group belongs to one warp. Each rank
// receives two tokens from every K and N partition and computes a warp maximum.
__device__ __forceinline__ void moe_c4_verify_store(
    int count, const uint8_t* paths, float y00, float y01, float y10, float y11,
    uint8_t* a2_q, float* a2_scales) {
    constexpr int kInter = MoeConfig::kIntermediateSize;
    constexpr int kInterGroups = kInter / 128;
    __shared__ __align__(16) float parts[2][2][256]; // [K half][gate/up][token][channel]
    const int rank = blockIdx.x & 3;
    const int g = blockIdx.x >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int owner = lane & 3;
    const int col = (rank >> 1) * 64 + (warp & 3) * 16 + (lane >> 2);
    // Down may start reading W2 now. Its A2 loads still wait for this grid.
    pdl_trigger_launch();
    cluster_wait_relaxed();
    auto cluster = cg::this_cluster();
    if (owner * 2 < count) {
        float* dst = cluster.map_shared_rank(&parts[rank & 1][warp >> 2][col], owner);
        dst[0] = y00;
        dst[8] = y10;
        if (owner * 2 + 1 < count) {
            dst[128] = y01;
            dst[136] = y11;
        }
    }
    cluster_arrive_release();
    cluster_wait_acquire();

    const int token = rank * 2 + warp;
    if (warp < 2 && token < count) {
        const int base_idx = lane * 4;
        const float4 g0 = *reinterpret_cast<const float4*>(&parts[0][0][warp * 128 + base_idx]);
        const float4 u0 = *reinterpret_cast<const float4*>(&parts[0][1][warp * 128 + base_idx]);
        const float4 g1 = *reinterpret_cast<const float4*>(&parts[1][0][warp * 128 + base_idx]);
        const float4 u1 = *reinterpret_cast<const float4*>(&parts[1][1][warp * 128 + base_idx]);
        const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
        const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
        const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
        const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
        const float mx = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
        const float amax = warp_reduce_max(mx);
        const float scale = fmaxf(__fmul_rn(amax, fast_rcp_f32(MoeConfig::kE4M3Max)),
                                  MoeConfig::kQuantFloorHidden);
        const float inv_scale = fast_rcp_f32(scale);
        const int path = int(paths[token]);
        if (lane == 0) a2_scales[path * kInterGroups + g] = scale;
        const uint32_t packed = f32x4_to_e4m3fn_x4(
            __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
            __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
        *reinterpret_cast<uint32_t*>(a2_q + path * kInter + g * 128 + base_idx) = packed;
    }
}

// High-wave-efficiency SM120 256T Cluster-4 (Split-N=2 x Split-K=2) deduplicated gate+up + SiLU + FP8 quant
// for M = 2..8. Grid: dim3(16, M * 8), Block: 256 threads (8 warps: 4 gate + 4 up), 4 CTAs/SM (752 CTAs/wave
// = 2x c2's 376 CTAs/wave -> 0 idle SMs at M=4 and 1 full wave up to U=47 at M=8!).
// - rank = (n_half << 1) | kh: n_half in {0,1} splits each 128-ch block into 64+64; kh in {0,1} splits K 8+8.
// - 1-sided PTX DSMEM push (kh=1 -> kh=0) + 1-float half-block amax exchange (Rank 0 <-> Rank 2) keeps
//   0-ULP bit-exact 128-channel FP8 requantization while quantizing 64+64 channels in parallel.
// - The default variant targets 4 CTAs/SM. AR order keeps up to four extra partial sums alive.
//   Like M=1, each MMA visits a contiguous K=32 slice (quad_transpose_u4), each quarter
//   accumulates four scaled groups and the final sum is (q0 + q1) + (q2 + q3).
template <bool kPdlWait, bool kArOrder, bool kWholeWarp>
__global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, (kArOrder ? 3 : 4))
void moe_dedup_gate_up_silu_quant_c4_256t_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeDedupEntry* __restrict__ entries,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    const int tile_idx = blockIdx.y;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 8;
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kHalfGroups = kGroups / 2;              // 8
    constexpr int kHalfU4 = kHalfGroups * 8;              // 64 uint4 = 1024 B
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    auto cluster = cg::this_cluster();
    const int rank = int(cluster.block_rank());           // 0..3
    const int n_half = rank >> 1;                         // 0 = cols 0..63, 1 = cols 64..127
    const int kh_k = rank & 1;                            // 0 = grps 0..7, 1 = grps 8..15
    const int g_blk = blockIdx.x >> 2;                    // intermediate 128-block [0..3]
    const int grp_base = kh_k * kHalfGroups;

    const uint4 ent = ld_global_ca_u4(reinterpret_cast<const uint4*>(entries) + tile_idx);
    const int tile_expert = int(ent.x & 0xFFFFu);
    const int tile_count_init = int(ent.x >> 16);
    const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    cluster_arrive_relaxed();

    const int warp_k = threadIdx.x >> 5;     // 0..7
    const int is_up_k = warp_k >> 2;         // 0 = gate, 1 = up
    const int sub_warp_k = warp_k & 3;       // 0..3 (4 warps x 16 rows = 64 rows = n_half)
    const uint4* ap = reinterpret_cast<const uint4*>(
                          w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                           : MoeExpertSoaLayout::kW13GateOffsetBytes))
                      + size_t(g_blk * 128 + n_half * 64 + sub_warp_k * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                      + kh_k * kHalfU4 + (threadIdx.x & 3) * 2;
    u32x8 cur0 = ld_na_ef_v8_struct(ap);
    u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);

    __shared__ uint8_t s_path[TILE_M];
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[TILE_M][kHalfGroups + 1];       // 288 B
    __shared__ float s_sw[2][kHalfGroups];                // 64 B
    __shared__ float s_amax[2][TILE_M];                   // 64 B (half-block amax exchange)
    __shared__ __align__(16) union {
        uint4 s_x_u4[kHalfU4];                            // 1,024 B (count == 1)
        Word s_x_full[kHalfGroups][8][32];                // 8,192 B (count 2..8)
    } smem_x;
    __shared__ __align__(16) float s_part[2][2][8][68];   // 8,704 B (64 cols + 4 pad)

    if (threadIdx.x == 0) {
        s_tile_count = tile_count_init;
    }
    if (threadIdx.x < 16 && ((ent.y >> threadIdx.x) & 1u)) {
        const int col = __popc(ent.y & ((1u << threadIdx.x) - 1u));
        const uint32_t sw = (threadIdx.x < 8) ? ent.z : ent.w;
        const int slot = int((sw >> ((threadIdx.x & 7) * 4)) & 7u);
        s_path[col] = uint8_t((threadIdx.x << 3) | slot);
    }
    const int sw_tid = threadIdx.x - 128;
    if (sw_tid >= 0 && sw_tid < kHalfGroups) {
        const int grp = grp_base + sw_tid;
        s_sw[0][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g_blk * kGroups + grp);
        s_sw[1][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g_blk * kGroups + grp);
    }

    if (tile_count_init == 1) {
        const int tok0 = __ffs(static_cast<int>(ent.y)) - 1;
        if (threadIdx.x < kHalfU4) {
            smem_x.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a1_q + uint32_t(tok0) * uint32_t(K)) +
                kh_k * kHalfU4 + threadIdx.x);
        } else if (threadIdx.x < kHalfU4 + kHalfGroups) {
            const int idx = threadIdx.x - kHalfU4;
            s_sx[0][idx] = ld_global_ca_f32(
                a1_scales + uint32_t(tok0) * uint32_t(kGroups) + uint32_t(grp_base + idx));
        }
        __syncthreads();

        const Word* s_x = reinterpret_cast<const Word*>(smem_x.s_x_u4);
        const float* s_sw_my = s_sw[is_up_k];
        const int lane_tid = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;
        float first0 = 0.0f, first1 = 0.0f;

        #pragma unroll 1
        for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
            u32x8 nxt0, nxt1;
            if (ig + 1 < kHalfGroups) {
                nxt0 = ld_na_ef_v8_struct(ap + 8);
                nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            }
            cur0.lo = quad_transpose_u4(cur0.lo, lane_tid);
            cur0.hi = quad_transpose_u4(cur0.hi, lane_tid);
            cur1.lo = quad_transpose_u4(cur1.lo, lane_tid);
            cur1.hi = quad_transpose_u4(cur1.hi, lane_tid);

            const int w_off = ig * 32 + lane_tid;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_e4m3_m16n8k32_reg(cur0.lo.x, cur1.lo.x, cur0.hi.x, cur1.hi.x,
                                  s_x[w_off +  0], s_x[w_off +  4], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.y, cur1.lo.y, cur0.hi.y, cur1.hi.y,
                                  s_x[w_off +  8], s_x[w_off + 12], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.z, cur1.lo.z, cur0.hi.z, cur1.hi.z,
                                  s_x[w_off + 16], s_x[w_off + 20], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.w, cur1.lo.w, cur0.hi.w, cur1.hi.w,
                                  s_x[w_off + 24], s_x[w_off + 28], d0, d1, d2, d3);

            const float sx = s_sx[0][ig];
            const float sw = s_sw_my[ig];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sx), sw));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sx), sw));
            if constexpr (kArOrder) {
                if (ig == kHalfGroups / 2 - 1) {
                    first0 = y0;
                    first1 = y1;
                    y0 = y1 = 0.0f;
                }
            }

            cur0 = nxt0;
            cur1 = nxt1;
        }
        if constexpr (kArOrder) {
            y0 = __fadd_rn(first0, y0);
            y1 = __fadd_rn(first1, y1);
        }

        if constexpr (kWholeWarp) {
            moe_c4_verify_store(1, s_path, y0, 0.0f, y1, 0.0f, a2_q, a2_scales);
            return;
        }
        int ep_tx, ep_bx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(ep_bx));
        const int g = ep_bx >> 2;
        const int ep_rank = ep_bx & 3;
        const int ep_n_half = ep_rank >> 1;
        const int ep_kh = ep_rank & 1;
        const int warp = ep_tx >> 5;
        const int is_up = warp >> 2;
        const int sub_warp = warp & 3;
        const int lane = ep_tx & 31;
        const int group_id = (lane >> 2) & 7;
        const int tid = lane & 3;
        const int local_r = sub_warp * 16 + group_id;
        const int target_rank = ep_n_half * 2;

        cluster_wait_relaxed();
        if (tid == 0) {
            float* dst_p = (ep_kh == 0)
                               ? &s_part[0][is_up][0][0]
                               : cluster.map_shared_rank(&s_part[1][is_up][0][0], target_rank);
            dst_p[local_r] = y0;
            dst_p[local_r + 8] = y1;
        }
        cluster_arrive_release();
        cluster_wait_acquire();

        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        if (ep_kh == 0 && warp == 0 && lane < 16) {
            const int base_idx = lane * 4;
            const float4 g0 = *reinterpret_cast<const float4*>(&s_part[0][0][0][base_idx]);
            const float4 u0 = *reinterpret_cast<const float4*>(&s_part[0][1][0][base_idx]);
            const float4 g1 = *reinterpret_cast<const float4*>(&s_part[1][0][0][base_idx]);
            const float4 u1 = *reinterpret_cast<const float4*>(&s_part[1][1][0][base_idx]);
            h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
            h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
            h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
            h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFu, amax, off));
            }
            if (lane == 0) {
                s_amax[ep_n_half][0] = amax;
                *cluster.map_shared_rank(&s_amax[ep_n_half][0], target_rank ^ 2) = amax;
            }
        }
        cluster_arrive_release();
        cluster_wait_acquire();
        pdl_trigger_launch();

        if (ep_kh == 0 && warp == 0 && lane < 16) {
            const float full_amax = fmaxf(s_amax[0][0], s_amax[1][0]);
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
            const float scale = fmaxf(__fmul_rn(full_amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
            const float inv_scale = fast_rcp_f32(scale);
            const int dst_path = int(s_path[0]);
            if (ep_n_half == 0 && lane == 0) {
                a2_scales[uint32_t(dst_path) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
            }
            const uint32_t packed = f32x4_to_e4m3fn_x4(
                __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
            *reinterpret_cast<uint32_t*>(
                a2_q + uint32_t(dst_path) * uint32_t(kInter) +
                uint32_t(g) * 128u + uint32_t(ep_n_half) * 64u + uint32_t(lane) * 4u) = packed;
        }
        return;
    }

    const int sx_tid = threadIdx.x - 64;
    if (sx_tid >= 0 && sx_tid < TILE_M * kHalfGroups) {
        const int col = sx_tid >> 3;
        const int ig = sx_tid & 7;
        if (col < tile_count_init) {
            const int tok = dedup_tok_from_mask(ent.y, col);
            s_sx[col][ig] = ld_global_ca_f32(
                a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp_base + ig));
        } else {
            s_sx[col][ig] = 0.0f;
        }
    }
    const int total_u4 = tile_count_init * kHalfU4;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = threadIdx.x + it * 256;
        if (idx < total_u4) {
            const int col = idx >> 6;          // 0..tile_count-1
            const int ig = (idx >> 3) & 7;     // 0..7
            const int u4_idx = idx & 7;        // 0..7
            const int su4 = u4_idx ^ col;
            const int tok = dedup_tok_from_mask(ent.y, col);
            *reinterpret_cast<uint4*>(&smem_x.s_x_full[ig][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    a1_q + uint32_t(tok) * uint32_t(K) + uint32_t(grp_base + ig) * 128u + uint32_t(u4_idx) * 16u));
        }
    }
    __syncthreads();

    float y_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float first[4] = {};
    const float* s_sw_my = s_sw[is_up_k];

    #pragma unroll 1
    for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
        u32x8 nxt0, nxt1;
        if (ig + 1 < kHalfGroups) {
            nxt0 = ld_na_ef_v8_struct(ap + 8);
            nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
        }
        const int lane_tid = threadIdx.x & 3;
        const int group_id_k = (threadIdx.x >> 2) & 7;
        float d[1][4] = {{0}};
        run_kgroup_mma_v8<1>(&smem_x.s_x_full[ig][0][0], cur0, cur1, group_id_k, lane_tid, d);

        const float sw = s_sw_my[ig];
        const float sx0 = s_sx[2 * lane_tid][ig];
        const float sx1 = s_sx[2 * lane_tid + 1][ig];
        y_reg[0] = __fadd_rn(y_reg[0], __fmul_rn(__fmul_rn(d[0][0], sx0), sw));
        y_reg[1] = __fadd_rn(y_reg[1], __fmul_rn(__fmul_rn(d[0][1], sx1), sw));
        y_reg[2] = __fadd_rn(y_reg[2], __fmul_rn(__fmul_rn(d[0][2], sx0), sw));
        y_reg[3] = __fadd_rn(y_reg[3], __fmul_rn(__fmul_rn(d[0][3], sx1), sw));
        if constexpr (kArOrder) {
            if (ig == kHalfGroups / 2 - 1) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    first[j] = y_reg[j];
                    y_reg[j] = 0.0f;
                }
            }
        }

        cur0 = nxt0;
        cur1 = nxt1;
    }
    if constexpr (kArOrder) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) y_reg[j] = __fadd_rn(first[j], y_reg[j]);
    }

    if constexpr (kWholeWarp) {
        moe_c4_verify_store(s_tile_count, s_path, y_reg[0], y_reg[1], y_reg[2], y_reg[3],
                            a2_q, a2_scales);
        return;
    }
    int ep_tx, ep_bx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(ep_bx));
    const int g = ep_bx >> 2;
    const int ep_rank = ep_bx & 3;
    const int ep_n_half = ep_rank >> 1;
    const int ep_kh = ep_rank & 1;
    const int warp = ep_tx >> 5;
    const int is_up = warp >> 2;
    const int sub_warp = warp & 3;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = sub_warp * 16 + group_id;
    const int tile_count = s_tile_count;
    const int target_rank = ep_n_half * 2;

    cluster_wait_relaxed();
    const int c0 = 2 * tid;
    const int c1 = c0 + 1;
    float (*dst_p)[68] = (ep_kh == 0)
                             ? &s_part[0][is_up][0]
                             : reinterpret_cast<float (*)[68]>(
                                   cluster.map_shared_rank(&s_part[1][is_up][0][0], target_rank));
    if (c0 < tile_count) {
        dst_p[c0][local_r] = y_reg[0];
        dst_p[c0][local_r + 8] = y_reg[2];
    }
    if (c1 < tile_count) {
        dst_p[c1][local_r] = y_reg[1];
        dst_p[c1][local_r + 8] = y_reg[3];
    }
    cluster_arrive_release();
    cluster_wait_acquire();

    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    if (ep_kh == 0 && warp < tile_count && lane < 16) {
        const int base_idx = lane * 4;
        const float4 g0 = *reinterpret_cast<const float4*>(&s_part[0][0][warp][base_idx]);
        const float4 u0 = *reinterpret_cast<const float4*>(&s_part[0][1][warp][base_idx]);
        const float4 g1 = *reinterpret_cast<const float4*>(&s_part[1][0][warp][base_idx]);
        const float4 u1 = *reinterpret_cast<const float4*>(&s_part[1][1][warp][base_idx]);
        h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
        h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
        h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
        h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
        float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFu, amax, off));
        }
        if (lane == 0) {
            s_amax[ep_n_half][warp] = amax;
            *cluster.map_shared_rank(&s_amax[ep_n_half][warp], target_rank ^ 2) = amax;
        }
    }
    cluster_arrive_release();
    cluster_wait_acquire();
    pdl_trigger_launch();

    if (ep_kh == 0 && warp < tile_count && lane < 16) {
        const float full_amax = fmaxf(s_amax[0][warp], s_amax[1][warp]);
        const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
        const float scale = fmaxf(__fmul_rn(full_amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
        const float inv_scale = fast_rcp_f32(scale);
        const int dst_path = int(s_path[warp]);
        if (ep_n_half == 0 && lane == 0) {
            a2_scales[uint32_t(dst_path) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
        }
        const uint32_t packed = f32x4_to_e4m3fn_x4(
            __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
            __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
        *reinterpret_cast<uint32_t*>(
            a2_q + uint32_t(dst_path) * uint32_t(kInter) +
            uint32_t(g) * 128u + uint32_t(ep_n_half) * 64u + uint32_t(lane) * 4u) = packed;
    }
}

// Zero-permute deduplicated down GEMM for M = 2..16.
// Grid: (16, M * 8). Block: 256 threads (8 warps = 128 output cols/CTA, 4 CTAs/SM).
// Loads each unique expert's w2 ONCE via LDG.E.NA.EFL2.256, multiplies 1..16 active a2_q[path_id]
// tokens (count==1 broadcast fast path, count=2..8 half-tile, count=9..16 bank-free ldmatrix.x4),
// scales by top_weights[path_id], and writes L2-resident full-FP32 down_buf[path_id] (<= 1 MiB
// for M <= 16, 0-ULP bit-exact to moe_decode_down_reduce with zero intermediate BF16 rounding!).
// - Separate s_x_full and s_out (~12.8 KiB -> 4 CTAs/SM without MaxShared, 0 post-K sync).
// - REG <= 64, STACK:0, LOCAL:0, mutable buffers never use __ldg.
template <bool kTwoTiles, bool kPacked32 = false>
__global__ __launch_bounds__(256, 4) void moe_dedup_down_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const float* __restrict__ top_weights,
    const int32_t* __restrict__ num_tiles,
    const MoeDedupEntry* __restrict__ entries,
    float* __restrict__ down_buf) {
    // Each router CTA produces a local 16-bit token mask. Rebase the
    // tensors once so all paths, including count==1, keep the same math.
    int tile_idx = blockIdx.y;
    if constexpr (kTwoTiles) {
        constexpr int stride = MoeConfig::kDecodeThreshold * MoeConfig::kTopK;
        const int page = tile_idx / stride;
        const int offset = page * stride;
        tile_idx -= offset;
        num_tiles += page;
        entries += offset;
        a2_q += offset * MoeConfig::kIntermediateSize;
        a2_scales += offset * MoeConfig::kInterBlocks;
        top_weights += offset;
        down_buf += offset * MoeConfig::kHiddenSize;
    }
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int kMaxTileM = 16;
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const uint4 ent = ld_global_ca_u4(reinterpret_cast<const uint4*>(entries) + tile_idx);
    const int tile_expert = int(ent.x & 0xFFFFu);
    const int tile_count_init = int(ent.x >> 16);
    const uint8_t* w2_e = w2 + size_t(tile_expert) * MoeExpertSoaLayout::kW2ExpertBytes;
    const float* s2_e = w2_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW2ScaleExpertElems;

    __shared__ uint8_t s_path[kMaxTileM];
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[kMaxTileM][kGroups + 1];  // +1 pad eliminates 4-way bank conflicts (320 B)
    __shared__ float s_sw[kGroups];                 // 16 B
    __shared__ float s_wt[kMaxTileM];               // 64 B
    __shared__ __align__(128) union {
        uint4 s_x_u4[kU4PerRow];                    //   512 B (count == 1 broadcast fast path)
        Word s_x_full8[4][8][32];                   // 4,096 B (count 2..8 XOR-swizzled)
        Word s_x_full16[4][16][32];                 // 8,192 B (count 9..16 LDSM.x4 XOR-swizzled)
    } smem_x;
    __shared__ __align__(16) float s_out[8][132];   // 4,224 B (un-unioned -> 0 post-K sync, 4 CTAs/SM!)

    if (threadIdx.x == 0) {
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 72;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[sw_tid] = __ldg(s2_e + blockIdx.x * kGroups + sw_tid);
    }

    if (tile_count_init == 1) {
        const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                            + size_t(blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                            + (threadIdx.x & 3) * 2;
        u32x8 w0_0 = ld_na_ef_v8_struct(a_r0 + 0);
        u32x8 w1_0 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 0);

        const int tok0 = __ffs(static_cast<int>(ent.y)) - 1;
        const uint32_t sw0 = (kPacked32 || tok0 < 8) ? ent.z : ent.w;
        const int p0 = (tok0 << 3) | int((sw0 >> (kPacked32 ? 0 : ((tok0 & 7) * 4))) & 7u);
        if (threadIdx.x == 64) {
            s_path[0] = uint8_t(p0);
            s_wt[0] = ld_global_ca_f32(top_weights + p0);
        }
        pdl_wait_primary();

        if (threadIdx.x < kU4PerRow) {
            smem_x.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a2_q + uint32_t(p0) * uint32_t(K)) + threadIdx.x);
        }
        if (threadIdx.x >= 32 && threadIdx.x < 36) {
            const int grp = threadIdx.x - 32;
            s_sx[0][grp] = ld_global_ca_f32(a2_scales + uint32_t(p0) * uint32_t(kGroups) + uint32_t(grp));
        }
        __syncthreads();

        const int tid_k = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        auto do_grp1 = [&](const u32x8& c0, const u32x8& c1, int grp) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            run_kgroup_mma_v8_noshuf_c1(smem_x.s_x_u4, grp, c0, c1, tid_k, d0, d1, d2, d3);
            const float sxg = s_sx[0][grp];
            const float swg = s_sw[grp];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sxg), swg));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sxg), swg));
        };

        u32x8 w0_1 = ld_na_ef_v8_struct(a_r0 + 8);
        u32x8 w1_1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
        do_grp1(w0_0, w1_0, 0);
        u32x8 w0_2 = ld_na_ef_v8_struct(a_r0 + 16);
        u32x8 w1_2 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 16);
        do_grp1(w0_1, w1_1, 1);
        u32x8 w0_3 = ld_na_ef_v8_struct(a_r0 + 24);
        u32x8 w1_3 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 24);
        do_grp1(w0_2, w1_2, 2);
        do_grp1(w0_3, w1_3, 3);

        pdl_trigger_launch();
        // Zero-sync warp-direct 64B coalesced L2 FP32 store (no SMEM transpose, no epilogue barriers!).
        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int warp = ep_tx >> 5;
        const int lane = ep_tx & 31;
        const float wt = s_wt[0];
        const float v0 = __fmul_rn(y0, wt);
        const float v1 = __fmul_rn(y1, wt);
        const int src_lane = (lane & 7) * 4;
        const float out_lo = __shfl_sync(0xFFFFFFFFu, v0, src_lane);
        const float out_hi = __shfl_sync(0xFFFFFFFFu, v1, src_lane);
        if (lane < 16) {
            const int dst_path = int(s_path[0]);
            down_buf[size_t(dst_path) * N + blockIdx.x * 128 + warp * 16 + lane] =
                (lane < 8) ? out_lo : out_hi;
        }
        return;
    }

    // Decode active path_ids[0..tile_count-1] and pre-finalized top_weights BEFORE pdl_wait_primary().
    if (threadIdx.x < (kPacked32 ? 32 : 16) && ((ent.y >> threadIdx.x) & 1u)) {
        const int col = __popc(ent.y & ((1u << threadIdx.x) - 1u));
        const int field = kPacked32 ? col : int(threadIdx.x);
        const uint32_t sw = (field < 8) ? ent.z : ent.w;
        const int slot = int((sw >> ((field & 7) * 4)) & 7u);
        const int p = (threadIdx.x << 3) | slot;
        s_path[col] = uint8_t(p);
        s_wt[col] = ld_global_ca_f32(top_weights + p);
    }

    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                        + size_t(blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                        + (threadIdx.x & 3) * 2;

    // Issue K-group 0 weight prefetch BEFORE pdl_wait_primary(), and sync s_path/s_wt pre-wait
    // so ent.y/z/w die immediately (zero __fns in staging -> REG<=64, STACK:0!).
    u32x8 cur0 = ld_na_ef_v8_struct(a_r0);
    u32x8 cur1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow);
    __syncthreads();
    pdl_wait_primary();

    if (tile_count_init <= 8) {
        const int sx_tid = threadIdx.x - 32;
        if (sx_tid >= 0 && sx_tid < 8 * kGroups) {
            const int col = sx_tid >> 2;
            const int grp = sx_tid & 3;
            s_sx[col][grp] = (col < tile_count_init)
                                 ? ld_global_ca_f32(
                                       a2_scales +
                                       uint32_t(s_path[col]) * uint32_t(kGroups) +
                                       uint32_t(grp))
                                 : 0.0f;
        }
        if (threadIdx.x < tile_count_init * kU4PerRow) {
            const int col = threadIdx.x >> 5;
            const int grp = (threadIdx.x >> 3) & 3;
            const int u4_idx = threadIdx.x & 7;
            const int su4 = u4_idx ^ col;
            const int p = int(s_path[col]);
            *reinterpret_cast<uint4*>(&smem_x.s_x_full8[grp][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    a2_q + uint32_t(p) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
        }
        __syncthreads();

        float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                nxt0 = ld_na_ef_v8_struct(a_r0 + 8);
                nxt1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
            }
            const int group_id_k = (threadIdx.x >> 2) & 7;
            const int tid_k = threadIdx.x & 3;
            float d[1][4] = {{0}};
            run_kgroup_mma_v8_noshuf<1>(smem_x.s_x_full8[grp], cur0, cur1, group_id_k, tid_k, d);
            const float swg = s_sw[grp];
            const float sx0 = s_sx[2 * tid_k][grp];
            const float sx1 = s_sx[2 * tid_k + 1][grp];
            y[0] = __fadd_rn(y[0], __fmul_rn(__fmul_rn(d[0][0], sx0), swg));
            y[1] = __fadd_rn(y[1], __fmul_rn(__fmul_rn(d[0][1], sx1), swg));
            y[2] = __fadd_rn(y[2], __fmul_rn(__fmul_rn(d[0][2], sx0), swg));
            y[3] = __fadd_rn(y[3], __fmul_rn(__fmul_rn(d[0][3], sx1), swg));
            cur0 = nxt0;
            cur1 = nxt1;
        }

        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int warp = ep_tx >> 5;
        const int lane = ep_tx & 31;
        const int group_id = (lane >> 2) & 7;
        const int tid = lane & 3;
        const int local_r = warp * 16 + group_id;
        const int tile_count = s_tile_count;
        const int col_base = blockIdx.x * 128;

        const int c0 = 2 * tid;
        const int c1 = c0 + 1;
        if (c0 < tile_count) {
            const float wt0 = s_wt[c0];
            s_out[c0][local_r] = __fmul_rn(y[0], wt0);
            s_out[c0][local_r + 8] = __fmul_rn(y[2], wt0);
        }
        if (c1 < tile_count) {
            const float wt1 = s_wt[c1];
            s_out[c1][local_r] = __fmul_rn(y[1], wt1);
            s_out[c1][local_r + 8] = __fmul_rn(y[3], wt1);
        }
        __syncthreads();
        pdl_trigger_launch();

        // 1 warp per active token in tile: 32 lanes x 16B = 512B = 128 floats in 1 coalesced STG.E.128!
        if (warp < tile_count) {
            const int dst_path = int(s_path[warp]);
            const uint4 v = *reinterpret_cast<const uint4*>(&s_out[warp][lane * 4]);
            reinterpret_cast<uint4*>(down_buf + size_t(dst_path) * N + col_base)[lane] = v;
        }
        return;
    }

    // Full-tile path (count = 9..16): 8 KiB s_x_full16 + zero-shuffle LDS.128 + 2-pass FP32 epilogue.
    #pragma unroll 1
    for (int it = 0; it < 2; ++it) {
        const int idx = threadIdx.x + it * 256;
        const int grp = idx >> 7;
        const int col = (idx >> 3) & 15;
        const int u4_idx = idx & 7;
        const int su4 = u4_idx ^ (col & 7);
        if (col < tile_count_init) {
            const int p = int(s_path[col]);
            *reinterpret_cast<uint4*>(&smem_x.s_x_full16[grp][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    a2_q + uint32_t(p) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
        } else {
            *reinterpret_cast<uint4*>(&smem_x.s_x_full16[grp][col][su4 * 4]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (threadIdx.x < 16 * kGroups) {
        const int col = threadIdx.x >> 2;
        const int grp = threadIdx.x & 3;
        s_sx[col][grp] = (col < tile_count_init)
                             ? ld_global_ca_f32(
                                   a2_scales +
                                   uint32_t(s_path[col]) * uint32_t(kGroups) +
                                   uint32_t(grp))
                             : 0.0f;
    }
    __syncthreads();

    float y[2][4] = {{0}};
    #pragma unroll 1
    for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
        u32x8 nxt0, nxt1;
        if (grp + 1 < kGroups) {
            nxt0 = ld_na_ef_v8_struct(a_r0 + 8);
            nxt1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
        }
        const int tid_k = threadIdx.x & 3;
        const int group_id_k = (threadIdx.x >> 2) & 7;
        const int su4_lo = (tid_k * 2 + 0) ^ group_id_k;
        const int su4_hi = (tid_k * 2 + 1) ^ group_id_k;
        const float swg = s_sw[grp];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 bx_lo = *reinterpret_cast<const uint4*>(&smem_x.s_x_full16[grp][h * 8 + group_id_k][su4_lo * 4]);
            const uint4 bx_hi = *reinterpret_cast<const uint4*>(&smem_x.s_x_full16[grp][h * 8 + group_id_k][su4_hi * 4]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_e4m3_m16n8k32_reg(cur0.lo.x, cur1.lo.x, cur0.hi.x, cur1.hi.x, bx_lo.x, bx_hi.x, d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.y, cur1.lo.y, cur0.hi.y, cur1.hi.y, bx_lo.y, bx_hi.y, d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.z, cur1.lo.z, cur0.hi.z, cur1.hi.z, bx_lo.z, bx_hi.z, d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.w, cur1.lo.w, cur0.hi.w, cur1.hi.w, bx_lo.w, bx_hi.w, d0, d1, d2, d3);
            const float sx0 = s_sx[h * 8 + 2 * tid_k][grp];
            const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][grp];
            y[h][0] = __fadd_rn(y[h][0], __fmul_rn(__fmul_rn(d0, sx0), swg));
            y[h][1] = __fadd_rn(y[h][1], __fmul_rn(__fmul_rn(d1, sx1), swg));
            y[h][2] = __fadd_rn(y[h][2], __fmul_rn(__fmul_rn(d2, sx0), swg));
            y[h][3] = __fadd_rn(y[h][3], __fmul_rn(__fmul_rn(d3, sx1), swg));
        }
        cur0 = nxt0;
        cur1 = nxt1;
    }

    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int warp = ep_tx >> 5;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = warp * 16 + group_id;
    const int tile_count = s_tile_count;
    const int col_base = blockIdx.x * 128;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (h == 1) __syncthreads();
        const int c0 = 2 * tid;
        const int c1 = c0 + 1;
        const int gc0 = h * 8 + c0;
        const int gc1 = gc0 + 1;
        if (gc0 < tile_count) {
            const float wt0 = s_wt[gc0];
            s_out[c0][local_r] = __fmul_rn(y[h][0], wt0);
            s_out[c0][local_r + 8] = __fmul_rn(y[h][2], wt0);
        }
        if (gc1 < tile_count) {
            const float wt1 = s_wt[gc1];
            s_out[c1][local_r] = __fmul_rn(y[h][1], wt1);
            s_out[c1][local_r + 8] = __fmul_rn(y[h][3], wt1);
        }
        __syncthreads();
        if (h == 1) {
            pdl_trigger_launch();
        }
        const int col = h * 8 + warp;
        if (col < tile_count) {
            const int dst_path = int(s_path[col]);
            const uint4 v = *reinterpret_cast<const uint4*>(&s_out[warp][lane * 4]);
            reinterpret_cast<uint4*>(down_buf + size_t(dst_path) * N + col_base)[lane] = v;
        }
    }
}

// Deterministic contiguous 8-slot full-FP32 -> BF16 reduction for L2-resident [M, 8, 2048] FP32.
// 0-ULP bit-exact to moe_decode_down_reduce (strict left-to-right k=0..7 __fadd_rn, single BF16
// round at output). Zero atomics, zero SMEM, zero barriers, streaming 2-row 256-bit loads
// (REG<=40, 100% occupancy) + coalesced 16B STG.E.128.
// Grid: (M, 256 / Threads). Each thread reduces eight columns.
template <bool kPdlWait, int Threads = 64>
__global__ __launch_bounds__(Threads) void moe_dedup_reduce_v8_kernel(
    const float* __restrict__ down_buf,
    __nv_bfloat16* __restrict__ routed_out) {
    constexpr int N = MoeConfig::kHiddenSize;  // 2048
    constexpr int K = MoeConfig::kTopK;        // 8
    constexpr int kV8Stride = N / 8;           // 256 u32x8 (256 * 8 floats)/row

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    const int token = blockIdx.x;
    const int col_v8 = blockIdx.y * Threads + threadIdx.x;  // 0..255

    const u32x8* base = reinterpret_cast<const u32x8*>(down_buf) +
                        size_t(token) * K * kV8Stride + col_v8;
    u32x8 r0 = ld_global_ef_l2ef_v8(base + 0 * kV8Stride);
    u32x8 r1 = ld_global_ef_l2ef_v8(base + 1 * kV8Stride);

    float acc[8];
    {
        const float* f0 = reinterpret_cast<const float*>(&r0);
        const float* f1 = reinterpret_cast<const float*>(&r1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __fadd_rn(f0[i], f1[i]);
        }
    }
    #pragma unroll
    for (int k = 2; k < K; k += 2) {
        const u32x8 ra = ld_global_ef_l2ef_v8(base + size_t(k) * kV8Stride);
        const u32x8 rb = ld_global_ef_l2ef_v8(base + size_t(k + 1) * kV8Stride);
        const float* fa = reinterpret_cast<const float*>(&ra);
        const float* fb = reinterpret_cast<const float*>(&rb);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __fadd_rn(acc[i], fa[i]);
            acc[i] = __fadd_rn(acc[i], fb[i]);
        }
    }

    uint4 out_v;
    __nv_bfloat162* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        out_pairs[p] = __floats2bfloat162_rn(acc[2 * p + 0], acc[2 * p + 1]);
    }
    reinterpret_cast<uint4*>(routed_out)[size_t(token) * kV8Stride + col_v8] = out_v;
}

// Fallback when routed_out is not 16B aligned (still uses 32B L2-aligned FP32 down_buf).
__global__ __launch_bounds__(64) void moe_dedup_reduce_v4_kernel(
    const float* __restrict__ down_buf,
    __nv_bfloat16* __restrict__ routed_out) {
    constexpr int N = MoeConfig::kHiddenSize;  // 2048
    constexpr int K = MoeConfig::kTopK;        // 8
    constexpr int kV8Stride = N / 8;           // 256 u32x8/row

    const int token = blockIdx.x;
    const int col_v8 = blockIdx.y * 64 + threadIdx.x;  // 0..255

    const u32x8* base = reinterpret_cast<const u32x8*>(down_buf) +
                        size_t(token) * K * kV8Stride + col_v8;
    u32x8 r0 = ld_global_ef_l2ef_v8(base + 0 * kV8Stride);
    u32x8 r1 = ld_global_ef_l2ef_v8(base + 1 * kV8Stride);

    float acc[8];
    {
        const float* f0 = reinterpret_cast<const float*>(&r0);
        const float* f1 = reinterpret_cast<const float*>(&r1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __fadd_rn(f0[i], f1[i]);
        }
    }
    #pragma unroll
    for (int k = 2; k < K; k += 2) {
        const u32x8 ra = ld_global_ef_l2ef_v8(base + size_t(k) * kV8Stride);
        const u32x8 rb = ld_global_ef_l2ef_v8(base + size_t(k + 1) * kV8Stride);
        const float* fa = reinterpret_cast<const float*>(&ra);
        const float* fb = reinterpret_cast<const float*>(&rb);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = __fadd_rn(acc[i], fa[i]);
            acc[i] = __fadd_rn(acc[i], fb[i]);
        }
    }

    __nv_bfloat16* dst = routed_out + size_t(token) * N + size_t(col_v8) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = __float2bfloat16_rn(acc[i]);
    }
}

// Small-M deduplicated gate+up + fused SiLU-mul + 128-block FP8 quant (TILE_M = 8).
// Grid: (4, max_tiles). Block: 1024 threads (32 warps: intra-CTA Split-K=2 x gate/up split).
// Designed for small-M decode & MTP verify (M = 2..12):
// - 32 warps/SM (67% occupancy even when active CTAs < 188 or on sparse tail waves).
// - Sparse L2-cached preload of ONLY active rows (col < tile_count): 0 zero-fill traffic,
//   <= 1 load/thread, overlapped with immediate 256-bit weight prefetch.
// - Zero barriers inside the 8-group K-loop; REG <= 64, STACK:0, LOCAL:0.
template <bool kPdlWait>
__global__ __launch_bounds__(1024, 1) void moe_grouped_gate_up_silu_quant_tile8_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int tile_idx = blockIdx.y;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 8;
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kHalfGroups = kGroups / 2;              // 8
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    // Issue K-group 0 weight prefetch immediately so DRAM latency overlaps metadata + a1_q load.
    const int warp_k = threadIdx.x >> 5;     // 0..31
    const int is_up_k = warp_k >> 4;         // 0 = gate, 1 = up
    const int kh_k = (warp_k >> 3) & 1;      // 0 = grps 0..7, 1 = grps 8..15
    const int sub_warp_k = warp_k & 7;       // 0..7
    const uint4* ap = reinterpret_cast<const uint4*>(
                          w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                           : MoeExpertSoaLayout::kW13GateOffsetBytes))
                      + size_t(blockIdx.x * 128 + sub_warp_k * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                      + kh_k * (kHalfGroups * 8) + (threadIdx.x & 3) * 2;
    u32x8 cur0 = ld_na_ef_v8_struct(ap);
    u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);

    __shared__ int32_t s_tok[TILE_M];
    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[TILE_M][kGroups + 1];  // +1 pad eliminates bank conflicts
    __shared__ float s_sw[2][kGroups];
    __shared__ __align__(16) union {
        uint4 s_x_u4[kU4PerRow];                 // 2,048 B (count == 1 broadcast fast path)
        Word s_x_full[16][8][32];                // 16,384 B (all 16 K-groups x 8 rows)
    } smem_x;
    __shared__ __align__(16) float s_part[2][2][8][132];  // 16,896 B (un-unioned -> 0 post-K sync!)

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 256;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        const int g = blockIdx.x;
        s_sw[0][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g * kGroups + sw_tid);
        s_sw[1][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g * kGroups + sw_tid);
    }

    if (tile_count_init == 1) {
        const int tok0 = ld_global_ca_i32(sorted_tok_ids + tile_start_init);
        if (threadIdx.x < kU4PerRow) {
            smem_x.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a1_q + uint32_t(tok0) * uint32_t(K)) + threadIdx.x);
        } else if (threadIdx.x < kU4PerRow + kGroups) {
            const int idx = threadIdx.x - kU4PerRow;
            s_sx[0][idx] = ld_global_ca_f32(a1_scales + uint32_t(tok0) * uint32_t(kGroups) + uint32_t(idx));
        }
        __syncthreads();

        const float* s_sw_my = s_sw[is_up_k];
        const int lane_tid = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        #pragma unroll 1
        for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
            u32x8 nxt0, nxt1;
            if (ig + 1 < kHalfGroups) {
                nxt0 = ld_na_ef_v8_struct(ap + 8);
                nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            }
            const int grp = kh_k * kHalfGroups + ig;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            run_kgroup_mma_v8_noshuf_c1(smem_x.s_x_u4, grp, cur0, cur1, lane_tid, d0, d1, d2, d3);

            const float sx = s_sx[0][grp];
            const float sw = s_sw_my[grp];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sx), sw));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sx), sw));

            cur0 = nxt0;
            cur1 = nxt1;
        }

        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int g = blockIdx.x;
        const int warp = ep_tx >> 5;
        const int is_up = warp >> 4;
        const int kh = (warp >> 3) & 1;
        const int sub_warp = warp & 7;
        const int lane = ep_tx & 31;
        const int group_id = (lane >> 2) & 7;
        const int tid = lane & 3;
        const int local_r = sub_warp * 16 + group_id;

        if (tid == 0) {
            s_part[is_up][kh][0][local_r] = y0;
            s_part[is_up][kh][0][local_r + 8] = y1;
        }
        __syncthreads();
        pdl_trigger_launch();

        if (warp == 0) {
            const int base_idx = lane * 4;
            const float4 g0 = *reinterpret_cast<const float4*>(&s_part[0][0][0][base_idx]);
            const float4 g1 = *reinterpret_cast<const float4*>(&s_part[0][1][0][base_idx]);
            const float4 u0 = *reinterpret_cast<const float4*>(&s_part[1][0][0][base_idx]);
            const float4 u1 = *reinterpret_cast<const float4*>(&s_part[1][1][0][base_idx]);
            const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
            const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
            const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
            const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            amax = warp_reduce_max(amax);
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
            const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
            const float inv_scale = fast_rcp_f32(scale);
            const int dst_row = s_tile_start;
            if (lane == 0) {
                a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
            }
            const uint32_t packed = f32x4_to_e4m3fn_x4(
                __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
            *reinterpret_cast<uint32_t*>(
                a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
        }
        return;
    }

    if (threadIdx.x < TILE_M) {
        s_tok[threadIdx.x] = (threadIdx.x < tile_count_init)
                                 ? ld_global_ca_i32(sorted_tok_ids + tile_start_init + threadIdx.x)
                                 : -1;
    }
    __syncthreads();

    // Sparse L2-cached preload of ONLY active rows (col < tile_count, <= 1 load/thread).
    const int tc = s_tile_count;
    const int total_u4 = tc * kU4PerRow;
    if (threadIdx.x < total_u4) {
        const int col = threadIdx.x >> 7;         // 0..tc-1
        const int grp = (threadIdx.x >> 3) & 15;  // 0..15
        const int u4_idx = threadIdx.x & 7;       // 0..7
        const int su4 = u4_idx ^ col;
        const int row = s_tok[col];
        *reinterpret_cast<uint4*>(&smem_x.s_x_full[grp][col][su4 * 4]) =
            ld_global_ca_u4(reinterpret_cast<const uint4*>(
                a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
    }
    if (threadIdx.x < TILE_M * kGroups) {
        const int col = threadIdx.x >> 4;
        const int grp = threadIdx.x & 15;
        const int tok = s_tok[col];
        s_sx[col][grp] = (tok >= 0)
                             ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
                             : 0.0f;
    }
    __syncthreads();

    float y_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* s_sw_my = s_sw[is_up_k];

    #pragma unroll 1
    for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
        u32x8 nxt0, nxt1;
        if (ig + 1 < kHalfGroups) {
            nxt0 = ld_na_ef_v8_struct(ap + 8);
            nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
        }
        const int grp = kh_k * kHalfGroups + ig;
        const int lane_tid = threadIdx.x & 3;
        const int group_id_k = (threadIdx.x >> 2) & 7;
        float d[1][4] = {{0}};
        run_kgroup_mma_v8_noshuf<1>(smem_x.s_x_full[grp], cur0, cur1, group_id_k, lane_tid, d);

        const float sw = s_sw_my[grp];
        const float sx0 = s_sx[2 * lane_tid][grp];
        const float sx1 = s_sx[2 * lane_tid + 1][grp];
        y_reg[0] = __fadd_rn(y_reg[0], __fmul_rn(__fmul_rn(d[0][0], sx0), sw));
        y_reg[1] = __fadd_rn(y_reg[1], __fmul_rn(__fmul_rn(d[0][1], sx1), sw));
        y_reg[2] = __fadd_rn(y_reg[2], __fmul_rn(__fmul_rn(d[0][2], sx0), sw));
        y_reg[3] = __fadd_rn(y_reg[3], __fmul_rn(__fmul_rn(d[0][3], sx1), sw));

        cur0 = nxt0;
        cur1 = nxt1;
    }

    // Re-read threadIdx.x in epilogue so K-loop stays spill-free (REG <= 64, STACK:0).
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int g = blockIdx.x;
    const int warp = ep_tx >> 5;
    const int is_up = warp >> 4;
    const int kh = (warp >> 3) & 1;
    const int sub_warp = warp & 7;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = sub_warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;

    const int c0 = 2 * tid;
    const int c1 = c0 + 1;
    if (c0 < tile_count) {
        s_part[is_up][kh][c0][local_r] = y_reg[0];
        s_part[is_up][kh][c0][local_r + 8] = y_reg[2];
    }
    if (c1 < tile_count) {
        s_part[is_up][kh][c1][local_r] = y_reg[1];
        s_part[is_up][kh][c1][local_r + 8] = y_reg[3];
    }
    __syncthreads();
    pdl_trigger_launch();

    if (warp < tile_count) {
        const int base_idx = lane * 4;
        const float4 g0 = *reinterpret_cast<const float4*>(&s_part[0][0][warp][base_idx]);
        const float4 g1 = *reinterpret_cast<const float4*>(&s_part[0][1][warp][base_idx]);
        const float4 u0 = *reinterpret_cast<const float4*>(&s_part[1][0][warp][base_idx]);
        const float4 u1 = *reinterpret_cast<const float4*>(&s_part[1][1][warp][base_idx]);
        const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
        const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
        const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
        const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
        float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
        amax = warp_reduce_max(amax);
        const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
        const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
        const float inv_scale = fast_rcp_f32(scale);
        const int dst_row = tile_start + warp;
        if (lane == 0) {
            a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
        }
        const uint32_t packed = f32x4_to_e4m3fn_x4(
            __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
            __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
        *reinterpret_cast<uint32_t*>(
            a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
    }
}

// Dedicated small-M deduplicated down GEMM (TILE_M = 8).
// Grid: (16, max_tiles). Block: 256 threads (8 warps = 128 output rows/CTA).
// - Immediate 2-group L1+L2 evict-first 256-bit weight prefetch (4 in flight before a2_q load).
// - Dedicated count == 1 fast path with broadcast LDS + zero-sync warp-direct 32B store!
// - Un-unioned s_out eliminates post-K-loop sync (SMEM ~7.6 KB -> 4 CTAs/SM).
// - REG <= 64, STACK:0, LOCAL:0.
__global__ __launch_bounds__(256, 4) void moe_grouped_down_tile8_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 8;
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const uint8_t* w2_e = w2 + size_t(tile_expert) * MoeExpertSoaLayout::kW2ExpertBytes;
    const float* s2_e = w2_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW2ScaleExpertElems;

    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[TILE_M][kGroups + 1];  // +1 pad eliminates 4-way bank conflicts
    __shared__ float s_sw[kGroups];
    __shared__ float s_wt[TILE_M];
    __shared__ __align__(32) union {
        uint4 s_x_u4[kU4PerRow];       // 512 B (count == 1 broadcast fast path)
        Word s_x_full[4][8][32];       // 4,096 B (all 4 K-groups x 8 rows, XOR swizzled)
    } smem_x;
    __shared__ __align__(32) __nv_bfloat16 s_out[8][144];  // 2,304 B (un-unioned -> 0 post-K sync!)

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 72;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[sw_tid] = __ldg(s2_e + blockIdx.x * kGroups + sw_tid);
    }

    if (tile_count_init == 1) {
        const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                            + size_t(blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                            + (threadIdx.x & 3) * 2;
        u32x8 w0_0 = ld_na_ef_v8_struct(a_r0 + 0);
        u32x8 w1_0 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 0);
        u32x8 w0_1 = ld_na_ef_v8_struct(a_r0 + 8);
        u32x8 w1_1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);

        if (threadIdx.x == 64) {
            s_wt[0] = ld_global_ca_f32(sorted_weights + tile_start_init);
        }
        pdl_wait_primary();

        if (threadIdx.x < kU4PerRow) {
            smem_x.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a2_q + uint32_t(tile_start_init) * uint32_t(K)) + threadIdx.x);
        }
        if (threadIdx.x >= 32 && threadIdx.x < 36) {
            const int grp = threadIdx.x - 32;
            s_sx[0][grp] = ld_global_ca_f32(a2_scales + uint32_t(tile_start_init) * uint32_t(kGroups) + uint32_t(grp));
        }
        __syncthreads();

        const int tid_k = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        auto do_grp1 = [&](const u32x8& c0, const u32x8& c1, int grp) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            run_kgroup_mma_v8_noshuf_c1(smem_x.s_x_u4, grp, c0, c1, tid_k, d0, d1, d2, d3);
            const float sxg = s_sx[0][grp];
            const float swg = s_sw[grp];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sxg), swg));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sxg), swg));
        };

        do_grp1(w0_0, w1_0, 0);
        u32x8 w0_2 = ld_na_ef_v8_struct(a_r0 + 16);
        u32x8 w1_2 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 16);

        do_grp1(w0_1, w1_1, 1);
        u32x8 w0_3 = ld_na_ef_v8_struct(a_r0 + 24);
        u32x8 w1_3 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 24);
        do_grp1(w0_2, w1_2, 2);
        do_grp1(w0_3, w1_3, 3);

        pdl_trigger_launch();
        // Zero-sync warp-direct 32B coalesced store (no SMEM transpose, no epilogue barriers!).
        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int warp = ep_tx >> 5;
        const int lane = ep_tx & 31;
        const float wt = s_wt[0];
        const uint16_t h0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y0, wt)));
        const uint16_t h1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y1, wt)));
        const int src_lo = (lane & 3) * 8;
        const int src_hi = src_lo + 4;
        const uint16_t a0 = __shfl_sync(0xFFFFFFFFu, h0, src_lo);
        const uint16_t a1 = __shfl_sync(0xFFFFFFFFu, h0, src_hi);
        const uint16_t b0 = __shfl_sync(0xFFFFFFFFu, h1, src_lo);
        const uint16_t b1 = __shfl_sync(0xFFFFFFFFu, h1, src_hi);
        if (lane < 8) {
            const uint32_t packed = (lane < 4)
                                        ? (uint32_t(a0) | (uint32_t(a1) << 16))
                                        : (uint32_t(b0) | (uint32_t(b1) << 16));
            *reinterpret_cast<uint32_t*>(
                down_sorted + size_t(s_tile_start) * N + blockIdx.x * 128 + warp * 16 + lane * 2) = packed;
        }
        return;
    }

    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                        + size_t(blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                        + (threadIdx.x & 3) * 2;
    u32x8 cur0 = ld_na_ef_v8_struct(a_r0);
    u32x8 cur1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow);

    const int wt_tid = threadIdx.x - 64;
    if (wt_tid >= 0 && wt_tid < TILE_M) {
        s_wt[wt_tid] = (wt_tid < tile_count_init)
                           ? ld_global_ca_f32(sorted_weights + tile_start_init + wt_tid)
                           : 0.0f;
    }
    pdl_wait_primary();

    const int sx_tid = threadIdx.x - 32;
    if (sx_tid >= 0 && sx_tid < TILE_M * kGroups) {
        const int col = sx_tid >> 2;
        const int grp = sx_tid & 3;
        s_sx[col][grp] = (col < tile_count_init)
                             ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_init + col) * uint32_t(kGroups) + uint32_t(grp))
                             : 0.0f;
    }
    const uint8_t* tile_a2_q = a2_q + uint32_t(tile_start_init) * uint32_t(K);
    if (threadIdx.x < tile_count_init * kU4PerRow) {
        const int col = threadIdx.x >> 5;
        const int grp = (threadIdx.x >> 3) & 3;
        const int u4_idx = threadIdx.x & 7;
        const int su4 = u4_idx ^ col;
        *reinterpret_cast<uint4*>(&smem_x.s_x_full[grp][col][su4 * 4]) =
            ld_global_ca_u4(reinterpret_cast<const uint4*>(
                tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
    }
    __syncthreads();

    float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
        u32x8 nxt0, nxt1;
        if (grp + 1 < kGroups) {
            nxt0 = ld_na_ef_v8_struct(a_r0 + 8);
            nxt1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
        } else {
            nxt0 = {};
            nxt1 = {};
        }
        int tk;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tk));
        const int group_id_k = (tk >> 2) & 7;
        const int tid_k = tk & 3;
        float d[1][4] = {{0}};
        run_kgroup_mma_v8_noshuf<1>(smem_x.s_x_full[grp], cur0, cur1, group_id_k, tid_k, d);
        const float swg = s_sw[grp];
        const float sx0 = s_sx[2 * tid_k][grp];
        const float sx1 = s_sx[2 * tid_k + 1][grp];
        y[0] = __fadd_rn(y[0], __fmul_rn(__fmul_rn(d[0][0], sx0), swg));
        y[1] = __fadd_rn(y[1], __fmul_rn(__fmul_rn(d[0][1], sx1), swg));
        y[2] = __fadd_rn(y[2], __fmul_rn(__fmul_rn(d[0][2], sx0), swg));
        y[3] = __fadd_rn(y[3], __fmul_rn(__fmul_rn(d[0][3], sx1), swg));
        cur0 = nxt0;
        cur1 = nxt1;
    }

    // Re-read threadIdx.x in epilogue so K-loop stays spill-free (REG <= 64, STACK:0).
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int warp = ep_tx >> 5;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const int col_base = blockIdx.x * 128;

    const int c0 = 2 * tid;
    const int c1 = c0 + 1;
    const float wt0 = (c0 < tile_count) ? s_wt[c0] : 0.0f;
    const float wt1 = (c1 < tile_count) ? s_wt[c1] : 0.0f;
    const __nv_bfloat16 b0_lo = __float2bfloat16_rn(__fmul_rn(y[0], wt0));
    const __nv_bfloat16 b0_hi = __float2bfloat16_rn(__fmul_rn(y[2], wt0));
    const __nv_bfloat16 b1_lo = __float2bfloat16_rn(__fmul_rn(y[1], wt1));
    const __nv_bfloat16 b1_hi = __float2bfloat16_rn(__fmul_rn(y[3], wt1));
    const __nv_bfloat16 p0_lo = __shfl_xor_sync(0xFFFFFFFFu, b0_lo, 4);
    const __nv_bfloat16 p0_hi = __shfl_xor_sync(0xFFFFFFFFu, b0_hi, 4);
    const __nv_bfloat16 p1_lo = __shfl_xor_sync(0xFFFFFFFFu, b1_lo, 4);
    const __nv_bfloat16 p1_hi = __shfl_xor_sync(0xFFFFFFFFu, b1_hi, 4);
    if ((group_id & 1) == 0) {
        if (c0 < tile_count) {
            *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r]) =
                __halves2bfloat162(b0_lo, p0_lo);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r + 8]) =
                __halves2bfloat162(b0_hi, p0_hi);
        }
        if (c1 < tile_count) {
            *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r]) =
                __halves2bfloat162(b1_lo, p1_lo);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r + 8]) =
                __halves2bfloat162(b1_hi, p1_hi);
        }
    }
    __syncthreads();
    pdl_trigger_launch();

    if (ep_tx < tile_count * 8) {
        const int out_r = ep_tx >> 3;   // 0..tile_count-1
        const int out_v8 = ep_tx & 7;   // 0..7 (8 u32x8 = 128 BF16/row)
        const u32x8 v = *reinterpret_cast<const u32x8*>(&s_out[out_r][out_v8 * 16]);
        st_global_v8(
            reinterpret_cast<u32x8*>(down_sorted + size_t(tile_start + out_r) * N + col_base) + out_v8,
            v);
    }
}

template <bool kHalfTile, bool kEarlyTrigger>
__device__ __forceinline__ void moe_grouped_gate_up_silu_quant_tile16_body(
    const uint4* ap,
    u32x8 cur0,
    u32x8 cur1,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales,
    const int32_t& s_tile_start,
    const int32_t& s_tile_count,
    const int32_t (&s_tok)[16],
    float (&s_sx)[16][MoeConfig::kHiddenSize / 128 + 1],
    const float (&s_sw)[2][MoeConfig::kHiddenSize / 128],
    Word (&s_x_full8)[16][8][32],
    Word (&s_x_full16)[16][16][32],
    float (&s_part)[2][2][8][132]) {
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kHalfGroups = kGroups / 2;              // 8
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4
    constexpr int kH = kHalfTile ? 1 : 2;
    const int tile_count_ld = s_tile_count;

    if constexpr (kHalfTile) {
        // Sparse L2-cached preload of ONLY active rows (col < tile_count, <= 1 load/thread).
        const int total_u4 = tile_count_ld * kU4PerRow;
        if (threadIdx.x < total_u4) {
            const int col = threadIdx.x >> 7;
            const int grp = (threadIdx.x >> 3) & 15;
            const int u4_idx = threadIdx.x & 7;
            const int su4 = u4_idx ^ col;
            const int row = s_tok[col];
            *reinterpret_cast<uint4*>(&s_x_full8[grp][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
        }
        if (threadIdx.x < 8 * kGroups) {
            const int col = threadIdx.x >> 4;
            const int grp = threadIdx.x & 15;
            const int tok = s_tok[col];
            s_sx[col][grp] = (tok >= 0)
                                 ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
    } else {
        // Preload ALL 16 K-groups x 16 rows (32 KB, 2 loads/thread; zero-fill inactive rows).
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = threadIdx.x + it * 1024;
            const int col = idx >> 7;          // 0..15
            const int grp = (idx >> 3) & 15;   // 0..15
            const int u4_idx = idx & 7;
            const int su4 = u4_idx ^ (col & 7);
            if (col < tile_count_ld) {
                const int row = s_tok[col];
                *reinterpret_cast<uint4*>(&s_x_full16[grp][col][su4 * 4]) =
                    ld_global_ca_u4(reinterpret_cast<const uint4*>(
                        a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
            } else {
                *reinterpret_cast<uint4*>(&s_x_full16[grp][col][su4 * 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (threadIdx.x < 16 * kGroups) {
            const int col = threadIdx.x >> 4;
            const int grp = threadIdx.x & 15;
            const int tok = s_tok[col];
            s_sx[col][grp] = (tok >= 0)
                                 ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
    }
    __syncthreads();

    float y[kH][4] = {{0}};

    if constexpr (kHalfTile) {
        #pragma unroll 1
        for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
            if constexpr (kEarlyTrigger) {
                if (ig == kHalfGroups - 2) pdl_trigger_launch();
            }
            u32x8 nxt0, nxt1;
            if (ig + 1 < kHalfGroups) {
                nxt0 = ld_na_ef_v8_struct(ap + 8);
                nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            } else {
                nxt0 = {};
                nxt1 = {};
            }
            int tk;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tk));
            const int grp = ((tk >> 8) & 1) * kHalfGroups + ig;
            const int lane_tid = tk & 3;
            const int group_id_k = (tk >> 2) & 7;
            float d[1][4] = {{0}};
            run_kgroup_mma_v8_noshuf<1>(s_x_full8[grp], cur0, cur1, group_id_k, lane_tid, d);

            const float sw = s_sw[tk >> 9][grp];
            const float sx0 = s_sx[2 * lane_tid][grp];
            const float sx1 = s_sx[2 * lane_tid + 1][grp];
            y[0][0] = __fadd_rn(y[0][0], __fmul_rn(__fmul_rn(d[0][0], sx0), sw));
            y[0][1] = __fadd_rn(y[0][1], __fmul_rn(__fmul_rn(d[0][1], sx1), sw));
            y[0][2] = __fadd_rn(y[0][2], __fmul_rn(__fmul_rn(d[0][2], sx0), sw));
            y[0][3] = __fadd_rn(y[0][3], __fmul_rn(__fmul_rn(d[0][3], sx1), sw));

            cur0 = nxt0;
            cur1 = nxt1;
        }
    } else {
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_full16[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);
        #pragma unroll 1
        for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
            if constexpr (kEarlyTrigger) {
                if (ig == kHalfGroups - 2) pdl_trigger_launch();
            }
            u32x8 nxt0, nxt1;
            if (ig + 1 < kHalfGroups) {
                nxt0 = ld_na_ef_v8_struct(ap + 8);
                nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            } else {
                nxt0 = {};
                nxt1 = {};
            }
            int tk;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tk));
            const int grp = ((tk >> 8) & 1) * kHalfGroups + ig;
            const int tid_k = tk & 3;
            cur0.lo = quad_transpose_u4(cur0.lo, tid_k);
            cur0.hi = quad_transpose_u4(cur0.hi, tid_k);
            cur1.lo = quad_transpose_u4(cur1.lo, tid_k);
            cur1.hi = quad_transpose_u4(cur1.hi, tid_k);

            float d[2][4] = {{0}};
            run_kgroup_mma_v8_ldsm2_lean(sx_smem0 + uint32_t(grp * 2048), cur0, cur1, 0u, d);
            const float sw = s_sw[tk >> 9][grp];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float sx0 = s_sx[h * 8 + 2 * tid_k][grp];
                const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][grp];
                y[h][0] = __fadd_rn(y[h][0], __fmul_rn(__fmul_rn(d[h][0], sx0), sw));
                y[h][1] = __fadd_rn(y[h][1], __fmul_rn(__fmul_rn(d[h][1], sx1), sw));
                y[h][2] = __fadd_rn(y[h][2], __fmul_rn(__fmul_rn(d[h][2], sx0), sw));
                y[h][3] = __fadd_rn(y[h][3], __fmul_rn(__fmul_rn(d[h][3], sx1), sw));
            }
            cur0 = nxt0;
            cur1 = nxt1;
        }
    }

    if constexpr (!kHalfTile) {
        __syncthreads();
    }
    if constexpr (!kEarlyTrigger) pdl_trigger_launch();

    // Re-read threadIdx.x in epilogue so K-loop stays spill-free (REG <= 64, STACK:0).
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int g = blockIdx.x;
    const int warp = ep_tx >> 5;
    const int is_up = warp >> 4;
    const int kh = (warp >> 3) & 1;
    const int sub_warp = warp & 7;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = sub_warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);

    // 8-row epilogue passes via separate s_part[2][2][8][132] (0 post-K sync; 1 pass when count <= 8).
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        if constexpr (!kHalfTile) {
            if (h > 0) __syncthreads();
        }
        const int c0 = 2 * tid;
        const int c1 = c0 + 1;
        const int gc0 = h * 8 + c0;
        const int gc1 = gc0 + 1;
        if (gc0 < tile_count) {
            s_part[is_up][kh][c0][local_r] = y[h][0];
            s_part[is_up][kh][c0][local_r + 8] = y[h][2];
        }
        if (gc1 < tile_count) {
            s_part[is_up][kh][c1][local_r] = y[h][1];
            s_part[is_up][kh][c1][local_r + 8] = y[h][3];
        }
        __syncthreads();

        if (warp < 8) {
            const int col = h * 8 + warp;
            if (col < tile_count) {
                const int base_idx = lane * 4;
                const float4 g0 = *reinterpret_cast<const float4*>(&s_part[0][0][warp][base_idx]);
                const float4 g1 = *reinterpret_cast<const float4*>(&s_part[0][1][warp][base_idx]);
                const float4 u0 = *reinterpret_cast<const float4*>(&s_part[1][0][warp][base_idx]);
                const float4 u1 = *reinterpret_cast<const float4*>(&s_part[1][1][warp][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
                const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
                const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
                const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_row = tile_start + col;
                if (lane == 0) {
                    a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
            }
        }
    }
}

// The <=8-row fast path traverses K in a different order. If an expert
// spans multiple contiguous tiles, keep the full tile's arithmetic on its
// zero-padded last tile so path assignment order cannot change the result.
__device__ __forceinline__ bool use_small_tile16(
    const MoeTile* tiles, int tile_idx, int expert, int count) {
    return count <= 8 &&
           (tile_idx == 0 || ld_global_ca_i32(&tiles[tile_idx - 1].expert_id) != expert);
}

// Tiled SM120 FP8 block-scaled grouped gate+up + fused SiLU-mul + 128-block FP8 quant.
// Grid: (4, max_tiles). Block: 1024 threads (32 warps: intra-CTA Split-K=2 x gate/up split).
// TILE_M = 16, high-occupancy 32-warp/SM SM120 design (REG <= 64, STACK:0, LOCAL:0):
// - Immediate K-group 0 L1+L2 evict-first 256-bit weight prefetch before metadata/a1_q staging.
// - Dedicated count == 1 fast path (broadcast LDS, 2 accumulators, 1 sync before K-loop).
// - Separate s_part eliminates post-K-loop __syncthreads() (SMEM ~51 KB << 100 KB).
// - Sparse active-only half-tile (count <= 8) + full-tile LDSM.16.M88.4 (count 9..16).
template <bool kPdlWait, bool kEarlyTrigger = false>
__global__ __launch_bounds__(1024, 1) void moe_grouped_gate_up_silu_quant_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int tile_idx = blockIdx.y;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 16;
    constexpr int K = MoeConfig::kHiddenSize;
    constexpr int kU4PerRow = K / 16;
    constexpr int kGroups = K / 128;
    constexpr int kHalfGroups = kGroups / 2;
    constexpr int kInter = MoeConfig::kIntermediateSize;
    constexpr int kInterGroups = kInter / 128;

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const bool small_tile = use_small_tile16(tiles, tile_idx, tile_expert, tile_count_init);
    const int g = blockIdx.x;
    const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    // Issue K-group 0 weight prefetch immediately before metadata + a1_q staging.
    const int warp_k = threadIdx.x >> 5;
    const int is_up_k = warp_k >> 4;
    const int kh_k = (warp_k >> 3) & 1;
    const int sub_warp_k = warp_k & 7;
    const uint4* ap = reinterpret_cast<const uint4*>(
                          w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                           : MoeExpertSoaLayout::kW13GateOffsetBytes))
                      + size_t(g * 128 + sub_warp_k * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                      + kh_k * (kHalfGroups * 8) + (threadIdx.x & 3) * 2;
    u32x8 cur0 = ld_na_ef_v8_struct(ap);
    u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);

    __shared__ int32_t s_tok[TILE_M];
    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[TILE_M][kGroups + 1];
    __shared__ float s_sw[2][kGroups];
    __shared__ __align__(128) union {
        struct {
            union {
                uint4 s_x_u4[kU4PerRow];         //  2,048 B (count == 1 broadcast fast path)
                Word s_x_full8[16][8][32];       // 16,384 B (kHalfTile: all 16 K-groups x 8 rows)
            } x8;
            float s_part[2][2][8][132];          // 16,896 B (un-unioned with x8 -> 0 post-K sync for count<=8!)
        } half;
        Word s_x_full16[16][16][32];             // 32,768 B (full tile: all 16 K-groups x 16 rows)
    } smem;

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 256;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[0][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g * kGroups + sw_tid);
        s_sw[1][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g * kGroups + sw_tid);
    }

    if (small_tile && tile_count_init == 1) {
        const int tok0 = ld_global_ca_i32(sorted_tok_ids + tile_start_init);
        if (threadIdx.x < kU4PerRow) {
            smem.half.x8.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a1_q + uint32_t(tok0) * uint32_t(K)) + threadIdx.x);
        } else if (threadIdx.x < kU4PerRow + kGroups) {
            const int idx = threadIdx.x - kU4PerRow;
            s_sx[0][idx] = ld_global_ca_f32(a1_scales + uint32_t(tok0) * uint32_t(kGroups) + uint32_t(idx));
        }
        __syncthreads();

        const float* s_sw_my = s_sw[is_up_k];
        const int lane_tid = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        #pragma unroll 1
        for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
            if constexpr (kEarlyTrigger) {
                if (ig == kHalfGroups - 2) pdl_trigger_launch();
            }
            u32x8 nxt0, nxt1;
            if (ig + 1 < kHalfGroups) {
                nxt0 = ld_na_ef_v8_struct(ap + 8);
                nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
            }
            const int grp = kh_k * kHalfGroups + ig;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            run_kgroup_mma_v8_noshuf_c1(smem.half.x8.s_x_u4, grp, cur0, cur1, lane_tid, d0, d1, d2, d3);

            const float sx = s_sx[0][grp];
            const float sw = s_sw_my[grp];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sx), sw));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sx), sw));

            cur0 = nxt0;
            cur1 = nxt1;
        }

        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int g_ep = blockIdx.x;
        const int warp = ep_tx >> 5;
        const int is_up = warp >> 4;
        const int kh = (warp >> 3) & 1;
        const int sub_warp = warp & 7;
        const int lane = ep_tx & 31;
        const int group_id = (lane >> 2) & 7;
        const int tid = lane & 3;
        const int local_r = sub_warp * 16 + group_id;

        if (tid == 0) {
            smem.half.s_part[is_up][kh][0][local_r] = y0;
            smem.half.s_part[is_up][kh][0][local_r + 8] = y1;
        }
        __syncthreads();
        if constexpr (!kEarlyTrigger) pdl_trigger_launch();

        if (warp == 0) {
            const int base_idx = lane * 4;
            const float4 g0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][0][0][base_idx]);
            const float4 g1 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][1][0][base_idx]);
            const float4 u0 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][0][0][base_idx]);
            const float4 u1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][1][0][base_idx]);
            const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
            const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
            const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
            const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            amax = warp_reduce_max(amax);
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
            const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
            const float inv_scale = fast_rcp_f32(scale);
            const int dst_row = s_tile_start;
            if (lane == 0) {
                a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
            }
            const uint32_t packed = f32x4_to_e4m3fn_x4(
                __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
            *reinterpret_cast<uint32_t*>(
                a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
        }
        return;
    }

    if (threadIdx.x < TILE_M) {
        s_tok[threadIdx.x] = (threadIdx.x < tile_count_init)
                                 ? ld_global_ca_i32(sorted_tok_ids + tile_start_init + threadIdx.x)
                                 : -1;
    }
    __syncthreads();

    if (small_tile) {
        moe_grouped_gate_up_silu_quant_tile16_body<true, kEarlyTrigger>(
            ap, cur0, cur1, a1_q, a1_scales, a2_q, a2_scales,
            s_tile_start, s_tile_count, s_tok, s_sx, s_sw,
            smem.half.x8.s_x_full8, smem.s_x_full16, smem.half.s_part);
    } else {
        moe_grouped_gate_up_silu_quant_tile16_body<false, kEarlyTrigger>(
            ap, cur0, cur1, a1_q, a1_scales, a2_q, a2_scales,
            s_tile_start, s_tile_count, s_tok, s_sx, s_sw,
            smem.half.x8.s_x_full8, smem.s_x_full16, smem.half.s_part);
    }
}

template <bool kHalfTile>
__device__ __forceinline__ void moe_grouped_down_body(
    const uint8_t* __restrict__ w2_e,
    int tile_start_ld,
    int tile_count_ld,
    const int32_t& s_tile_start,
    const int32_t& s_tile_count,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted,
    float (&s_sx)[16][MoeConfig::kIntermediateSize / 128 + 1],
    const float (&s_sw)[MoeConfig::kIntermediateSize / 128],
    float (&s_wt)[16],
    Word (&s_x_full8)[4][8][32],
    Word (&s_x_full16)[4][16][32],
    __nv_bfloat16 (&s_out)[16][144]) {
    constexpr int kH = kHalfTile ? 1 : 2;
    constexpr int kRows = kHalfTile ? 8 : 16;
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                        + size_t(blockIdx.x * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                        + (threadIdx.x & 3) * 2;
    const uint8_t* tile_a2_q = a2_q + uint32_t(tile_start_ld) * uint32_t(K);
    float y[kH][4] = {{0}};

    if constexpr (kHalfTile) {
        // Issue K-group 0 weight prefetch immediately before pdl_wait_primary().
        u32x8 cur0 = ld_na_ef_v8_struct(a_r0);
        u32x8 cur1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow);

        const int wt_tid = threadIdx.x - 64;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        pdl_wait_primary();

        const int sx_tid = threadIdx.x - 32;
        if (sx_tid >= 0 && sx_tid < kRows * kGroups) {
            const int col = sx_tid >> 2;
            const int grp = sx_tid & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_ld + col) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
        if (threadIdx.x < tile_count_ld * kU4PerRow) {
            const int col = threadIdx.x >> 5;
            const int grp = (threadIdx.x >> 3) & 3;
            const int u4_idx = threadIdx.x & 7;
            const int su4 = u4_idx ^ col;
            *reinterpret_cast<uint4*>(&s_x_full8[grp][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
        }
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                nxt0 = ld_na_ef_v8_struct(a_r0 + 8);
                nxt1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
            } else {
                nxt0 = {};
                nxt1 = {};
            }
            int tk;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tk));
            const int group_id_k = (tk >> 2) & 7;
            const int tid_k = tk & 3;
            float d[1][4] = {{0}};
            run_kgroup_mma_v8_noshuf<1>(s_x_full8[grp], cur0, cur1, group_id_k, tid_k, d);
            const float swg = s_sw[grp];
            const float sx0 = s_sx[2 * tid_k][grp];
            const float sx1 = s_sx[2 * tid_k + 1][grp];
            y[0][0] = __fadd_rn(y[0][0], __fmul_rn(__fmul_rn(d[0][0], sx0), swg));
            y[0][1] = __fadd_rn(y[0][1], __fmul_rn(__fmul_rn(d[0][1], sx1), swg));
            y[0][2] = __fadd_rn(y[0][2], __fmul_rn(__fmul_rn(d[0][2], sx0), swg));
            y[0][3] = __fadd_rn(y[0][3], __fmul_rn(__fmul_rn(d[0][3], sx1), swg));
            cur0 = nxt0;
            cur1 = nxt1;
        }
    } else {
        // Full tile (9..16 rows): L2-cached preload of ALL 4 K-groups x 16 rows (8 KB = 512 uint4)
        // overlapped with immediate K-group 0 L1::no_allocate.L2::evict_first prefetch + 1-group software prefetch!
        u32x8 cur0 = ld_na_ef_v8_struct(a_r0);
        u32x8 cur1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow);

        const int wt_tid = threadIdx.x - 128;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        pdl_wait_primary();

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = threadIdx.x + it * 256;
            const int grp = idx >> 7;
            const int col = (idx >> 3) & 15;
            const int u4_idx = idx & 7;
            const int su4 = u4_idx ^ (col & 7);
            *reinterpret_cast<uint4*>(&s_x_full16[grp][col][su4 * 4]) =
                (col < tile_count_ld)
                    ? ld_global_ca_u4(reinterpret_cast<const uint4*>(
                          tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u))
                    : make_uint4(0, 0, 0, 0);
        }
        if (threadIdx.x < kRows * kGroups) {
            const int col = threadIdx.x >> 2;
            const int grp = threadIdx.x & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_ld + col) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_full16[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                nxt0 = ld_na_ef_v8_struct(a_r0 + 8);
                nxt1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
            }
            const int tid_k = threadIdx.x & 3;
            cur0.lo = quad_transpose_u4(cur0.lo, tid_k);
            cur0.hi = quad_transpose_u4(cur0.hi, tid_k);
            cur1.lo = quad_transpose_u4(cur1.lo, tid_k);
            cur1.hi = quad_transpose_u4(cur1.hi, tid_k);

            float d[2][4] = {{0}};
            run_kgroup_mma_v8_ldsm2_lean(sx_smem0 + uint32_t(grp * 2048), cur0, cur1, 0u, d);
            const float swg = s_sw[grp];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float sx0 = s_sx[h * 8 + 2 * tid_k][grp];
                const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][grp];
                y[h][0] = __fadd_rn(y[h][0], __fmul_rn(__fmul_rn(d[h][0], sx0), swg));
                y[h][1] = __fadd_rn(y[h][1], __fmul_rn(__fmul_rn(d[h][1], sx1), swg));
                y[h][2] = __fadd_rn(y[h][2], __fmul_rn(__fmul_rn(d[h][2], sx0), swg));
                y[h][3] = __fadd_rn(y[h][3], __fmul_rn(__fmul_rn(d[h][3], sx1), swg));
            }
            cur0 = nxt0;
            cur1 = nxt1;
        }
    }

    // Re-read threadIdx.x / tile metadata in epilogue so K-loop stays spill-free (STACK:0).
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int warp = ep_tx >> 5;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const int col_base = blockIdx.x * 128;

    // Single-pass coalesced 32B (u32x8 = 16 BF16) 256-bit store epilogue via separate s_out[16][144].
    const bool is_even_g = (group_id & 1) == 0;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        const int c0 = h * 8 + 2 * tid;
        const int c1 = c0 + 1;
        const float w0 = (c0 < tile_count) ? s_wt[c0] : 0.0f;
        const float w1 = (c1 < tile_count) ? s_wt[c1] : 0.0f;
        const __nv_bfloat16 b0_lo = __float2bfloat16_rn(__fmul_rn(y[h][0], w0));
        const __nv_bfloat16 b0_hi = __float2bfloat16_rn(__fmul_rn(y[h][2], w0));
        const __nv_bfloat16 b1_lo = __float2bfloat16_rn(__fmul_rn(y[h][1], w1));
        const __nv_bfloat16 b1_hi = __float2bfloat16_rn(__fmul_rn(y[h][3], w1));
        const __nv_bfloat16 p0_lo = __shfl_xor_sync(0xFFFFFFFFu, b0_lo, 4);
        const __nv_bfloat16 p0_hi = __shfl_xor_sync(0xFFFFFFFFu, b0_hi, 4);
        const __nv_bfloat16 p1_lo = __shfl_xor_sync(0xFFFFFFFFu, b1_lo, 4);
        const __nv_bfloat16 p1_hi = __shfl_xor_sync(0xFFFFFFFFu, b1_hi, 4);
        if (is_even_g) {
            if (c0 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r]) =
                    __halves2bfloat162(b0_lo, p0_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r + 8]) =
                    __halves2bfloat162(b0_hi, p0_hi);
            }
            if (c1 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r]) =
                    __halves2bfloat162(b1_lo, p1_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r + 8]) =
                    __halves2bfloat162(b1_hi, p1_hi);
            }
        }
    }
    __syncthreads();
    pdl_trigger_launch();

    if (ep_tx < tile_count * 8) {
        const int out_r = ep_tx >> 3;   // 0..15 (16 rows x 8 u32x8 = 128 threads)
        const int out_v8 = ep_tx & 7;   // 0..7 (8 u32x8 = 128 BF16/row)
        const u32x8 v = *reinterpret_cast<const u32x8*>(&s_out[out_r][out_v8 * 16]);
        st_global_v8(
            reinterpret_cast<u32x8*>(down_sorted + size_t(tile_start + out_r) * N + col_base) + out_v8,
            v);
    }
}

// Tiled SM120 FP8 block-scaled grouped down GEMM (TILE_M = 16).
// Grid: (16, max_tiles). Block: 256 threads (8 warps = 128 output rows/CTA).
// High-occupancy 4-CTA/SM design (REG <= 64, STACK:0, LOCAL:0, SMEM ~13.5 KB -> 4 CTAs/SM):
// - Immediate L1+L2 evict-first 256-bit K-group 0 weight prefetch before any __syncthreads().
// - Dedicated count == 1 fast path (broadcast LDS + zero-sync warp-direct 32B store!).
// - Half-tile (count 2..8): 2-group lookahead unrolled 4-K-group loop (0 post-K sync).
// - Full-tile (count 9..16): 8 KB L2-cached preload + LDSM.16.M88.4 + 1-group prefetch.
__global__ __launch_bounds__(256, 4) void moe_grouped_down_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted) {
    const int tile_idx = blockIdx.y;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 16;
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const bool small_tile = use_small_tile16(tiles, tile_idx, tile_expert, tile_count_init);
    const int n_block = blockIdx.x;                  // 0..15 (128 output cols/CTA)
    const uint8_t* w2_e = w2 + size_t(tile_expert) * MoeExpertSoaLayout::kW2ExpertBytes;
    const float* s2_e = w2_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW2ScaleExpertElems;

    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[TILE_M][kGroups + 1];  // +1 pad eliminates 4-way bank conflicts
    __shared__ float s_sw[kGroups];
    __shared__ float s_wt[TILE_M];
    __shared__ __align__(128) union {
        uint4 s_x_u4[kU4PerRow];        //   512 B (count == 1 broadcast fast path)
        Word s_x_full8[4][8][32];       // 4,096 B (kHalfTile: all 4 K-groups x 8 rows)
        Word s_x_full16[4][16][32];     // 8,192 B (full tile: all 4 K-groups x 16 rows)
    } smem_x;
    __shared__ __align__(32) __nv_bfloat16 s_out[16][144];  // 4,608 B (un-unioned -> 0 post-K sync!)

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 160;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[sw_tid] = __ldg(s2_e + n_block * kGroups + sw_tid);
    }

    if (small_tile && tile_count_init == 1) {
        const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                            + size_t(n_block * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                            + (threadIdx.x & 3) * 2;
        u32x8 w0_0 = ld_na_ef_v8_struct(a_r0 + 0);
        u32x8 w1_0 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 0);
        u32x8 w0_1 = ld_na_ef_v8_struct(a_r0 + 8);
        u32x8 w1_1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);

        if (threadIdx.x == 64) {
            s_wt[0] = ld_global_ca_f32(sorted_weights + tile_start_init);
        }
        pdl_wait_primary();

        if (threadIdx.x < kU4PerRow) {
            smem_x.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a2_q + uint32_t(tile_start_init) * uint32_t(K)) + threadIdx.x);
        }
        if (threadIdx.x >= 32 && threadIdx.x < 36) {
            const int grp = threadIdx.x - 32;
            s_sx[0][grp] = ld_global_ca_f32(a2_scales + uint32_t(tile_start_init) * uint32_t(kGroups) + uint32_t(grp));
        }
        __syncthreads();

        const int tid_k = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        auto do_grp1 = [&](const u32x8& c0, const u32x8& c1, int grp) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            run_kgroup_mma_v8_noshuf_c1(smem_x.s_x_u4, grp, c0, c1, tid_k, d0, d1, d2, d3);
            const float sxg = s_sx[0][grp];
            const float swg = s_sw[grp];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sxg), swg));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sxg), swg));
        };

        u32x8 w0_2 = ld_na_ef_v8_struct(a_r0 + 16);
        u32x8 w1_2 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 16);
        do_grp1(w0_0, w1_0, 0);

        u32x8 w0_3 = ld_na_ef_v8_struct(a_r0 + 24);
        u32x8 w1_3 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 24);
        do_grp1(w0_1, w1_1, 1);
        do_grp1(w0_2, w1_2, 2);
        do_grp1(w0_3, w1_3, 3);

        pdl_trigger_launch();
        // Zero-sync warp-direct 32B coalesced store (no SMEM transpose, no epilogue barriers!).
        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int warp = ep_tx >> 5;
        const int lane = ep_tx & 31;
        const float wt = s_wt[0];
        const uint16_t h0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y0, wt)));
        const uint16_t h1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y1, wt)));
        const int src_lo = (lane & 3) * 8;
        const int src_hi = src_lo + 4;
        const uint16_t a0 = __shfl_sync(0xFFFFFFFFu, h0, src_lo);
        const uint16_t a1 = __shfl_sync(0xFFFFFFFFu, h0, src_hi);
        const uint16_t b0 = __shfl_sync(0xFFFFFFFFu, h1, src_lo);
        const uint16_t b1 = __shfl_sync(0xFFFFFFFFu, h1, src_hi);
        if (lane < 8) {
            const uint32_t packed = (lane < 4)
                                        ? (uint32_t(a0) | (uint32_t(a1) << 16))
                                        : (uint32_t(b0) | (uint32_t(b1) << 16));
            *reinterpret_cast<uint32_t*>(
                down_sorted + size_t(s_tile_start) * N + blockIdx.x * 128 + warp * 16 + lane * 2) = packed;
        }
        return;
    }

    if (small_tile) {
        moe_grouped_down_body<true>(
            w2_e, tile_start_init, tile_count_init,
            s_tile_start, s_tile_count, a2_q, a2_scales, sorted_weights,
            down_sorted, s_sx, s_sw, s_wt, smem_x.s_x_full8, smem_x.s_x_full16, s_out);
    } else {
        moe_grouped_down_body<false>(
            w2_e, tile_start_init, tile_count_init,
            s_tile_start, s_tile_count, a2_q, a2_scales, sorted_weights,
            down_sorted, s_sx, s_sw, s_wt, smem_x.s_x_full8, smem_x.s_x_full16, s_out);
    }
}

// ============================================================================
// 4a. TILE_M = 16 Persistent SM120 Fast Path (M = 17..255) & 512T Bucket Permute
// ============================================================================
// Volatile S2R special-register readers prevent ptxas from hoisting thread/cluster IDs
// out of persistent loops and carrying them live across register-tight MMA K-loops.
__device__ __forceinline__ int tile16_read_tid_x() {
    int tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tx));
    return tx;
}

__device__ __forceinline__ int tile16_read_nctaid_x() {
    int n;
    asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(n));
    return n;
}

__device__ __forceinline__ int tile16_read_cta_rank() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
#else
    return 0;
#endif
}

// ============================================================================
// 1. Parallel Vectorized 512T Fused Bucket + Prefix-Sum + Permute Kernel
//    For total_assignments <= 512 (M <= 64):
//    - 512 threads (1 thread per assignment, zero 2-iter loop!).
//    - 256-bit vectorized ld_global_cs_coh_v8 loads of top_ids & top_weights
//      (with scalar fallback when unaligned or non-multiple of 8).
//    - 4-bank padded SMEM histogram s_counts[4][264] (zero SMEM bank contention,
//      AND reuses bank_pos + per-bank prefix offsets to eliminate s_cursors and
//      the entire 2nd pass of SMEM atomics!).
//    - Parallel warp-scan prefix sum + tile emission + early-launch trigger before permute stores.
//    - Warp-shuffle 256-bit st_global_v8 for inverse_map (with scalar fallback).
// ============================================================================
template <bool kPdlWait>
__global__ __launch_bounds__(512, 1) void moe_fused_bucket_permute_512t_kernel(
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    int total_assignments,
    int tile_shift,
    int32_t* __restrict__ num_tiles,
    MoeTile* __restrict__ tiles,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    constexpr int E = MoeConfig::kNumExperts;  // 256
    constexpr int kBankStride = E + 8;         // +8 shifts each bank by 8 SMEM banks (0 conflicts)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;                 // 0..15
    const int lane = tid & 31;                 // 0..31
    const int bank = warp & 3;                 // 0..3 (even across warps 0..7 for M <= 32)
    const int tile_m = 1 << tile_shift;

    __shared__ __align__(32) int32_t s_ids[512];
    __shared__ __align__(32) float s_w[512];
    __shared__ int32_t s_counts[4][kBankStride];
    __shared__ int32_t s_warp_c[8];
    __shared__ int32_t s_warp_t[8];

    // Zero all 4 x 256 histogram bins before waiting on early-launch primary (2 stores/thread).
    const int b_init = tid >> 8;               // 0 or 1
    const int e_init = tid & 255;              // 0..255
    s_counts[b_init][e_init] = 0;
    s_counts[b_init + 2][e_init] = 0;

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    // Vectorized 256-bit load of top_ids & top_weights (<= 64 threads each), scalar fallback.
    const bool aligned32_in =
        (((reinterpret_cast<uintptr_t>(top_ids) | reinterpret_cast<uintptr_t>(top_weights)) & 31u) == 0u) &&
        ((total_assignments & 7) == 0);
    if (aligned32_in) {
        const int num_v8 = total_assignments >> 3;  // <= 64
        if (tid < num_v8) {
            reinterpret_cast<u32x8*>(s_ids)[tid] =
                ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(top_ids) + tid);
        } else if (tid >= 64 && tid < 64 + num_v8) {
            const int idx = tid - 64;
            reinterpret_cast<u32x8*>(s_w)[idx] =
                ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(top_weights) + idx);
        }
    } else {
        if (tid < total_assignments) {
            s_ids[tid] = ld_global_ca_i32(top_ids + tid);
            s_w[tid] = ld_global_ca_f32(top_weights + tid);
        }
    }
    __syncthreads();

    // 4-bank privatized SMEM histogram (captures exact per-bank local rank -> 0 second atomics!).
    int32_t my_e = -1;
    int32_t bank_pos = 0;
    if (tid < total_assignments) {
        my_e = s_ids[tid];
        bank_pos = atomicAdd(&s_counts[bank][my_e], 1);
    }
    __syncthreads();

    // Parallel warp-scan prefix sum over 256 experts (warps 0..7).
    int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int32_t c = 0, nt = 0, wc = 0, wt = 0;
    if (tid < E) {
        c0 = s_counts[0][tid];
        c1 = s_counts[1][tid];
        c2 = s_counts[2][tid];
        c3 = s_counts[3][tid];
        c = c0 + c1 + c2 + c3;
        nt = (c > 0) ? ((c + tile_m - 1) >> tile_shift) : 0;
        wc = c;
        wt = nt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            const int32_t pt = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) {
                wc += pc;
                wt += pt;
            }
        }
        if (lane == 31) {
            s_warp_c[warp] = wc;
            s_warp_t[warp] = wt;
        }
    }
    __syncthreads();

    if (warp == 0) {
        int32_t bc = (lane < 8) ? s_warp_c[lane] : 0;
        int32_t bt = (lane < 8) ? s_warp_t[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t pbc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
            const int32_t pbt = __shfl_up_sync(0xFFFFFFFFu, bt, off);
            if (lane >= off) {
                bc += pbc;
                bt += pbt;
            }
        }
        if (lane < 8) {
            s_warp_c[lane] = bc;
            s_warp_t[lane] = bt;
        }
    }
    __syncthreads();

    if (tid < E) {
        const int32_t warp_c_base = (warp > 0) ? s_warp_c[warp - 1] : 0;
        const int32_t warp_t_base = (warp > 0) ? s_warp_t[warp - 1] : 0;
        const int32_t my_off = warp_c_base + wc - c;
        const int32_t my_toff = warp_t_base + wt - nt;

        // Overwrite s_counts in-place with per-bank global base offsets.
        s_counts[0][tid] = my_off;
        s_counts[1][tid] = my_off + c0;
        s_counts[2][tid] = my_off + c0 + c1;
        s_counts[3][tid] = my_off + c0 + c1 + c2;

        if (tid == E - 1) {
            *num_tiles = warp_t_base + wt;
        }
        for (int t = 0; t < nt; ++t) {
            const int start_rel = t << tile_shift;
            const int rem = c - start_rel;
            tiles[my_toff + t] = MoeTile{tid, my_off + start_rel, (rem < tile_m) ? rem : tile_m};
        }
    }
    __syncthreads();
    pdl_trigger_launch();

    // Zero-atomic permute + warp-shuffle 256-bit STG.E.256 for inverse_map.
    int32_t dst = 0;
    if (tid < total_assignments) {
        dst = s_counts[bank][my_e] + bank_pos;
        sorted_tok_ids[dst] = tid >> 3;
        sorted_weights[dst] = s_w[tid];
    }

    const bool inv_aligned32 =
        ((reinterpret_cast<uintptr_t>(inverse_map) & 31u) == 0u) &&
        ((total_assignments & 7) == 0);
    if (inv_aligned32) {
        const int gbase = lane & ~7;
        u32x8 v;
        v.lo.x = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 0));
        v.lo.y = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 1));
        v.lo.z = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 2));
        v.lo.w = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 3));
        v.hi.x = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 4));
        v.hi.y = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 5));
        v.hi.z = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 6));
        v.hi.w = static_cast<uint32_t>(__shfl_sync(0xFFFFFFFFu, dst, gbase + 7));
        if ((lane & 7) == 0 && tid < total_assignments) {
            st_global_v8(reinterpret_cast<u32x8*>(inverse_map) + (tid >> 3), v);
        }
    } else {
        if (tid < total_assignments) {
            inverse_map[tid] = dst;
        }
    }
}

// ============================================================================
// 2A. TILE_M = 16 Gate+Up + SiLU-Mul + 128-Block FP8 Quant
//     Mode 0 (Default): 512T Cluster-2 Split-K Persistent Kernel
//     - __cluster_dims__(2, 1, 1), __launch_bounds__(512, 2): 2 CTAs/SM (32 warps/SM),
//       ~25.2 KiB SMEM (<= 64 KiB default carveout -> ZERO MaxShared needed!).
//     - 1D persistent grid-stride loop over w in [0, active_tiles * 4):
//       tile_idx = w >> 2, g = w & 3 (sibling N-blocks stay co-scheduled!), ZERO dead CTAs!
//     - 100% ld_na_ef_v8_struct (LDG.E.NA.EFL2.LTC128B.256) eliminates L1 pollution on w13.
//     - Zero loop-carried outer registers + volatile S2R readers -> REG <= 64, STACK:0!
//     - Early kernel launch: pdl_wait_primary() once on entry; pdl_trigger_launch() once before
//       final iteration's epilogue (or on early exit).
// ============================================================================
template <bool kPdlWait>
__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(512, 2)
void moe_grouped_gate_up_silu_quant_tile16_c2_persist_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    const int active_tiles = ld_global_ca_i32(num_tiles);
    const int total_work_init = active_tiles * MoeConfig::kInterBlocks;  // active_tiles * 4
    const int cluster_id = int(blockIdx.x) >> 1;
    if (cluster_id >= total_work_init) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 16;
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kHalfGroups = kGroups / 2;              // 8
    constexpr int kHalfU4 = kHalfGroups * 8;              // 64 uint4 = 1024 B
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    __shared__ int32_t s_tok[TILE_M];                         //     64 B
    __shared__ int32_t s_tile_start;                          //      4 B
    __shared__ int32_t s_tile_count;                          //      4 B
    __shared__ int32_t s_w_cur;                               //      4 B
    __shared__ int32_t s_total_work;                          //      4 B
    __align__(8) __shared__ float s_sx[kHalfGroups][TILE_M];  //    512 B (bank-free LDS.64)
    __shared__ float s_sw[2][kHalfGroups];                    //     64 B
    __shared__ __align__(128) union {
        struct {
            union {
                uint4 s_x_u4[kHalfU4];                        //  1,024 B (count == 1)
                Word s_x_full8[kHalfGroups][8][32];           //  8,192 B (count 2..8)
            } x8;
            float s_part[2][2][8][132];                       // 16,896 B (un-unioned with x8!)
        } half;                                               // 25,088 B
        Word s_x_full16[kHalfGroups][16][32];                 // 16,384 B (count 9..16)
    } smem;

    if (tile16_read_tid_x() == 0) {
        s_w_cur = cluster_id;
        s_total_work = total_work_init;
    }
    __syncthreads();
    cluster_arrive_relaxed();

    for (;;) {
        const int tx = tile16_read_tid_x();
        const int w = s_w_cur;
        const int kh_k = tile16_read_cta_rank();              // 0 = grps 0..7, 1 = grps 8..15
        const int grp_base = kh_k * kHalfGroups;
        const int tile_idx = w >> 2;
        const int g_blk = w & 3;

        const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
        const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
        const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
        const bool small_tile = use_small_tile16(tiles, tile_idx, tile_expert, tile_count_init);
        const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
        const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

        if (tx == 0) {
            s_tile_start = tile_start_init;
            s_tile_count = tile_count_init;
        }
        const int sw_tid = tx - 128;
        if (sw_tid >= 0 && sw_tid < kHalfGroups) {
            const int grp = grp_base + sw_tid;
            s_sw[0][sw_tid] = __ldg(
                s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g_blk * kGroups + grp);
            s_sw[1][sw_tid] = __ldg(
                s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g_blk * kGroups + grp);
        }

        if (small_tile && tile_count_init == 1) {
            const int warp_k = tx >> 5;
            const int is_up_k = warp_k >> 3;
            const int sub_warp_k = warp_k & 7;
            const uint4* ap = reinterpret_cast<const uint4*>(
                                  w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                   : MoeExpertSoaLayout::kW13GateOffsetBytes))
                              + size_t(g_blk * 128 + sub_warp_k * 16 + ((tx >> 2) & 7)) * kU4PerRow
                              + kh_k * kHalfU4 + (tx & 3) * 2;
            u32x8 cur0 = ld_na_ef_v8_struct(ap);
            u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);

            const int tok0 = ld_global_ca_i32(sorted_tok_ids + tile_start_init);
            if (tx < kHalfU4) {
                smem.half.x8.s_x_u4[tx] = ld_global_ca_u4(
                    reinterpret_cast<const uint4*>(a1_q + uint32_t(tok0) * uint32_t(K)) +
                    kh_k * kHalfU4 + tx);
            } else if (tx < kHalfU4 + kHalfGroups) {
                const int idx = tx - kHalfU4;
                s_sx[idx][0] = ld_global_ca_f32(
                    a1_scales + uint32_t(tok0) * uint32_t(kGroups) + uint32_t(grp_base + idx));
            }
            __syncthreads();

            const float* s_sw_my = s_sw[is_up_k];
            const int lane_tid = tile16_read_tid_x() & 3;
            float y0 = 0.0f, y1 = 0.0f;

            #pragma unroll 1
            for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
                u32x8 nxt0, nxt1;
                if (ig + 1 < kHalfGroups) {
                    nxt0 = ld_na_ef_v8_struct(ap + 8);
                    nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
                } else {
                    nxt0 = {};
                    nxt1 = {};
                }
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                run_kgroup_mma_v8_noshuf_c1(smem.half.x8.s_x_u4, ig, cur0, cur1, lane_tid, d0, d1, d2, d3);

                const float sc = __fmul_rn(s_sx[ig][0], s_sw_my[ig]);
                y0 = __fmaf_rn(d0, sc, y0);
                y1 = __fmaf_rn(d2, sc, y1);

                cur0 = nxt0;
                cur1 = nxt1;
            }

            const int ep_tx = tile16_read_tid_x();
            const int w_ep = s_w_cur;
            const int tot_ep = s_total_work;
            const int g_ep = w_ep & 3;
            const int warp = ep_tx >> 5;
            const int is_up = warp >> 3;
            const int sub_warp = warp & 7;
            const int lane = ep_tx & 31;
            const int group_id = (lane >> 2) & 7;
            const int tid = lane & 3;
            const int local_r = sub_warp * 16 + group_id;
            const int kh_ep = tile16_read_cta_rank();
            const int w_next = w_ep + (tile16_read_nctaid_x() >> 1);
            auto cluster = cg::this_cluster();

            cluster_wait_acquire();
            if (tid == 0) {
                float* dst_p = (kh_ep == 0)
                                   ? &smem.half.s_part[0][is_up][0][0]
                                   : cluster.map_shared_rank(&smem.half.s_part[1][is_up][0][0], 0);
                dst_p[local_r] = y0;
                dst_p[local_r + 8] = y1;
            }
            cluster_arrive_release();
            cluster_wait_acquire();
            if (w_next >= tot_ep) {
                pdl_trigger_launch();
            }

            if (kh_ep == 0 && warp == 0) {
                const int base_idx = lane * 4;
                const float4 g0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][0][0][base_idx]);
                const float4 u0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][1][0][base_idx]);
                const float4 g1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][0][0][base_idx]);
                const float4 u1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][1][0][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
                const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
                const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
                const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_row = s_tile_start;
                if (lane == 0) {
                    a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
            }
            if (w_next >= tot_ep) break;
            __syncthreads();
            if (ep_tx == 0) s_w_cur = w_next;
            __syncthreads();
            cluster_arrive_release();
            continue;
        }

        if (tx < TILE_M) {
            s_tok[tx] = (tx < tile_count_init)
                            ? ld_global_ca_i32(sorted_tok_ids + tile_start_init + tx)
                            : -1;
        }
        __syncthreads();

        if (small_tile) {
            const int tx2 = tile16_read_tid_x();
            const int warp_k = tx2 >> 5;
            const int is_up_k = warp_k >> 3;
            const int sub_warp_k = warp_k & 7;
            const uint4* ap = reinterpret_cast<const uint4*>(
                                  w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                   : MoeExpertSoaLayout::kW13GateOffsetBytes))
                              + size_t(g_blk * 128 + sub_warp_k * 16 + ((tx2 >> 2) & 7)) * kU4PerRow
                              + kh_k * kHalfU4 + (tx2 & 3) * 2;
            u32x8 cur0 = ld_na_ef_v8_struct(ap);
            u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);

            if (tx2 < 8 * kHalfGroups) {
                const int col = tx2 >> 3;
                const int ig = tx2 & 7;
                const int tok = s_tok[col];
                s_sx[ig][col] = (tok >= 0)
                    ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp_base + ig))
                    : 0.0f;
            }
            if (tx2 < tile_count_init * kHalfU4) {
                const int col = tx2 >> 6;          // 0..tile_count-1
                const int ig = (tx2 >> 3) & 7;     // 0..7
                const int u4_idx = tx2 & 7;        // 0..7
                const int su4 = u4_idx ^ col;
                const int row = s_tok[col];
                *reinterpret_cast<uint4*>(&smem.half.x8.s_x_full8[ig][col][su4 * 4]) =
                    ld_global_ca_u4(reinterpret_cast<const uint4*>(
                        a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp_base + ig) * 128u + uint32_t(u4_idx) * 16u));
            }
            __syncthreads();

            float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float* s_sw_my = s_sw[is_up_k];

            #pragma unroll 1
            for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
                u32x8 nxt0, nxt1;
                if (ig + 1 < kHalfGroups) {
                    nxt0 = ld_na_ef_v8_struct(ap + 8);
                    nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
                } else {
                    nxt0 = {};
                    nxt1 = {};
                }
                const int tk = tile16_read_tid_x();
                const int lane_tid = tk & 3;
                const int group_id_k = (tk >> 2) & 7;
                float d[1][4] = {{0}};
                run_kgroup_mma_v8_noshuf<1>(smem.half.x8.s_x_full8[ig], cur0, cur1, group_id_k, lane_tid, d);

                const float sw = s_sw_my[ig];
                const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[ig][2 * lane_tid]);
                const float s0 = __fmul_rn(sxf.x, sw);
                const float s1 = __fmul_rn(sxf.y, sw);
                y[0] = __fmaf_rn(d[0][0], s0, y[0]);
                y[1] = __fmaf_rn(d[0][1], s1, y[1]);
                y[2] = __fmaf_rn(d[0][2], s0, y[2]);
                y[3] = __fmaf_rn(d[0][3], s1, y[3]);

                cur0 = nxt0;
                cur1 = nxt1;
            }

            const int ep_tx = tile16_read_tid_x();
            const int w_ep = s_w_cur;
            const int tot_ep = s_total_work;
            const int g_ep = w_ep & 3;
            const int warp = ep_tx >> 5;
            const int is_up = warp >> 3;
            const int sub_warp = warp & 7;
            const int lane = ep_tx & 31;
            const int group_id = (lane >> 2) & 7;
            const int tid = lane & 3;
            const int local_r = sub_warp * 16 + group_id;
            const int tile_start = s_tile_start;
            const int tile_count = s_tile_count;
            const int kh_ep = tile16_read_cta_rank();
            const int w_next = w_ep + (tile16_read_nctaid_x() >> 1);
            auto cluster = cg::this_cluster();

            cluster_wait_acquire();
            const int c0 = 2 * tid;
            const int c1 = c0 + 1;
            float (*dst_p)[132] = (kh_ep == 0)
                                      ? &smem.half.s_part[0][is_up][0]
                                      : reinterpret_cast<float (*)[132]>(
                                            cluster.map_shared_rank(&smem.half.s_part[1][is_up][0][0], 0));
            if (c0 < tile_count) {
                dst_p[c0][local_r] = y[0];
                dst_p[c0][local_r + 8] = y[2];
            }
            if (c1 < tile_count) {
                dst_p[c1][local_r] = y[1];
                dst_p[c1][local_r + 8] = y[3];
            }
            cluster_arrive_release();
            cluster_wait_acquire();
            if (w_next >= tot_ep) {
                pdl_trigger_launch();
            }

            if (kh_ep == 0 && warp < tile_count) {
                const int base_idx = lane * 4;
                const float4 g0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][0][warp][base_idx]);
                const float4 u0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][1][warp][base_idx]);
                const float4 g1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][0][warp][base_idx]);
                const float4 u1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][1][warp][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
                const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
                const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
                const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_row = tile_start + warp;
                if (lane == 0) {
                    a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
            }
            if (w_next >= tot_ep) break;
            __syncthreads();
            if (ep_tx == 0) s_w_cur = w_next;
            __syncthreads();
            cluster_arrive_release();
        } else {
            // Full tile (count 9..16): 16 KiB preload + LDSM.16.M88.4 + 2-pass DSMEM.
            const int tx2 = tile16_read_tid_x();
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tx2 + it * 512;
                const int col = idx >> 6;          // 0..15
                const int ig = (idx >> 3) & 7;     // 0..7
                const int u4_idx = idx & 7;        // 0..7
                const int su4 = u4_idx ^ (col & 7);
                if (col < tile_count_init) {
                    const int row = s_tok[col];
                    *reinterpret_cast<uint4*>(&smem.s_x_full16[ig][col][su4 * 4]) =
                        ld_global_ca_u4(reinterpret_cast<const uint4*>(
                            a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp_base + ig) * 128u + uint32_t(u4_idx) * 16u));
                } else {
                    *reinterpret_cast<uint4*>(&smem.s_x_full16[ig][col][su4 * 4]) = make_uint4(0, 0, 0, 0);
                }
            }
            if (tx2 < 16 * kHalfGroups) {
                const int col = tx2 >> 3;
                const int ig = tx2 & 7;
                const int tok = s_tok[col];
                s_sx[ig][col] = (tok >= 0)
                    ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp_base + ig))
                    : 0.0f;
            }
            const int warp_k = tx2 >> 5;
            const int is_up_k = warp_k >> 3;
            const int sub_warp_k = warp_k & 7;
            const uint4* ap = reinterpret_cast<const uint4*>(
                                  w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                   : MoeExpertSoaLayout::kW13GateOffsetBytes))
                              + size_t(g_blk * 128 + sub_warp_k * 16 + ((tx2 >> 2) & 7)) * kU4PerRow
                              + kh_k * kHalfU4 + (tx2 & 3) * 2;
            const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.s_x_full16[0][0][0])) +
                                      ldmatrix_sx_lane_off_s0(tx2 & 31);
            __syncthreads();

            float y[2][4] = {{0}};
            const float* s_sw_my = s_sw[is_up_k];

            #pragma unroll 1
            for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
                const int tid_k = tile16_read_tid_x() & 3;
                u32x8 w0 = ld_na_ef_v8_struct(ap);
                u32x8 w1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);
                w0.lo = quad_transpose_u4(w0.lo, tid_k);
                w0.hi = quad_transpose_u4(w0.hi, tid_k);
                w1.lo = quad_transpose_u4(w1.lo, tid_k);
                w1.hi = quad_transpose_u4(w1.hi, tid_k);

                float d[2][4] = {{0}};
                run_kgroup_mma_v8_ldsm2_lean(sx_smem0 + uint32_t(ig * 2048), w0, w1, 0u, d);
                const float sw = s_sw_my[ig];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[ig][h * 8 + 2 * tid_k]);
                    const float s0 = __fmul_rn(sxf.x, sw);
                    const float s1 = __fmul_rn(sxf.y, sw);
                    y[h][0] = __fmaf_rn(d[h][0], s0, y[h][0]);
                    y[h][1] = __fmaf_rn(d[h][1], s1, y[h][1]);
                    y[h][2] = __fmaf_rn(d[h][2], s0, y[h][2]);
                    y[h][3] = __fmaf_rn(d[h][3], s1, y[h][3]);
                }
            }

            // s_part aliases s_x_full16[4..7]: finish K-loop reads and sync both ranks before DSMEM push.
            __syncthreads();
            cluster_wait_acquire();
            cluster_arrive_release();
            cluster_wait_acquire();

            const int ep_tx = tile16_read_tid_x();
            const int w_ep = s_w_cur;
            const int tot_ep = s_total_work;
            const int g_ep = w_ep & 3;
            const int warp = ep_tx >> 5;
            const int is_up = warp >> 3;
            const int sub_warp = warp & 7;
            const int lane = ep_tx & 31;
            const int group_id = (lane >> 2) & 7;
            const int tid = lane & 3;
            const int local_r = sub_warp * 16 + group_id;
            const int tile_start = s_tile_start;
            const int tile_count = s_tile_count;
            const int kh_ep = tile16_read_cta_rank();
            const int w_next = w_ep + (tile16_read_nctaid_x() >> 1);
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
            auto cluster = cg::this_cluster();

            float (*dst_p)[132] = (kh_ep == 0)
                                      ? &smem.half.s_part[0][is_up][0]
                                      : reinterpret_cast<float (*)[132]>(
                                            cluster.map_shared_rank(&smem.half.s_part[1][is_up][0][0], 0));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h > 0) {
                    __syncthreads();
                    cluster_arrive_release();
                    cluster_wait_acquire();
                }
                const int c0 = 2 * tid;
                const int c1 = c0 + 1;
                const int gc0 = h * 8 + c0;
                const int gc1 = gc0 + 1;
                if (gc0 < tile_count) {
                    dst_p[c0][local_r] = y[h][0];
                    dst_p[c0][local_r + 8] = y[h][2];
                }
                if (gc1 < tile_count) {
                    dst_p[c1][local_r] = y[h][1];
                    dst_p[c1][local_r + 8] = y[h][3];
                }
                cluster_arrive_release();
                cluster_wait_acquire();
                if (h == 1 && w_next >= tot_ep) {
                    pdl_trigger_launch();
                }

                if (kh_ep == 0 && warp < 8) {
                    const int col = h * 8 + warp;
                    if (col < tile_count) {
                        const int base_idx = lane * 4;
                        const float4 g0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][0][warp][base_idx]);
                        const float4 u0 = *reinterpret_cast<const float4*>(&smem.half.s_part[0][1][warp][base_idx]);
                        const float4 g1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][0][warp][base_idx]);
                        const float4 u1 = *reinterpret_cast<const float4*>(&smem.half.s_part[1][1][warp][base_idx]);
                        const float h0 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.x, g1.x)), __fadd_rn(u0.x, u1.x));
                        const float h1 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.y, g1.y)), __fadd_rn(u0.y, u1.y));
                        const float h2 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.z, g1.z)), __fadd_rn(u0.z, u1.z));
                        const float h3 = __fmul_rn(silu_f32_tile64(__fadd_rn(g0.w, g1.w)), __fadd_rn(u0.w, u1.w));
                        float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                        amax = warp_reduce_max(amax);
                        const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                        const float inv_scale = fast_rcp_f32(scale);
                        const int dst_row = tile_start + col;
                        if (lane == 0) {
                            a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
                        }
                        const uint32_t packed = f32x4_to_e4m3fn_x4(
                            __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                            __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                        *reinterpret_cast<uint32_t*>(
                            a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
                    }
                }
            }
            if (w_next >= tot_ep) break;
            __syncthreads();
            if (ep_tx == 0) s_w_cur = w_next;
            __syncthreads();
            cluster_arrive_release();
        }
    }
}

// ============================================================================
// 2B. TILE_M = 16 Gate+Up + SiLU-Mul + 128-Block FP8 Quant
//     Mode 1 (A/B): 512T Non-Cluster Persistent Kernel (16 K-groups/CTA)
//     - __launch_bounds__(512, 2): 2 CTAs/SM (32 warps/SM), ~25.5 KiB SMEM
//       (ZERO MaxShared carveout, ZERO cluster barriers, ZERO DSMEM traffic!).
//     - 1D persistent grid-stride loop over w in [0, active_tiles * 4):
//       tile_idx = w >> 2, g = w & 3 (sibling N-blocks co-scheduled), ZERO dead CTAs!
//     - 100% ld_na_ef_v8_struct (LDG.E.NA.EFL2.LTC128B.256) eliminates L1 pollution on w13.
//     - Un-unioned s_gate8/s_up8 eliminates post-K __syncthreads() across ALL counts!
//     - Count 9..16 stages 2 chunks of 8 K-groups (16 KiB) to stay <= 25.5 KiB SMEM.
//     - Zero loop-carried outer registers + volatile S2R readers -> REG <= 64, STACK:0!
// ============================================================================
template <bool kPdlWait>
__global__ __launch_bounds__(512, 2)
void moe_grouped_gate_up_silu_quant_tile16_512t_persist_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    const int active_tiles = ld_global_ca_i32(num_tiles);
    const int total_work_init = active_tiles * MoeConfig::kInterBlocks;  // active_tiles * 4
    const int w_init = int(blockIdx.x);
    if (w_init >= total_work_init) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 16;
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kHalfGroups = kGroups / 2;              // 8
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    __shared__ int32_t s_tok[TILE_M];                     //     64 B
    __shared__ int32_t s_tile_start;                      //      4 B
    __shared__ int32_t s_tile_count;                      //      4 B
    __shared__ int32_t s_w_cur;                           //      4 B
    __shared__ int32_t s_total_work;                      //      4 B
    __align__(8) __shared__ float s_sx[kGroups][TILE_M];  //  1,024 B (bank-free LDS.64)
    __shared__ float s_sw[2][kGroups];                    //    128 B
    __shared__ __align__(128) union {
        uint4 s_x_u4[kU4PerRow];                          //  2,048 B (count == 1)
        Word s_x_full8[kGroups][8][32];                   // 16,384 B (count 2..8: 16 grps x 8 rows)
        Word s_x_8g16[kHalfGroups][16][32];               // 16,384 B (count 9..16: 8 grps x 16 rows)
    } smem_x;
    __shared__ __align__(16) float s_gate8[8][132];       //  4,224 B (un-unioned -> 0 post-K sync!)
    __shared__ __align__(16) float s_up8[8][132];         //  4,224 B

    if (tile16_read_tid_x() == 0) {
        s_w_cur = w_init;
        s_total_work = total_work_init;
    }
    __syncthreads();

    for (;;) {
        const int tx = tile16_read_tid_x();
        const int w = s_w_cur;
        const int tile_idx = w >> 2;
        const int g_blk = w & 3;
        const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
        const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
        const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
        const bool small_tile = use_small_tile16(tiles, tile_idx, tile_expert, tile_count_init);
        const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
        const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

        if (tx == 0) {
            s_tile_start = tile_start_init;
            s_tile_count = tile_count_init;
        }
        const int sw_tid = tx - 256;
        if (sw_tid >= 0 && sw_tid < kGroups) {
            s_sw[0][sw_tid] = __ldg(
                s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g_blk * kGroups + sw_tid);
            s_sw[1][sw_tid] = __ldg(
                s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g_blk * kGroups + sw_tid);
        }

        if (small_tile && tile_count_init == 1) {
            const int warp_k = tx >> 5;
            const int is_up_k = warp_k >> 3;
            const int sub_warp_k = warp_k & 7;
            const uint4* ap = reinterpret_cast<const uint4*>(
                                  w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                   : MoeExpertSoaLayout::kW13GateOffsetBytes))
                              + size_t(g_blk * 128 + sub_warp_k * 16 + ((tx >> 2) & 7)) * kU4PerRow
                              + (tx & 3) * 2;
            u32x8 cur0 = ld_na_ef_v8_struct(ap);
            u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);

            const int tok0 = ld_global_ca_i32(sorted_tok_ids + tile_start_init);
            if (tx < kU4PerRow) {
                smem_x.s_x_u4[tx] = ld_global_ca_u4(
                    reinterpret_cast<const uint4*>(a1_q + uint32_t(tok0) * uint32_t(K)) + tx);
            } else if (tx < kU4PerRow + kGroups) {
                const int idx = tx - kU4PerRow;
                s_sx[idx][0] = ld_global_ca_f32(
                    a1_scales + uint32_t(tok0) * uint32_t(kGroups) + uint32_t(idx));
            }
            __syncthreads();

            const float* s_sw_my = s_sw[is_up_k];
            const int lane_tid = tile16_read_tid_x() & 3;
            float y0 = 0.0f, y1 = 0.0f;

            #pragma unroll 1
            for (int grp = 0; grp < kGroups; ++grp, ap += 8) {
                u32x8 nxt0, nxt1;
                if (grp + 1 < kGroups) {
                    nxt0 = ld_na_ef_v8_struct(ap + 8);
                    nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
                } else {
                    nxt0 = {};
                    nxt1 = {};
                }
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                run_kgroup_mma_v8_noshuf_c1(smem_x.s_x_u4, grp, cur0, cur1, lane_tid, d0, d1, d2, d3);

                const float sc = __fmul_rn(s_sx[grp][0], s_sw_my[grp]);
                y0 = __fmaf_rn(d0, sc, y0);
                y1 = __fmaf_rn(d2, sc, y1);

                cur0 = nxt0;
                cur1 = nxt1;
            }

            const int ep_tx = tile16_read_tid_x();
            const int w_ep = s_w_cur;
            const int tot_ep = s_total_work;
            const int g_ep = w_ep & 3;
            const int warp = ep_tx >> 5;
            const int is_up = warp >> 3;
            const int sub_warp = warp & 7;
            const int lane = ep_tx & 31;
            const int group_id = (lane >> 2) & 7;
            const int tid = lane & 3;
            const int local_r = sub_warp * 16 + group_id;
            const int w_next = w_ep + tile16_read_nctaid_x();

            if (tid == 0) {
                if (is_up) {
                    s_up8[0][local_r] = y0;
                    s_up8[0][local_r + 8] = y1;
                } else {
                    s_gate8[0][local_r] = y0;
                    s_gate8[0][local_r + 8] = y1;
                }
            }
            __syncthreads();
            if (w_next >= tot_ep) {
                pdl_trigger_launch();
            }

            if (warp == 0) {
                const int base_idx = lane * 4;
                const float4 gv = *reinterpret_cast<const float4*>(&s_gate8[0][base_idx]);
                const float4 uv = *reinterpret_cast<const float4*>(&s_up8[0][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
                const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
                const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
                const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_row = s_tile_start;
                if (lane == 0) {
                    a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
            }
            if (w_next >= tot_ep) break;
            __syncthreads();
            if (ep_tx == 0) s_w_cur = w_next;
            __syncthreads();
            continue;
        }

        if (tx < TILE_M) {
            s_tok[tx] = (tx < tile_count_init)
                            ? ld_global_ca_i32(sorted_tok_ids + tile_start_init + tx)
                            : -1;
        }
        __syncthreads();

        if (small_tile) {
            const int tx2 = tile16_read_tid_x();
            const int warp_k = tx2 >> 5;
            const int is_up_k = warp_k >> 3;
            const int sub_warp_k = warp_k & 7;
            const uint4* ap = reinterpret_cast<const uint4*>(
                                  w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                   : MoeExpertSoaLayout::kW13GateOffsetBytes))
                              + size_t(g_blk * 128 + sub_warp_k * 16 + ((tx2 >> 2) & 7)) * kU4PerRow
                              + (tx2 & 3) * 2;
            u32x8 cur0 = ld_na_ef_v8_struct(ap);
            u32x8 cur1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);

            const int total_u4 = tile_count_init * kU4PerRow;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tx2 + it * 512;
                if (idx < total_u4) {
                    const int col = idx >> 7;
                    const int grp = (idx >> 3) & 15;
                    const int u4_idx = idx & 7;
                    const int su4 = u4_idx ^ col;
                    const int row = s_tok[col];
                    *reinterpret_cast<uint4*>(&smem_x.s_x_full8[grp][col][su4 * 4]) =
                        ld_global_ca_u4(reinterpret_cast<const uint4*>(
                            a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
                }
            }
            if (tx2 < 8 * kGroups) {
                const int col = tx2 >> 4;
                const int grp = tx2 & 15;
                const int tok = s_tok[col];
                s_sx[grp][col] = (tok >= 0)
                    ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
                    : 0.0f;
            }
            __syncthreads();

            float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (int grp = 0; grp < kGroups; ++grp, ap += 8) {
                u32x8 nxt0, nxt1;
                if (grp + 1 < kGroups) {
                    nxt0 = ld_na_ef_v8_struct(ap + 8);
                    nxt1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow + 8);
                } else {
                    nxt0 = {};
                    nxt1 = {};
                }

                const int tk = tile16_read_tid_x();
                const int group_id_k = (tk >> 2) & 7;
                const int tid_k = tk & 3;
                float d[1][4] = {{0}};
                run_kgroup_mma_v8_noshuf<1>(smem_x.s_x_full8[grp], cur0, cur1, group_id_k, tid_k, d);

                const int tk2 = tile16_read_tid_x();
                const float sw = s_sw[tk2 >> 8][grp];
                const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[grp][2 * (tk2 & 3)]);
                const float s0 = __fmul_rn(sxf.x, sw);
                const float s1 = __fmul_rn(sxf.y, sw);
                y[0] = __fmaf_rn(d[0][0], s0, y[0]);
                y[1] = __fmaf_rn(d[0][1], s1, y[1]);
                y[2] = __fmaf_rn(d[0][2], s0, y[2]);
                y[3] = __fmaf_rn(d[0][3], s1, y[3]);

                cur0 = nxt0;
                cur1 = nxt1;
            }

            const int ep_tx = tile16_read_tid_x();
            const int w_ep = s_w_cur;
            const int tot_ep = s_total_work;
            const int g_ep = w_ep & 3;
            const int warp = ep_tx >> 5;
            const int is_up = warp >> 3;
            const int sub_warp = warp & 7;
            const int lane = ep_tx & 31;
            const int group_id = (lane >> 2) & 7;
            const int tid = lane & 3;
            const int local_r = sub_warp * 16 + group_id;
            const int tile_start = s_tile_start;
            const int tile_count = s_tile_count;
            const int w_next = w_ep + tile16_read_nctaid_x();

            const int c0 = 2 * tid;
            const int c1 = c0 + 1;
            if (is_up) {
                if (c0 < tile_count) {
                    s_up8[c0][local_r] = y[0];
                    s_up8[c0][local_r + 8] = y[2];
                }
                if (c1 < tile_count) {
                    s_up8[c1][local_r] = y[1];
                    s_up8[c1][local_r + 8] = y[3];
                }
            } else {
                if (c0 < tile_count) {
                    s_gate8[c0][local_r] = y[0];
                    s_gate8[c0][local_r + 8] = y[2];
                }
                if (c1 < tile_count) {
                    s_gate8[c1][local_r] = y[1];
                    s_gate8[c1][local_r + 8] = y[3];
                }
            }
            __syncthreads();
            if (w_next >= tot_ep) {
                pdl_trigger_launch();
            }

            if (warp < tile_count) {
                const int base_idx = lane * 4;
                const float4 gv = *reinterpret_cast<const float4*>(&s_gate8[warp][base_idx]);
                const float4 uv = *reinterpret_cast<const float4*>(&s_up8[warp][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
                const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
                const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
                const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_row = tile_start + warp;
                if (lane == 0) {
                    a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
            }
            if (w_next >= tot_ep) break;
            __syncthreads();
            if (ep_tx == 0) s_w_cur = w_next;
            __syncthreads();
        } else {
            // Full tile (count 9..16): 2 chunks of 8 K-groups x 16 rows (16 KiB SMEM -> 2 CTAs/SM without MaxShared).
            const int tx2 = tile16_read_tid_x();
            if (tx2 < 16 * kGroups) {
                const int col = tx2 >> 4;
                const int grp = tx2 & 15;
                const int tok = s_tok[col];
                s_sx[grp][col] = (tok >= 0)
                    ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
                    : 0.0f;
            }
            const int warp_k = tx2 >> 5;
            const int is_up_k = warp_k >> 3;
            const int sub_warp_k = warp_k & 7;
            const uint4* ap = reinterpret_cast<const uint4*>(
                                  w13_e + (is_up_k ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                   : MoeExpertSoaLayout::kW13GateOffsetBytes))
                              + size_t(g_blk * 128 + sub_warp_k * 16 + ((tx2 >> 2) & 7)) * kU4PerRow
                              + (tx2 & 3) * 2;
            const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_x.s_x_8g16[0][0][0])) +
                                      ldmatrix_sx_lane_off_s0(tx2 & 31);

            float y[2][4] = {{0}};
            const float* s_sw_my = s_sw[is_up_k];

            #pragma unroll 1
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const int grp_base = half_idx * kHalfGroups;
                const int tc_ld = s_tile_count;
                const int tx_st = tile16_read_tid_x();
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int idx = tx_st + it * 512;
                    const int col = idx >> 6;          // 0..15
                    const int ig = (idx >> 3) & 7;     // 0..7
                    const int u4_idx = idx & 7;        // 0..7
                    const int su4 = u4_idx ^ (col & 7);
                    if (col < tc_ld) {
                        const int row = s_tok[col];
                        *reinterpret_cast<uint4*>(&smem_x.s_x_8g16[ig][col][su4 * 4]) =
                            ld_global_ca_u4(reinterpret_cast<const uint4*>(
                                a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp_base + ig) * 128u + uint32_t(u4_idx) * 16u));
                    } else {
                        *reinterpret_cast<uint4*>(&smem_x.s_x_8g16[ig][col][su4 * 4]) = make_uint4(0, 0, 0, 0);
                    }
                }
                __syncthreads();

                #pragma unroll 1
                for (int ig = 0; ig < kHalfGroups; ++ig, ap += 8) {
                    const int grp = grp_base + ig;
                    const int tid_k = tile16_read_tid_x() & 3;
                    u32x8 w0 = ld_na_ef_v8_struct(ap);
                    u32x8 w1 = ld_na_ef_v8_struct(ap + 8 * kU4PerRow);
                    w0.lo = quad_transpose_u4(w0.lo, tid_k);
                    w0.hi = quad_transpose_u4(w0.hi, tid_k);
                    w1.lo = quad_transpose_u4(w1.lo, tid_k);
                    w1.hi = quad_transpose_u4(w1.hi, tid_k);

                    float d[2][4] = {{0}};
                    run_kgroup_mma_v8_ldsm2_lean(sx_smem0 + uint32_t(ig * 2048), w0, w1, 0u, d);
                    const float sw = s_sw_my[grp];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[grp][h * 8 + 2 * tid_k]);
                        const float s0 = __fmul_rn(sxf.x, sw);
                        const float s1 = __fmul_rn(sxf.y, sw);
                        y[h][0] = __fmaf_rn(d[h][0], s0, y[h][0]);
                        y[h][1] = __fmaf_rn(d[h][1], s1, y[h][1]);
                        y[h][2] = __fmaf_rn(d[h][2], s0, y[h][2]);
                        y[h][3] = __fmaf_rn(d[h][3], s1, y[h][3]);
                    }
                }
                if (half_idx == 0) {
                    __syncthreads();
                }
            }

            const int ep_tx = tile16_read_tid_x();
            const int w_ep = s_w_cur;
            const int tot_ep = s_total_work;
            const int g_ep = w_ep & 3;
            const int warp = ep_tx >> 5;
            const int is_up = warp >> 3;
            const int sub_warp = warp & 7;
            const int lane = ep_tx & 31;
            const int group_id = (lane >> 2) & 7;
            const int tid = lane & 3;
            const int local_r = sub_warp * 16 + group_id;
            const int tile_start = s_tile_start;
            const int tile_count = s_tile_count;
            const int w_next = w_ep + tile16_read_nctaid_x();
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h > 0) {
                    __syncthreads();
                }
                const int c0 = 2 * tid;
                const int c1 = c0 + 1;
                const int gc0 = h * 8 + c0;
                const int gc1 = gc0 + 1;
                if (is_up) {
                    if (gc0 < tile_count) {
                        s_up8[c0][local_r] = y[h][0];
                        s_up8[c0][local_r + 8] = y[h][2];
                    }
                    if (gc1 < tile_count) {
                        s_up8[c1][local_r] = y[h][1];
                        s_up8[c1][local_r + 8] = y[h][3];
                    }
                } else {
                    if (gc0 < tile_count) {
                        s_gate8[c0][local_r] = y[h][0];
                        s_gate8[c0][local_r + 8] = y[h][2];
                    }
                    if (gc1 < tile_count) {
                        s_gate8[c1][local_r] = y[h][1];
                        s_gate8[c1][local_r + 8] = y[h][3];
                    }
                }
                __syncthreads();
                if (h == 1 && w_next >= tot_ep) {
                    pdl_trigger_launch();
                }

                if (warp < 8) {
                    const int col = h * 8 + warp;
                    if (col < tile_count) {
                        const int base_idx = lane * 4;
                        const float4 gv = *reinterpret_cast<const float4*>(&s_gate8[warp][base_idx]);
                        const float4 uv = *reinterpret_cast<const float4*>(&s_up8[warp][base_idx]);
                        const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
                        const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
                        const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
                        const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
                        float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                        amax = warp_reduce_max(amax);
                        const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                        const float inv_scale = fast_rcp_f32(scale);
                        const int dst_row = tile_start + col;
                        if (lane == 0) {
                            a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
                        }
                        const uint32_t packed = f32x4_to_e4m3fn_x4(
                            __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                            __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                        *reinterpret_cast<uint32_t*>(
                            a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
                    }
                }
            }
            if (w_next >= tot_ep) break;
            __syncthreads();
            if (ep_tx == 0) s_w_cur = w_next;
            __syncthreads();
        }
    }
}

// ============================================================================
// 3. TILE_M = 16 Down GEMM (256T, 4 CTAs/SM, Persistent 1D Grid-Stride Loop)
//    - __launch_bounds__(256, 4): 4 CTAs/SM, ~12.9 KiB SMEM (<= 64 KiB default carveout).
//    - 1D persistent loop capped at 752 CTAs (188 SMs * 4 = 1 wave): ZERO dead CTAs!
//      tile_idx = w >> 4, n_block = w & 15 (sibling N-blocks co-scheduled for L2 a2_q!).
//    - 100% ld_na_ef_v8_struct (LDG.E.NA.EFL2.LTC128B.256) eliminates L1 pollution on w2.
//    - Early w2 + s_sw + s_wt prefetch BEFORE pdl_wait_primary() on iter 0!
//    - pdl_trigger_launch() emitted once before final iteration's epilogue stores.
//    - Zero loop-carried outer registers + volatile S2R readers -> REG <= 64, STACK:0!
// ============================================================================
template <bool kHalfTile>
__device__ __forceinline__ void moe_grouped_down_tile16_persist_body(
    const uint8_t* __restrict__ w2_e,
    int n_block_ld,
    int tile_start_ld,
    int tile_count_ld,
    bool do_pdl_wait,
    const int32_t& s_tile_start,
    const int32_t& s_tile_count,
    const int32_t& s_w_cur,
    const int32_t& s_total_work,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted,
    float (&s_sx)[16][MoeConfig::kIntermediateSize / 128 + 1],
    const float (&s_sw)[MoeConfig::kIntermediateSize / 128],
    float (&s_wt)[16],
    Word (&s_x_full8)[4][8][32],
    Word (&s_x_full16)[4][16][32],
    __nv_bfloat16 (&s_out)[16][144]) {
    constexpr int kH = kHalfTile ? 1 : 2;
    constexpr int kRows = kHalfTile ? 8 : 16;
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const int tx = tile16_read_tid_x();
    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                        + size_t(n_block_ld * 128 + (tx >> 5) * 16 + ((tx >> 2) & 7)) * kU4PerRow
                        + (tx & 3) * 2;
    const uint8_t* tile_a2_q = a2_q + uint32_t(tile_start_ld) * uint32_t(K);
    float y[kH][4] = {{0}};

    if constexpr (kHalfTile) {
        // Early K-group 0 LDG.E.NA.EFL2.LTC128B.256 prefetch BEFORE pdl_wait_primary() on iter 0!
        u32x8 cur0 = ld_na_ef_v8_struct(a_r0);
        u32x8 cur1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow);

        const int wt_tid = tx - 64;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        if (do_pdl_wait) {
            pdl_wait_primary();
        }

        const int sx_tid = tx - 32;
        if (sx_tid >= 0 && sx_tid < kRows * kGroups) {
            const int col = sx_tid >> 2;
            const int grp = sx_tid & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_ld + col) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
        if (tx < tile_count_ld * kU4PerRow) {
            const int col = tx >> 5;
            const int grp = (tx >> 3) & 3;
            const int u4_idx = tx & 7;
            const int su4 = u4_idx ^ col;
            *reinterpret_cast<uint4*>(&s_x_full8[grp][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
        }
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                nxt0 = ld_na_ef_v8_struct(a_r0 + 8);
                nxt1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
            } else {
                nxt0 = {};
                nxt1 = {};
            }
            const int tk = tile16_read_tid_x();
            const int group_id_k = (tk >> 2) & 7;
            const int tid_k = tk & 3;
            float d[1][4] = {{0}};
            run_kgroup_mma_v8_noshuf<1>(s_x_full8[grp], cur0, cur1, group_id_k, tid_k, d);
            const float swg = s_sw[grp];
            const float s0 = __fmul_rn(s_sx[2 * tid_k][grp], swg);
            const float s1 = __fmul_rn(s_sx[2 * tid_k + 1][grp], swg);
            y[0][0] = __fmaf_rn(d[0][0], s0, y[0][0]);
            y[0][1] = __fmaf_rn(d[0][1], s1, y[0][1]);
            y[0][2] = __fmaf_rn(d[0][2], s0, y[0][2]);
            y[0][3] = __fmaf_rn(d[0][3], s1, y[0][3]);
            cur0 = nxt0;
            cur1 = nxt1;
        }
    } else {
        // Full tile (9..16 rows): early K-group 0 LDG.E.NA.EFL2.LTC128B.256 prefetch before pdl_wait_primary().
        const int wt_tid = tx - 128;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        if (do_pdl_wait) {
            pdl_wait_primary();
        }

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tx + it * 256;
            const int grp = idx >> 7;
            const int col = (idx >> 3) & 15;
            const int u4_idx = idx & 7;
            const int su4 = u4_idx ^ (col & 7);
            *reinterpret_cast<uint4*>(&s_x_full16[grp][col][su4 * 4]) =
                (col < tile_count_ld)
                    ? ld_global_ca_u4(reinterpret_cast<const uint4*>(
                          tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u))
                    : make_uint4(0, 0, 0, 0);
        }
        if (tx < kRows * kGroups) {
            const int col = tx >> 2;
            const int grp = tx & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_ld + col) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_full16[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(tx & 31);
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            const int tid_k = tile16_read_tid_x() & 3;
            u32x8 w0 = ld_na_ef_v8_struct(a_r0);
            u32x8 w1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow);
            w0.lo = quad_transpose_u4(w0.lo, tid_k);
            w0.hi = quad_transpose_u4(w0.hi, tid_k);
            w1.lo = quad_transpose_u4(w1.lo, tid_k);
            w1.hi = quad_transpose_u4(w1.hi, tid_k);

            float d[2][4] = {{0}};
            run_kgroup_mma_v8_ldsm2_lean(sx_smem0 + uint32_t(grp * 2048), w0, w1, 0u, d);
            const float swg = s_sw[grp];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float s0 = __fmul_rn(s_sx[h * 8 + 2 * tid_k][grp], swg);
                const float s1 = __fmul_rn(s_sx[h * 8 + 2 * tid_k + 1][grp], swg);
                y[h][0] = __fmaf_rn(d[h][0], s0, y[h][0]);
                y[h][1] = __fmaf_rn(d[h][1], s1, y[h][1]);
                y[h][2] = __fmaf_rn(d[h][2], s0, y[h][2]);
                y[h][3] = __fmaf_rn(d[h][3], s1, y[h][3]);
            }
        }
    }

    const int ep_tx = tile16_read_tid_x();
    const int warp = ep_tx >> 5;
    const int lane = ep_tx & 31;
    const int group_id = (lane >> 2) & 7;
    const int tid = lane & 3;
    const int local_r = warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const int w_ep = s_w_cur;
    const int col_base = (w_ep & 15) * 128;

    const bool is_even_g = (group_id & 1) == 0;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        const int c0 = h * 8 + 2 * tid;
        const int c1 = c0 + 1;
        const float w0 = (c0 < tile_count) ? s_wt[c0] : 0.0f;
        const float w1 = (c1 < tile_count) ? s_wt[c1] : 0.0f;
        const __nv_bfloat16 b0_lo = __float2bfloat16_rn(__fmul_rn(y[h][0], w0));
        const __nv_bfloat16 b0_hi = __float2bfloat16_rn(__fmul_rn(y[h][2], w0));
        const __nv_bfloat16 b1_lo = __float2bfloat16_rn(__fmul_rn(y[h][1], w1));
        const __nv_bfloat16 b1_hi = __float2bfloat16_rn(__fmul_rn(y[h][3], w1));
        const __nv_bfloat16 p0_lo = __shfl_xor_sync(0xFFFFFFFFu, b0_lo, 4);
        const __nv_bfloat16 p0_hi = __shfl_xor_sync(0xFFFFFFFFu, b0_hi, 4);
        const __nv_bfloat16 p1_lo = __shfl_xor_sync(0xFFFFFFFFu, b1_lo, 4);
        const __nv_bfloat16 p1_hi = __shfl_xor_sync(0xFFFFFFFFu, b1_hi, 4);
        if (is_even_g) {
            if (c0 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r]) =
                    __halves2bfloat162(b0_lo, p0_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r + 8]) =
                    __halves2bfloat162(b0_hi, p0_hi);
            }
            if (c1 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r]) =
                    __halves2bfloat162(b1_lo, p1_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r + 8]) =
                    __halves2bfloat162(b1_hi, p1_hi);
            }
        }
    }
    __syncthreads();
    if (w_ep + tile16_read_nctaid_x() >= s_total_work) {
        pdl_trigger_launch();
    }

    if (ep_tx < tile_count * 8) {
        const int out_r = ep_tx >> 3;   // 0..15
        const int out_v8 = ep_tx & 7;   // 0..7 (8 u32x8 = 128 BF16/row)
        const u32x8 v = *reinterpret_cast<const u32x8*>(&s_out[out_r][out_v8 * 16]);
        st_global_v8(
            reinterpret_cast<u32x8*>(down_sorted + size_t(tile_start + out_r) * N + col_base) + out_v8,
            v);
    }
}

__global__ __launch_bounds__(256, 4) void moe_grouped_down_tile16_persist_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted) {
    const int active_tiles = ld_global_ca_i32(num_tiles);
    const int total_work_init = active_tiles * MoeConfig::kHiddenBlocks;  // active_tiles * 16
    const int w_init = int(blockIdx.x);
    if (w_init >= total_work_init) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 16;
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __shared__ int32_t s_w_cur;
    __shared__ int32_t s_total_work;
    __shared__ int32_t s_is_first;
    __shared__ float s_sx[TILE_M][kGroups + 1];      // 320 B (+1 pad eliminates 4-way bank conflicts)
    __shared__ float s_sw[kGroups];                  //  16 B
    __shared__ float s_wt[TILE_M];                   //  64 B
    __shared__ __align__(128) union {
        uint4 s_x_u4[kU4PerRow];                     //   512 B (count == 1)
        Word s_x_full8[4][8][32];                    // 4,096 B (count 2..8)
        Word s_x_full16[4][16][32];                  // 8,192 B (count 9..16)
    } smem_x;
    __shared__ __align__(32) __nv_bfloat16 s_out[16][144];  // 4,608 B (un-unioned -> 0 post-K sync!)

    if (tile16_read_tid_x() == 0) {
        s_w_cur = w_init;
        s_total_work = total_work_init;
        s_is_first = 1;
    }
    __syncthreads();

    for (;;) {
        const int tx = tile16_read_tid_x();
        const int w = s_w_cur;
        const bool is_first = (s_is_first != 0);
        const int tile_idx = w >> 4;
        const int n_block = w & 15;
        const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
        const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
        const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
        const bool small_tile = use_small_tile16(tiles, tile_idx, tile_expert, tile_count_init);
        const uint8_t* w2_e = w2 + size_t(tile_expert) * MoeExpertSoaLayout::kW2ExpertBytes;
        const float* s2_e = w2_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW2ScaleExpertElems;

        if (tx == 0) {
            s_tile_start = tile_start_init;
            s_tile_count = tile_count_init;
        }
        const int sw_tid = tx - 160;
        if (sw_tid >= 0 && sw_tid < kGroups) {
            s_sw[sw_tid] = __ldg(s2_e + n_block * kGroups + sw_tid);
        }

        if (small_tile && tile_count_init == 1) {
            const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                                + size_t(n_block * 128 + (tx >> 5) * 16 + ((tx >> 2) & 7)) * kU4PerRow
                                + (tx & 3) * 2;
            u32x8 cur0 = ld_na_ef_v8_struct(a_r0);
            u32x8 cur1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow);

            if (tx == 64) {
                s_wt[0] = ld_global_ca_f32(sorted_weights + tile_start_init);
            }
            if (is_first) {
                pdl_wait_primary();
            }

            if (tx < kU4PerRow) {
                smem_x.s_x_u4[tx] = ld_global_ca_u4(
                    reinterpret_cast<const uint4*>(a2_q + uint32_t(tile_start_init) * uint32_t(K)) + tx);
            }
            if (tx >= 32 && tx < 36) {
                const int grp = tx - 32;
                s_sx[0][grp] = ld_global_ca_f32(a2_scales + uint32_t(tile_start_init) * uint32_t(kGroups) + uint32_t(grp));
            }
            __syncthreads();

            const int tid_k = tile16_read_tid_x() & 3;
            float y0 = 0.0f, y1 = 0.0f;

            #pragma unroll 1
            for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
                u32x8 nxt0, nxt1;
                if (grp + 1 < kGroups) {
                    nxt0 = ld_na_ef_v8_struct(a_r0 + 8);
                    nxt1 = ld_na_ef_v8_struct(a_r0 + 8 * kU4PerRow + 8);
                } else {
                    nxt0 = {};
                    nxt1 = {};
                }
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                run_kgroup_mma_v8_noshuf_c1(smem_x.s_x_u4, grp, cur0, cur1, tid_k, d0, d1, d2, d3);
                const float sc = __fmul_rn(s_sx[0][grp], s_sw[grp]);
                y0 = __fmaf_rn(d0, sc, y0);
                y1 = __fmaf_rn(d2, sc, y1);
                cur0 = nxt0;
                cur1 = nxt1;
            }

            const int ep_tx = tile16_read_tid_x();
            const int w_ep = s_w_cur;
            const int tot_ep = s_total_work;
            const int w_next = w_ep + tile16_read_nctaid_x();
            if (w_next >= tot_ep) {
                pdl_trigger_launch();
            }

            // Zero-sync warp-direct 32B coalesced store.
            const int warp = ep_tx >> 5;
            const int lane = ep_tx & 31;
            const float wt = s_wt[0];
            const uint16_t h0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y0, wt)));
            const uint16_t h1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y1, wt)));
            const int src_lo = (lane & 3) * 8;
            const int src_hi = src_lo + 4;
            const uint16_t a0 = __shfl_sync(0xFFFFFFFFu, h0, src_lo);
            const uint16_t a1 = __shfl_sync(0xFFFFFFFFu, h0, src_hi);
            const uint16_t b0 = __shfl_sync(0xFFFFFFFFu, h1, src_lo);
            const uint16_t b1 = __shfl_sync(0xFFFFFFFFu, h1, src_hi);
            if (lane < 8) {
                const uint32_t packed = (lane < 4)
                                            ? (uint32_t(a0) | (uint32_t(a1) << 16))
                                            : (uint32_t(b0) | (uint32_t(b1) << 16));
                *reinterpret_cast<uint32_t*>(
                    down_sorted + size_t(s_tile_start) * N + (w_ep & 15) * 128 + warp * 16 + lane * 2) = packed;
            }
            if (w_next >= tot_ep) break;
            __syncthreads();
            if (ep_tx == 0) {
                s_w_cur = w_next;
                s_is_first = 0;
            }
            __syncthreads();
            continue;
        }

        if (small_tile) {
            moe_grouped_down_tile16_persist_body<true>(
                w2_e, n_block, tile_start_init, tile_count_init, is_first,
                s_tile_start, s_tile_count, s_w_cur, s_total_work,
                a2_q, a2_scales, sorted_weights, down_sorted,
                s_sx, s_sw, s_wt, smem_x.s_x_full8, smem_x.s_x_full16, s_out);
        } else {
            moe_grouped_down_tile16_persist_body<false>(
                w2_e, n_block, tile_start_init, tile_count_init, is_first,
                s_tile_start, s_tile_count, s_w_cur, s_total_work,
                a2_q, a2_scales, sorted_weights, down_sorted,
                s_sx, s_sw, s_wt, smem_x.s_x_full8, smem_x.s_x_full16, s_out);
        }

        const int w_next = s_w_cur + tile16_read_nctaid_x();
        if (w_next >= s_total_work) break;
        __syncthreads();
        if (tile16_read_tid_x() == 0) {
            s_w_cur = w_next;
            s_is_first = 0;
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. A/B Environment Controls & Drop-In Launch Helpers (100% CUDA-Graph Safe)
// ============================================================================
inline int env_moe_tile16_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("Q4_MOE_TILE16_MODE");
        if (v == nullptr) return 2;  // Default: non-persistent 1024T Split-K=2 + 256T down (SM120 winner)
        if (v[0] == '0') return 0;   // A/B: 512T Cluster-2 Split-K persistent
        if (v[0] == '1') return 1;   // A/B: 512T Non-Cluster persistent (16 K-groups/CTA)
        return 2;
    }();
    return mode;
}

inline bool env_moe_bucket_512t_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("Q4_MOE_BUCKET_512T");
        return (v != nullptr && v[0] == '1');  // Opt in to the alternative bucket and permutation path.
    }();
    return enabled;
}

inline int env_moe_tile16_waves() noexcept {
    static const int waves = []() {
        const char* v = std::getenv("Q4_MOE_TILE16_WAVES");
        if (v == nullptr) return 1;  // Default: 1 exact SM120 wave (376 CTAs 512T / 752 CTAs 256T)
        const int parsed = std::atoi(v);
        return (parsed < 1) ? 1 : ((parsed > 4) ? 4 : parsed);
    }();
    return waves;
}

inline void launch_moe_fused_bucket_permute_512t(
    const int32_t* top_ids,
    const float* top_weights,
    int total_assignments,
    int tile_shift,
    int32_t* num_tiles,
    MoeTile* tiles,
    int32_t* sorted_tok_ids,
    float* sorted_weights,
    int32_t* inverse_map,
    cudaStream_t stream,
    bool pdl_wait = true) {
    if (pdl_wait) {
        launch_pdl_kernel_ex(
            moe_fused_bucket_permute_512t_kernel<true>,
            dim3(1), dim3(512), stream,
            top_ids, top_weights, total_assignments, tile_shift,
            num_tiles, tiles, sorted_tok_ids, sorted_weights, inverse_map);
    } else {
        launch_pdl_kernel_ex(
            moe_fused_bucket_permute_512t_kernel<false>,
            dim3(1), dim3(512), stream,
            top_ids, top_weights, total_assignments, tile_shift,
            num_tiles, tiles, sorted_tok_ids, sorted_weights, inverse_map);
    }
}

// Returns true if handled by optimized tile16 path (mode 0 or 1);
// returns false for Q4_MOE_TILE16_MODE=2 to select 1024-thread tile16 kernels.
inline bool launch_moe_tile16_opt(
    const uint8_t* w13,
    const float* w13_scale_inv,
    const uint8_t* w2,
    const float* w2_scale_inv,
    const uint8_t* a1_q,
    const float* a1_scales,
    int max_tiles,
    MoeWorkspace& ws,
    cudaStream_t stream,
    bool pdl_wait_gate_up) {
    const int mode = env_moe_tile16_mode();
    if (mode == 2) return false;
    if (max_tiles <= 0) return true;

    const int num_sms = q4_get_device_sm_count();
    const int waves = env_moe_tile16_waves();
    const int max_gu_work = max_tiles * MoeConfig::kInterBlocks;
    const int max_dn_work = max_tiles * MoeConfig::kHiddenBlocks;

    if (mode == 0) {
        // Mode 0: 512T Cluster-2 Split-K persistent (num_sms clusters = 2*num_sms CTAs per wave).
        const int num_clusters = std::min(max_gu_work, num_sms * waves);
        const dim3 gu_grid(num_clusters * 2);
        if (pdl_wait_gate_up) {
            launch_pdl_kernel_ex(
                moe_grouped_gate_up_silu_quant_tile16_c2_persist_kernel<true>,
                gu_grid, dim3(512), stream,
                w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                ws.a2_q, ws.a2_scales);
        } else {
            launch_pdl_kernel_ex(
                moe_grouped_gate_up_silu_quant_tile16_c2_persist_kernel<false>,
                gu_grid, dim3(512), stream,
                w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                ws.a2_q, ws.a2_scales);
        }
    } else {
        // Mode 1: 512T Non-Cluster persistent (2*num_sms CTAs per wave).
        const int gu_blocks = std::min(max_gu_work, num_sms * 2 * waves);
        if (pdl_wait_gate_up) {
            launch_pdl_kernel_ex(
                moe_grouped_gate_up_silu_quant_tile16_512t_persist_kernel<true>,
                dim3(gu_blocks), dim3(512), stream,
                w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                ws.a2_q, ws.a2_scales);
        } else {
            launch_pdl_kernel_ex(
                moe_grouped_gate_up_silu_quant_tile16_512t_persist_kernel<false>,
                dim3(gu_blocks), dim3(512), stream,
                w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                ws.a2_q, ws.a2_scales);
        }
    }

    // 256T Persistent Down (4 CTAs/SM -> 4*num_sms CTAs per wave).
    const int dn_blocks = std::min(max_dn_work, num_sms * 4 * waves);
    launch_pdl_kernel_ex(
        moe_grouped_down_tile16_persist_kernel,
        dim3(dn_blocks), dim3(256), stream,
        w2, w2_scale_inv, ws.a2_q, ws.a2_scales, ws.num_tiles, ws.tiles, ws.sorted_weights,
        ws.down_sorted);
    return true;
}


// ============================================================================
// 4b. TILE_M = 32 Prefill Fast Path (M >= 256)
//     SM120 high-occupancy tile32 design:
//     - gate_up: 512T (16 warps: warps 0..7 gate, warps 8..15 up) at 2 CTAs/SM
//       (REG:64, STACK:0, LOCAL:0), 256-bit load L1-evict/L2-retain, bank-free
//       LDSM.16.M88.4, 4-K-group cp.async batching (4 K-loop barriers), and
//       compile-time <kHalfTile> full 16-K-group preload for tail tiles (count <= 16).
//     - down: 256T at 4 CTAs/SM (REG:64, STACK:0, LOCAL:0), 256-bit load
//       L1-evict/L2-retain, bank-free LDSM.16.M88.4, 4-K-group preload
//       (0 barriers on count <= 16, 1 barrier on full tile), and single-pass
//       32B-aligned 256-bit store epilogue.
//     100% native FP8 E4M3 128x128 block-scaled math + FP32 scale_inv (ZERO E8M0).
// ============================================================================

// 把连续 4 组 K × 32 行（16 KB）写入交错排布的共享内存 s_x[4][32][32]
// using 512 threads (2 cp.async.cg.16/thread) to cut K-loop __syncthreads() from 16 to 4.
__device__ __forceinline__ void stage_4kgroups_cpasync_tile32_512t(
    Word (&s_x)[4][32][32],
    const uint8_t* __restrict__ base_q,
    const int32_t* __restrict__ s_tok,
    int tile_count,
    int grp_base) {
    constexpr int K = MoeConfig::kHiddenSize;  // 2048
    const int g_pair = threadIdx.x >> 8;       // 0..1
    const int col = (threadIdx.x >> 3) & 31;   // 0..31
    const int u4_idx = threadIdx.x & 7;        // 0..7
    const int su4 = u4_idx ^ (col & 7);
    if (col < tile_count) {
        const int row = s_tok[col];
        const uint8_t* src = base_q + uint32_t(row) * uint32_t(K) +
                             uint32_t(grp_base + g_pair * 2) * 128u + uint32_t(u4_idx) * 16u;
        cp_async_cg_16(&s_x[g_pair * 2 + 0][col][su4 * 4], src, 16);
        cp_async_cg_16(&s_x[g_pair * 2 + 1][col][su4 * 4], src + 128, 16);
    } else {
        cp_async_cg_16(&s_x[g_pair * 2 + 0][col][su4 * 4], base_q, 0);
        cp_async_cg_16(&s_x[g_pair * 2 + 1][col][su4 * 4], base_q, 0);
    }
}

// kTier: 1 = count 2..8 (1 h-tile, 16KB active-only preload, 0 K-loop barriers, 0 post-K sync)
//        2 = count 9..16 (2 h-tiles, 32KB full preload, 0 K-loop barriers, 1-grp SW prefetch)
//        3 = count 17..32 (4 h-tiles, 2x4-grp cp.async double-buffer, 3 K-loop barriers)
template <int kTier>
__device__ __forceinline__ void moe_grouped_gate_up_silu_quant_tile32_body(
    const uint8_t* __restrict__ w13_e,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales,
    int tile_count_ld,
    const int32_t& s_tile_start,
    const int32_t& s_tile_count,
    const int32_t (&s_tok)[32],
    float (&s_sx)[MoeConfig::kHiddenSize / 128][32],
    const float (&s_sw)[2][MoeConfig::kHiddenSize / 128],
    Word (&s_x_full8)[16][8][32],
    float (&s_gate8)[8][132],
    float (&s_up8)[8][132],
    Word (&s_x_full16)[16][16][32],
    Word (&s_x_dbl)[2][4][32][32],
    float (&s_gate)[32][132],
    float (&s_up)[32][132]) {
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4
    constexpr int kH = (kTier == 1) ? 1 : ((kTier == 2) ? 2 : 4);

    float y[kH][4] = {{0}};

    if constexpr (kTier == 1) {
        const uint4* ap = reinterpret_cast<const uint4*>(
                              w13_e + ((threadIdx.x >> 8) ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                          : MoeExpertSoaLayout::kW13GateOffsetBytes))
                          + size_t(blockIdx.y * 128 + ((threadIdx.x >> 5) & 7) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                          + (threadIdx.x & 3) * 2;
        u32x8 cur0, cur1;
        ld_na_ef_v8(ap, cur0.lo, cur0.hi);
        ld_na_ef_v8(ap + 8 * kU4PerRow, cur1.lo, cur1.hi);

        // Sparse L2-cached preload of ONLY active rows (col < tile_count, <= 2 loads/thread).
        const int total_u4 = tile_count_ld * kU4PerRow;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = threadIdx.x + it * 512;
            if (idx < total_u4) {
                const int col = idx >> 7;
                const int grp = (idx >> 3) & 15;
                const int u4_idx = idx & 7;
                const int su4 = u4_idx ^ col;
                const int row = s_tok[col];
                *reinterpret_cast<uint4*>(&s_x_full8[grp][col][su4 * 4]) =
                    ld_global_ca_u4(reinterpret_cast<const uint4*>(
                        a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
            }
        }
        if (threadIdx.x < 8 * kGroups) {
            const int c = threadIdx.x >> 4;
            const int grp = threadIdx.x & 15;
            const int tok = s_tok[c];
            s_sx[grp][c] = (tok >= 0)
                ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
                : 0.0f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, ap += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                ld_na_ef_v8(ap + 8, nxt0.lo, nxt0.hi);
                ld_na_ef_v8(ap + 8 * kU4PerRow + 8, nxt1.lo, nxt1.hi);
            }
            const int tid_k = threadIdx.x & 3;
            const int group_id_k = (threadIdx.x >> 2) & 7;
            float d[1][4] = {{0}};
            run_kgroup_mma_v8<1>(&s_x_full8[grp][0][0], cur0, cur1, group_id_k, tid_k, d);
            const float sw = s_sw[threadIdx.x >> 8][grp];
            const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[grp][2 * tid_k]);
            const float s0 = __fmul_rn(sxf.x, sw);
            const float s1 = __fmul_rn(sxf.y, sw);
            y[0][0] = __fmaf_rn(d[0][0], s0, y[0][0]);
            y[0][1] = __fmaf_rn(d[0][1], s1, y[0][1]);
            y[0][2] = __fmaf_rn(d[0][2], s0, y[0][2]);
            y[0][3] = __fmaf_rn(d[0][3], s1, y[0][3]);
            cur0 = nxt0;
            cur1 = nxt1;
        }
    } else if constexpr (kTier == 2) {
        const uint4* ap = reinterpret_cast<const uint4*>(
                              w13_e + ((threadIdx.x >> 8) ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                          : MoeExpertSoaLayout::kW13GateOffsetBytes))
                          + size_t(blockIdx.y * 128 + ((threadIdx.x >> 5) & 7) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                          + (threadIdx.x & 3) * 2;
        u32x8 cur0, cur1;
        ld_na_ef_v8(ap, cur0.lo, cur0.hi);
        ld_na_ef_v8(ap + 8 * kU4PerRow, cur1.lo, cur1.hi);

        // Preload ALL 16 K-groups x 16 rows (32 KB = 2048 u4 -> 4 L1/L2-cached loads/thread; 0 K-loop barriers!).
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = threadIdx.x + it * 512;
            const int col = idx >> 7;          // 0..15
            const int grp = (idx >> 3) & 15;   // 0..15
            const int u4_idx = idx & 7;
            const int su4 = u4_idx ^ (col & 7);
            if (col < tile_count_ld) {
                const int row = s_tok[col];
                *reinterpret_cast<uint4*>(&s_x_full16[grp][col][su4 * 4]) =
                    ld_global_ca_u4(reinterpret_cast<const uint4*>(
                        a1_q + uint32_t(row) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
            } else {
                *reinterpret_cast<uint4*>(&s_x_full16[grp][col][su4 * 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (threadIdx.x < 16 * kGroups) {
            const int c = threadIdx.x >> 4;
            const int grp = threadIdx.x & 15;
            const int tok = s_tok[c];
            s_sx[grp][c] = (tok >= 0)
                ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
                : 0.0f;
        }
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_full16[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, ap += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                ld_na_ef_v8(ap + 8, nxt0.lo, nxt0.hi);
                ld_na_ef_v8(ap + 8 * kU4PerRow + 8, nxt1.lo, nxt1.hi);
            }
            const int tid_k = threadIdx.x & 3;
            cur0.lo = quad_transpose_u4(cur0.lo, tid_k);
            cur0.hi = quad_transpose_u4(cur0.hi, tid_k);
            cur1.lo = quad_transpose_u4(cur1.lo, tid_k);
            cur1.hi = quad_transpose_u4(cur1.hi, tid_k);
            float d[2][4] = {{0}};
            run_kgroup_mma_v8_ldsm2_lean(sx_smem0 + uint32_t(grp * 2048), cur0, cur1, 0u, d);
            const float sw = s_sw[threadIdx.x >> 8][grp];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[grp][h * 8 + 2 * tid_k]);
                const float s0 = __fmul_rn(sxf.x, sw);
                const float s1 = __fmul_rn(sxf.y, sw);
                y[h][0] = __fmaf_rn(d[h][0], s0, y[h][0]);
                y[h][1] = __fmaf_rn(d[h][1], s1, y[h][1]);
                y[h][2] = __fmaf_rn(d[h][2], s0, y[h][2]);
                y[h][3] = __fmaf_rn(d[h][3], s1, y[h][3]);
            }
            cur0 = nxt0;
            cur1 = nxt1;
        }
        __syncthreads();
    } else {
        stage_4kgroups_cpasync_tile32_512t(s_x_dbl[0], a1_q, s_tok, tile_count_ld, 0);
        cp_async_commit_group();
        const int c = threadIdx.x >> 4;
        const int grp = threadIdx.x & 15;
        const int tok = s_tok[c];
        s_sx[grp][c] = (tok >= 0)
            ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp))
            : 0.0f;
        cp_async_wait_group<0>();
        __syncthreads();

        const uint4* ap = reinterpret_cast<const uint4*>(
                              w13_e + ((threadIdx.x >> 8) ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                          : MoeExpertSoaLayout::kW13GateOffsetBytes))
                          + size_t(blockIdx.y * 128 + ((threadIdx.x >> 5) & 7) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                          + (threadIdx.x & 3) * 2;
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_dbl[0][0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);

        #pragma unroll 1
        for (int st = 0; st < 4; ++st, ap += 32) {
            const int grp0 = st * 4;
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            if (st + 1 < 4) {
                stage_4kgroups_cpasync_tile32_512t(s_x_dbl[nxt], a1_q, s_tok, s_tile_count, grp0 + 4);
                cp_async_commit_group();
            }
            const uint32_t stage_addr = sx_smem0 + uint32_t(cur * 16384);
            #pragma unroll 1
            for (int sg = 0; sg < 4; ++sg) {
                const int grp = grp0 + sg;
                const int tid_k = threadIdx.x & 3;
                u32x8 w0, w1;
                ld_na_ef_v8(ap + sg * 8, w0.lo, w0.hi);
                ld_na_ef_v8(ap + 8 * kU4PerRow + sg * 8, w1.lo, w1.hi);
                w0.lo = quad_transpose_u4(w0.lo, tid_k);
                w0.hi = quad_transpose_u4(w0.hi, tid_k);
                w1.lo = quad_transpose_u4(w1.lo, tid_k);
                w1.hi = quad_transpose_u4(w1.hi, tid_k);
                const float sw = s_sw[threadIdx.x >> 8][grp];
                const uint32_t kg_addr = stage_addr + uint32_t(sg * 4096);
                #pragma unroll 1
                for (int hh = 0; hh < 2; ++hh) {
                    float d[2][4] = {{0}};
                    run_kgroup_mma_v8_ldsm2_lean(kg_addr, w0, w1, uint32_t(hh * 2048), d);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int h = hh * 2 + j;
                        const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[grp][h * 8 + 2 * tid_k]);
                        const float s0 = __fmul_rn(sxf.x, sw);
                        const float s1 = __fmul_rn(sxf.y, sw);
                        if (hh == 0) {
                            y[j][0] = __fmaf_rn(d[j][0], s0, y[j][0]);
                            y[j][1] = __fmaf_rn(d[j][1], s1, y[j][1]);
                            y[j][2] = __fmaf_rn(d[j][2], s0, y[j][2]);
                            y[j][3] = __fmaf_rn(d[j][3], s1, y[j][3]);
                        } else {
                            y[2 + j][0] = __fmaf_rn(d[j][0], s0, y[2 + j][0]);
                            y[2 + j][1] = __fmaf_rn(d[j][1], s1, y[2 + j][1]);
                            y[2 + j][2] = __fmaf_rn(d[j][2], s0, y[2 + j][2]);
                            y[2 + j][3] = __fmaf_rn(d[j][3], s1, y[2 + j][3]);
                        }
                    }
                }
            }
            if (st + 1 < 4) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }
    }

    // Re-read threadIdx.x in epilogue so K-loop stays spill-free (REG:64, STACK:0, LOCAL:0).
    pdl_trigger_launch();
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int g = blockIdx.y;
    const int warp = ep_tx >> 5;
    const int is_up = warp >> 3;
    const int sub_warp = warp & 7;
    const int lane = ep_tx & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int local_r = sub_warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);

    if constexpr (kTier == 1) {
        const int c0 = 2 * tid;
        const int c1 = c0 + 1;
        if (is_up) {
            if (c0 < tile_count) {
                s_up8[c0][local_r] = y[0][0];
                s_up8[c0][local_r + 8] = y[0][2];
            }
            if (c1 < tile_count) {
                s_up8[c1][local_r] = y[0][1];
                s_up8[c1][local_r + 8] = y[0][3];
            }
        } else {
            if (c0 < tile_count) {
                s_gate8[c0][local_r] = y[0][0];
                s_gate8[c0][local_r + 8] = y[0][2];
            }
            if (c1 < tile_count) {
                s_gate8[c1][local_r] = y[0][1];
                s_gate8[c1][local_r + 8] = y[0][3];
            }
        }
        __syncthreads();

        if (warp < tile_count) {
            const int base_idx = lane * 4;
            const float4 gv = *reinterpret_cast<const float4*>(&s_gate8[warp][base_idx]);
            const float4 uv = *reinterpret_cast<const float4*>(&s_up8[warp][base_idx]);
            const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
            const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
            const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
            const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            amax = warp_reduce_max(amax);
            const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
            const float inv_scale = fast_rcp_f32(scale);
            const int dst_row = tile_start + warp;
            if (lane == 0) {
                a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
            }
            const uint32_t packed = f32x4_to_e4m3fn_x4(
                __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
            *reinterpret_cast<uint32_t*>(
                a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < kH; ++h) {
            const int c0 = h * 8 + 2 * tid;
            const int c1 = c0 + 1;
            if (is_up) {
                if (c0 < tile_count) {
                    s_up[c0][local_r] = y[h][0];
                    s_up[c0][local_r + 8] = y[h][2];
                }
                if (c1 < tile_count) {
                    s_up[c1][local_r] = y[h][1];
                    s_up[c1][local_r + 8] = y[h][3];
                }
            } else {
                if (c0 < tile_count) {
                    s_gate[c0][local_r] = y[h][0];
                    s_gate[c0][local_r + 8] = y[h][2];
                }
                if (c1 < tile_count) {
                    s_gate[c1][local_r] = y[h][1];
                    s_gate[c1][local_r + 8] = y[h][3];
                }
            }
        }
        __syncthreads();

        constexpr int kSubs = (kTier == 2) ? 1 : 2;
        #pragma unroll
        for (int sub = 0; sub < kSubs; ++sub) {
            const int col = warp + sub * 16;
            if (col < tile_count) {
                const int base_idx = lane * 4;
                const float4 gv = *reinterpret_cast<const float4*>(&s_gate[col][base_idx]);
                const float4 uv = *reinterpret_cast<const float4*>(&s_up[col][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
                const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
                const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
                const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_row = tile_start + col;
                if (lane == 0) {
                    a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g)] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g) * 128u + uint32_t(base_idx)) = packed;
            }
        }
    }
}

// Tiled SM120 FP8 block-scaled grouped gate+up + fused SiLU-mul + 128-block FP8 quant.
// Swapped Grid: (max_tiles, 4). Block: 512 threads (16 warps: warps 0..7 = gate, warps 8..15 = up).
// High-occupancy 2-CTA/SM design (REG:64, STACK:0, LOCAL:0, 32 warps/SM = 67% occupancy):
// - Swapped grid (tile_idx=blockIdx.x, g=blockIdx.y) co-schedules sibling tiles of each expert
//   on the same 512 KiB gate+up slice of w13 for high L2 weight reuse.
// - L1::no_allocate.L2::evict_first 256-bit w13 loads (`ld_na_ef_v8`, zero L1 pollution)
//   preserve a1_q/a2_q/down_sorted/metadata in 128 MiB L2.
// - Transposed bank-free s_sx[kGroups][TILE_M] (LDS.64) + IEEE FP32 __fmaf_rn scale-accum.
// - 4-tier dispatch + SM120 dependent-kernel early launch producer trigger before epilogue.
__global__ __launch_bounds__(512, 2) void moe_grouped_gate_up_silu_quant_tile32_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 32;
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const int g = blockIdx.y;
    const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    __shared__ int32_t s_tok[TILE_M];
    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __align__(8) __shared__ float s_sx[kGroups][TILE_M];  // transposed for bank-free LDS.64 (float2) loads
    __shared__ float s_sw[2][kGroups];
    __shared__ __align__(128) union {
        struct {
            union {
                uint4 s_x_u4[kU4PerRow];          //  2,048 B (count == 1)
                Word s_x_full8[16][8][32];        // 16,384 B (count 2..8)
            } x8;
            float s_gate8[8][132];                //  4,224 B (un-unioned -> 0 post-K sync!)
            float s_up8[8][132];                  //  4,224 B
        } q8;                                     // 24,832 B
        Word s_x_full16[16][16][32];              // 32,768 B (count 9..16: all 16 K-groups x 16 rows)
        Word s_x_dbl[2][4][TILE_M][32];           // 32,768 B (count 17..32: 2 stages x 4 K-groups x 32 rows)
        struct {
            float s_gate[32][132];                // 16,896 B
            float s_up[32][132];                  // 16,896 B
        } ep;                                     // 33,792 B
    } smem;

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 256;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[0][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g * kGroups + sw_tid);
        s_sw[1][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g * kGroups + sw_tid);
    }

    if (tile_count_init == 1) {
        const uint4* ap = reinterpret_cast<const uint4*>(
                              w13_e + ((threadIdx.x >> 8) ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                          : MoeExpertSoaLayout::kW13GateOffsetBytes))
                          + size_t(g * 128 + ((threadIdx.x >> 5) & 7) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                          + (threadIdx.x & 3) * 2;
        u32x8 cur0, cur1;
        ld_na_ef_v8(ap, cur0.lo, cur0.hi);
        ld_na_ef_v8(ap + 8 * kU4PerRow, cur1.lo, cur1.hi);

        const int tok0 = ld_global_ca_i32(sorted_tok_ids + tile_start_init);
        if (threadIdx.x < kU4PerRow) {
            smem.q8.x8.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a1_q + uint32_t(tok0) * uint32_t(K)) + threadIdx.x);
        } else if (threadIdx.x < kU4PerRow + kGroups) {
            const int idx = threadIdx.x - kU4PerRow;
            s_sx[idx][0] = ld_global_ca_f32(a1_scales + uint32_t(tok0) * uint32_t(kGroups) + uint32_t(idx));
        }
        __syncthreads();

        const Word* s_x = reinterpret_cast<const Word*>(smem.q8.x8.s_x_u4);
        const float* s_sw_my = s_sw[threadIdx.x >> 8];
        const int lane_tid = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, ap += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                ld_na_ef_v8(ap + 8, nxt0.lo, nxt0.hi);
                ld_na_ef_v8(ap + 8 * kU4PerRow + 8, nxt1.lo, nxt1.hi);
            }
            cur0.lo = quad_transpose_u4(cur0.lo, lane_tid);
            cur0.hi = quad_transpose_u4(cur0.hi, lane_tid);
            cur1.lo = quad_transpose_u4(cur1.lo, lane_tid);
            cur1.hi = quad_transpose_u4(cur1.hi, lane_tid);

            const int w_off = grp * 32 + lane_tid;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_e4m3_m16n8k32_reg(cur0.lo.x, cur1.lo.x, cur0.hi.x, cur1.hi.x,
                                  s_x[w_off +  0], s_x[w_off +  4], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.y, cur1.lo.y, cur0.hi.y, cur1.hi.y,
                                  s_x[w_off +  8], s_x[w_off + 12], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.z, cur1.lo.z, cur0.hi.z, cur1.hi.z,
                                  s_x[w_off + 16], s_x[w_off + 20], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(cur0.lo.w, cur1.lo.w, cur0.hi.w, cur1.hi.w,
                                  s_x[w_off + 24], s_x[w_off + 28], d0, d1, d2, d3);

            const float s0 = __fmul_rn(s_sx[grp][0], s_sw_my[grp]);
            y0 = __fmaf_rn(d0, s0, y0);
            y1 = __fmaf_rn(d2, s0, y1);
            cur0 = nxt0;
            cur1 = nxt1;
        }

        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int g_ep = blockIdx.y;
        const int warp = ep_tx >> 5;
        const int is_up = warp >> 3;
        const int sub_warp = warp & 7;
        const int lane = ep_tx & 31;
        const int group_id = lane >> 2;
        const int tid = lane & 3;
        const int local_r = sub_warp * 16 + group_id;
        if (tid == 0) {
            if (is_up) {
                smem.q8.s_up8[0][local_r] = y0;
                smem.q8.s_up8[0][local_r + 8] = y1;
            } else {
                smem.q8.s_gate8[0][local_r] = y0;
                smem.q8.s_gate8[0][local_r + 8] = y1;
            }
        }
        __syncthreads();
        pdl_trigger_launch();

        if (warp == 0) {
            const int base_idx = lane * 4;
            const float4 gv = *reinterpret_cast<const float4*>(&smem.q8.s_gate8[0][base_idx]);
            const float4 uv = *reinterpret_cast<const float4*>(&smem.q8.s_up8[0][base_idx]);
            const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
            const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
            const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
            const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
            float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
            amax = warp_reduce_max(amax);
            const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);
            const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
            const float inv_scale = fast_rcp_f32(scale);
            const int dst_row = s_tile_start;
            if (lane == 0) {
                a2_scales[uint32_t(dst_row) * uint32_t(kInterGroups) + uint32_t(g_ep)] = scale;
            }
            const uint32_t packed = f32x4_to_e4m3fn_x4(
                __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
            *reinterpret_cast<uint32_t*>(
                a2_q + uint32_t(dst_row) * uint32_t(kInter) + uint32_t(g_ep) * 128u + uint32_t(base_idx)) = packed;
        }
        return;
    }

    if (threadIdx.x < TILE_M) {
        s_tok[threadIdx.x] = (threadIdx.x < tile_count_init)
                                 ? ld_global_ca_i32(sorted_tok_ids + tile_start_init + threadIdx.x)
                                 : -1;
    }
    __syncthreads();

    if (tile_count_init <= 8) {
        moe_grouped_gate_up_silu_quant_tile32_body<1>(
            w13_e, a1_q, a1_scales, a2_q, a2_scales,
            tile_count_init, s_tile_start, s_tile_count, s_tok, s_sx, s_sw,
            smem.q8.x8.s_x_full8, smem.q8.s_gate8, smem.q8.s_up8,
            smem.s_x_full16, smem.s_x_dbl, smem.ep.s_gate, smem.ep.s_up);
    } else if (tile_count_init <= 16) {
        moe_grouped_gate_up_silu_quant_tile32_body<2>(
            w13_e, a1_q, a1_scales, a2_q, a2_scales,
            tile_count_init, s_tile_start, s_tile_count, s_tok, s_sx, s_sw,
            smem.q8.x8.s_x_full8, smem.q8.s_gate8, smem.q8.s_up8,
            smem.s_x_full16, smem.s_x_dbl, smem.ep.s_gate, smem.ep.s_up);
    } else {
        moe_grouped_gate_up_silu_quant_tile32_body<3>(
            w13_e, a1_q, a1_scales, a2_q, a2_scales,
            tile_count_init, s_tile_start, s_tile_count, s_tok, s_sx, s_sw,
            smem.q8.x8.s_x_full8, smem.q8.s_gate8, smem.q8.s_up8,
            smem.s_x_full16, smem.s_x_dbl, smem.ep.s_gate, smem.ep.s_up);
    }
}

// kTier: 1 = count 2..8 (2-grp lookahead L2 evict-first prefetch, 0 K-barriers, 0 post-K sync)
//        2 = count 9..16 (8KB L1/L2 preload + 1-grp SW prefetch, 0 K-barriers, LDSM.16.M88.4)
//        3 = count 17..32 (16KB L1/L2 preload, 0 K-barriers, immediate grp0 prefetch, LDSM.16.M88.4)
template <int kTier>
__device__ __forceinline__ void moe_grouped_down_tile32_body(
    int tile_start_ld,
    int tile_count_ld,
    const int32_t& s_tile_start,
    const int32_t& s_tile_count,
    const uint8_t* __restrict__ w2_e,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted,
    float (&s_sx)[32][MoeConfig::kIntermediateSize / 128 + 1],
    const float (&s_sw)[MoeConfig::kIntermediateSize / 128],
    float (&s_wt)[32],
    Word (&s_x_full8)[4][8][32],
    __nv_bfloat16 (&s_out8)[8][144],
    Word (&s_x_full)[4][32][32],
    __nv_bfloat16 (&s_out)[32][144]) {
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048
    constexpr int kH = (kTier == 1) ? 1 : ((kTier == 2) ? 2 : 4);
    constexpr int kRows = (kTier == 1) ? 8 : ((kTier == 2) ? 16 : 32);

    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                        + size_t(blockIdx.y * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                        + (threadIdx.x & 3) * 2;
    const uint8_t* tile_a2_q = a2_q + uint32_t(tile_start_ld) * uint32_t(K);
    float y[kH][4] = {{0}};

    if constexpr (kTier == 1) {
        u32x8 w0_0, w1_0, w0_1, w1_1;
        ld_na_ef_v8(a_r0 + 0, w0_0.lo, w0_0.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 0, w1_0.lo, w1_0.hi);
        ld_na_ef_v8(a_r0 + 8, w0_1.lo, w0_1.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 8, w1_1.lo, w1_1.hi);

        const int wt_tid = threadIdx.x - 64;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        pdl_wait_primary();

        const int sx_tid = threadIdx.x - 32;
        if (sx_tid >= 0 && sx_tid < kRows * kGroups) {
            const int col = sx_tid >> 2;
            const int grp = sx_tid & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_ld + col) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
        if (threadIdx.x < tile_count_ld * kU4PerRow) {
            const int col = threadIdx.x >> 5;
            const int grp = (threadIdx.x >> 3) & 3;
            const int u4_idx = threadIdx.x & 7;
            const int su4 = u4_idx ^ col;
            *reinterpret_cast<uint4*>(&s_x_full8[grp][col][su4 * 4]) =
                ld_global_ca_u4(reinterpret_cast<const uint4*>(
                    tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u));
        }
        __syncthreads();

        const int group_id_k = (threadIdx.x >> 2) & 7;
        const int tid_k = threadIdx.x & 3;
        auto do_grp = [&](u32x8& c0, u32x8& c1, int grp) {
            float d[1][4] = {{0}};
            run_kgroup_mma_v8<1>(&s_x_full8[grp][0][0], c0, c1, group_id_k, tid_k, d);
            const float swg = s_sw[grp];
            const float sx0 = s_sx[2 * tid_k][grp];
            const float sx1 = s_sx[2 * tid_k + 1][grp];
            y[0][0] = __fadd_rn(y[0][0], __fmul_rn(__fmul_rn(d[0][0], sx0), swg));
            y[0][1] = __fadd_rn(y[0][1], __fmul_rn(__fmul_rn(d[0][1], sx1), swg));
            y[0][2] = __fadd_rn(y[0][2], __fmul_rn(__fmul_rn(d[0][2], sx0), swg));
            y[0][3] = __fadd_rn(y[0][3], __fmul_rn(__fmul_rn(d[0][3], sx1), swg));
        };

        u32x8 w0_2, w1_2;
        ld_na_ef_v8(a_r0 + 16, w0_2.lo, w0_2.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 16, w1_2.lo, w1_2.hi);
        do_grp(w0_0, w1_0, 0);

        u32x8 w0_3, w1_3;
        ld_na_ef_v8(a_r0 + 24, w0_3.lo, w0_3.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 24, w1_3.lo, w1_3.hi);
        do_grp(w0_1, w1_1, 1);
        do_grp(w0_2, w1_2, 2);
        do_grp(w0_3, w1_3, 3);
    } else if constexpr (kTier == 2) {
        u32x8 cur0, cur1;
        ld_na_ef_v8(a_r0, cur0.lo, cur0.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow, cur1.lo, cur1.hi);

        const int wt_tid = threadIdx.x - 128;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        pdl_wait_primary();

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = threadIdx.x + it * 256;
            const int grp = idx >> 7;
            const int col = (idx >> 3) & 15;
            const int u4_idx = idx & 7;
            const int su4 = u4_idx ^ (col & 7);
            *reinterpret_cast<uint4*>(&s_x_full[grp][col][su4 * 4]) =
                (col < tile_count_ld)
                    ? ld_global_ca_u4(reinterpret_cast<const uint4*>(
                          tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u))
                    : make_uint4(0, 0, 0, 0);
        }
        if (threadIdx.x < kRows * kGroups) {
            const int col = threadIdx.x >> 2;
            const int grp = threadIdx.x & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_ld + col) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_full[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                ld_na_ef_v8(a_r0 + 8, nxt0.lo, nxt0.hi);
                ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 8, nxt1.lo, nxt1.hi);
            }
            const int tid_k = threadIdx.x & 3;
            cur0.lo = quad_transpose_u4(cur0.lo, tid_k);
            cur0.hi = quad_transpose_u4(cur0.hi, tid_k);
            cur1.lo = quad_transpose_u4(cur1.lo, tid_k);
            cur1.hi = quad_transpose_u4(cur1.hi, tid_k);

            float d[2][4] = {{0}};
            run_kgroup_mma_v8_ldsm2_lean(sx_smem0 + uint32_t(grp * 4096), cur0, cur1, 0u, d);
            const float swg = s_sw[grp];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float sx0 = s_sx[h * 8 + 2 * tid_k][grp];
                const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][grp];
                y[h][0] = __fadd_rn(y[h][0], __fmul_rn(__fmul_rn(d[h][0], sx0), swg));
                y[h][1] = __fadd_rn(y[h][1], __fmul_rn(__fmul_rn(d[h][1], sx1), swg));
                y[h][2] = __fadd_rn(y[h][2], __fmul_rn(__fmul_rn(d[h][2], sx0), swg));
                y[h][3] = __fadd_rn(y[h][3], __fmul_rn(__fmul_rn(d[h][3], sx1), swg));
            }
            cur0 = nxt0;
            cur1 = nxt1;
        }
        __syncthreads();
    } else {
        // Full tile (17..32 rows): immediate K-group 0 L1::no_allocate.L2::evict_first weight
        // prefetch BEFORE pdl_wait_primary(), then L1/L2-cached 16 KB preload of ALL 4 K-groups.
        u32x8 w0, w1;
        ld_na_ef_v8(a_r0, w0.lo, w0.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow, w1.lo, w1.hi);
        const int wt_tid = threadIdx.x - 128;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        pdl_wait_primary();

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = threadIdx.x + it * 256;
            const int grp = idx >> 8;           // 0..3
            const int col = (idx >> 3) & 31;    // 0..31
            const int u4_idx = idx & 7;         // 0..7
            const int su4 = u4_idx ^ (col & 7);
            *reinterpret_cast<uint4*>(&s_x_full[grp][col][su4 * 4]) =
                (col < tile_count_ld)
                    ? ld_global_ca_u4(reinterpret_cast<const uint4*>(
                          tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u))
                    : make_uint4(0, 0, 0, 0);
        }
        if (threadIdx.x < kRows * kGroups) {
            const int col = threadIdx.x >> 2;
            const int grp = threadIdx.x & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + uint32_t(tile_start_ld + col) * uint32_t(kGroups) + uint32_t(grp))
                                 : 0.0f;
        }
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_full[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            const int tid_k = threadIdx.x & 3;
            w0.lo = quad_transpose_u4(w0.lo, tid_k);
            w0.hi = quad_transpose_u4(w0.hi, tid_k);
            w1.lo = quad_transpose_u4(w1.lo, tid_k);
            w1.hi = quad_transpose_u4(w1.hi, tid_k);

            const uint32_t sx_cur_addr = sx_smem0 + uint32_t(grp * 4096);
            const float swg = s_sw[grp];
            #pragma unroll 1
            for (int hh = 0; hh < 2; ++hh) {
                float d[2][4] = {{0}};
                run_kgroup_mma_v8_ldsm2_lean(sx_cur_addr, w0, w1, uint32_t(hh * 2048), d);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int h = hh * 2 + j;
                    const float sx0 = s_sx[h * 8 + 2 * tid_k][grp];
                    const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][grp];
                    if (hh == 0) {
                        y[j][0] = __fadd_rn(y[j][0], __fmul_rn(__fmul_rn(d[j][0], sx0), swg));
                        y[j][1] = __fadd_rn(y[j][1], __fmul_rn(__fmul_rn(d[j][1], sx1), swg));
                        y[j][2] = __fadd_rn(y[j][2], __fmul_rn(__fmul_rn(d[j][2], sx0), swg));
                        y[j][3] = __fadd_rn(y[j][3], __fmul_rn(__fmul_rn(d[j][3], sx1), swg));
                    } else {
                        y[2 + j][0] = __fadd_rn(y[2 + j][0], __fmul_rn(__fmul_rn(d[j][0], sx0), swg));
                        y[2 + j][1] = __fadd_rn(y[2 + j][1], __fmul_rn(__fmul_rn(d[j][1], sx1), swg));
                        y[2 + j][2] = __fadd_rn(y[2 + j][2], __fmul_rn(__fmul_rn(d[j][2], sx0), swg));
                        y[2 + j][3] = __fadd_rn(y[2 + j][3], __fmul_rn(__fmul_rn(d[j][3], sx1), swg));
                    }
                }
            }
            if (grp + 1 < kGroups) {
                ld_na_ef_v8(a_r0 + 8, w0.lo, w0.hi);
                ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 8, w1.lo, w1.hi);
            }
        }
        __syncthreads();
    }

    // Re-read threadIdx.x in epilogue so K-loop stays spill-free (REG:64, STACK:0, LOCAL:0).
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int warp = ep_tx >> 5;
    const int ep_lane = ep_tx & 31;
    const int group_id = (ep_lane >> 2) & 7;
    const int ep_tid = ep_lane & 3;
    const int local_r = warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const int col_base_n = blockIdx.y * 128;

    const bool is_even_g = (group_id & 1) == 0;
    if constexpr (kTier == 1) {
        const int c0 = 2 * ep_tid;
        const int c1 = c0 + 1;
        const float w0 = (c0 < tile_count) ? s_wt[c0] : 0.0f;
        const float w1 = (c1 < tile_count) ? s_wt[c1] : 0.0f;
        const __nv_bfloat16 b0_lo = __float2bfloat16_rn(__fmul_rn(y[0][0], w0));
        const __nv_bfloat16 b0_hi = __float2bfloat16_rn(__fmul_rn(y[0][2], w0));
        const __nv_bfloat16 b1_lo = __float2bfloat16_rn(__fmul_rn(y[0][1], w1));
        const __nv_bfloat16 b1_hi = __float2bfloat16_rn(__fmul_rn(y[0][3], w1));
        const __nv_bfloat16 p0_lo = __shfl_xor_sync(0xFFFFFFFFu, b0_lo, 4);
        const __nv_bfloat16 p0_hi = __shfl_xor_sync(0xFFFFFFFFu, b0_hi, 4);
        const __nv_bfloat16 p1_lo = __shfl_xor_sync(0xFFFFFFFFu, b1_lo, 4);
        const __nv_bfloat16 p1_hi = __shfl_xor_sync(0xFFFFFFFFu, b1_hi, 4);
        if (is_even_g) {
            if (c0 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out8[c0][local_r]) = __halves2bfloat162(b0_lo, p0_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out8[c0][local_r + 8]) = __halves2bfloat162(b0_hi, p0_hi);
            }
            if (c1 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out8[c1][local_r]) = __halves2bfloat162(b1_lo, p1_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out8[c1][local_r + 8]) = __halves2bfloat162(b1_hi, p1_hi);
            }
        }
        __syncthreads();
        if (ep_tx < tile_count * 8) {
            const int out_r = ep_tx >> 3;
            const int out_v8 = ep_tx & 7;
            const u32x8 v = *reinterpret_cast<const u32x8*>(&s_out8[out_r][out_v8 * 16]);
            st_global_v8(
                reinterpret_cast<u32x8*>(down_sorted + size_t(tile_start + out_r) * N + col_base_n) + out_v8,
                v);
        }
    } else {
        #pragma unroll
        for (int h = 0; h < kH; ++h) {
            const int c0 = h * 8 + 2 * ep_tid;
            const int c1 = c0 + 1;
            const float w0 = (c0 < tile_count) ? s_wt[c0] : 0.0f;
            const float w1 = (c1 < tile_count) ? s_wt[c1] : 0.0f;
            const __nv_bfloat16 b0_lo = __float2bfloat16_rn(__fmul_rn(y[h][0], w0));
            const __nv_bfloat16 b0_hi = __float2bfloat16_rn(__fmul_rn(y[h][2], w0));
            const __nv_bfloat16 b1_lo = __float2bfloat16_rn(__fmul_rn(y[h][1], w1));
            const __nv_bfloat16 b1_hi = __float2bfloat16_rn(__fmul_rn(y[h][3], w1));
            const __nv_bfloat16 p0_lo = __shfl_xor_sync(0xFFFFFFFFu, b0_lo, 4);
            const __nv_bfloat16 p0_hi = __shfl_xor_sync(0xFFFFFFFFu, b0_hi, 4);
            const __nv_bfloat16 p1_lo = __shfl_xor_sync(0xFFFFFFFFu, b1_lo, 4);
            const __nv_bfloat16 p1_hi = __shfl_xor_sync(0xFFFFFFFFu, b1_hi, 4);
            if (is_even_g) {
                if (c0 < tile_count) {
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r]) =
                        __halves2bfloat162(b0_lo, p0_lo);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r + 8]) =
                        __halves2bfloat162(b0_hi, p0_hi);
                }
                if (c1 < tile_count) {
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r]) =
                        __halves2bfloat162(b1_lo, p1_lo);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r + 8]) =
                        __halves2bfloat162(b1_hi, p1_hi);
                }
            }
        }
        __syncthreads();
        pdl_trigger_launch();

        // Single-pass coalesced 32B (u32x8 = 16 BF16) 256-bit store epilogue (1 store/thread).
        const int out_r = ep_tx >> 3;   // 0..31 (all 32 rows in 1 pass)
        const int out_v8 = ep_tx & 7;   // 0..7 (8 u32x8 = 128 BF16/row)
        if (out_r < tile_count) {
            const u32x8 v = *reinterpret_cast<const u32x8*>(&s_out[out_r][out_v8 * 16]);
            st_global_v8(
                reinterpret_cast<u32x8*>(down_sorted + size_t(tile_start + out_r) * N + col_base_n) + out_v8,
                v);
        }
    }
}

// Tiled SM120 FP8 block-scaled grouped down GEMM (TILE_M = 32).
// Swapped Grid: (max_tiles, 16). Block: 256 threads (8 warps = 128 output cols/CTA).
// High-occupancy 4-CTA/SM design (REG:64, STACK:0, LOCAL:0, 32 warps/SM = 67% occupancy):
// - Swapped grid (tile_idx=blockIdx.x, n_block=blockIdx.y) co-schedules sibling tiles of
//   each expert on the same 64 KiB w2 slice for high L2 weight reuse.
// - L1::no_allocate.L2::evict_first 256-bit w2 loads (`ld_na_ef_v8`) keep down_sorted L2-hot.
// - SM120 dependent-kernel early launch consumer: prefetches immutable w2 + s_wt before pdl_wait_primary().
__global__ __launch_bounds__(256, 4) void moe_grouped_down_tile32_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 32;
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const int n_block = blockIdx.y;  // 0..15 (128 output cols/CTA)
    const uint8_t* w2_e = w2 + size_t(tile_expert) * MoeExpertSoaLayout::kW2ExpertBytes;
    const float* s2_e = w2_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW2ScaleExpertElems;

    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[TILE_M][kGroups + 1];  // +1 pad eliminates 4-way bank conflicts
    __shared__ float s_sw[kGroups];
    __shared__ float s_wt[TILE_M];
    __shared__ __align__(128) union {
        struct {
            union {
                uint4 s_x_u4[kU4PerRow];         //   512 B (count == 1)
                Word s_x_full8[4][8][32];        // 4,096 B (count 2..8)
            } x8;
            __nv_bfloat16 s_out8[8][144];        // 2,304 B (un-unioned -> 0 post-K sync!)
        } q8;                                    // 6,400 B
        Word s_x_full[4][TILE_M][32];            // 16,384 B (all 4 K-groups, bank-free XOR swizzled)
        __nv_bfloat16 s_out[32][144];            //  9,216 B (32B-aligned u32x8 coalesced epilogue)
    } smem;

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 160;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[sw_tid] = __ldg(s2_e + n_block * kGroups + sw_tid);
    }

    if (tile_count_init == 1) {
        const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                            + size_t(n_block * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                            + (threadIdx.x & 3) * 2;
        u32x8 w0_0, w1_0, w0_1, w1_1;
        ld_na_ef_v8(a_r0 + 0, w0_0.lo, w0_0.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 0, w1_0.lo, w1_0.hi);
        ld_na_ef_v8(a_r0 + 8, w0_1.lo, w0_1.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 8, w1_1.lo, w1_1.hi);

        if (threadIdx.x == 64) {
            s_wt[0] = ld_global_ca_f32(sorted_weights + tile_start_init);
        }
        pdl_wait_primary();

        if (threadIdx.x < kU4PerRow) {
            smem.q8.x8.s_x_u4[threadIdx.x] = ld_global_ca_u4(
                reinterpret_cast<const uint4*>(a2_q + uint32_t(tile_start_init) * uint32_t(K)) + threadIdx.x);
        }
        if (threadIdx.x >= 32 && threadIdx.x < 36) {
            const int grp = threadIdx.x - 32;
            s_sx[0][grp] = ld_global_ca_f32(a2_scales + uint32_t(tile_start_init) * uint32_t(kGroups) + uint32_t(grp));
        }
        __syncthreads();

        const Word* sx_w = reinterpret_cast<const Word*>(smem.q8.x8.s_x_u4);
        const int tid_k = threadIdx.x & 3;
        float y0 = 0.0f, y1 = 0.0f;

        auto do_grp1 = [&](u32x8& c0, u32x8& c1, int grp) {
            c0.lo = quad_transpose_u4(c0.lo, tid_k);
            c0.hi = quad_transpose_u4(c0.hi, tid_k);
            c1.lo = quad_transpose_u4(c1.lo, tid_k);
            c1.hi = quad_transpose_u4(c1.hi, tid_k);

            const int w_off = grp * 32 + tid_k;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_e4m3_m16n8k32_reg(c0.lo.x, c1.lo.x, c0.hi.x, c1.hi.x,
                                  sx_w[w_off +  0], sx_w[w_off +  4], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(c0.lo.y, c1.lo.y, c0.hi.y, c1.hi.y,
                                  sx_w[w_off +  8], sx_w[w_off + 12], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(c0.lo.z, c1.lo.z, c0.hi.z, c1.hi.z,
                                  sx_w[w_off + 16], sx_w[w_off + 20], d0, d1, d2, d3);
            mma_e4m3_m16n8k32_reg(c0.lo.w, c1.lo.w, c0.hi.w, c1.hi.w,
                                  sx_w[w_off + 24], sx_w[w_off + 28], d0, d1, d2, d3);
            const float sxg = s_sx[0][grp];
            const float swg = s_sw[grp];
            y0 = __fadd_rn(y0, __fmul_rn(__fmul_rn(d0, sxg), swg));
            y1 = __fadd_rn(y1, __fmul_rn(__fmul_rn(d2, sxg), swg));
        };

        u32x8 w0_2, w1_2;
        ld_na_ef_v8(a_r0 + 16, w0_2.lo, w0_2.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 16, w1_2.lo, w1_2.hi);
        do_grp1(w0_0, w1_0, 0);

        u32x8 w0_3, w1_3;
        ld_na_ef_v8(a_r0 + 24, w0_3.lo, w0_3.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 24, w1_3.lo, w1_3.hi);
        do_grp1(w0_1, w1_1, 1);
        do_grp1(w0_2, w1_2, 2);
        do_grp1(w0_3, w1_3, 3);

        pdl_trigger_launch();
        int ep_tx;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
        const int warp = ep_tx >> 5;
        const int lane = ep_tx & 31;
        const float wt = s_wt[0];
        const uint16_t h0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y0, wt)));
        const uint16_t h1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(y1, wt)));
        const int src_lo = (lane & 3) * 8;
        const int src_hi = src_lo + 4;
        const uint16_t a0 = __shfl_sync(0xFFFFFFFFu, h0, src_lo);
        const uint16_t a1 = __shfl_sync(0xFFFFFFFFu, h0, src_hi);
        const uint16_t b0 = __shfl_sync(0xFFFFFFFFu, h1, src_lo);
        const uint16_t b1 = __shfl_sync(0xFFFFFFFFu, h1, src_hi);
        if (lane < 8) {
            const uint32_t packed = (lane < 4)
                                        ? (uint32_t(a0) | (uint32_t(a1) << 16))
                                        : (uint32_t(b0) | (uint32_t(b1) << 16));
            *reinterpret_cast<uint32_t*>(
                down_sorted + size_t(s_tile_start) * N + blockIdx.y * 128 + warp * 16 + lane * 2) = packed;
        }
        return;
    }

    if (tile_count_init <= 8) {
        moe_grouped_down_tile32_body<1>(
            tile_start_init, tile_count_init, s_tile_start, s_tile_count,
            w2_e, a2_q, a2_scales, sorted_weights, down_sorted,
            s_sx, s_sw, s_wt, smem.q8.x8.s_x_full8, smem.q8.s_out8,
            smem.s_x_full, smem.s_out);
    } else if (tile_count_init <= 16) {
        moe_grouped_down_tile32_body<2>(
            tile_start_init, tile_count_init, s_tile_start, s_tile_count,
            w2_e, a2_q, a2_scales, sorted_weights, down_sorted,
            s_sx, s_sw, s_wt, smem.q8.x8.s_x_full8, smem.q8.s_out8,
            smem.s_x_full, smem.s_out);
    } else {
        moe_grouped_down_tile32_body<3>(
            tile_start_init, tile_count_init, s_tile_start, s_tile_count,
            w2_e, a2_q, a2_scales, sorted_weights, down_sorted,
            s_sx, s_sw, s_wt, smem.q8.x8.s_x_full8, smem.q8.s_out8,
            smem.s_x_full, smem.s_out);
    }
}

// ============================================================================
// 4c. TILE_M = 64 Prefill Fast Path (M >= 1024)
//     Quarters redundant FP8 weight reads vs TILE_M=16 (4x fewer DRAM reads)
//     by reusing each loaded weight quad across 64 token rows while preserving
//     100% bit-exact native FP8 E4M3 128x128 block-scaled math + FP32 scale_inv.
// ============================================================================

template <bool kIndirectTok>
__device__ __forceinline__ void stage_kgroup_cpasync_tile64(
    Word (&s_x)[64][32],
    const uint8_t* __restrict__ base_q,
    int row_stride_bytes,
    const int32_t* __restrict__ s_tok,
    int tile_count,
    int grp) {
    // 256 threads x 2 x 16B = 64 rows x 128 B = 8,192 B.
    // XOR swizzle su4 = u4_idx ^ (col & 7) ensures 0 bank conflicts on both
    // cp.async.cg writes and MMA b0/b1 LDS.32 reads across all 32 lanes.
    const int col_base = threadIdx.x >> 3;  // 0..31
    const int u4_idx = threadIdx.x & 7;     // 0..7
    if constexpr (kIndirectTok) {
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int col = col_base + pass * 32;  // 0..63
            const int su4 = u4_idx ^ (col & 7);
            void* dst = &s_x[col][su4 * 4];
            if (col < tile_count) {
                const int row = s_tok[col];
                const uint8_t* src = base_q + size_t(row) * row_stride_bytes +
                                     size_t(grp) * 128 + size_t(u4_idx) * 16;
                cp_async_cg_16(dst, src, 16);
            } else {
                cp_async_cg_16(dst, base_q, 0);
            }
        }
    } else {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int col = col_base + pass * 32;  // 0..63
            const int su4 = u4_idx ^ (col & 7);
            void* dst = &s_x[col][su4 * 4];
            if (col < tile_count) {
                const uint8_t* src = base_q + size_t(col) * row_stride_bytes +
                                     size_t(grp) * 128 + size_t(u4_idx) * 16;
                cp_async_cg_16(dst, src, 16);
            } else {
                cp_async_cg_16(dst, base_q, 0);
            }
        }
    }
}

// Two consecutive K-groups x 64 rows (16 KB) into XOR-swizzled s_x[2][64][32]
// using 512 threads (2 cp.async.cg.16/thread) to halve K-loop __syncthreads() from 16 to 8.
__device__ __forceinline__ void stage_2kgroups_cpasync_tile64_512t(
    Word (&s_x)[2][64][32],
    const uint8_t* __restrict__ base_q,
    const int32_t* __restrict__ s_tok,
    int tile_count,
    int grp_base) {
    constexpr int K = MoeConfig::kHiddenSize;
    const int col = threadIdx.x >> 3;    // 0..63
    const int u4_idx = threadIdx.x & 7;  // 0..7
    const int su4 = u4_idx ^ (col & 7);
    if (col < tile_count) {
        const int row = s_tok[col];
        const uint8_t* src = base_q + uint32_t(row) * uint32_t(K) +
                             uint32_t(grp_base) * 128u + uint32_t(u4_idx) * 16u;
        cp_async_cg_16(&s_x[0][col][su4 * 4], src, 16);
        cp_async_cg_16(&s_x[1][col][su4 * 4], src + 128, 16);
    } else {
        cp_async_cg_16(&s_x[0][col][su4 * 4], base_q, 0);
        cp_async_cg_16(&s_x[1][col][su4 * 4], base_q, 0);
    }
}

template <bool kHalfTile>
__device__ __forceinline__ void moe_grouped_gate_up_silu_quant_tile64_body(
    const uint4* ap,
    u32x8 cur0,
    u32x8 cur1,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales,
    const int32_t& s_tile_start,
    const int32_t& s_tile_count,
    const int32_t (&s_tok)[64],
    float (&s_sx)[MoeConfig::kHiddenSize / 128][64],
    const float (&s_sw)[2][MoeConfig::kHiddenSize / 128],
    Word (&s_x_half)[2][4][32][32],
    Word (&s_x)[2][2][64][32],
    float (&s_gate)[32][132],
    float (&s_up)[32][132]) {
    constexpr int K = MoeConfig::kHiddenSize;             // 2048
    constexpr int kU4PerRow = K / 16;                     // 128 uint4/row
    constexpr int kGroups = K / 128;                      // 16
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512
    constexpr int kInterGroups = kInter / 128;            // 4
    constexpr int kH = kHalfTile ? 4 : 8;

    const int tile_count_ld = s_tile_count;
    if constexpr (kHalfTile) {
        stage_4kgroups_cpasync_tile32_512t(s_x_half[0], a1_q, s_tok, tile_count_ld, 0);
        cp_async_commit_group();
        const int col = threadIdx.x >> 4;
        const int grp = threadIdx.x & 15;
        const int tok = s_tok[col];
        s_sx[grp][col] = (tok >= 0) ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp)) : 0.0f;
    } else {
        stage_2kgroups_cpasync_tile64_512t(s_x[0], a1_q, s_tok, tile_count_ld, 0);
        cp_async_commit_group();
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = threadIdx.x + it * 512;
            const int col = idx >> 4;
            const int grp = idx & 15;
            const int tok = s_tok[col];
            s_sx[grp][col] = (tok >= 0) ? ld_global_ca_f32(a1_scales + uint32_t(tok) * uint32_t(kGroups) + uint32_t(grp)) : 0.0f;
        }
    }

    const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(
                                  kHalfTile ? &s_x_half[0][0][0][0] : &s_x[0][0][0][0])) +
                              ldmatrix_sx_lane_off_s0(threadIdx.x & 31);

    cp_async_wait_group<0>();
    __syncthreads();

    float y[kH][4] = {{0}};

    if constexpr (kHalfTile) {
        #pragma unroll 1
        for (int st = 0; st < 4; ++st, ap += 32) {
            const int grp0 = st * 4;
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            if (st + 1 < 4) {
                stage_4kgroups_cpasync_tile32_512t(s_x_half[nxt], a1_q, s_tok, s_tile_count, grp0 + 4);
                cp_async_commit_group();
            }
            const uint32_t stage_addr = sx_smem0 + uint32_t(cur * 16384);
            #pragma unroll 1
            for (int sg = 0; sg < 4; ++sg) {
                const int grp = grp0 + sg;
                const int tid_k = threadIdx.x & 3;
                u32x8 nxt0, nxt1;
                if (grp + 1 < kGroups) {
                    ld_na_ef_v8(ap + (sg + 1) * 8, nxt0.lo, nxt0.hi);
                    ld_na_ef_v8(ap + 8 * kU4PerRow + (sg + 1) * 8, nxt1.lo, nxt1.hi);
                }
                cur0.lo = quad_transpose_u4(cur0.lo, tid_k);
                cur0.hi = quad_transpose_u4(cur0.hi, tid_k);
                cur1.lo = quad_transpose_u4(cur1.lo, tid_k);
                cur1.hi = quad_transpose_u4(cur1.hi, tid_k);
                float d[4][4] = {{0}};
                run_kgroup_mma_v8_ldsm4_dbl(stage_addr + uint32_t(sg * 4096), cur0, cur1, 0u, d);
                const float sw = s_sw[threadIdx.x >> 8][grp];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[grp][h * 8 + 2 * tid_k]);
                    const float s0 = __fmul_rn(sxf.x, sw);
                    const float s1 = __fmul_rn(sxf.y, sw);
                    y[h][0] = __fmaf_rn(d[h][0], s0, y[h][0]);
                    y[h][1] = __fmaf_rn(d[h][1], s1, y[h][1]);
                    y[h][2] = __fmaf_rn(d[h][2], s0, y[h][2]);
                    y[h][3] = __fmaf_rn(d[h][3], s1, y[h][3]);
                }
                cur0 = nxt0;
                cur1 = nxt1;
            }
            if (st + 1 < 4) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }
    } else {
        auto do_kgroup_full = [&](uint32_t kg_addr, u32x8& w0, u32x8& w1, int grp, int tid_k) {
            w0.lo = quad_transpose_u4(w0.lo, tid_k);
            w0.hi = quad_transpose_u4(w0.hi, tid_k);
            w1.lo = quad_transpose_u4(w1.lo, tid_k);
            w1.hi = quad_transpose_u4(w1.hi, tid_k);
            const float sw = s_sw[threadIdx.x >> 8][grp];
            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                float d[4][4] = {{0}};
                run_kgroup_mma_v8_ldsm4_dbl(kg_addr, w0, w1, uint32_t(half * 4096), d);
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float2 sxf = *reinterpret_cast<const float2*>(&s_sx[grp][(half * 4 + h) * 8 + 2 * tid_k]);
                    const float s0 = __fmul_rn(sxf.x, sw);
                    const float s1 = __fmul_rn(sxf.y, sw);
                    if (half == 0) {
                        y[h][0] = __fmaf_rn(d[h][0], s0, y[h][0]);
                        y[h][1] = __fmaf_rn(d[h][1], s1, y[h][1]);
                        y[h][2] = __fmaf_rn(d[h][2], s0, y[h][2]);
                        y[h][3] = __fmaf_rn(d[h][3], s1, y[h][3]);
                    } else {
                        y[h + 4][0] = __fmaf_rn(d[h][0], s0, y[h + 4][0]);
                        y[h + 4][1] = __fmaf_rn(d[h][1], s1, y[h + 4][1]);
                        y[h + 4][2] = __fmaf_rn(d[h][2], s0, y[h + 4][2]);
                        y[h + 4][3] = __fmaf_rn(d[h][3], s1, y[h + 4][3]);
                    }
                }
            }
        };

        #pragma unroll 1
        for (int pair = 0; pair < kGroups / 2; ++pair, ap += 16) {
            const int grp0 = pair * 2;
            const int cur = pair & 1;
            const int nxt = cur ^ 1;
            if (pair + 1 < kGroups / 2) {
                stage_2kgroups_cpasync_tile64_512t(s_x[nxt], a1_q, s_tok, s_tile_count, grp0 + 2);
                cp_async_commit_group();
            }
            const int tid_k = threadIdx.x & 3;
            const uint32_t stage_addr = sx_smem0 + uint32_t(cur * 16384);

            u32x8 nxt0, nxt1;
            ld_na_ef_v8(ap + 8, nxt0.lo, nxt0.hi);
            ld_na_ef_v8(ap + 8 * kU4PerRow + 8, nxt1.lo, nxt1.hi);
            do_kgroup_full(stage_addr, cur0, cur1, grp0, tid_k);

            if (pair + 1 < kGroups / 2) {
                ld_na_ef_v8(ap + 16, cur0.lo, cur0.hi);
                ld_na_ef_v8(ap + 8 * kU4PerRow + 16, cur1.lo, cur1.hi);
            }
            do_kgroup_full(stage_addr + 8192u, nxt0, nxt1, grp0 + 1, tid_k);

            if (pair + 1 < kGroups / 2) {
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }
    }

    // Re-read threadIdx.x in epilogue so K-loop stays spill-free (REG<=128, STACK:0).
    pdl_trigger_launch();
    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int g = blockIdx.y;
    const int warp = ep_tx >> 5;
    const int is_up = warp >> 3;
    const int sub_warp = warp & 7;
    const int lane = ep_tx & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int local_r = sub_warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const float inv_e4m3_max = fast_rcp_f32(MoeConfig::kE4M3Max);

    constexpr int kPasses = kHalfTile ? 1 : 2;
    #pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int h_base = pass * 4;
        const int col_base = pass * 32;
        if constexpr (!kHalfTile) {
            if (pass > 0) __syncthreads();
        }
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const int h = h_base + hh;
            const int c0 = h * 8 + 2 * tid;
            const int c1 = c0 + 1;
            if (is_up) {
                if (c0 < tile_count) {
                    s_up[c0 - col_base][local_r] = y[h][0];
                    s_up[c0 - col_base][local_r + 8] = y[h][2];
                }
                if (c1 < tile_count) {
                    s_up[c1 - col_base][local_r] = y[h][1];
                    s_up[c1 - col_base][local_r + 8] = y[h][3];
                }
            } else {
                if (c0 < tile_count) {
                    s_gate[c0 - col_base][local_r] = y[h][0];
                    s_gate[c0 - col_base][local_r + 8] = y[h][2];
                }
                if (c1 < tile_count) {
                    s_gate[c1 - col_base][local_r] = y[h][1];
                    s_gate[c1 - col_base][local_r + 8] = y[h][3];
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = col_base + warp + sub * 16;
            if (col < tile_count) {
                const int base_idx = lane * 4;
                const float4 gv = *reinterpret_cast<const float4*>(&s_gate[col - col_base][base_idx]);
                const float4 uv = *reinterpret_cast<const float4*>(&s_up[col - col_base][base_idx]);
                const float h0 = __fmul_rn(silu_f32_tile64(gv.x), uv.x);
                const float h1 = __fmul_rn(silu_f32_tile64(gv.y), uv.y);
                const float h2 = __fmul_rn(silu_f32_tile64(gv.z), uv.z);
                const float h3 = __fmul_rn(silu_f32_tile64(gv.w), uv.w);
                float amax = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
                amax = warp_reduce_max(amax);
                const float scale = fmaxf(__fmul_rn(amax, inv_e4m3_max), MoeConfig::kQuantFloorHidden);
                const float inv_scale = fast_rcp_f32(scale);
                const int dst_row = tile_start + col;
                if (lane == 0) {
                    a2_scales[size_t(dst_row) * kInterGroups + g] = scale;
                }
                const uint32_t packed = f32x4_to_e4m3fn_x4(
                    __fmul_rn(h0, inv_scale), __fmul_rn(h1, inv_scale),
                    __fmul_rn(h2, inv_scale), __fmul_rn(h3, inv_scale));
                *reinterpret_cast<uint32_t*>(
                    a2_q + size_t(dst_row) * kInter + size_t(g) * 128 + base_idx) = packed;
            }
        }
    }
}

// Tiled SM120 FP8 block-scaled grouped gate+up + fused SiLU-mul + 128-block FP8 quant.
// Swapped Grid: (max_tiles, 4). Block: 512 threads (16 warps: warps 0..7 = gate, warps 8..15 = up).
// TILE_M = 64:
// - Swapped grid (tile_idx=blockIdx.x, g=blockIdx.y) co-schedules sibling tiles of each expert
//   on the same 512 KiB gate+up slice of w13 in the same wave for ~100% L2 w13 reuse.
// - L1::no_allocate.L2::evict_first 256-bit w13 loads (`ld_na_ef_v8`, zero L1 pollution,
//   no read-only cache / __ldg) preserve a1_q/a2_q/metadata in 128 MiB L2.
// - Transposed bank-free s_sx[kGroups][TILE_M] (LDS.64) + fused IEEE FP32 __fmaf_rn scale-accum.
// - SM120 dependent-kernel early launch producer triggers down_tile64 before epilogue (0-risk overlap of w2 prefetch).
// - Native FP8 E4M3 128x128 block-scaled math + FP32 scale_inv; REG<=128, STACK:0, LOCAL:0.
__global__ __launch_bounds__(512, 1) void moe_grouped_gate_up_silu_quant_tile64_kernel(
    const uint8_t* __restrict__ w13,
    const float* __restrict__ w13_scale_inv,
    const uint8_t* __restrict__ a1_q,
    const float* __restrict__ a1_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    uint8_t* __restrict__ a2_q,
    float* __restrict__ a2_scales) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 64;
    constexpr int K = MoeConfig::kHiddenSize;  // 2048
    constexpr int kU4PerRow = K / 16;          // 128 uint4/row
    constexpr int kGroups = K / 128;           // 16

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const int g = blockIdx.y;
    const uint8_t* w13_e = w13 + size_t(tile_expert) * MoeExpertSoaLayout::kW13ExpertBytes;
    const float* s13_e = w13_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW13ScaleExpertElems;

    // Issue K-group 0 L1::no_allocate.L2::evict_first weight prefetch immediately.
    const uint4* ap = reinterpret_cast<const uint4*>(
                          w13_e + ((threadIdx.x >> 8) ? MoeExpertSoaLayout::kW13UpOffsetBytes
                                                      : MoeExpertSoaLayout::kW13GateOffsetBytes))
                      + size_t(g * 128 + ((threadIdx.x >> 5) & 7) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                      + (threadIdx.x & 3) * 2;
    u32x8 cur0, cur1;
    ld_na_ef_v8(ap, cur0.lo, cur0.hi);
    ld_na_ef_v8(ap + 8 * kU4PerRow, cur1.lo, cur1.hi);

    __shared__ int32_t s_tok[TILE_M];
    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __align__(8) __shared__ float s_sx[kGroups][TILE_M];  // transposed for bank-free LDS.64 (float2) loads
    __shared__ float s_sw[2][kGroups];
    __shared__ __align__(128) union {
        Word s_x_half[2][4][32][32];    // 32,768 B (kHalfTile: 2 stages x 4 K-groups x 32 rows)
        Word s_x[2][2][TILE_M][32];     // 32,768 B (full tile: 2 stages x 2 K-groups x 64 rows)
        struct {
            float s_gate[32][132];      // 16,896 B
            float s_up[32][132];        // 16,896 B
        } ep;                           // 33,792 B (total SMEM ~39.4 KB <= 48 KB)
    } smem;

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    if (threadIdx.x < TILE_M) {
        s_tok[threadIdx.x] = (threadIdx.x < tile_count_init)
                                 ? ld_global_ca_i32(sorted_tok_ids + tile_start_init + threadIdx.x)
                                 : -1;
    }
    const int sw_tid = threadIdx.x - 64;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[0][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13GateScaleOffsetElems + g * kGroups + sw_tid);
        s_sw[1][sw_tid] = __ldg(
            s13_e + MoeExpertSoaLayout::kW13UpScaleOffsetElems + g * kGroups + sw_tid);
    }
    __syncthreads();

    if (s_tile_count <= 32) {
        moe_grouped_gate_up_silu_quant_tile64_body<true>(
            ap, cur0, cur1, a1_q, a1_scales, a2_q, a2_scales,
            s_tile_start, s_tile_count, s_tok, s_sx, s_sw,
            smem.s_x_half, smem.s_x, smem.ep.s_gate, smem.ep.s_up);
    } else {
        moe_grouped_gate_up_silu_quant_tile64_body<false>(
            ap, cur0, cur1, a1_q, a1_scales, a2_q, a2_scales,
            s_tile_start, s_tile_count, s_tok, s_sx, s_sw,
            smem.s_x_half, smem.s_x, smem.ep.s_gate, smem.ep.s_up);
    }
}

template <bool kHalfTile>
__device__ __forceinline__ void moe_grouped_down_tile64_body(
    int tile_start_ld,
    int tile_count_ld,
    const int32_t& s_tile_start,
    const int32_t& s_tile_count,
    const uint8_t* __restrict__ w2_e,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted,
    float (&s_sx)[64][MoeConfig::kIntermediateSize / 128 + 1],
    const float (&s_sw)[MoeConfig::kIntermediateSize / 128],
    float (&s_wt)[64],
    Word (&s_x_full32)[4][32][32],
    Word (&s_x)[2][64][32],
    __nv_bfloat16 (&s_out)[64][136]) {
    constexpr int K = MoeConfig::kIntermediateSize;  // 512
    constexpr int kU4PerRow = K / 16;                // 32 uint4/row
    constexpr int kGroups = K / 128;                 // 4
    constexpr int N = MoeConfig::kHiddenSize;        // 2048
    constexpr int kH = kHalfTile ? 4 : 8;
    constexpr int kRows = kHalfTile ? 32 : 64;

    const uint8_t* tile_a2_q = a2_q + size_t(tile_start_ld) * K;
    const int32_t* dummy_tok = nullptr;

    // Swapped grid dim3(max_tiles, 16): blockIdx.x = tile_idx, blockIdx.y = n_block (0..15).
    // All sibling tiles of the same expert for the same 64 KiB n_block execute concurrently
    // in the same wave for ~100% L2 w2 reuse while L1::no_allocate.L2::evict_first
    // keeps down_sorted resident in L2 for unpermute_reduce_v8.
    const uint4* a_r0 = reinterpret_cast<const uint4*>(w2_e)
                        + size_t(blockIdx.y * 128 + (threadIdx.x >> 5) * 16 + ((threadIdx.x >> 2) & 7)) * kU4PerRow
                        + (threadIdx.x & 3) * 2;
    float y[kH][4] = {{0}};

    if constexpr (kHalfTile) {
        // Half-tile (count 1..32): immediate K-group 0 L1::no_allocate.L2::evict_first weight
        // prefetch + s_wt before pdl_wait_primary(), then full 16 KB preload of ALL 4 K-groups.
        u32x8 cur0, cur1;
        ld_na_ef_v8(a_r0, cur0.lo, cur0.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow, cur1.lo, cur1.hi);

        const int wt_tid = threadIdx.x - 128;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        pdl_wait_primary();

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = threadIdx.x + it * 256;
            const int grp = idx >> 8;           // 0..3
            const int col = (idx >> 3) & 31;    // 0..31
            const int u4_idx = idx & 7;         // 0..7
            const int su4 = u4_idx ^ (col & 7);
            *reinterpret_cast<uint4*>(&s_x_full32[grp][col][su4 * 4]) =
                (col < tile_count_ld)
                    ? ld_global_ca_u4(reinterpret_cast<const uint4*>(
                          tile_a2_q + uint32_t(col) * uint32_t(K) + uint32_t(grp) * 128u + uint32_t(u4_idx) * 16u))
                    : make_uint4(0, 0, 0, 0);
        }
        if (threadIdx.x < kRows * kGroups) {
            const int col = threadIdx.x >> 2;
            const int grp = threadIdx.x & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + size_t(tile_start_ld + col) * kGroups + grp)
                                 : 0.0f;
        }
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_full32[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            u32x8 nxt0, nxt1;
            if (grp + 1 < kGroups) {
                ld_na_ef_v8(a_r0 + 8, nxt0.lo, nxt0.hi);
                ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 8, nxt1.lo, nxt1.hi);
            }
            const int tid_k = threadIdx.x & 3;
            cur0.lo = quad_transpose_u4(cur0.lo, tid_k);
            cur0.hi = quad_transpose_u4(cur0.hi, tid_k);
            cur1.lo = quad_transpose_u4(cur1.lo, tid_k);
            cur1.hi = quad_transpose_u4(cur1.hi, tid_k);

            const uint32_t sx_cur_addr = sx_smem0 + uint32_t(grp * 4096);
            const float swg = s_sw[grp];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float d[2][4] = {{0}};
                run_kgroup_mma_v8_ldsm2_lean(sx_cur_addr, cur0, cur1, uint32_t(hh * 2048), d);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int h = hh * 2 + j;
                    const float sx0 = s_sx[h * 8 + 2 * tid_k][grp];
                    const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][grp];
                    y[h][0] = __fadd_rn(y[h][0], __fmul_rn(__fmul_rn(d[j][0], sx0), swg));
                    y[h][1] = __fadd_rn(y[h][1], __fmul_rn(__fmul_rn(d[j][1], sx1), swg));
                    y[h][2] = __fadd_rn(y[h][2], __fmul_rn(__fmul_rn(d[j][2], sx0), swg));
                    y[h][3] = __fadd_rn(y[h][3], __fmul_rn(__fmul_rn(d[j][3], sx1), swg));
                }
            }
            cur0 = nxt0;
            cur1 = nxt1;
        }
        __syncthreads();
    } else {
        // Full tile (count 33..64): L1::no_allocate.L2::evict_first 256-bit w2 prefetch +
        // s_wt BEFORE pdl_wait_primary() (early launch wait), then double-buffered cp.async + LDSM +
        // bank-conflict-free s_out[64][136] 128-bit store epilogue (REG:80, STACK:0, LOCAL:0, 3 CTAs/SM).
        u32x8 w0, w1;
        ld_na_ef_v8(a_r0, w0.lo, w0.hi);
        ld_na_ef_v8(a_r0 + 8 * kU4PerRow, w1.lo, w1.hi);

        const int wt_tid = threadIdx.x - 192;
        if (wt_tid >= 0 && wt_tid < kRows) {
            s_wt[wt_tid] = (wt_tid < tile_count_ld)
                               ? ld_global_ca_f32(sorted_weights + tile_start_ld + wt_tid)
                               : 0.0f;
        }
        pdl_wait_primary();

        stage_kgroup_cpasync_tile64<false>(s_x[0], tile_a2_q, K, dummy_tok, tile_count_ld, 0);
        cp_async_commit_group();
        {
            const int col = threadIdx.x >> 2;
            const int grp = threadIdx.x & 3;
            s_sx[col][grp] = (col < tile_count_ld)
                                 ? ld_global_ca_f32(a2_scales + size_t(tile_start_ld + col) * kGroups + grp)
                                 : 0.0f;
        }
        const uint32_t sx_smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x[0][0][0])) +
                                  ldmatrix_sx_lane_off_s0(threadIdx.x & 31);
        cp_async_wait_group<0>();
        __syncthreads();

        #pragma unroll 1
        for (int grp = 0; grp < kGroups; ++grp, a_r0 += 8) {
            const int cur = grp & 1;
            const int nxt = cur ^ 1;
            if (grp + 1 < kGroups) {
                stage_kgroup_cpasync_tile64<false>(s_x[nxt], tile_a2_q, K, dummy_tok, s_tile_count, grp + 1);
                cp_async_commit_group();
            }

            const int tid_k = threadIdx.x & 3;
            w0.lo = quad_transpose_u4(w0.lo, tid_k);
            w0.hi = quad_transpose_u4(w0.hi, tid_k);
            w1.lo = quad_transpose_u4(w1.lo, tid_k);
            w1.hi = quad_transpose_u4(w1.hi, tid_k);

            const uint32_t sx_cur_addr = sx_smem0 + uint32_t(cur * 8192);
            const float swg = s_sw[grp];
            #pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                float d[2][4] = {{0}};
                run_kgroup_mma_v8_ldsm2_dbl(sx_cur_addr, w0, w1, uint32_t(hh * 2048), d);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int h = hh * 2 + j;
                    const float sx0 = s_sx[h * 8 + 2 * tid_k][grp];
                    const float sx1 = s_sx[h * 8 + 2 * tid_k + 1][grp];
                    y[h][0] = __fadd_rn(y[h][0], __fmul_rn(__fmul_rn(d[j][0], sx0), swg));
                    y[h][1] = __fadd_rn(y[h][1], __fmul_rn(__fmul_rn(d[j][1], sx1), swg));
                    y[h][2] = __fadd_rn(y[h][2], __fmul_rn(__fmul_rn(d[j][2], sx0), swg));
                    y[h][3] = __fadd_rn(y[h][3], __fmul_rn(__fmul_rn(d[j][3], sx1), swg));
                }
            }

            // Overlap grp+1 weight prefetch with cp.async wait + barrier (0 extra regs!).
            if (grp + 1 < kGroups) {
                ld_na_ef_v8(a_r0 + 8, w0.lo, w0.hi);
                ld_na_ef_v8(a_r0 + 8 * kU4PerRow + 8, w1.lo, w1.hi);
                cp_async_wait_group<0>();
            }
            __syncthreads();
        }
    }

    int ep_tx;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tx));
    const int warp = ep_tx >> 5;
    const int ep_lane = ep_tx & 31;
    const int group_id = (ep_lane >> 2) & 7;
    const int ep_tid = ep_lane & 3;
    const int local_r = warp * 16 + group_id;
    const int tile_start = s_tile_start;
    const int tile_count = s_tile_count;
    const int col_base_n = blockIdx.y * 128;

    // Single-pass 64-row bank-conflict-free coalesced 16B (uint4 = 8 BF16) 128-bit store epilogue
    // via s_out[64][136] (stride 68 banks -> 0 write bank conflicts across ep_tid=0..3).
    const bool is_even_g = (group_id & 1) == 0;
    #pragma unroll
    for (int h = 0; h < kH; ++h) {
        const int c0 = h * 8 + 2 * ep_tid;
        const int c1 = c0 + 1;
        const float w0 = (c0 < tile_count) ? s_wt[c0] : 0.0f;
        const float w1 = (c1 < tile_count) ? s_wt[c1] : 0.0f;
        const __nv_bfloat16 b0_lo = __float2bfloat16_rn(__fmul_rn(y[h][0], w0));
        const __nv_bfloat16 b0_hi = __float2bfloat16_rn(__fmul_rn(y[h][2], w0));
        const __nv_bfloat16 b1_lo = __float2bfloat16_rn(__fmul_rn(y[h][1], w1));
        const __nv_bfloat16 b1_hi = __float2bfloat16_rn(__fmul_rn(y[h][3], w1));
        const __nv_bfloat16 p0_lo = __shfl_xor_sync(0xFFFFFFFFu, b0_lo, 4);
        const __nv_bfloat16 p0_hi = __shfl_xor_sync(0xFFFFFFFFu, b0_hi, 4);
        const __nv_bfloat16 p1_lo = __shfl_xor_sync(0xFFFFFFFFu, b1_lo, 4);
        const __nv_bfloat16 p1_hi = __shfl_xor_sync(0xFFFFFFFFu, b1_hi, 4);
        if (is_even_g) {
            if (c0 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r]) =
                    __halves2bfloat162(b0_lo, p0_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c0][local_r + 8]) =
                    __halves2bfloat162(b0_hi, p0_hi);
            }
            if (c1 < tile_count) {
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r]) =
                    __halves2bfloat162(b1_lo, p1_lo);
                *reinterpret_cast<__nv_bfloat162*>(&s_out[c1][local_r + 8]) =
                    __halves2bfloat162(b1_hi, p1_hi);
            }
        }
    }
    __syncthreads();
    pdl_trigger_launch();

    const int out_r = ep_tx >> 4;   // 0..15 (16 rows per pass)
    const int out_u4 = ep_tx & 15;  // 0..15 (16 uint4 = 128 BF16/row -> 128-bit store)
    constexpr int kSubs = kHalfTile ? 2 : 4;
    #pragma unroll
    for (int sub = 0; sub < kSubs; ++sub) {
        const int c = out_r + sub * 16;
        if (c < tile_count) {
            const uint4 v = *reinterpret_cast<const uint4*>(&s_out[c][out_u4 * 8]);
            reinterpret_cast<uint4*>(down_sorted + size_t(tile_start + c) * N + col_base_n)[out_u4] = v;
        }
    }
}

// Tiled SM120 FP8 block-scaled grouped down GEMM (TILE_M = 64).
// Swapped Grid: (max_tiles, 16). Block: 256 threads (8 warps = 128 output cols/CTA).
// High-occupancy 3-CTA/SM design (`REG<=80, STACK:0, LOCAL:0`, 24 warps/SM = 50% occupancy):
// - Swapped grid (tile_idx=blockIdx.x, n_block=blockIdx.y) co-schedules sibling tiles of
//   each expert on the same 64 KiB slice of w2 in the same wave for ~100% L2 w2 reuse.
// - L1::no_allocate.L2::evict_first 256-bit w2 loads (`ld_na_ef_v8`, zero L1 pollution,
//   no read-only cache / __ldg) keep 128 MiB down_sorted L2-resident for unpermute_reduce_v8.
// - Strict IEEE FP32 __fmul_rn/__fadd_rn scale-accum matches tile32 bit-for-bit.
// - SM120 dependent-kernel early launch consumer: prefetches immutable w2 K-group 0 + s_wt before pdl_wait_primary().
// - Unioned bank-conflict-free s_out[64][136] (17,408 B) for single-pass coalesced stores.
__global__ __launch_bounds__(256, 3) void moe_grouped_down_tile64_kernel(
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2_scale_inv,
    const uint8_t* __restrict__ a2_q,
    const float* __restrict__ a2_scales,
    const int32_t* __restrict__ num_tiles,
    const MoeTile* __restrict__ tiles,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ down_sorted) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= ld_global_ca_i32(num_tiles)) {
        pdl_trigger_launch();
        return;
    }

    constexpr int TILE_M = 64;
    constexpr int kGroups = MoeConfig::kIntermediateSize / 128;  // 4

    const int tile_expert = ld_global_ca_i32(&tiles[tile_idx].expert_id);
    const int tile_start_init = ld_global_ca_i32(&tiles[tile_idx].start);
    const int tile_count_init = ld_global_ca_i32(&tiles[tile_idx].count);
    const int n_block = blockIdx.y;                  // 0..15 (128 output cols/CTA)
    const uint8_t* w2_e = w2 + size_t(tile_expert) * MoeExpertSoaLayout::kW2ExpertBytes;
    const float* s2_e = w2_scale_inv + size_t(tile_expert) * MoeExpertSoaLayout::kW2ScaleExpertElems;

    __shared__ int32_t s_tile_start;
    __shared__ int32_t s_tile_count;
    __shared__ float s_sx[TILE_M][kGroups + 1];  // +1 pad eliminates 4-way bank conflicts
    __shared__ float s_sw[kGroups];
    __shared__ float s_wt[TILE_M];
    __shared__ __align__(128) union {
        Word s_x_full32[4][32][32];    // 16,384 B (kHalfTile: all 4 K-groups x 32 rows, 0 K-barriers)
        Word s_x[2][TILE_M][32];       // 16,384 B (full tile: 2 stages x 64 rows, XOR swizzled)
        __nv_bfloat16 s_out[64][136];  // 17,408 B (bank-conflict-free single-pass epilogue)
    } smem;

    if (threadIdx.x == 0) {
        s_tile_start = tile_start_init;
        s_tile_count = tile_count_init;
    }
    const int sw_tid = threadIdx.x - 160;
    if (sw_tid >= 0 && sw_tid < kGroups) {
        s_sw[sw_tid] = __ldg(s2_e + n_block * kGroups + sw_tid);
    }

    if (tile_count_init <= 32) {
        moe_grouped_down_tile64_body<true>(
            tile_start_init, tile_count_init, s_tile_start, s_tile_count,
            w2_e, a2_q, a2_scales, sorted_weights, down_sorted,
            s_sx, s_sw, s_wt, smem.s_x_full32, smem.s_x, smem.s_out);
    } else {
        moe_grouped_down_tile64_body<false>(
            tile_start_init, tile_count_init, s_tile_start, s_tile_count,
            w2_e, a2_q, a2_scales, sorted_weights, down_sorted,
            s_sx, s_sw, s_wt, smem.s_x_full32, smem.s_x, smem.s_out);
    }
}

// Coherent 256-bit (L1+L2 evict-first 256-bit load / 256-bit store, 16 BF16/insn) deterministic FP32
// unpermute-reduce into BF16 using inverse_map (zero atomics, zero SMEM, zero barriers,
// 0-ULP bit-exact). Using L1::evict_first.L2::evict_first prevents DRAM misses from
// evicting still-unread L2-resident rows of down_sorted at M=4096..8192.
// Requires 32-byte alignment of down_sorted and routed_out (v4 fallback handles unaligned).
// Grid: (M, slices), Block: (128 / slices) threads (each thread reduces 16 contiguous BF16 cols).
template <bool kPdlWait>
__global__ __launch_bounds__(64) void moe_unpermute_reduce_v8_kernel(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ inverse_map,
    __nv_bfloat16* __restrict__ routed_out) {
    constexpr int N = MoeConfig::kHiddenSize;  // 2048
    constexpr int K = MoeConfig::kTopK;        // 8
    constexpr int kV8Stride = N / 16;          // 128 u32x8/row

    const int token = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int col_v8 = blockIdx.y * blockDim.x + threadIdx.x;  // 0..127

    // inverse_map is already finalized by permute before gate_up/down: prefetch before early-launch wait!
    int32_t my_src = 0;
    if (lane < K) {
        my_src = ld_global_ca_i32(inverse_map + token * K + lane);
    }
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, my_src, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, my_src, 1);
    const int32_t s2 = __shfl_sync(0xFFFFFFFFu, my_src, 2);
    const int32_t s3 = __shfl_sync(0xFFFFFFFFu, my_src, 3);
    const int32_t s4 = __shfl_sync(0xFFFFFFFFu, my_src, 4);
    const int32_t s5 = __shfl_sync(0xFFFFFFFFu, my_src, 5);
    const int32_t s6 = __shfl_sync(0xFFFFFFFFu, my_src, 6);
    const int32_t s7 = __shfl_sync(0xFFFFFFFFu, my_src, 7);

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    // Stream 4+4 coherent L1/L2 evict-first 256-bit (BF16x16) loads: keeps REG<=40
    // for 100% SM120 occupancy (48 warps/SM) while preserving 4x256B = 1KB/warp MLP.
    const u32x8* base = reinterpret_cast<const u32x8*>(down_sorted) + col_v8;
    const u32x8 r0 = ld_global_ef_l2ef_v8(base + size_t(s0) * kV8Stride);
    const u32x8 r1 = ld_global_ef_l2ef_v8(base + size_t(s1) * kV8Stride);
    const u32x8 r2 = ld_global_ef_l2ef_v8(base + size_t(s2) * kV8Stride);
    const u32x8 r3 = ld_global_ef_l2ef_v8(base + size_t(s3) * kV8Stride);

    float acc[16];
    {
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&r0);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            acc[2 * p + 0] = f.x;
            acc[2 * p + 1] = f.y;
        }
    }
    auto add_row = [&](const u32x8& v) {
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            acc[2 * p + 0] = __fadd_rn(acc[2 * p + 0], f.x);
            acc[2 * p + 1] = __fadd_rn(acc[2 * p + 1], f.y);
        }
    };
    add_row(r1);
    add_row(r2);
    add_row(r3);

    const u32x8 r4 = ld_global_ef_l2ef_v8(base + size_t(s4) * kV8Stride);
    const u32x8 r5 = ld_global_ef_l2ef_v8(base + size_t(s5) * kV8Stride);
    const u32x8 r6 = ld_global_ef_l2ef_v8(base + size_t(s6) * kV8Stride);
    const u32x8 r7 = ld_global_ef_l2ef_v8(base + size_t(s7) * kV8Stride);
    add_row(r4);
    add_row(r5);
    add_row(r6);
    add_row(r7);

    u32x8 out_v;
    __nv_bfloat162* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        out_pairs[p] = __floats2bfloat162_rn(acc[2 * p + 0], acc[2 * p + 1]);
    }
    st_global_v8(reinterpret_cast<u32x8*>(routed_out) + size_t(token) * kV8Stride + col_v8, out_v);
}

// Deterministic vectorized FP32 unpermute-reduce into BF16 using inverse_map (zero atomics).
// Zero shared memory / zero barriers: warp-broadcasts inverse_map, batches all 8 coherent
// 128-bit BF16x8 loads up front for maximum MLP, and writes coalesced 128-bit stores.
// Grid: (slices, M), Block: (256 / slices) threads (each thread reduces 8 contiguous BF16 cols).
__global__ __launch_bounds__(256) void moe_unpermute_reduce_kernel(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ inverse_map,
    __nv_bfloat16* __restrict__ routed_out) {
    constexpr int N = MoeConfig::kHiddenSize;  // 2048
    constexpr int K = MoeConfig::kTopK;        // 8
    constexpr int kU4Stride = N / 8;           // 256 uint4/row

    const int token = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int col_u4 = blockIdx.x * blockDim.x + threadIdx.x;  // 0..255

    // Load 8 inverse_map indices per warp with zero SMEM and zero __syncthreads().
    int32_t my_src = 0;
    if (lane < K) {
        my_src = ld_global_ca_i32(inverse_map + token * K + lane);
    }
    const int32_t s0 = __shfl_sync(0xFFFFFFFFu, my_src, 0);
    const int32_t s1 = __shfl_sync(0xFFFFFFFFu, my_src, 1);
    const int32_t s2 = __shfl_sync(0xFFFFFFFFu, my_src, 2);
    const int32_t s3 = __shfl_sync(0xFFFFFFFFu, my_src, 3);
    const int32_t s4 = __shfl_sync(0xFFFFFFFFu, my_src, 4);
    const int32_t s5 = __shfl_sync(0xFFFFFFFFu, my_src, 5);
    const int32_t s6 = __shfl_sync(0xFFFFFFFFu, my_src, 6);
    const int32_t s7 = __shfl_sync(0xFFFFFFFFu, my_src, 7);

    // Batch all 8 coherent uint4 (BF16x8) loads up front to hide scattered DRAM latency.
    const uint4* base = reinterpret_cast<const uint4*>(down_sorted) + col_u4;
    const uint4 r0 = ld_global_cs_u4(base + size_t(s0) * kU4Stride);
    const uint4 r1 = ld_global_cs_u4(base + size_t(s1) * kU4Stride);
    const uint4 r2 = ld_global_cs_u4(base + size_t(s2) * kU4Stride);
    const uint4 r3 = ld_global_cs_u4(base + size_t(s3) * kU4Stride);
    const uint4 r4 = ld_global_cs_u4(base + size_t(s4) * kU4Stride);
    const uint4 r5 = ld_global_cs_u4(base + size_t(s5) * kU4Stride);
    const uint4 r6 = ld_global_cs_u4(base + size_t(s6) * kU4Stride);
    const uint4 r7 = ld_global_cs_u4(base + size_t(s7) * kU4Stride);

    const uint4 rows[K] = {r0, r1, r2, r3, r4, r5, r6, r7};
    float acc[8];
    {
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&rows[0]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            acc[2 * p + 0] = f.x;
            acc[2 * p + 1] = f.y;
        }
    }
    #pragma unroll
    for (int r = 1; r < K; ++r) {
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&rows[r]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(pairs[p]);
            acc[2 * p + 0] = __fadd_rn(acc[2 * p + 0], f.x);
            acc[2 * p + 1] = __fadd_rn(acc[2 * p + 1], f.y);
        }
    }
    uint4 out_v;
    __nv_bfloat162* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        out_pairs[p] = __floats2bfloat162_rn(acc[2 * p + 0], acc[2 * p + 1]);
    }
    reinterpret_cast<uint4*>(routed_out)[size_t(token) * kU4Stride + col_u4] = out_v;
}

// ============================================================================
// 5. Shared Expert Helpers
// ============================================================================

// Exact BF16 SiLU-and-mul matching q4engine/reference/moe.py:
// out = bf16(bf16(gate * sigmoid(gate)) * up).
// Coherent 256-bit SM120 fast path (32B-aligned, inter_size % 16 == 0):
// 16 BF16/thread via 256-bit load + 256-bit store, zero division on inter_size == 512.
__global__ __launch_bounds__(128) void moe_silu_and_mul_bf16_v8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    int m, int inter_v8,
    __nv_bfloat16* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * inter_v8) return;
    const int row = (inter_v8 == 32) ? (idx >> 5) : (idx / inter_v8);
    const int col_v8 = (inter_v8 == 32) ? (idx & 31) : (idx - row * inter_v8);
    const u32x8* gu = reinterpret_cast<const u32x8*>(gate_up) + size_t(row) * (2 * inter_v8);
    const u32x8 gv = ld_global_cs_coh_v8(gu + col_v8);
    const u32x8 uv = ld_global_cs_coh_v8(gu + inter_v8 + col_v8);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    u32x8 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 gf = __bfloat1622float2(gp[p]);
        const float2 uf = __bfloat1622float2(up[p]);
        const float2 sf = __bfloat1622float2(
            __floats2bfloat162_rn(silu_f32_tile64(gf.x), silu_f32_tile64(gf.y)));
        op[p] = __floats2bfloat162_rn(__fmul_rn(sf.x, uf.x), __fmul_rn(sf.y, uf.y));
    }
    st_global_v8(reinterpret_cast<u32x8*>(out) + idx, ov);
}

// Coherent 128-bit v4 fallback (16B-aligned, inter_size % 8 == 0): 8 BF16/thread.
__global__ __launch_bounds__(128) void moe_silu_and_mul_bf16_v4_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    int m, int inter_v4,
    __nv_bfloat16* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * inter_v4) return;
    const int row = (inter_v4 == 64) ? (idx >> 6) : (idx / inter_v4);
    const int col_v4 = (inter_v4 == 64) ? (idx & 63) : (idx - row * inter_v4);
    const uint4* gu = reinterpret_cast<const uint4*>(gate_up) + size_t(row) * (2 * inter_v4);
    const uint4 gv = ld_global_cs_u4(gu + col_v4);
    const uint4 uv = ld_global_cs_u4(gu + inter_v4 + col_v4);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 gf = __bfloat1622float2(gp[p]);
        const float2 uf = __bfloat1622float2(up[p]);
        const float2 sf = __bfloat1622float2(
            __floats2bfloat162_rn(silu_f32_tile64(gf.x), silu_f32_tile64(gf.y)));
        op[p] = __floats2bfloat162_rn(__fmul_rn(sf.x, uf.x), __fmul_rn(sf.y, uf.y));
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

// Scalar fallback for unaligned pointers or odd inter_size.
__global__ __launch_bounds__(256) void moe_silu_and_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    int m, int inter_size,
    __nv_bfloat16* __restrict__ out) {
    const int total = m * inter_size;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = idx / inter_size;
    const int col = idx % inter_size;
    const size_t base = size_t(row) * (2 * inter_size);
    const float g = __bfloat162float(ld_global_ca_bf16(gate_up + base + col));
    const float u = __bfloat162float(ld_global_ca_bf16(gate_up + base + inter_size + col));
    const float s = __bfloat162float(__float2bfloat16_rn(silu_f32_tile64(g)));
    out[idx] = __float2bfloat16_rn(__fmul_rn(s, u));
}

// Fused shared expert gate dot product: [M, 2048] x [1, 2048]^T -> [M, 1] BF16.
// 32B-aligned fast path: 4 warps/CTA (128 threads) per row, 1 coherent 256-bit load (16 BF16)
// of x + 1 L1-cached 256-bit load of w per thread, FFMA accumulation, warp + 4-float SMEM reduce
// (REG:26, STACK:0, no read-only cache on mutable buffers).
__global__ __launch_bounds__(128) void moe_shared_gate_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out) {
    constexpr int kV8Stride = MoeConfig::kHiddenSize / 16;  // 128 u32x8/row
    const int row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const u32x8 xv = ld_global_ca_v8(reinterpret_cast<const u32x8*>(x) + size_t(row) * kV8Stride + tid);
    const u32x8 wv = ld_global_nc_v8(reinterpret_cast<const u32x8*>(w) + tid);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 xf = __bfloat1622float2(xp[p]);
        const float2 wf = __bfloat1622float2(wp[p]);
        sum = __fmaf_rn(xf.x, wf.x, sum);
        sum = __fmaf_rn(xf.y, wf.y, sum);
    }
    sum = warp_reduce_sum(sum);
    __shared__ float s_w[4];
    if (lane == 0) {
        s_w[warp] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        const float tot = __fadd_rn(__fadd_rn(s_w[0], s_w[1]), __fadd_rn(s_w[2], s_w[3]));
        out[row] = __float2bfloat16_rn(tot);
    }
}

// 16B-aligned fallback for shared expert gate dot product when x or w is not 32B-aligned.
__global__ __launch_bounds__(256) void moe_shared_gate_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int m,
    __nv_bfloat16* __restrict__ out) {
    constexpr int K = MoeConfig::kHiddenSize;  // 2048
    constexpr int kU4Stride = K / 8;           // 256
    constexpr int kWarpsPerBlock = 8;
    constexpr int kIters = kU4Stride / 32;     // 8 uint4 per lane

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= m) return;

    const uint4* x_row = reinterpret_cast<const uint4*>(x) + size_t(row) * kU4Stride;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

    uint4 xv[kIters];
    uint4 wv[kIters];
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const int idx = lane + i * 32;
        xv[i] = ld_global_ca_u4(x_row + idx);
        wv[i] = ld_global_nc_u4(w_u4 + idx);
    }

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf = __bfloat1622float2(xp[p]);
            const float2 wf = __bfloat1622float2(wp[p]);
            sum = __fmaf_rn(xf.x, wf.x, sum);
            sum = __fmaf_rn(xf.y, wf.y, sum);
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        out[row] = __float2bfloat16_rn(sum);
    }
}

// ============================================================================
// 5b. SM120 Fused Dense BF16 Kernels for M = 1..64
//     Eliminate 120x cublasGemmEx + Kernel2/splitKreduce + 120x epilogs/step at M=1..64:
//     1) moe_router_topk_fused_kernel:      [M,2048] x [256,2048]^T -> top_ids, top_weights, margins
//     2) moe_shared_gate_up_silu_mul_kernel / _mt32_kernel: [M,2048] x [1024,2048]^T -> silu(gate)*up [M,512]
//     3) moe_shared_down_and_gate_kernel:   [M,512] x [2048,512]^T + [M,2048] x [1,2048]^T
//     100% BF16 weights + strict IEEE FP32 BF16 Tensor Core MMA accumulation, no read-only cache on mutable buffers,
//     STACK:0, LOCAL:0, STG.E.EF:0 (no evict-first stores), 100% CUDA-Graph safe.
// ============================================================================

__device__ __forceinline__ __nv_bfloat16 silu_mul_bf16_from_f32(float g_f32, float u_f32) {
    const float gf = __bfloat162float(__float2bfloat16_rn(g_f32));
    const float uf = __bfloat162float(__float2bfloat16_rn(u_f32));
    const float s = __bfloat162float(__float2bfloat16_rn(silu_f32_tile64(gf)));
    return __float2bfloat16_rn(__fmul_rn(s, uf));
}

// Fused Router GEMM + Top-8 Softmax + Renorm (+ optional margins) in 1 kernel for M = 1..64.
// Uses SM120 Thread Block Cluster-16 (16 CTAs x 16 experts = 256 experts) x grid.y = (m+7)/8 clusters:
// - Each cluster computes up to 8 tokens (kMTile=8, REG<=72, SMEM=9.5 KB) across kWarpsK=16 warps.
// - M = 1..8 (grid.y == 1): kRetainL2 = false (`ld_na_ef_v8`, zero L2 pollution).
// - M = 9..64 (grid.y = 2..8): kRetainL2 = true (`ld_global_nc_l1ef_v8`, L2-resident 1 MiB router
//   across 32..128 CTAs).
// - Scatters each token rm's 16 BF16 logits directly into CTA rm's Distributed Shared Memory
//   (`s_my_logits[256]`) via 128-bit uint4 DSMEM stores (zero CTA-0 hotspot, zero DRAM traffic!).
template <int kMTile, bool kRetainL2, bool kWriteMargins>
__global__ __cluster_dims__(16, 1, 1) __launch_bounds__(512, 1)
void moe_router_topk_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ router,
    int m,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    float* __restrict__ margins) {
    constexpr int kWarpsK = 16;
    constexpr int K = MoeConfig::kTopK;  // 8
    constexpr int kVecK = MoeConfig::kHiddenSize / 8;  // 256 uint4/row

    __shared__ __align__(16) uint16_t s_my_logits[MoeConfig::kNumExperts];
    __shared__ __align__(16) uint16_t s_local[kMTile][16];
    __shared__ float s_red[kWarpsK][kMTile][17];  // +1 pad eliminates bank conflicts

    auto cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    const int m_base = blockIdx.y * kMTile;
    const int m_rem = min(kMTile, m - m_base);
    if (m_rem <= 0) return;
    cluster_arrive_relaxed();

    const int kw = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;           // 0..7
    const int t = lane & 3;            // 0..3
    const int e_base = rank * 16;

    const uint4* xb = reinterpret_cast<const uint4*>(x) + size_t(m_base) * kVecK;
    const uint4* wb = reinterpret_cast<const uint4*>(router);
    const bool vm0 = (g < m_rem);
    const bool vm1 = (kMTile == 16) && (g + 8 < m_rem);
    const uint4* x0_row = vm0 ? (xb + size_t(g) * kVecK) : xb;
    const uint4* x1_row = vm1 ? (xb + size_t(g + 8) * kVecK) : xb;
    const uint4* w0_row = wb + size_t(e_base + g) * kVecK;
    const uint4* w1_row = w0_row + size_t(8) * kVecK;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    constexpr int kVecStride = kWarpsK * 8;  // 128 uint4 -> exactly 2 steps across 256 uint4
    #pragma unroll
    for (int kv = kw * 8 + t * 2; kv < kVecK; kv += kVecStride) {
        uint4 w0a, w0b, w1a, w1b;
        if constexpr (kRetainL2) {
            const u32x8 w0v = ld_global_nc_l1ef_v8(w0_row + kv);
            const u32x8 w1v = ld_global_nc_l1ef_v8(w1_row + kv);
            w0a = w0v.lo; w0b = w0v.hi;
            w1a = w1v.lo; w1b = w1v.hi;
        } else {
            ld_na_ef_v8(w0_row + kv, w0a, w0b);
            ld_na_ef_v8(w1_row + kv, w1a, w1b);
        }
        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
        if (vm0) ld_ca_v8_pair(x0_row + kv, x0a, x0b);
        if constexpr (kMTile == 16) {
            if (vm1) ld_ca_v8_pair(x1_row + kv, x1a, x1b);
        }
        mma4_v8_bf16_f32(a0, a1, a2, a3, x0a, x0b, x1a, x1b, w0a, w0b);
        mma4_v8_bf16_f32(b0, b1, b2, b3, x0a, x0b, x1a, x1b, w1a, w1b);
    }

    s_red[kw][g][2 * t] = a0;
    s_red[kw][g][2 * t + 1] = a1;
    s_red[kw][g][8 + 2 * t] = b0;
    s_red[kw][g][8 + 2 * t + 1] = b1;
    if constexpr (kMTile == 16) {
        s_red[kw][g + 8][2 * t] = a2;
        s_red[kw][g + 8][2 * t + 1] = a3;
        s_red[kw][g + 8][8 + 2 * t] = b2;
        s_red[kw][g + 8][8 + 2 * t + 1] = b3;
    }
    __syncthreads();

    const int total_out = m_rem * 16;
    if (threadIdx.x < total_out) {
        const int rm = threadIdx.x >> 4;
        const int rn = threadIdx.x & 15;
        float sum = s_red[0][rm][rn];
        #pragma unroll
        for (int k = 1; k < kWarpsK; ++k) {
            sum = __fadd_rn(sum, s_red[k][rm][rn]);
        }
        const __nv_bfloat16 b = __float2bfloat16_rn(sum);
        s_local[rm][rn] = *reinterpret_cast<const uint16_t*>(&b);
    }
    __syncthreads();

    // Wait for all cluster CTAs to enter before DSMEM scatter (1-sided PTX barrier, 0 MEMBAR/CCTL).
    cluster_wait_relaxed();

    // Scatter token rm's 16 BF16 logits (2x uint4) directly into CTA rm's s_my_logits.
    if (threadIdx.x < m_rem * 2) {
        const int rm = threadIdx.x >> 1;
        const int half = threadIdx.x & 1;
        uint4* dst_u4 = reinterpret_cast<uint4*>(cluster.map_shared_rank(s_my_logits, rm));
        dst_u4[rank * 2 + half] = reinterpret_cast<const uint4*>(s_local[rm])[half];
    }
    cluster_arrive_release();
    cluster_wait_acquire();

    if (rank < m_rem && kw == 0) {
        const uint4 raw = reinterpret_cast<const uint4*>(s_my_logits)[lane];
        const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&raw);
        const int e_b = lane * 8;
        uint32_t keys[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t b = uint32_t(h16[j]);
            if (b == 0x8000u) b = 0u;  // normalize -0.0 to +0.0 for exact tie-break
            const uint32_t ord16 = (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
            keys[j] = (ord16 << 8) | uint32_t(255 - (e_b + j));
        }

        uint32_t my_chosen_key = 0u;
        uint32_t max_key = 0u;
        uint32_t eighth_key = 0u;
        uint32_t ninth_key = 0u;

        constexpr int n_pick = kWriteMargins ? (K + 1) : K;
        #pragma unroll
        for (int r = 0; r < n_pick; ++r) {
            const uint32_t m0 = max(keys[0], keys[1]);
            const uint32_t m1 = max(keys[2], keys[3]);
            const uint32_t m2 = max(keys[4], keys[5]);
            const uint32_t m3 = max(keys[6], keys[7]);
            const uint32_t best = warp_redux_max_u32(max(max(m0, m1), max(m2, m3)));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (keys[j] == best) keys[j] = 0u;
            }
            if (r == 0) max_key = best;
            if (r < K) {
                if (lane == r) my_chosen_key = best;
                if constexpr (kWriteMargins) {
                    if (r == K - 1) eighth_key = best;
                }
            } else {
                ninth_key = best;
            }
        }

        auto key_to_f32 = [](uint32_t key) -> float {
            const uint32_t ord16 = key >> 8;
            const uint32_t b = (ord16 & 0x8000u) ? (ord16 & 0x7FFFu) : (~ord16 & 0xFFFFu);
            return __uint_as_float(b << 16);
        };

        if (lane < K) {
            const float max_v = key_to_f32(max_key);
            const float my_v = key_to_f32(my_chosen_key);
            const float my_exp = expf(my_v - max_v);
            float sum = my_exp;
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 4));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 2));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 1));
            const float inv_sum = fast_rcp_f32(sum);
            const int row = m_base + rank;
            const size_t base = size_t(row) * K + lane;
            top_ids[base] = 255 - int32_t(my_chosen_key & 0xFFu);
            top_weights[base] = __fmul_rn(my_exp, inv_sum);
            if constexpr (kWriteMargins) {
                if (lane == 0) {
                    margins[row] = key_to_f32(eighth_key) - key_to_f32(ninth_key);
                }
            }
        }
    }
}

// Fused Cluster-16 Router + Top-8 Softmax + Dynamic 128-block FP8 E4M3 Activation
// Quantization (+ optional M=2..16 zero-permute dedup in CTA 0) for M = 1..64.
// - M = 1..8  (kMTile = 8,  kRetainL2 = false, grid.y = 1): optional dedup step + early-launch trigger.
// - M = 9..16 (kMTile = 16, kRetainL2 = false, grid.y = 1): reads 1 MiB router ONCE via ld_na_ef_v8,
//   uses all 16 MMA rows & all 16 cluster ranks (1 token/rank) + optional dedup step (4 warps)!
// - M = 17..64 (kMTile = 16, kRetainL2 = true, grid.y = ceil(M/16)): 2x fewer router clusters vs kMTile=8!
// - REG <= 72, STACK:0, LOCAL:0, mutable buffers never use __ldg, 100% CUDA-Graph safe.
template <int kMTile, bool kRetainL2, bool kWriteMargins, bool kEmitDedup, int kDedupWarps>
__global__ __cluster_dims__(16, 1, 1) __launch_bounds__(512, 1)
void moe_router_topk_and_quant_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ router,
    int m,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    float* __restrict__ margins,
    uint8_t* __restrict__ a1_q,
    float* __restrict__ a1_scales,
    int32_t* __restrict__ num_tiles,
    MoeDedupEntry* __restrict__ dedup_entries) {
    constexpr int kWarpsK = 16;
    constexpr int K = MoeConfig::kTopK;                // 8
    constexpr int kVecK = MoeConfig::kHiddenSize / 8;  // 256 uint4/row

    __shared__ __align__(16) uint16_t s_my_logits[MoeConfig::kNumExperts];
    __shared__ __align__(16) uint16_t s_local[kMTile][16];
    __shared__ float s_red[kWarpsK][kMTile][17];  // +1 pad eliminates bank conflicts
    __shared__ __align__(16) int32_t s_all_top_ids[kEmitDedup ? (kMTile * K) : 1];

    auto cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    const int m_base = kRetainL2 ? (blockIdx.y * kMTile) : 0;
    const int m_rem = kRetainL2 ? min(kMTile, m - m_base) : m;
    if (m_rem <= 0) {
        pdl_trigger_launch();
        return;
    }
    cluster_arrive_relaxed();
    const int kw = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;           // 0..7
    const int t = lane & 3;            // 0..3
    const int e_base = rank * 16;

    const uint4* xb = reinterpret_cast<const uint4*>(x) + size_t(m_base) * kVecK;
    const uint4* wb = reinterpret_cast<const uint4*>(router);
    const bool vm0 = (g < m_rem);
    const bool vm1 = (kMTile == 16) && (g + 8 < m_rem);
    const uint4* x0_row = vm0 ? (xb + size_t(g) * kVecK) : xb;
    const uint4* x1_row = vm1 ? (xb + size_t(g + 8) * kVecK) : xb;
    const uint4* w0_row = wb + size_t(e_base + g) * kVecK;
    const uint4* w1_row = w0_row + size_t(8) * kVecK;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    constexpr int kVecStride = kWarpsK * 8;  // 128 uint4 -> 2 steps across 256 uint4
    #pragma unroll
    for (int kv = kw * 8 + t * 2; kv < kVecK; kv += kVecStride) {
        uint4 w0a, w0b, w1a, w1b;
        if constexpr (kRetainL2) {
            const u32x8 w0v = ld_global_nc_l1ef_v8(w0_row + kv);
            const u32x8 w1v = ld_global_nc_l1ef_v8(w1_row + kv);
            w0a = w0v.lo; w0b = w0v.hi;
            w1a = w1v.lo; w1b = w1v.hi;
        } else {
            ld_na_ef_v8(w0_row + kv, w0a, w0b);
            ld_na_ef_v8(w1_row + kv, w1a, w1b);
        }
        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0};
        uint4 x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
        if (vm0) ld_el_v8_pair(x0_row + kv, x0a, x0b);
        if constexpr (kMTile == 16) {
            if (vm1) ld_el_v8_pair(x1_row + kv, x1a, x1b);
        }
        mma4_v8_bf16_f32(a0, a1, a2, a3, x0a, x0b, x1a, x1b, w0a, w0b);
        mma4_v8_bf16_f32(b0, b1, b2, b3, x0a, x0b, x1a, x1b, w1a, w1b);
    }

    s_red[kw][g][2 * t] = a0;
    s_red[kw][g][2 * t + 1] = a1;
    s_red[kw][g][8 + 2 * t] = b0;
    s_red[kw][g][8 + 2 * t + 1] = b1;
    if constexpr (kMTile == 16) {
        s_red[kw][g + 8][2 * t] = a2;
        s_red[kw][g + 8][2 * t + 1] = a3;
        s_red[kw][g + 8][8 + 2 * t] = b2;
        s_red[kw][g + 8][8 + 2 * t + 1] = b3;
    }
    __syncthreads();

    const int total_out = m_rem * 16;
    if (threadIdx.x < total_out) {
        const int rm = threadIdx.x >> 4;
        const int rn = threadIdx.x & 15;
        float sum = s_red[0][rm][rn];
        #pragma unroll
        for (int k = 1; k < kWarpsK; ++k) {
            sum = __fadd_rn(sum, s_red[k][rm][rn]);
        }
        const __nv_bfloat16 b = __float2bfloat16_rn(sum);
        s_local[rm][rn] = *reinterpret_cast<const uint16_t*>(&b);
    }
    __syncthreads();

    // Wait for all cluster CTAs to enter before DSMEM scatter (1-sided PTX barrier, 0 MEMBAR/CCTL).
    cluster_wait_relaxed();

    // Scatter token rm's 16 BF16 logits (2x uint4) directly into CTA rm's s_my_logits
    // (distributed across ranks 0..m_rem-1: zero 16-to-1 DSMEM hotspot on CTA 0!).
    if (threadIdx.x < m_rem * 2) {
        const int rm = threadIdx.x >> 1;
        const int half = threadIdx.x & 1;
        uint4* dst_u4 = reinterpret_cast<uint4*>(cluster.map_shared_rank(s_my_logits, rm));
        dst_u4[rank * 2 + half] = reinterpret_cast<const uint4*>(s_local[rm])[half];
    }
    cluster_arrive_release();

    // Quantization step (kw == 1..kMaxQuantWarps, ALL 16 CTAs): Dynamic 128-element FP8 E4M3 quantization of x!
    // Executed IN FLIGHT between cluster_arrive_release() and cluster_wait_acquire() so
    // a1_q quantization overlaps 100% with the 16-CTA cluster barrier (touches zero SMEM).
    constexpr int kMaxQuantWarps = (kMTile == 16) ? 4 : 2;
    if (kw >= 1 && kw <= kMaxQuantWarps) {
        const int tok = (kw - 1) * 4 + (lane >> 3);  // 0..15
        if (tok < m_rem) {
            const int sub_lane = lane & 7;
            const int global_tok = m_base + tok;
            const int global_group = global_tok * MoeConfig::kHiddenBlocks + rank;
            const int v8_tid = global_group * 8 + sub_lane;

            const u32x8 xv = ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(x) + v8_tid);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);

            const __nv_bfloat162 m0 = __hmax2(__habs2(xp[0]), __habs2(xp[1]));
            const __nv_bfloat162 m1 = __hmax2(__habs2(xp[2]), __habs2(xp[3]));
            const __nv_bfloat162 m2 = __hmax2(__habs2(xp[4]), __habs2(xp[5]));
            const __nv_bfloat162 m3 = __hmax2(__habs2(xp[6]), __habs2(xp[7]));
            const float2 mf = __bfloat1622float2(__hmax2(__hmax2(m0, m1), __hmax2(m2, m3)));
            const uint32_t mask = 0xFFu << (lane & 24);
            float amax = fmaxf(mf.x, mf.y);
            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

            constexpr float kInvE4M3Max = 1.0f / MoeConfig::kE4M3Max;
            const float scale = __fmul_rn(fmaxf(amax, MoeConfig::kQuantFloorInput), kInvE4M3Max);
            const float inv_scale = fast_rcp_f32(scale);

            if (sub_lane == 0) {
                a1_scales[global_group] = scale;
            }

            auto pack4 = [&](int p0, int p1) -> uint32_t {
                const float2 a = __bfloat1622float2(xp[p0]);
                const float2 b = __bfloat1622float2(xp[p1]);
                return f32x4_to_e4m3fn_x4(
                    __fmul_rn(a.x, inv_scale), __fmul_rn(a.y, inv_scale),
                    __fmul_rn(b.x, inv_scale), __fmul_rn(b.y, inv_scale));
            };
            reinterpret_cast<uint4*>(a1_q)[v8_tid] =
                make_uint4(pack4(0, 1), pack4(2, 3), pack4(4, 5), pack4(6, 7));
        }
    }

    cluster_wait_acquire();
    // Early kernel launch trigger after barrier #2 overlaps downstream launch latency with Top-8 / dedup steps
    // (secondary m1_c4/dedup_c2/fused_bucket execute ACQBULK before reading top_ids/a1_q/entries).
    pdl_trigger_launch();

    // Top-8 softmax step (kw == 0, rank < m_rem): distributed Top-8 softmax + renorm.
    if (kw == 0 && rank < m_rem) {
        const uint4 raw = reinterpret_cast<const uint4*>(s_my_logits)[lane];
        const uint16_t* h16 = reinterpret_cast<const uint16_t*>(&raw);
        const int e_b = lane * 8;
        uint32_t keys[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t b = uint32_t(h16[j]);
            if (b == 0x8000u) b = 0u;  // normalize -0.0 to +0.0 for exact tie-break
            const uint32_t ord16 = (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
            keys[j] = (ord16 << 8) | uint32_t(255 - (e_b + j));
        }

        uint32_t my_chosen_key = 0u;
        uint32_t max_key = 0u;
        uint32_t eighth_key = 0u;
        uint32_t ninth_key = 0u;

        constexpr int n_pick = kWriteMargins ? (K + 1) : K;
        #pragma unroll
        for (int r = 0; r < n_pick; ++r) {
            const uint32_t m0 = max(keys[0], keys[1]);
            const uint32_t m1 = max(keys[2], keys[3]);
            const uint32_t m2 = max(keys[4], keys[5]);
            const uint32_t m3 = max(keys[6], keys[7]);
            const uint32_t best = warp_redux_max_u32(max(max(m0, m1), max(m2, m3)));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (keys[j] == best) keys[j] = 0u;
            }
            if (r == 0) max_key = best;
            if (r < K) {
                if (lane == r) my_chosen_key = best;
                if constexpr (kWriteMargins) {
                    if (r == K - 1) eighth_key = best;
                }
            } else {
                ninth_key = best;
            }
        }

        auto key_to_f32 = [](uint32_t key) -> float {
            const uint32_t ord16 = key >> 8;
            const uint32_t b = (ord16 & 0x8000u) ? (ord16 & 0x7FFFu) : (~ord16 & 0xFFFFu);
            return __uint_as_float(b << 16);
        };

        if (lane < K) {
            const float max_v = key_to_f32(max_key);
            const float my_v = key_to_f32(my_chosen_key);
            const float my_exp = expf(my_v - max_v);
            float sum = my_exp;
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 4));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 2));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 1));
            const float inv_sum = fast_rcp_f32(sum);
            const int32_t eid = 255 - int32_t(my_chosen_key & 0xFFu);
            const int row = m_base + rank;
            const size_t base = size_t(row) * K + lane;
            top_ids[base] = eid;
            top_weights[base] = __fmul_rn(my_exp, inv_sum);
            if constexpr (kEmitDedup) {
                int32_t* dst = cluster.map_shared_rank(s_all_top_ids, 0);
                dst[size_t(rank) * K + lane] = eid;
            }
            if constexpr (kWriteMargins) {
                if (lane == 0) {
                    margins[row] = key_to_f32(eighth_key) - key_to_f32(ninth_key);
                }
            }
        }
    }

    // Optional dedup step (kEmitDedup): CTA 0 builds MoeDedupEntry directly from DSMEM s_all_top_ids.
    if constexpr (kEmitDedup) {
        cluster_arrive_release();
        cluster_wait_acquire();
        if (rank == 0) {
            dedup_m2_16_block_impl<kDedupWarps, true>(
                s_all_top_ids, m_rem * K, num_tiles, dedup_entries);
        }
    }
}

// ============================================================================
// SM120 Zero-Cluster 2-Kernel early-launch Router + FP8 Quant + O(1) Dedup (M = 1..64)
// - First kernel (`moe_router_2k_gemm_quant_kernel`): Grid=(128, ceil(M/kMTile)), 256T
//   (32 N-tiles x Split-K=4 = 128 CTAs = 8x SM parallelism vs Cluster-16).
//   Prefetches 100% of router weights (1 LDG.256/thread) BEFORE `pdl_wait_primary()`,
//   quantizes x in parallel on CTAs 0..15 / 32..47, and eliminates Cluster-16 GPC
//   co-scheduling stalls with the shared expert on aux_stream.
// - Second kernel (`moe_router_2k_topk_dedup_kernel`): Grid=(ceil(M/kMTile)), 256T.
//   After waiting for the first kernel, trigger the dependent kernel. Each warp sums the
//   4 FP32 splits in order and selects Top-8 from BF16 scores in registers.
//   Optional dedup uses one shared-memory entry per expert.
// - Zero global atomics, zero ABI change (reuses ws.down_sorted as temp partial_f32),
//   strict BF16+FP32 accum (zero TF32/E8M0).
// ============================================================================
__device__ __forceinline__ void router_2k_quant_group_inline(
    const __nv_bfloat16* __restrict__ x,
    int m_base,
    int m_rem,
    int group_id,
    int tok_base,
    int lane,
    uint8_t* __restrict__ a1_q,
    float* __restrict__ a1_scales) {
    const int tok = tok_base + (lane >> 3);
    if (tok >= m_rem) return;
    const int sub_lane = lane & 7;
    const int global_tok = m_base + tok;
    const int global_group = global_tok * MoeConfig::kHiddenBlocks + group_id;
    const int v8_tid = global_group * 8 + sub_lane;

    const u32x8 xv = ld_global_cs_coh_v8(reinterpret_cast<const u32x8*>(x) + v8_tid);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162 m0 = __hmax2(__habs2(xp[0]), __habs2(xp[1]));
    const __nv_bfloat162 m1 = __hmax2(__habs2(xp[2]), __habs2(xp[3]));
    const __nv_bfloat162 m2 = __hmax2(__habs2(xp[4]), __habs2(xp[5]));
    const __nv_bfloat162 m3 = __hmax2(__habs2(xp[6]), __habs2(xp[7]));
    const float2 mf = __bfloat1622float2(__hmax2(__hmax2(m0, m1), __hmax2(m2, m3)));
    const uint32_t mask = 0xFFu << (lane & 24);
    float amax = fmaxf(mf.x, mf.y);
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));

    constexpr float kInvE4M3Max = 1.0f / MoeConfig::kE4M3Max;
    const float scale = __fmul_rn(fmaxf(amax, MoeConfig::kQuantFloorInput), kInvE4M3Max);
    const float inv_scale = fast_rcp_f32(scale);
    if (sub_lane == 0) {
        a1_scales[global_group] = scale;
    }
    auto pack4 = [&](int p0, int p1) -> uint32_t {
        const float2 a = __bfloat1622float2(xp[p0]);
        const float2 b = __bfloat1622float2(xp[p1]);
        return f32x4_to_e4m3fn_x4(
            __fmul_rn(a.x, inv_scale), __fmul_rn(a.y, inv_scale),
            __fmul_rn(b.x, inv_scale), __fmul_rn(b.y, inv_scale));
    };
    reinterpret_cast<uint4*>(a1_q)[v8_tid] =
        make_uint4(pack4(0, 1), pack4(2, 3), pack4(4, 5), pack4(6, 7));
}

template <int kMTile, bool kRetainL2, bool kPdlWait>
__global__ __launch_bounds__(256, 4)
void moe_router_2k_gemm_quant_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ router,
    int m,
    float* __restrict__ partial_f32,
    uint8_t* __restrict__ a1_q,
    float* __restrict__ a1_scales) {
    constexpr int kSplitK = 4;
    constexpr int kWarpsK = 8;
    constexpr int kVecK = MoeConfig::kHiddenSize / 8;  // 256 uint4/row
    constexpr int kVecPerSplit = kVecK / kSplitK;      // 64 uint4 -> 1 single LDG.256/thread!

    const int m_tile_idx = kRetainL2 ? int(blockIdx.y) : 0;
    const int m_base = m_tile_idx * kMTile;
    const int m_rem = kRetainL2 ? min(kMTile, m - m_base) : m;
    if (m_rem <= 0) {
        pdl_wait_primary();
        pdl_trigger_launch();
        return;
    }

    const int bid = blockIdx.x;        // 0..127
    const int n_tile = bid & 31;       // 0..31 -> 8 experts
    const int sk = bid >> 5;           // 0..3
    const int kw = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Prefetch 100% of this CTA's 8 KiB router weights BEFORE pdl_wait_primary()!
    const uint4* wb = reinterpret_cast<const uint4*>(router);
    const uint4* w0_row = wb + size_t(n_tile * 8 + g) * kVecK;
    const int kv = sk * kVecPerSplit + kw * 8 + t * 2;
    uint4 w0a, w0b;
    if constexpr (kRetainL2) {
        const u32x8 w0v = ld_global_nc_l1ef_v8(w0_row + kv);
        w0a = w0v.lo;
        w0b = w0v.hi;
    } else {
        ld_na_ef_v8(w0_row + kv, w0a, w0b);
    }

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    __shared__ float s_red[kWarpsK][kMTile][9];
    const uint4* xb = reinterpret_cast<const uint4*>(x) + size_t(m_base) * kVecK;
    const bool vm0 = (g < m_rem);
    const bool vm1 = (kMTile == 16) && (g + 8 < m_rem);
    uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
    if (vm0) ld_el_v8_pair(xb + size_t(g) * kVecK + kv, x0a, x0b);
    if constexpr (kMTile == 16) {
        if (vm1) ld_el_v8_pair(xb + size_t(g + 8) * kVecK + kv, x1a, x1b);
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    mma4_v8_bf16_f32(a0, a1, a2, a3, x0a, x0b, x1a, x1b, w0a, w0b);

    s_red[kw][g][2 * t] = a0;
    s_red[kw][g][2 * t + 1] = a1;
    if constexpr (kMTile == 16) {
        s_red[kw][g + 8][2 * t] = a2;
        s_red[kw][g + 8][2 * t + 1] = a3;
    }
    __syncthreads();
    // With independent X, overlap the GEMM with the preceding router's Top-8.
    // Its second kernel can still be reading partial_f32 after it triggers this grid.
    if constexpr (!kPdlWait) pdl_wait_primary();
    pdl_trigger_launch();

    if constexpr (kMTile == 8) {
        if (bid < 16 && (kw == 2 || kw == 3)) {
            router_2k_quant_group_inline(x, m_base, m_rem, bid, (kw - 2) * 4, lane, a1_q, a1_scales);
        }
    } else {
        if (bid >= 32 && bid < 48 && kw < 4) {
            router_2k_quant_group_inline(x, m_base, m_rem, bid - 32, kw * 4, lane, a1_q, a1_scales);
        }
    }

    float* tile_partial = partial_f32 + size_t(m_tile_idx) * (kSplitK * kMTile * 256);
    const int total_out = m_rem * 8;
    for (int idx = threadIdx.x; idx < total_out; idx += 256) {
        const int rm = idx >> 3;
        const int rn = idx & 7;
        float sum = s_red[0][rm][rn];
        #pragma unroll
        for (int k = 1; k < kWarpsK; ++k) {
            sum = __fadd_rn(sum, s_red[k][rm][rn]);
        }
        tile_partial[(sk * kMTile + rm) * 256 + n_tile * 8 + rn] = sum;
    }
}

// With kPacked32, one CTA covers both 16-row router tiles. The mask is indexed by the
// original row (0..31), and slot nibbles by rank among the mask's set bits.
// An expert with >16 assignments gets two entries split at the old boundary.
// Every entry is nonempty, so m*8 existing workspace records suffice.
template <int kMTile, bool kWriteMargins, bool kEmitDedup, bool kPacked32 = false>
__global__ __launch_bounds__((kPacked32 ? 512 : 256), 1)
void moe_router_2k_topk_dedup_kernel(
    const float* __restrict__ partial_f32,
    int m,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    float* __restrict__ margins,
    int32_t* __restrict__ num_tiles,
    MoeDedupEntry* __restrict__ dedup_entries) {
    constexpr int kSplitK = 4;
    constexpr int K = MoeConfig::kTopK;

    const int m_tile_idx = int(blockIdx.x);
    const int m_base = m_tile_idx * kMTile;
    static_assert(!kPacked32 || (kEmitDedup && kMTile == 16 && K == 8 &&
                                 MoeConfig::kNumExperts == 256 && MoeConfig::kVerifyRows == 32));
    const int m_rem = kPacked32 ? m : min(kMTile, m - m_base);
    if (m_rem <= 0) {
        pdl_wait_primary();
        pdl_trigger_launch();
        return;
    }

    __shared__ uint32_t s_tok_mask[kEmitDedup ? 256 : 1];
    constexpr int threads = kPacked32 ? 512 : 256;
    __shared__ uint32_t s_slots_lo[kEmitDedup ? threads : 1];
    __shared__ uint32_t s_slots_hi[(kEmitDedup && kMTile == 16) ? threads : 1];
    __shared__ int32_t s_warp_cnt[kEmitDedup ? threads / 32 : 1];
    __shared__ int32_t selected[kPacked32 ? 256 : 1];

    if constexpr (kEmitDedup) {
        if (!kPacked32 || threadIdx.x < 256) s_tok_mask[threadIdx.x] = 0u;
        s_slots_lo[threadIdx.x] = 0u;
        if constexpr (kMTile == 16) s_slots_hi[threadIdx.x] = 0u;
    }

    pdl_wait_primary();

    if constexpr (kEmitDedup) __syncthreads();
    pdl_trigger_launch();

    const int kw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int n_pick = kWriteMargins ? (K + 1) : K;

    for (int tok = kw; tok < m_rem; tok += threads / 32) {
        const int local_tok = kPacked32 ? tok & 15 : tok;
        const int tile = kPacked32 ? tok >> 4 : m_tile_idx;
        const float* tile_partial = partial_f32 + size_t(tile) * (kSplitK * kMTile * 256);
        // A warp owns all 256 scores for one token. Load independent
        // experts in coalesced stripes and retain the split reduction order.
        uint32_t keys[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int expert = lane + j * 32;
            float sum = tile_partial[local_tok * 256 + expert];
            #pragma unroll
            for (int s = 1; s < kSplitK; ++s) {
                sum = __fadd_rn(sum, tile_partial[(s * kMTile + local_tok) * 256 + expert]);
            }
            uint32_t b = __bfloat16_as_ushort(__float2bfloat16_rn(sum));
            if (b == 0x8000u) b = 0u;
            const uint32_t ord16 = (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
            keys[j] = (ord16 << 8) | uint32_t(255 - expert);
        }
        // Sort each lane once. The packed keys include the expert ID, so
        // only the winning lane advances its queue after a warp maximum.
        auto order_pair = [](uint32_t& hi, uint32_t& lo) {
            const uint32_t a = hi;
            hi = max(a, lo);
            lo = min(a, lo);
        };
        // Six layers of an eight-input sorting network (19 comparisons).
        order_pair(keys[0], keys[2]); order_pair(keys[1], keys[3]);
        order_pair(keys[4], keys[6]); order_pair(keys[5], keys[7]);

        order_pair(keys[0], keys[4]); order_pair(keys[1], keys[5]);
        order_pair(keys[2], keys[6]); order_pair(keys[3], keys[7]);

        order_pair(keys[0], keys[1]); order_pair(keys[2], keys[3]);
        order_pair(keys[4], keys[5]); order_pair(keys[6], keys[7]);

        order_pair(keys[2], keys[4]); order_pair(keys[3], keys[5]);
        order_pair(keys[1], keys[4]); order_pair(keys[3], keys[6]);
        order_pair(keys[1], keys[2]); order_pair(keys[3], keys[4]); order_pair(keys[5], keys[6]);
        uint32_t my_chosen_key = 0u, max_key = 0u, eighth_key = 0u, ninth_key = 0u;
        #pragma unroll
        for (int r = 0; r < n_pick; ++r) {
            const uint32_t best = warp_redux_max_u32(keys[0]);
            const bool won = keys[0] == best;
            #pragma unroll
            for (int j = 0; j < 7; ++j) {
                if (won) keys[j] = keys[j + 1];
            }
            if (won) keys[7] = 0u;
            if (r == 0) max_key = best;
            if (r < K) {
                if (lane == r) my_chosen_key = best;
                if constexpr (kWriteMargins) {
                    if (r == K - 1) eighth_key = best;
                }
            } else {
                ninth_key = best;
            }
        }
        auto key_to_f32 = [](uint32_t key) -> float {
            const uint32_t ord16 = key >> 8;
            const uint32_t b = (ord16 & 0x8000u) ? (ord16 & 0x7FFFu) : (~ord16 & 0xFFFFu);
            return __uint_as_float(b << 16);
        };
        if (lane < K) {
            const int32_t eid = 255 - int32_t(my_chosen_key & 0xFFu);
            if constexpr (kEmitDedup) {
                // Each winning lane owns one (token, slot) pair.
                atomicOr(&s_tok_mask[eid], 1u << tok);
                if constexpr (kPacked32) {
                    selected[tok * K + lane] = eid;
                } else if constexpr (kMTile == 16) {
                    if (tok >= 8) atomicOr(&s_slots_hi[eid], uint32_t(lane) << ((tok - 8) * 4));
                    else          atomicOr(&s_slots_lo[eid], uint32_t(lane) << (tok * 4));
                } else {
                    atomicOr(&s_slots_lo[eid], uint32_t(lane) << (tok * 4));
                }
            }
            const float max_v = key_to_f32(max_key);
            const float my_v = key_to_f32(my_chosen_key);
            const float my_exp = expf(my_v - max_v);
            float sum = my_exp;
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 4));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 2));
            sum = __fadd_rn(sum, __shfl_xor_sync(0xFFu, sum, 1));
            const float inv_sum = fast_rcp_f32(sum);
            const int row = m_base + tok;
            const size_t base = size_t(row) * K + lane;
            top_ids[base] = eid;
            top_weights[base] = __fmul_rn(my_exp, inv_sum);
            if constexpr (kWriteMargins) {
                if (lane == 0) {
                    margins[row] = key_to_f32(eighth_key) - key_to_f32(ninth_key);
                }
            }
        }
    }

    if constexpr (kPacked32) {
        const int tid = threadIdx.x;
        __syncthreads();
        // Only the split expert uses its odd-indexed scratch entry.
        if (tid < m * K) {
            const int e = selected[tid];
            const int t = tid >> 3;
            const uint32_t full = s_tok_mask[e];
            const bool high = __popc(full) > 16 && t >= 16;
            const int i = 2 * e + int(high);
            const uint32_t mask = high ? (full & 0xffff0000u) : full;
            const int rank = __popc(mask & ((1u << t) - 1u));
            const uint32_t bits = uint32_t(tid & 7) << ((rank & 7) * 4);
            if (rank < 8) atomicOr(&s_slots_lo[i], bits);
            else          atomicOr(&s_slots_hi[i], bits);
        }
        const int expert = tid >> 1;
        const uint32_t full = s_tok_mask[expert];
        const bool odd = (tid & 1) != 0;
        const uint32_t mask = __popc(full) > 16
            ? full & (odd ? 0xffff0000u : 0x0000ffffu) : (odd ? 0u : full);
        const uint32_t active = __ballot_sync(0xffffffffu, mask != 0u);
        if (lane == 0) s_warp_cnt[kw] = __popc(active);
        __syncthreads();
        const int prefix = __reduce_add_sync(0xffffffffu, lane < kw ? s_warp_cnt[lane] : 0);
        if (kw == 15 && lane == 0) num_tiles[0] = prefix + __popc(active);
        if (mask != 0u) {
            const int dest = prefix + __popc(active & ((1u << lane) - 1u));
            dedup_entries[dest] = MoeDedupEntry{
                uint32_t(expert) | (uint32_t(__popc(mask)) << 16),
                mask, s_slots_lo[tid], s_slots_hi[tid]};
        }
    } else if constexpr (kEmitDedup) {
        __syncthreads();
        const uint32_t tm = s_tok_mask[threadIdx.x];
        const bool active = (tm != 0u);
        const uint32_t amask = __ballot_sync(0xFFFFFFFFu, active);
        if (lane == 0) s_warp_cnt[kw] = __popc(amask);
        __syncthreads();
        // Each warp sums the counts of earlier warps. This preserves
        // ascending expert IDs without a second shared-memory exchange.
        const int prefix = __reduce_add_sync(0xFFFFFFFFu, lane < kw ? s_warp_cnt[lane] : 0);
        if (kw == 7 && lane == 0) num_tiles[m_tile_idx] = prefix + __popc(amask);
        if (active) {
            const int uidx = prefix + __popc(amask & ((1u << lane) - 1u));
            const uint32_t sh = (kMTile == 16) ? s_slots_hi[threadIdx.x] : 0u;
            dedup_entries[m_base * K + uidx] = MoeDedupEntry{
                (uint32_t(threadIdx.x) & 0xFFFFu) | (uint32_t(__popc(tm)) << 16),
                tm, s_slots_lo[threadIdx.x], sh};
        }
    }
}

inline bool env_moe_verify_merge32() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("Q4_MOE_VERIFY_MERGE32");
        return !v || v[0] != '0';
    }();
    return enabled;
}

inline bool env_moe_router_2k_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("Q4_MOE_ROUTER_2K");
        if (v != nullptr && v[0] == '0') return false;
        return true;  // Default to the two-kernel early-launch router without clusters.
    }();
    return enabled;
}

// Fused Shared Gate+Up GEMM + BF16 SiLU*Mul in 1 kernel for M = 1..16.
// Uses portable SM120 Thread Block Cluster-4 Split-K (256 CTAs across 188 SMs for M=1..16)
// with zero-shuffle BF16 Tensor Core MMA sharing L1-pinned ld_el_v8_pair X across both gate
// and up rows. #pragma unroll 1 keeps REG<=64 -> 4 CTAs/SM (2x occupancy for aux_stream co-residency!).
template <int kMTile, int kClusterSize, int kWarpsK>
__global__ __cluster_dims__(kClusterSize, 1, 1) __launch_bounds__(kWarpsK * 32, 4)
void moe_shared_gate_up_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shared_gate_up,
    int m,
    __nv_bfloat16* __restrict__ shared_act) {
    constexpr int kVecK = MoeConfig::kHiddenSize / 8;     // 256 uint4/row
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512

    __shared__ float s_g[kWarpsK][kMTile][9];  // +1 pad eliminates bank conflicts
    __shared__ float s_u[kWarpsK][kMTile][9];
    __shared__ float s_cg[kClusterSize][kMTile][8];
    __shared__ float s_cu[kClusterSize][kMTile][8];

    auto cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    cluster_arrive_relaxed();
    const int tile_idx = blockIdx.x / kClusterSize;  // 0..63
    const int c_base = tile_idx * 8;

    const int kw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const uint4* xb = reinterpret_cast<const uint4*>(x);
    const uint4* wb = reinterpret_cast<const uint4*>(shared_gate_up);
    const bool vm0 = (g < m);
    const bool vm1 = (kMTile == 16) && (g + 8 < m);
    const uint4* x0_row = vm0 ? (xb + size_t(g) * kVecK) : xb;
    const uint4* x1_row = vm1 ? (xb + size_t(g + 8) * kVecK) : xb;
    const uint4* wg_row = wb + size_t(c_base + g) * kVecK;
    const uint4* wu_row = wg_row + size_t(kInter) * kVecK;

    constexpr int kVecPerCta = kVecK / kClusterSize;
    constexpr int kVecStride = kWarpsK * 8;
    const int kv_begin = rank * kVecPerCta;
    const int kv_end = kv_begin + kVecPerCta;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    #pragma unroll 1
    for (int kv = kv_begin + kw * 8 + t * 2; kv < kv_end; kv += kVecStride) {
        uint4 ga, gb, ua, ub;
        ld_na_ef_v8(wg_row + kv, ga, gb);
        ld_na_ef_v8(wu_row + kv, ua, ub);
        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
        if (vm0) ld_el_v8_pair(x0_row + kv, x0a, x0b);
        if constexpr (kMTile == 16) {
            if (vm1) ld_el_v8_pair(x1_row + kv, x1a, x1b);
        }
        mma4_v8_bf16_f32(cg0, cg1, cg2, cg3, x0a, x0b, x1a, x1b, ga, gb);
        mma4_v8_bf16_f32(cu0, cu1, cu2, cu3, x0a, x0b, x1a, x1b, ua, ub);
    }

    s_g[kw][g][2 * t] = cg0;
    s_g[kw][g][2 * t + 1] = cg1;
    s_u[kw][g][2 * t] = cu0;
    s_u[kw][g][2 * t + 1] = cu1;
    if constexpr (kMTile == 16) {
        s_g[kw][g + 8][2 * t] = cg2;
        s_g[kw][g + 8][2 * t + 1] = cg3;
        s_u[kw][g + 8][2 * t] = cu2;
        s_u[kw][g + 8][2 * t + 1] = cu3;
    }
    __syncthreads();
    cluster_wait_relaxed();

    float* dst_cg = cluster.map_shared_rank(&s_cg[rank][0][0], 0);
    float* dst_cu = cluster.map_shared_rank(&s_cu[rank][0][0], 0);
    const int total = m * 8;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int rm = idx >> 3;
        const int rn = idx & 7;
        float tg = s_g[0][rm][rn];
        float tu = s_u[0][rm][rn];
        #pragma unroll
        for (int k = 1; k < kWarpsK; ++k) {
            tg = __fadd_rn(tg, s_g[k][rm][rn]);
            tu = __fadd_rn(tu, s_u[k][rm][rn]);
        }
        dst_cg[idx] = tg;
        dst_cu[idx] = tu;
    }
    cluster_arrive_release();
    cluster_wait_acquire();
    pdl_trigger_launch();

    if (rank == 0) {
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int rm = idx >> 3;
            const int rn = idx & 7;
            float tg = s_cg[0][rm][rn];
            float tu = s_cu[0][rm][rn];
            #pragma unroll
            for (int c = 1; c < kClusterSize; ++c) {
                tg = __fadd_rn(tg, s_cg[c][rm][rn]);
                tu = __fadd_rn(tu, s_cu[c][rm][rn]);
            }
            shared_act[size_t(rm) * kInter + c_base + rn] = silu_mul_bf16_from_f32(tg, tu);
        }
    }
}

// Fused Shared Gate+Up GEMM + BF16 SiLU*Mul for M = 17..64 (kMTile = 32, REG<=88, STACK:0).
// - M = 17..32: kClusterSize = 2, grid(128, 1) -> reads 4 MiB shared_gate_up ONCE via ld_na_ef_v8!
// - M = 33..64: kClusterSize = 1, grid(64, 2) -> zero cluster overhead, L2-retaining 4 MiB weights!
template <int kClusterSize>
__global__ __cluster_dims__(kClusterSize, 1, 1) __launch_bounds__(256, 2)
void moe_shared_gate_up_silu_mul_mt32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shared_gate_up,
    int m,
    __nv_bfloat16* __restrict__ shared_act) {
    constexpr int kWarpsK = 8;
    constexpr int kVecK = MoeConfig::kHiddenSize / 8;     // 256 uint4/row
    constexpr int kInter = MoeConfig::kIntermediateSize;  // 512

    __shared__ float s_g[kWarpsK][32][9];
    __shared__ float s_u[kWarpsK][32][9];
    __shared__ float s_cg[kClusterSize][32][8];
    __shared__ float s_cu[kClusterSize][32][8];

    auto cluster = cg::this_cluster();
    const int rank = (kClusterSize > 1) ? int(cluster.block_rank()) : 0;
    const int c_base = (blockIdx.x / kClusterSize) * 8;
    const int m_base = blockIdx.y * 32;
    const int m_rem = min(32, m - m_base);
    if (m_rem <= 0) {
        pdl_trigger_launch();
        return;
    }
    if constexpr (kClusterSize > 1) {
        cluster_arrive_relaxed();
    }

    const int kw = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const uint4* xb = reinterpret_cast<const uint4*>(x) + size_t(m_base) * kVecK;
    const uint4* wb = reinterpret_cast<const uint4*>(shared_gate_up);
    const uint4* wg_row = wb + size_t(c_base + g) * kVecK;
    const uint4* wu_row = wg_row + size_t(kInter) * kVecK;

    constexpr int kVecPerCta = kVecK / kClusterSize;
    const int kv_begin = rank * kVecPerCta;
    const int kv_end = kv_begin + kVecPerCta;

    float cg00 = 0.0f, cg01 = 0.0f, cg02 = 0.0f, cg03 = 0.0f;
    float cu00 = 0.0f, cu01 = 0.0f, cu02 = 0.0f, cu03 = 0.0f;
    float cg10 = 0.0f, cg11 = 0.0f, cg12 = 0.0f, cg13 = 0.0f;
    float cu10 = 0.0f, cu11 = 0.0f, cu12 = 0.0f, cu13 = 0.0f;

    #pragma unroll 1
    for (int kv = kv_begin + kw * 8 + t * 2; kv < kv_end; kv += kWarpsK * 8) {
        uint4 ga, gb, ua, ub;
        if constexpr (kClusterSize > 1) {
            ld_na_ef_v8(wg_row + kv, ga, gb);
            ld_na_ef_v8(wu_row + kv, ua, ub);
        } else {
            const u32x8 gv = ld_global_nc_l1ef_v8(wg_row + kv);
            const u32x8 uv = ld_global_nc_l1ef_v8(wu_row + kv);
            ga = gv.lo; gb = gv.hi;
            ua = uv.lo; ub = uv.hi;
        }
        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
        if (g < m_rem)     ld_el_v8_pair(xb + size_t(g) * kVecK + kv, x0a, x0b);
        if (g + 8 < m_rem) ld_el_v8_pair(xb + size_t(g + 8) * kVecK + kv, x1a, x1b);
        mma4_v8_bf16_f32(cg00, cg01, cg02, cg03, x0a, x0b, x1a, x1b, ga, gb);
        mma4_v8_bf16_f32(cu00, cu01, cu02, cu03, x0a, x0b, x1a, x1b, ua, ub);

        uint4 x2a{0, 0, 0, 0}, x2b{0, 0, 0, 0}, x3a{0, 0, 0, 0}, x3b{0, 0, 0, 0};
        if (g + 16 < m_rem) ld_el_v8_pair(xb + size_t(g + 16) * kVecK + kv, x2a, x2b);
        if (g + 24 < m_rem) ld_el_v8_pair(xb + size_t(g + 24) * kVecK + kv, x3a, x3b);
        mma4_v8_bf16_f32(cg10, cg11, cg12, cg13, x2a, x2b, x3a, x3b, ga, gb);
        mma4_v8_bf16_f32(cu10, cu11, cu12, cu13, x2a, x2b, x3a, x3b, ua, ub);
    }

    s_g[kw][g][2 * t] = cg00;      s_g[kw][g][2 * t + 1] = cg01;
    s_g[kw][g + 8][2 * t] = cg02;  s_g[kw][g + 8][2 * t + 1] = cg03;
    s_u[kw][g][2 * t] = cu00;      s_u[kw][g][2 * t + 1] = cu01;
    s_u[kw][g + 8][2 * t] = cu02;  s_u[kw][g + 8][2 * t + 1] = cu03;
    s_g[kw][g + 16][2 * t] = cg10; s_g[kw][g + 16][2 * t + 1] = cg11;
    s_g[kw][g + 24][2 * t] = cg12; s_g[kw][g + 24][2 * t + 1] = cg13;
    s_u[kw][g + 16][2 * t] = cu10; s_u[kw][g + 16][2 * t + 1] = cu11;
    s_u[kw][g + 24][2 * t] = cu12; s_u[kw][g + 24][2 * t + 1] = cu13;
    __syncthreads();

    const int total = m_rem * 8;
    if constexpr (kClusterSize == 1) {
        pdl_trigger_launch();
        if (threadIdx.x < total) {
            const int rm = threadIdx.x >> 3;
            const int rn = threadIdx.x & 7;
            float tg = s_g[0][rm][rn];
            float tu = s_u[0][rm][rn];
            #pragma unroll
            for (int k = 1; k < kWarpsK; ++k) {
                tg = __fadd_rn(tg, s_g[k][rm][rn]);
                tu = __fadd_rn(tu, s_u[k][rm][rn]);
            }
            shared_act[size_t(m_base + rm) * kInter + c_base + rn] = silu_mul_bf16_from_f32(tg, tu);
        }
    } else {
        cluster_wait_relaxed();
        float* dst_cg = cluster.map_shared_rank(&s_cg[rank][0][0], 0);
        float* dst_cu = cluster.map_shared_rank(&s_cu[rank][0][0], 0);
        if (threadIdx.x < total) {
            const int rm = threadIdx.x >> 3;
            const int rn = threadIdx.x & 7;
            float tg = s_g[0][rm][rn];
            float tu = s_u[0][rm][rn];
            #pragma unroll
            for (int k = 1; k < kWarpsK; ++k) {
                tg = __fadd_rn(tg, s_g[k][rm][rn]);
                tu = __fadd_rn(tu, s_u[k][rm][rn]);
            }
            dst_cg[threadIdx.x] = tg;
            dst_cu[threadIdx.x] = tu;
        }
        cluster_arrive_release();
        cluster_wait_acquire();
        pdl_trigger_launch();
        if (rank == 0 && threadIdx.x < total) {
            const int rm = threadIdx.x >> 3;
            const int rn = threadIdx.x & 7;
            float tg = s_cg[0][rm][rn];
            float tu = s_cu[0][rm][rn];
            #pragma unroll
            for (int c = 1; c < kClusterSize; ++c) {
                tg = __fadd_rn(tg, s_cg[c][rm][rn]);
                tu = __fadd_rn(tu, s_cu[c][rm][rn]);
            }
            shared_act[size_t(m_base + rm) * kInter + c_base + rn] = silu_mul_bf16_from_f32(tg, tu);
        }
    }
}

// Fused Shared Down [2048, 512] + Shared Gate [1, 2048] in 1 kernel for M = 1..64.
// Grid: (256 + M), Block: 256 (8 warps, 4 CTAs/SM):
// - CTAs 0..255: 8 output cols/CTA of shared_down via zero-shuffle BF16 Tensor Core MMA (kWarpsK=8,
//   1 K-step/warp -> prefetches shared_down ONCE via ld_na_ef_v8 BEFORE pdl_wait_primary(), overlapping
//   the 2 MiB HBM weight fetch with shared_gate_up's DSMEM reduction + SiLU epilogue!).
// - CTAs 256..256+M-1: shared_gate dot product (128 active threads, 1 x 256-bit load/thread; reads pre-finalized x).
template <int kMTile, bool kPdlWait = false>
__global__ __launch_bounds__(256, 4)
void moe_shared_down_and_gate_kernel(
    const __nv_bfloat16* __restrict__ shared_act,
    const __nv_bfloat16* __restrict__ shared_down,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shared_gate,
    int m,
    __nv_bfloat16* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ shared_gate_out) {
    constexpr int kDownBlocks = MoeConfig::kHiddenSize / 8;  // 256
    constexpr int kVecDown = MoeConfig::kIntermediateSize / 8;  // 64 uint4/row
    constexpr int kVecGate = MoeConfig::kHiddenSize / 8;        // 256 uint4/row
    constexpr int kWarpsK = 8;

    if (blockIdx.x >= kDownBlocks) {
        const int row = blockIdx.x - kDownBlocks;
        const int tid = threadIdx.x;
        __shared__ float s_w[4];
        if (tid < 128) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            uint4 xa, xb;
            ld_en_v8_pair(reinterpret_cast<const uint4*>(x) + size_t(row) * kVecGate + tid * 2, xa, xb);
            const u32x8 wv = ld_global_nc_v8(reinterpret_cast<const u32x8*>(shared_gate) + tid);
            float sum = 0.0f;
            sum = dot_u4_bf16_fp32(wv.lo, xa, sum);
            sum = dot_u4_bf16_fp32(wv.hi, xb, sum);
            sum = warp_reduce_sum(sum);
            if (lane == 0) {
                s_w[warp] = sum;
            }
        }
        __syncthreads();
        if constexpr (kPdlWait) {
            pdl_wait_primary();
        }
        pdl_trigger_launch();
        if (tid == 0) {
            const float tot = __fadd_rn(__fadd_rn(s_w[0], s_w[1]), __fadd_rn(s_w[2], s_w[3]));
            shared_gate_out[row] = __float2bfloat16_rn(tot);
        }
        return;
    }

    constexpr int kSmemRows = (kMTile <= 32) ? kMTile : 32;
    constexpr int kOuterPasses = (kMTile <= 32) ? 1 : 2;
    __shared__ float s_red[kWarpsK][kSmemRows][9];  // <= 9.2 KB -> 4 CTAs/SM!
    const int kw = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = blockIdx.x * 8;

    const uint4* ab = reinterpret_cast<const uint4*>(shared_act);
    const uint4* wb = reinterpret_cast<const uint4*>(shared_down);
    const uint4* w_row = wb + size_t(n_base + g) * kVecDown;

    // K = 512 = 64 uint4 = 8 warps * 8 uint4 -> prefetch weight ONCE BEFORE early-launch wait!
    const int kv = kw * 8 + t * 2;
    uint4 wa, wb0;
    ld_na_ef_v8(w_row + kv, wa, wb0);

    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    #pragma unroll
    for (int op = 0; op < kOuterPasses; ++op) {
        const int mb = op * 32;
        const int m_rem = min(kSmemRows, m - mb);
        if (m_rem <= 0) break;
        if constexpr (kOuterPasses > 1) {
            if (op > 0) __syncthreads();
        }
        const bool vm0 = (g < m_rem);
        const bool vm1 = (kSmemRows >= 16) && (g + 8 < m_rem);
        uint4 x0a{0, 0, 0, 0}, x0b{0, 0, 0, 0}, x1a{0, 0, 0, 0}, x1b{0, 0, 0, 0};
        if (vm0) ld_en_v8_pair(ab + size_t(mb + g) * kVecDown + kv, x0a, x0b);
        if constexpr (kSmemRows >= 16) {
            if (vm1) ld_en_v8_pair(ab + size_t(mb + g + 8) * kVecDown + kv, x1a, x1b);
        }
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb0);

        s_red[kw][g][2 * t] = c0;
        s_red[kw][g][2 * t + 1] = c1;
        if constexpr (kSmemRows >= 16) {
            s_red[kw][g + 8][2 * t] = c2;
            s_red[kw][g + 8][2 * t + 1] = c3;
        }
        if constexpr (kSmemRows == 32) {
            if (m_rem > 16) {
                uint4 x2a{0, 0, 0, 0}, x2b{0, 0, 0, 0}, x3a{0, 0, 0, 0}, x3b{0, 0, 0, 0};
                if (g + 16 < m_rem) ld_en_v8_pair(ab + size_t(mb + g + 16) * kVecDown + kv, x2a, x2b);
                if (g + 24 < m_rem) ld_en_v8_pair(ab + size_t(mb + g + 24) * kVecDown + kv, x3a, x3b);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma4_v8_bf16_f32(d0, d1, d2, d3, x2a, x2b, x3a, x3b, wa, wb0);
                s_red[kw][g + 16][2 * t] = d0;
                s_red[kw][g + 16][2 * t + 1] = d1;
                s_red[kw][g + 24][2 * t] = d2;
                s_red[kw][g + 24][2 * t + 1] = d3;
            }
        }
        __syncthreads();
        if (op + 1 == kOuterPasses || (m - (op + 1) * 32) <= 0) {
            pdl_trigger_launch();
        }

        const int total = m_rem * 8;
        if (threadIdx.x < total) {
            const int rm = threadIdx.x >> 3;
            const int rn = threadIdx.x & 7;
            float sum = s_red[0][rm][rn];
            #pragma unroll
            for (int k = 1; k < kWarpsK; ++k) {
                sum = __fadd_rn(sum, s_red[k][rm][rn]);
            }
            shared_out[size_t(mb + rm) * MoeConfig::kHiddenSize + n_base + rn] = __float2bfloat16_rn(sum);
        }
    }
}

bool ensure_router_cluster16_ready() {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, []() {
        const void* fns[] = {
            reinterpret_cast<const void*>(moe_router_topk_fused_kernel<8, false, false>),
            reinterpret_cast<const void*>(moe_router_topk_fused_kernel<8, false, true>),
            reinterpret_cast<const void*>(moe_router_topk_fused_kernel<8, true, false>),
            reinterpret_cast<const void*>(moe_router_topk_fused_kernel<8, true, true>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<8, false, false, false, 1>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<8, false, true, false, 1>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<8, false, false, true, 1>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<8, false, true, true, 1>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<8, false, false, true, 2>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<8, false, true, true, 2>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<16, false, false, false, 1>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<16, false, true, false, 1>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<16, false, false, true, 4>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<16, false, true, true, 4>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<16, true, false, false, 1>),
            reinterpret_cast<const void*>(moe_router_topk_and_quant_fused_kernel<16, true, true, false, 1>),
        };
        bool all_ok = true;
        for (const void* fn : fns) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
                all_ok = false;
            }
        }
        ok = all_ok;
        if (!ok) {
            cudaGetLastError();  // clear sticky error if non-portable cluster unsupported
        }
    });
    return ok;
}

inline void ensure_moe_prefill_smem_carveout() noexcept {
    static std::once_flag once;
    std::call_once(once, []() {
        // tile32 gate+up (37,248 B x 2 = 74,496 B > 64 KiB) and tile32 down (18,304 B x 4 = 73,216 B > 64 KiB)
        // need SM120's 100 KiB SMEM carveout to guarantee 2 / 4 CTAs/SM (32 warps/SM).
        // tile64 gate+up (1024T, 1 CTA/SM, ~39.4 KiB) keeps default carveout so remaining unified
        // L1/SMEM stays available as L1 cache for w13 sharing across m_half=0 and m_half=1.
        const void* const fns[] = {
            reinterpret_cast<const void*>(moe_grouped_gate_up_silu_quant_tile32_kernel),
            reinterpret_cast<const void*>(moe_grouped_down_tile32_kernel),
        };
        for (const void* fn : fns) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                cudaGetLastError();
            }
        }
    });
}

inline int env_moe_dedup_max_m() noexcept {
    static const int max_m = []() {
        const char* v = std::getenv("Q4_MOE_DEDUP_MAX_M");
        if (v != nullptr && v[0] != '\0') {
            const int parsed = std::atoi(v);
            if (parsed <= 1) return 1;
            if (parsed > MoeConfig::kDecodeThreshold) return MoeConfig::kDecodeThreshold;
            return parsed;
        }
        return 8;  // Default: 8 (SM120 winner; set Q4_MOE_DEDUP_MAX_M=16 for M=2..16 zero-permute dedup)
    }();
    return max_m;
}

inline bool env_moe_dedup_down_forced_off() noexcept {
    static const bool off = []() {
        const char* v = std::getenv("Q4_MOE_DEDUP_DOWN");
        return (v != nullptr && v[0] == '0');
    }();
    return off;
}

inline bool env_moe_dedup_c4_enabled() noexcept {
    static const bool enabled = []() {
        const char* v4 = std::getenv("Q4_MOE_DEDUP_C4");
        if (v4 != nullptr) return (v4[0] == '1');
        const char* v2 = std::getenv("Q4_MOE_DEDUP_C2");
        if (v2 != nullptr) return (v2[0] == '0');
        return false;  // Default to 512 threads and a two-block cluster.
    }();
    return enabled;
}

template <bool kArOrder, bool kWholeWarp>
inline void ensure_moe_dedup_c4_carveout() noexcept {
    static std::once_flag once;
    std::call_once(once, []() {
        // 256T Cluster-4 uses ~18.0 KiB SMEM x 4 CTAs/SM = 72 KiB > 64 KiB default carveout:
        // request SM120 MaxShared (100 KiB) so 4 CTAs/SM (752 CTAs/wave) is guaranteed!
        if (cudaFuncSetAttribute(
                reinterpret_cast<const void*>(moe_dedup_gate_up_silu_quant_c4_256t_kernel<true, kArOrder, kWholeWarp>),
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
            cudaGetLastError();
        }
    });
}

inline dim3 moe_unpermute_grid_v8(int m, int& block_threads) noexcept {
    // 128 u32x8 columns/token = slices x (128 / slices) threads (min 1 warp = 1024B coalesced).
    // Swapped grid dim3(m, slices) with slices=2 (64T, REG:58) maximizes L2 locality and
    // SM occupancy across M=128..8192; slices=4 (32T) keeps small M saturated.
    const int slices = (m <= 64) ? 4 : 2;
    block_threads = 128 / slices;
    return dim3(m, slices);
}

inline dim3 moe_unpermute_grid(int m, int& block_threads) noexcept {
    // 256 uint4 columns/token = slices x (256 / slices) threads (min 1 warp = 512B coalesced).
    // Multi-slice grid keeps all 188 SM120 SMs saturated across small, medium, and prefill M.
    const int slices = (m <= 64) ? 8 : ((m <= 256) ? 4 : 2);
    block_threads = 256 / slices;
    return dim3(slices, m);
}

inline void dispatch_moe_unpermute_reduce(const __nv_bfloat16* down_sorted,
                                          const int32_t* inverse_map,
                                          int m,
                                          __nv_bfloat16* routed_out,
                                          cudaStream_t stream,
                                          bool pdl_wait = false) {
    const bool aligned32 =
        ((reinterpret_cast<uintptr_t>(down_sorted) | reinterpret_cast<uintptr_t>(routed_out)) & 31u) == 0u;
    if (aligned32) {
        int threads = 128;
        const dim3 grid = moe_unpermute_grid_v8(m, threads);
        if (pdl_wait) {
            launch_pdl_kernel_ex(
                moe_unpermute_reduce_v8_kernel<true>,
                grid, dim3(threads), stream,
                down_sorted, inverse_map, routed_out);
        } else {
            moe_unpermute_reduce_v8_kernel<false><<<grid, threads, 0, stream>>>(
                down_sorted, inverse_map, routed_out);
            Q4_CHECK(cudaGetLastError());
        }
    } else {
        int threads = 256;
        const dim3 grid = moe_unpermute_grid(m, threads);
        moe_unpermute_reduce_kernel<<<grid, threads, 0, stream>>>(
            down_sorted, inverse_map, routed_out);
        Q4_CHECK(cudaGetLastError());
    }
}

template <bool kPdlWait>
inline void launch_moe_shared_down_and_gate_impl(const __nv_bfloat16* shared_act,
                                                 const __nv_bfloat16* shared_down,
                                                 const __nv_bfloat16* x,
                                                 const __nv_bfloat16* shared_gate,
                                                 int m,
                                                 __nv_bfloat16* shared_out,
                                                 __nv_bfloat16* shared_gate_out,
                                                 cudaStream_t stream) {
    const int grid = MoeConfig::kHiddenSize / 8 + m;
    auto run = [&]<int kMT>() {
        if constexpr (kPdlWait) {
            launch_pdl_kernel_ex(
                moe_shared_down_and_gate_kernel<kMT, true>,
                dim3(grid), dim3(256), stream,
                shared_act, shared_down, x, shared_gate, m, shared_out, shared_gate_out);
        } else {
            moe_shared_down_and_gate_kernel<kMT, false><<<grid, 256, 0, stream>>>(
                shared_act, shared_down, x, shared_gate, m, shared_out, shared_gate_out);
            Q4_CHECK(cudaGetLastError());
        }
    };
    if (m <= 8)       run.template operator()<8>();
    else if (m <= 16) run.template operator()<16>();
    else if (m <= 32) run.template operator()<32>();
    else              run.template operator()<64>();
}

void gemm_bf16_fp32_accum(cublasHandle_t blas, int m, int n, int k,
                          const __nv_bfloat16* x, const __nv_bfloat16* w,
                          __nv_bfloat16* y, cudaStream_t stream) {
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    Q4_CHECK(cublasSetStream(blas, stream));
    Q4_CHECK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                          &alpha,
                          w, CUDA_R_16BF, k,
                          x, CUDA_R_16BF, k,
                          &beta,
                          y, CUDA_R_16BF, n,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

}  // namespace

// ============================================================================
// Public Launcher API
// ============================================================================

void launch_moe_router_topk(const __nv_bfloat16* router_logits, int m,
                            int32_t* top_ids, float* top_weights, float* margins,
                            cudaStream_t stream) {
    if (m <= 0) return;
    constexpr int kWarpsPerBlock = 4;
    const int grid = (m + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (margins != nullptr) {
        moe_router_topk_kernel<true><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            router_logits, m, top_ids, top_weights, margins);
    } else {
        moe_router_topk_kernel<false><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            router_logits, m, top_ids, top_weights, nullptr);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_moe_quant_fp8_128(const __nv_bfloat16* x, int m, int k,
                              uint8_t* q, float* scales,
                              cudaStream_t stream) {
    if (m <= 0) return;
    const int total_groups = m * (k / MoeConfig::kBlockSize);
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(q);
    if ((ptr_bits & 31u) == 0u) {
        const int total_threads = total_groups * 8;
        const int grid = (total_threads + 127) / 128;
        moe_quant_fp8_128_v8_kernel<<<grid, 128, 0, stream>>>(x, total_groups, q, scales);
    } else if ((ptr_bits & 15u) == 0u) {
        const int total_threads = total_groups * 16;
        const int grid = (total_threads + 127) / 128;
        moe_quant_fp8_128_v4_kernel<<<grid, 128, 0, stream>>>(x, total_groups, q, scales);
    } else {
        constexpr int kWarpsPerBlock = 4;
        const int grid = (total_groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
        moe_quant_fp8_128_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(x, m, k, q, scales);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_moe_decode(const uint8_t* w13, const float* w13_scale_inv,
                       const uint8_t* w2, const float* w2_scale_inv,
                       const uint8_t* a1_q, const float* a1_scales,
                       const int32_t* top_ids, const float* top_weights,
                       int m,
                       uint8_t* a2_q, float* a2_scales,
                       __nv_bfloat16* routed_out,
                       cudaStream_t stream) {
    if (m <= 0) return;
    const int paths = m * MoeConfig::kTopK;
    if (m == 1) {
        launch_pdl_kernel_ex(
            moe_decode_gate_up_silu_quant_m1_c4_kernel<true>,
            dim3(MoeConfig::kInterBlocks * 4, paths), dim3(512), stream,
            w13, w13_scale_inv, a1_q, a1_scales, top_ids, a2_q, a2_scales);
        launch_pdl_kernel_ex(
            moe_decode_down_reduce_kernel<true>,
            dim3(MoeConfig::kHiddenSize / 16, 1), dim3(256), stream,
            w2, w2_scale_inv, a2_q, a2_scales, top_ids, top_weights, routed_out);
    } else {
        moe_decode_gate_up_silu_quant_kernel<<<dim3(MoeConfig::kInterBlocks, paths), 512, 0, stream>>>(
            w13, w13_scale_inv, a1_q, a1_scales, top_ids, a2_q, a2_scales);
        Q4_CHECK(cudaGetLastError());
        launch_pdl_kernel_ex(
            moe_decode_down_reduce_kernel<false>,
            dim3(m, MoeConfig::kHiddenSize / 16), dim3(256), stream,
            w2, w2_scale_inv, a2_q, a2_scales, top_ids, top_weights, routed_out);
    }
}

void launch_moe_quant_fp8_128_and_dedup(const __nv_bfloat16* x, int m,
                                        const int32_t* top_ids,
                                        MoeWorkspace& ws,
                                        cudaStream_t stream) {
    if (m <= 0) return;
    if (m > MoeConfig::kDecodeThreshold || m > ws.layout.max_m) {
        throw std::invalid_argument("launch_moe_quant_fp8_128_and_dedup: m out of bounds");
    }
    const int total_assign = m * MoeConfig::kTopK;
    auto* dedup_entries = reinterpret_cast<MoeDedupEntry*>(ws.expert_counts);
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(ws.a1_q);
    if ((ptr_bits & 31u) == 0u) {
        const int total_groups = m * MoeConfig::kHiddenBlocks;
        const int quant_blocks = (total_groups * 8 + 127) / 128;
        if (total_assign <= 32) {
            moe_quant_fp8_128_and_dedup_v8_kernel<1><<<quant_blocks + 1, 128, 0, stream>>>(
                x, total_groups, ws.a1_q, ws.a1_scales,
                top_ids, total_assign, ws.num_tiles, dedup_entries);
        } else if (total_assign <= 64) {
            moe_quant_fp8_128_and_dedup_v8_kernel<2><<<quant_blocks + 1, 128, 0, stream>>>(
                x, total_groups, ws.a1_q, ws.a1_scales,
                top_ids, total_assign, ws.num_tiles, dedup_entries);
        } else {
            moe_quant_fp8_128_and_dedup_v8_kernel<4><<<quant_blocks + 1, 128, 0, stream>>>(
                x, total_groups, ws.a1_q, ws.a1_scales,
                top_ids, total_assign, ws.num_tiles, dedup_entries);
        }
        Q4_CHECK(cudaGetLastError());
    } else {
        launch_moe_quant_fp8_128(x, m, MoeConfig::kHiddenSize, ws.a1_q, ws.a1_scales, stream);
        if (total_assign <= 32) {
            moe_dedup_m2_16_kernel<1><<<1, 32, 0, stream>>>(
                top_ids, total_assign, ws.num_tiles, dedup_entries);
        } else if (total_assign <= 64) {
            moe_dedup_m2_16_kernel<2><<<1, 64, 0, stream>>>(
                top_ids, total_assign, ws.num_tiles, dedup_entries);
        } else {
            moe_dedup_m2_16_kernel<4><<<1, 128, 0, stream>>>(
                top_ids, total_assign, ws.num_tiles, dedup_entries);
        }
        Q4_CHECK(cudaGetLastError());
    }
}

void launch_moe_decode_dedup(const uint8_t* w13, const float* w13_scale_inv,
                             const uint8_t* w2, const float* w2_scale_inv,
                             const uint8_t* a1_q, const float* a1_scales,
                             const int32_t* top_ids, const float* top_weights,
                             int m,
                             MoeWorkspace& ws,
                             __nv_bfloat16* routed_out,
                             cudaStream_t stream,
                             bool pre_deduped,
                             int down_mode,
                             bool ar_order,
                             MoeDedupLayout layout) {
    if (m <= 0) return;
    const bool packed32 = layout == MoeDedupLayout::Merged;
    if (packed32 && (!pre_deduped || m <= MoeConfig::kDecodeThreshold ||
                     !ws.num_tiles || !ws.router_scores)) {
        throw std::invalid_argument("launch_moe_decode_dedup: expected a merged router table for M=17..32");
    }
    if (m == 1) {
        launch_moe_decode(w13, w13_scale_inv, w2, w2_scale_inv,
                          a1_q, a1_scales, top_ids, top_weights, 1,
                          ws.a2_q, ws.a2_scales, routed_out, stream);
        return;
    }
    if (m > MoeConfig::kVerifyRows) {
        throw std::invalid_argument("launch_moe_decode_dedup: m must be in [1, 32]");
    }
    if (m > ws.layout.max_m) {
        throw std::invalid_argument("launch_moe_decode_dedup: m exceeds workspace max_m");
    }

    const int total = m * MoeConfig::kTopK;
    const bool two_tiles = m > MoeConfig::kDecodeThreshold;
    auto* dedup_entries = two_tiles ? reinterpret_cast<MoeDedupEntry*>(ws.router_scores)
                                    : reinterpret_cast<MoeDedupEntry*>(ws.expert_counts);

    if (!pre_deduped) {
        if (two_tiles) {
            constexpr int stride = MoeConfig::kDecodeThreshold * MoeConfig::kTopK;
            moe_dedup_m2_16_kernel<4><<<1, 128, 0, stream>>>(
                top_ids, stride, ws.num_tiles, dedup_entries);
            Q4_CHECK(cudaGetLastError());
            moe_dedup_m2_16_kernel<4><<<1, 128, 0, stream>>>(
                top_ids + stride, total - stride, ws.num_tiles + 1, dedup_entries + stride);
        } else if (total <= 32) {
            moe_dedup_m2_16_kernel<1><<<1, 32, 0, stream>>>(
                top_ids, total, ws.num_tiles, dedup_entries);
        } else if (total <= 64) {
            moe_dedup_m2_16_kernel<2><<<1, 64, 0, stream>>>(
                top_ids, total, ws.num_tiles, dedup_entries);
        } else {
            moe_dedup_m2_16_kernel<4><<<1, 128, 0, stream>>>(
                top_ids, total, ws.num_tiles, dedup_entries);
        }
        Q4_CHECK(cudaGetLastError());
    }

    // Default: SM120 512T Cluster-2 (Split-K=2, 1-sided PTX DSMEM push, 2 CTAs/SM without MaxShared,
    // supports M = 2..16). Q4_MOE_DEDUP_C4=1 (or C2=0) selects 256T Cluster-4 for M <= 8 A/B testing.
    auto launch_c4 = [&]<bool kArOrder, bool kWholeWarp = false>() {
        ensure_moe_dedup_c4_carveout<kArOrder, kWholeWarp>();
        launch_pdl_kernel_ex(
            moe_dedup_gate_up_silu_quant_c4_256t_kernel<true, kArOrder, kWholeWarp>,
            dim3(MoeConfig::kInterBlocks * 4, total), dim3(256), stream,
            w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, dedup_entries,
            ws.a2_q, ws.a2_scales);
    };
    if (ar_order && m <= 8) {
        // Full-warp 128-channel reduction for the common verification sizes.
        if (m == 4 || m == 8) launch_c4.template operator()<true, true>();
        else launch_c4.template operator()<true>();
    } else if (m > 8 || !env_moe_dedup_c4_enabled()) {
        auto launch_c2 = [&]<bool kEarlyTrigger, bool kTwoTiles = false, bool kPacked32 = false>() {
            launch_pdl_kernel_ex(
                moe_dedup_gate_up_silu_quant_c2_kernel<true, kEarlyTrigger, kTwoTiles, kPacked32>,
                dim3(MoeConfig::kInterBlocks * 2, total), dim3(512), stream,
                w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, dedup_entries,
                ws.a2_q, ws.a2_scales);
        };
        if (packed32) launch_c2.template operator()<true, false, true>();
        else if (two_tiles) launch_c2.template operator()<false, true>();
        else if (m == 8) launch_c2.template operator()<true>();
        else launch_c2.template operator()<false>();
    } else {
        launch_c4.template operator()<false>();
    }

    // Default M=2..16: lossless full-FP32 moe_dedup_down + deterministic FP32->BF16 reduce_v8
    // (0-ULP bit-exact to decode_down_reduce). Verify workspace down_sorted has FP32 capacity
    // (moe_workspace_plan reserves this space, but BF16-only down_sorted may be smaller).
    const bool has_fp32_down_buf =
        (ws.layout.shared_up_off >= ws.layout.down_sorted_off) &&
        ((ws.layout.shared_up_off - ws.layout.down_sorted_off) >=
         size_t(m) * MoeConfig::kTopK * MoeConfig::kHiddenSize * sizeof(float));
    const bool use_dedup_down =
        has_fp32_down_buf &&
        ((down_mode > 0) || (down_mode == 0 && !env_moe_dedup_down_forced_off()));
    if (use_dedup_down) {
        auto* down_f32 = reinterpret_cast<float*>(ws.down_sorted);
        auto launch_down = [&]<bool kTwoTiles, bool kPacked32 = false>() {
            launch_pdl_kernel_ex(
                moe_dedup_down_kernel<kTwoTiles, kPacked32>,
                dim3(MoeConfig::kHiddenBlocks, total), dim3(256), stream,
                w2, w2_scale_inv, ws.a2_q, ws.a2_scales, top_weights, ws.num_tiles, dedup_entries,
                down_f32);
        };
        if (packed32) launch_down.template operator()<false, true>();
        else if (two_tiles) launch_down.template operator()<true>();
        else           launch_down.template operator()<false>();

        const bool aligned16 = (reinterpret_cast<uintptr_t>(routed_out) & 15u) == 0u;
        // Use one warp per CTA for
        // four-row verification groups (M = 20, 24, 28, 32).
        if (aligned16 && packed32 && m % 4 == 0) {
            launch_pdl_kernel_ex(
                moe_dedup_reduce_v8_kernel<true, 32>,
                dim3(m, 8), dim3(32), stream, down_f32, routed_out);
        } else if (aligned16) {
            launch_pdl_kernel_ex(
                moe_dedup_reduce_v8_kernel<true>,
                dim3(m, 4), dim3(64), stream,
                down_f32, routed_out);
        } else {
            moe_dedup_reduce_v4_kernel<<<dim3(m, 4), 64, 0, stream>>>(down_f32, routed_out);
            Q4_CHECK(cudaGetLastError());
        }
    } else if (m >= 6) {
        launch_pdl_kernel_ex(
            moe_decode_down_reduce_32col_kernel,
            dim3(m, MoeConfig::kHiddenSize / 32), dim3(256), stream,
            w2, w2_scale_inv, ws.a2_q, ws.a2_scales, top_ids, top_weights, routed_out);
    } else {
        launch_pdl_kernel_ex(
            moe_decode_down_reduce_kernel<false>,
            dim3(m, MoeConfig::kHiddenSize / 16), dim3(256), stream,
            w2, w2_scale_inv, ws.a2_q, ws.a2_scales, top_ids, top_weights, routed_out);
    }
}

void launch_moe_prefill(const uint8_t* w13, const float* w13_scale_inv,
                        const uint8_t* w2, const float* w2_scale_inv,
                        const uint8_t* a1_q, const float* a1_scales,
                        const int32_t* top_ids, const float* top_weights,
                        int m,
                        MoeWorkspace& ws,
                        __nv_bfloat16* routed_out,
                        cudaStream_t stream,
                        int forced_tile_m) {
    if (m <= 0) return;
    const int total = m * MoeConfig::kTopK;
    int tile_m = forced_tile_m;
    if (tile_m == 0) {
        tile_m = (m >= MoeConfig::kPrefillTile64Threshold)
                     ? MoeConfig::kPrefillTile64
                     : (m >= MoeConfig::kPrefillTile32Threshold)
                           ? MoeConfig::kPrefillTileM
                           : (m <= MoeConfig::kSmallMTile8Threshold)
                                 ? MoeConfig::kSmallMTile8
                                 : MoeConfig::kDefaultTileM;
    } else if (tile_m != MoeConfig::kSmallMTile8 &&
               tile_m != MoeConfig::kDefaultTileM &&
               tile_m != MoeConfig::kPrefillTileM &&
               tile_m != MoeConfig::kPrefillTile64) {
        throw std::invalid_argument("launch_moe_prefill: forced_tile_m must be 0, 8, 16, 32, or 64");
    }
    const int max_tiles = moe_max_tiles(m, tile_m);
    if (max_tiles > ws.layout.max_tiles) {
        throw std::invalid_argument("launch_moe_prefill: workspace tile capacity exceeded");
    }

    const bool used_fused_bucket = (total <= 2 * MoeConfig::kNumExperts);
    if (used_fused_bucket) {
        const int tile_shift = (tile_m == MoeConfig::kPrefillTile64)
                                   ? 6
                                   : (tile_m == MoeConfig::kPrefillTileM)
                                         ? 5
                                         : (tile_m == MoeConfig::kDefaultTileM ? 4 : 3);
        if (env_moe_bucket_512t_enabled()) {
            launch_moe_fused_bucket_permute_512t(
                top_ids, top_weights, total, tile_shift,
                ws.num_tiles, ws.tiles, ws.sorted_tok_ids, ws.sorted_weights, ws.inverse_map,
                stream, /*pdl_wait=*/true);
        } else {
            launch_pdl_kernel_ex(
                moe_fused_bucket_permute_kernel<true>,
                dim3(1), dim3(MoeConfig::kNumExperts), stream,
                top_ids, top_weights, total, tile_shift,
                ws.num_tiles, ws.tiles, ws.sorted_tok_ids, ws.sorted_weights, ws.inverse_map);
        }
    } else {
        const int count_blocks = (m <= 1536) ? 1 : std::min(16, (m + 255) / 256);
        if (count_blocks > 1) {
            Q4_CHECK(cudaMemsetAsync(ws.expert_counts, 0,
                                     size_t(MoeConfig::kNumExperts) * sizeof(int32_t), stream));
        }
        const uintptr_t ids_bits = reinterpret_cast<uintptr_t>(top_ids);
        if ((ids_bits & 31u) == 0u && (total & 7) == 0) {
            moe_count_experts_v8_kernel<<<count_blocks, 256, 0, stream>>>(
                top_ids, m, ws.expert_counts);
        } else if ((ids_bits & 15u) == 0u && (total & 3) == 0) {
            moe_count_experts_v4_kernel<<<count_blocks, 256, 0, stream>>>(
                top_ids, total >> 2, ws.expert_counts);
        } else {
            moe_count_experts_kernel<<<count_blocks, 256, 0, stream>>>(
                top_ids, total, ws.expert_counts);
        }
        Q4_CHECK(cudaGetLastError());

        moe_bucket_prefix_sum_kernel<<<1, MoeConfig::kNumExperts, 0, stream>>>(
            ws.expert_counts, tile_m,
            ws.expert_offsets, ws.expert_cursors, ws.num_tiles, ws.tiles);
        Q4_CHECK(cudaGetLastError());

        const int assign_blocks = (total + 255) / 256;
        const uintptr_t perm_bits = reinterpret_cast<uintptr_t>(top_ids) |
                                    reinterpret_cast<uintptr_t>(top_weights) |
                                    reinterpret_cast<uintptr_t>(ws.inverse_map);
        if ((perm_bits & 31u) == 0u && (total & 7) == 0) {
            moe_permute_tokens_v8_kernel<<<assign_blocks, 256, 0, stream>>>(
                top_ids, top_weights, ws.expert_offsets, total,
                ws.expert_cursors, ws.sorted_tok_ids, ws.sorted_weights, ws.inverse_map);
        } else if ((perm_bits & 15u) == 0u && (total & 3) == 0) {
            moe_permute_tokens_v4_kernel<<<assign_blocks, 256, 0, stream>>>(
                top_ids, top_weights, ws.expert_offsets, total,
                ws.expert_cursors, ws.sorted_tok_ids, ws.sorted_weights, ws.inverse_map);
        } else {
            moe_permute_tokens_kernel<<<assign_blocks, 256, 0, stream>>>(
                top_ids, top_weights, ws.expert_offsets, total,
                ws.expert_cursors, ws.sorted_tok_ids, ws.sorted_weights, ws.inverse_map);
        }
        Q4_CHECK(cudaGetLastError());
    }

    if (tile_m == MoeConfig::kPrefillTile64) {
        moe_grouped_gate_up_silu_quant_tile64_kernel<<<dim3(max_tiles, MoeConfig::kInterBlocks), 512, 0, stream>>>(
            w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
            ws.a2_q, ws.a2_scales);
        Q4_CHECK(cudaGetLastError());

        launch_pdl_kernel_ex(
            moe_grouped_down_tile64_kernel,
            dim3(max_tiles, MoeConfig::kHiddenBlocks), dim3(256), stream,
            w2, w2_scale_inv, ws.a2_q, ws.a2_scales, ws.num_tiles, ws.tiles, ws.sorted_weights,
            ws.down_sorted);
    } else if (tile_m == MoeConfig::kPrefillTileM) {
        ensure_moe_prefill_smem_carveout();
        moe_grouped_gate_up_silu_quant_tile32_kernel<<<dim3(max_tiles, MoeConfig::kInterBlocks), 512, 0, stream>>>(
            w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
            ws.a2_q, ws.a2_scales);
        Q4_CHECK(cudaGetLastError());

        launch_pdl_kernel_ex(
            moe_grouped_down_tile32_kernel,
            dim3(max_tiles, MoeConfig::kHiddenBlocks), dim3(256), stream,
            w2, w2_scale_inv, ws.a2_q, ws.a2_scales, ws.num_tiles, ws.tiles, ws.sorted_weights,
            ws.down_sorted);
    } else if (tile_m == MoeConfig::kSmallMTile8) {
        if (used_fused_bucket) {
            launch_pdl_kernel_ex(
                moe_grouped_gate_up_silu_quant_tile8_kernel<true>,
                dim3(MoeConfig::kInterBlocks, max_tiles), dim3(1024), stream,
                w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                ws.a2_q, ws.a2_scales);
        } else {
            moe_grouped_gate_up_silu_quant_tile8_kernel<false><<<dim3(MoeConfig::kInterBlocks, max_tiles), 1024, 0, stream>>>(
                w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                ws.a2_q, ws.a2_scales);
            Q4_CHECK(cudaGetLastError());
        }

        launch_pdl_kernel_ex(
            moe_grouped_down_tile8_kernel,
            dim3(MoeConfig::kHiddenBlocks, max_tiles), dim3(256), stream,
            w2, w2_scale_inv, ws.a2_q, ws.a2_scales, ws.num_tiles, ws.tiles, ws.sorted_weights,
            ws.down_sorted);
    } else {
        if (!launch_moe_tile16_opt(
                w13, w13_scale_inv, w2, w2_scale_inv, a1_q, a1_scales,
                max_tiles, ws, stream, /*pdl_wait_gate_up=*/used_fused_bucket)) {
            if (used_fused_bucket && m >= 17 && m <= 32) {
                // Overlap the last two K groups with the down projection's W2 prefetch.
                launch_pdl_kernel_ex(
                    moe_grouped_gate_up_silu_quant_kernel<true, true>,
                    dim3(MoeConfig::kInterBlocks, max_tiles), dim3(1024), stream,
                    w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                    ws.a2_q, ws.a2_scales);
            } else if (used_fused_bucket) {
                launch_pdl_kernel_ex(
                    moe_grouped_gate_up_silu_quant_kernel<true>,
                    dim3(MoeConfig::kInterBlocks, max_tiles), dim3(1024), stream,
                    w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                    ws.a2_q, ws.a2_scales);
            } else {
                moe_grouped_gate_up_silu_quant_kernel<false><<<dim3(MoeConfig::kInterBlocks, max_tiles), 1024, 0, stream>>>(
                    w13, w13_scale_inv, a1_q, a1_scales, ws.num_tiles, ws.tiles, ws.sorted_tok_ids,
                    ws.a2_q, ws.a2_scales);
                Q4_CHECK(cudaGetLastError());
            }

            launch_pdl_kernel_ex(
                moe_grouped_down_kernel,
                dim3(MoeConfig::kHiddenBlocks, max_tiles), dim3(256), stream,
                w2, w2_scale_inv, ws.a2_q, ws.a2_scales, ws.num_tiles, ws.tiles, ws.sorted_weights,
                ws.down_sorted);
        }
    }

    dispatch_moe_unpermute_reduce(ws.down_sorted, ws.inverse_map, m, routed_out, stream, /*pdl_wait=*/true);
}

void launch_moe_silu_and_mul_bf16(const __nv_bfloat16* gate_up, int m, int inter_size,
                                  __nv_bfloat16* out, cudaStream_t stream) {
    const int total = m * inter_size;
    if (total <= 0) return;
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(gate_up) | reinterpret_cast<uintptr_t>(out);
    if ((ptr_bits & 31u) == 0u && (inter_size & 15) == 0) {
        const int inter_v8 = inter_size >> 4;
        const int total_v8 = m * inter_v8;
        const int threads = (m <= 1024) ? 64 : 128;
        const int blocks = (total_v8 + threads - 1) / threads;
        moe_silu_and_mul_bf16_v8_kernel<<<blocks, threads, 0, stream>>>(
            gate_up, m, inter_v8, out);
    } else if ((ptr_bits & 15u) == 0u && (inter_size & 7) == 0) {
        const int inter_v4 = inter_size >> 3;
        const int total_v4 = m * inter_v4;
        const int blocks = (total_v4 + 127) / 128;
        moe_silu_and_mul_bf16_v4_kernel<<<blocks, 128, 0, stream>>>(
            gate_up, m, inter_v4, out);
    } else {
        const int blocks = (total + 255) / 256;
        moe_silu_and_mul_bf16_kernel<<<blocks, 256, 0, stream>>>(gate_up, m, inter_size, out);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_moe_unpermute_reduce(const __nv_bfloat16* down_sorted,
                                 const int32_t* inverse_map,
                                 int m,
                                 __nv_bfloat16* routed_out,
                                 cudaStream_t stream) {
    if (m <= 0) return;
    dispatch_moe_unpermute_reduce(down_sorted, inverse_map, m, routed_out, stream);
}

void launch_moe_shared_gate(const __nv_bfloat16* x,
                            const __nv_bfloat16* w,
                            int m,
                            __nv_bfloat16* out,
                            cudaStream_t stream) {
    if (m <= 0) return;
    const bool aligned32 =
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 31u) == 0u;
    if (aligned32) {
        moe_shared_gate_v8_kernel<<<m, 128, 0, stream>>>(x, w, out);
    } else {
        constexpr int kWarpsPerBlock = 8;
        const int blocks = (m + kWarpsPerBlock - 1) / kWarpsPerBlock;
        moe_shared_gate_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(x, w, m, out);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_moe_router_topk_fused(const __nv_bfloat16* x,
                                  const __nv_bfloat16* router,
                                  int m,
                                  int32_t* top_ids,
                                  float* top_weights,
                                  float* margins,
                                  cudaStream_t stream) {
    if (m <= 0) return;
    if (m > 64) {
        throw std::invalid_argument("launch_moe_router_topk_fused: m must be in [1, 64]");
    }
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(router)) & 31u) != 0u) {
        throw std::invalid_argument("launch_moe_router_topk_fused: x and router must be 32B-aligned");
    }
    if (!ensure_router_cluster16_ready()) {
        throw std::runtime_error("launch_moe_router_topk_fused: SM120 cluster-16 unavailable");
    }
    if (m <= 8) {
        if (margins != nullptr) {
            moe_router_topk_fused_kernel<8, false, true><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, margins);
        } else {
            moe_router_topk_fused_kernel<8, false, false><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, nullptr);
        }
    } else {
        const int m_clusters = (m + 7) / 8;
        if (margins != nullptr) {
            moe_router_topk_fused_kernel<8, true, true><<<dim3(16, m_clusters), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, margins);
        } else {
            moe_router_topk_fused_kernel<8, true, false><<<dim3(16, m_clusters), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, nullptr);
        }
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_moe_router_topk_and_quant_fused(const __nv_bfloat16* x,
                                            const __nv_bfloat16* router,
                                            int m,
                                            int32_t* top_ids,
                                            float* top_weights,
                                            float* margins,
                                            uint8_t* a1_q,
                                            float* a1_scales,
                                            cudaStream_t stream,
                                            int32_t* num_tiles,
                                            MoeDedupEntry* dedup_entries) {
    if (m <= 0) return;
    if (m > 64) {
        throw std::invalid_argument("launch_moe_router_topk_and_quant_fused: m must be in [1, 64]");
    }
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(x) |
                               reinterpret_cast<uintptr_t>(router) |
                               reinterpret_cast<uintptr_t>(a1_q);
    if ((ptr_bits & 31u) != 0u) {
        throw std::invalid_argument("launch_moe_router_topk_and_quant_fused: x, router, and a1_q must be 32B-aligned");
    }
    if ((num_tiles == nullptr) != (dedup_entries == nullptr)) {
        throw std::invalid_argument("launch_moe_router_topk_and_quant_fused: num_tiles and dedup_entries must both be null or non-null");
    }
    const bool emit_dedup = (num_tiles != nullptr);
    if (emit_dedup && m > MoeConfig::kDecodeThreshold) {
        throw std::invalid_argument("launch_moe_router_topk_and_quant_fused: dedup emission requires m in [1, 16]");
    }
    if (!ensure_router_cluster16_ready()) {
        throw std::runtime_error("launch_moe_router_topk_and_quant_fused: SM120 cluster-16 unavailable");
    }
    const bool write_margins = (margins != nullptr);
    if (m > MoeConfig::kDecodeThreshold) {
        const int m_clusters = (m + 15) / 16;
        if (write_margins) {
            moe_router_topk_and_quant_fused_kernel<16, true, true, false, 1><<<dim3(16, m_clusters), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, margins, a1_q, a1_scales, nullptr, nullptr);
        } else {
            moe_router_topk_and_quant_fused_kernel<16, true, false, false, 1><<<dim3(16, m_clusters), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, nullptr, a1_q, a1_scales, nullptr, nullptr);
        }
    } else if (m > 8) {
        if (!emit_dedup) {
            if (write_margins) {
                moe_router_topk_and_quant_fused_kernel<16, false, true, false, 1><<<dim3(16, 1), 512, 0, stream>>>(
                    x, router, m, top_ids, top_weights, margins, a1_q, a1_scales, nullptr, nullptr);
            } else {
                moe_router_topk_and_quant_fused_kernel<16, false, false, false, 1><<<dim3(16, 1), 512, 0, stream>>>(
                    x, router, m, top_ids, top_weights, nullptr, a1_q, a1_scales, nullptr, nullptr);
            }
        } else {
            if (write_margins) {
                moe_router_topk_and_quant_fused_kernel<16, false, true, true, 4><<<dim3(16, 1), 512, 0, stream>>>(
                    x, router, m, top_ids, top_weights, margins, a1_q, a1_scales, num_tiles, dedup_entries);
            } else {
                moe_router_topk_and_quant_fused_kernel<16, false, false, true, 4><<<dim3(16, 1), 512, 0, stream>>>(
                    x, router, m, top_ids, top_weights, nullptr, a1_q, a1_scales, num_tiles, dedup_entries);
            }
        }
    } else if (!emit_dedup) {
        if (write_margins) {
            moe_router_topk_and_quant_fused_kernel<8, false, true, false, 1><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, margins, a1_q, a1_scales, nullptr, nullptr);
        } else {
            moe_router_topk_and_quant_fused_kernel<8, false, false, false, 1><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, nullptr, a1_q, a1_scales, nullptr, nullptr);
        }
    } else if (m * MoeConfig::kTopK <= 32) {
        if (write_margins) {
            moe_router_topk_and_quant_fused_kernel<8, false, true, true, 1><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, margins, a1_q, a1_scales, num_tiles, dedup_entries);
        } else {
            moe_router_topk_and_quant_fused_kernel<8, false, false, true, 1><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, nullptr, a1_q, a1_scales, num_tiles, dedup_entries);
        }
    } else {
        if (write_margins) {
            moe_router_topk_and_quant_fused_kernel<8, false, true, true, 2><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, margins, a1_q, a1_scales, num_tiles, dedup_entries);
        } else {
            moe_router_topk_and_quant_fused_kernel<8, false, false, true, 2><<<dim3(16, 1), 512, 0, stream>>>(
                x, router, m, top_ids, top_weights, nullptr, a1_q, a1_scales, num_tiles, dedup_entries);
        }
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_moe_router_2k_fused(const __nv_bfloat16* x,
                                const __nv_bfloat16* router,
                                int m,
                                float* temp_partial_f32,
                                int32_t* top_ids,
                                float* top_weights,
                                float* margins,
                                uint8_t* a1_q,
                                float* a1_scales,
                                cudaStream_t stream,
                                int32_t* num_tiles,
                                MoeDedupEntry* dedup_entries,
                                bool pdl_wait_stage1,
                                MoeDedupLayout layout) {
    if (m <= 0) return;
    if (m > 64) {
        throw std::invalid_argument("launch_moe_router_2k_fused: m must be in [1, 64]");
    }
    if (temp_partial_f32 == nullptr) {
        throw std::invalid_argument("launch_moe_router_2k_fused: temp_partial_f32 must be non-null");
    }
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(x) |
                               reinterpret_cast<uintptr_t>(router) |
                               reinterpret_cast<uintptr_t>(a1_q);
    if ((ptr_bits & 31u) != 0u) {
        throw std::invalid_argument("launch_moe_router_2k_fused: x, router, and a1_q must be 32B-aligned");
    }
    if ((num_tiles == nullptr) != (dedup_entries == nullptr)) {
        throw std::invalid_argument("launch_moe_router_2k_fused: num_tiles and dedup_entries must both be null or non-null");
    }
    const bool emit_dedup = (num_tiles != nullptr);
    if (emit_dedup && m > MoeConfig::kVerifyRows) {
        throw std::invalid_argument("launch_moe_router_2k_fused: dedup emission requires m in [1, 32]");
    }
    const bool packed32 = layout == MoeDedupLayout::Merged;
    if (packed32 && (!emit_dedup || m <= MoeConfig::kDecodeThreshold)) {
        throw std::invalid_argument("launch_moe_router_2k_fused: merged tables require M=17..32 and dedup buffers");
    }
    const bool write_margins = (margins != nullptr);

    auto launch_s1 = [&]<int kMT, bool kRetain>() {
        const dim3 grid(128, kRetain ? ((m + kMT - 1) / kMT) : 1);
        if (pdl_wait_stage1) {
            launch_pdl_kernel_ex(moe_router_2k_gemm_quant_kernel<kMT, kRetain, true>,
                                 grid, dim3(256), stream,
                                 x, router, m, temp_partial_f32, a1_q, a1_scales);
        } else {
            launch_pdl_kernel_ex(moe_router_2k_gemm_quant_kernel<kMT, kRetain, false>,
                                 grid, dim3(256), stream,
                                 x, router, m, temp_partial_f32, a1_q, a1_scales);
        }
    };
    auto launch_s2 = [&]<int kMT, bool kDedup, bool kMerged = false>() {
        const dim3 grid(kMerged ? 1 : (m + kMT - 1) / kMT);
        const dim3 block(kMerged ? 512 : 256);
        if (write_margins) {
            launch_pdl_kernel_ex(moe_router_2k_topk_dedup_kernel<kMT, true, kDedup, kMerged>,
                                 grid, block, stream,
                                 temp_partial_f32, m, top_ids, top_weights, margins, num_tiles, dedup_entries);
        } else {
            launch_pdl_kernel_ex(moe_router_2k_topk_dedup_kernel<kMT, false, kDedup, kMerged>,
                                 grid, block, stream,
                                 temp_partial_f32, m, top_ids, top_weights, nullptr, num_tiles, dedup_entries);
        }
    };

    if (m <= 8) {
        launch_s1.template operator()<8, false>();
        if (emit_dedup) launch_s2.template operator()<8, true>();
        else            launch_s2.template operator()<8, false>();
    } else if (m <= 16) {
        launch_s1.template operator()<16, false>();
        if (emit_dedup) launch_s2.template operator()<16, true>();
        else            launch_s2.template operator()<16, false>();
    } else {
        launch_s1.template operator()<16, true>();
        if (packed32) launch_s2.template operator()<16, true, true>();
        else if (emit_dedup) launch_s2.template operator()<16, true>();
        else launch_s2.template operator()<16, false>();
    }
}

void launch_moe_shared_gate_up_silu_mul(const __nv_bfloat16* x,
                                        const __nv_bfloat16* shared_gate_up,
                                        int m,
                                        __nv_bfloat16* shared_act,
                                        cudaStream_t stream) {
    if (m <= 0) return;
    if (m > 64) {
        throw std::invalid_argument("launch_moe_shared_gate_up_silu_mul: m must be in [1, 64]");
    }
    if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(shared_gate_up)) & 31u) != 0u) {
        throw std::invalid_argument("launch_moe_shared_gate_up_silu_mul: x and shared_gate_up must be 32B-aligned");
    }
    if (m <= 8) {
        moe_shared_gate_up_silu_mul_kernel<8, 4, 8><<<256, 256, 0, stream>>>(
            x, shared_gate_up, m, shared_act);
    } else if (m <= 16) {
        moe_shared_gate_up_silu_mul_kernel<16, 4, 8><<<256, 256, 0, stream>>>(
            x, shared_gate_up, m, shared_act);
    } else if (m <= 32) {
        moe_shared_gate_up_silu_mul_mt32_kernel<2><<<dim3(128, 1), 256, 0, stream>>>(
            x, shared_gate_up, m, shared_act);
    } else {
        moe_shared_gate_up_silu_mul_mt32_kernel<1><<<dim3(64, 2), 256, 0, stream>>>(
            x, shared_gate_up, m, shared_act);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_moe_shared_down_and_gate(const __nv_bfloat16* shared_act,
                                     const __nv_bfloat16* shared_down,
                                     const __nv_bfloat16* x,
                                     const __nv_bfloat16* shared_gate,
                                     int m,
                                     __nv_bfloat16* shared_out,
                                     __nv_bfloat16* shared_gate_out,
                                     cudaStream_t stream) {
    if (m <= 0) return;
    if (m > 64) {
        throw std::invalid_argument("launch_moe_shared_down_and_gate: m must be in [1, 64]");
    }
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(shared_act) |
                               reinterpret_cast<uintptr_t>(shared_down) |
                               reinterpret_cast<uintptr_t>(x) |
                               reinterpret_cast<uintptr_t>(shared_gate);
    if ((ptr_bits & 31u) != 0u) {
        throw std::invalid_argument("launch_moe_shared_down_and_gate: inputs must be 32B-aligned");
    }
    launch_moe_shared_down_and_gate_impl<false>(
        shared_act, shared_down, x, shared_gate, m, shared_out, shared_gate_out, stream);
}

void launch_moe_shared_expert(cublasHandle_t blas,
                              const __nv_bfloat16* x, int m,
                              const MoeLayerWeights& w,
                              MoeWorkspace& ws,
                              __nv_bfloat16* shared_out,
                              __nv_bfloat16* shared_gate_out,
                              cudaStream_t stream, bool batch_ar_order) {
    if (m <= 0) return;
    const uintptr_t gu_bits = reinterpret_cast<uintptr_t>(x) |
                              reinterpret_cast<uintptr_t>(w.shared_gate_up);
    const bool fused_gu = (m <= 64 && (gu_bits & 31u) == 0u);
    if (fused_gu && batch_ar_order && m > 16 && m <= 32) {
        // Match decode's 4 x 8 K partitions. The normal MT32 uses 2 x 8.
        moe_shared_gate_up_silu_mul_mt32_kernel<4><<<256, 256, 0, stream>>>(
            x, w.shared_gate_up, m, ws.shared_act);
        Q4_CHECK(cudaGetLastError());
    } else if (fused_gu) {
        launch_moe_shared_gate_up_silu_mul(x, w.shared_gate_up, m, ws.shared_act, stream);
    } else {
        gemm_bf16_fp32_accum(blas, m, MoeConfig::kGateUpSize, MoeConfig::kHiddenSize,
                             x, w.shared_gate_up, ws.shared_up, stream);
        launch_moe_silu_and_mul_bf16(ws.shared_up, m, MoeConfig::kIntermediateSize,
                                     ws.shared_act, stream);
    }
    const uintptr_t dn_bits = reinterpret_cast<uintptr_t>(ws.shared_act) |
                              reinterpret_cast<uintptr_t>(w.shared_down) |
                              reinterpret_cast<uintptr_t>(x) |
                              reinterpret_cast<uintptr_t>(w.shared_gate);
    if (m <= 64 && (dn_bits & 31u) == 0u) {
        if (fused_gu) {
            launch_moe_shared_down_and_gate_impl<true>(
                ws.shared_act, w.shared_down, x, w.shared_gate, m, shared_out, shared_gate_out, stream);
        } else {
            launch_moe_shared_down_and_gate_impl<false>(
                ws.shared_act, w.shared_down, x, w.shared_gate, m, shared_out, shared_gate_out, stream);
        }
    } else {
        gemm_bf16_fp32_accum(blas, m, MoeConfig::kHiddenSize, MoeConfig::kIntermediateSize,
                             ws.shared_act, w.shared_down, shared_out, stream);
        launch_moe_shared_gate(x, w.shared_gate, m, shared_gate_out, stream);
    }
}

void moe_forward_pdl(cublasHandle_t blas,
                     const __nv_bfloat16* x, int m,
                     const MoeLayerWeights& weights,
                     MoeWorkspace& ws,
                     MoeOutput& out,
                     cudaStream_t stream,
                     bool record_margins,
                     cudaStream_t shared_stream,
                     cublasHandle_t shared_blas,
                     cudaEvent_t fork_event,
                     cudaEvent_t join_event,
                     bool pdl_wait_router,
                     bool ar_order, bool batch_ar_order) {
    if (m < 1 || m > ws.layout.max_m) {
        throw std::invalid_argument("moe_forward: m out of workspace bounds");
    }
    if (!x || !weights.router || !weights.shared_gate_up || !weights.shared_down ||
        !weights.shared_gate || !weights.w13 || !weights.w13_scale_inv ||
        !weights.w2 || !weights.w2_scale_inv ||
        !out.routed || !out.shared || !out.shared_gate) {
        throw std::invalid_argument("moe_forward: null tensor pointer");
    }

    const bool overlap_shared = (shared_stream != nullptr && shared_stream != stream &&
                                 shared_blas != nullptr && fork_event != nullptr &&
                                 join_event != nullptr);
    if (overlap_shared) {
        // Fork BF16 shared expert onto secondary stream (graph-safe event dependency).
        Q4_CHECK(cudaEventRecord(fork_event, stream));
        Q4_CHECK(cudaStreamWaitEvent(shared_stream, fork_event, 0));
        launch_moe_shared_expert(shared_blas, x, m, weights, ws,
                                 out.shared, out.shared_gate, shared_stream, batch_ar_order);
        Q4_CHECK(cudaEventRecord(join_event, shared_stream));
    }

    // 1 + 2. Router logits [M, 256] BF16 (FP32 accum) + top-8 softmax renorm +
    //        dynamic 128-element per-block FP8 E4M3 activation quantization
    //        (+ parallel M=2..16 dedup when using deduplicated decode path).
    const bool router_aligned32 =
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weights.router)) & 31u) == 0u;
    const bool a1_aligned32 = (reinterpret_cast<uintptr_t>(ws.a1_q) & 31u) == 0u;
    const int dedup_max_m = env_moe_dedup_max_m();
    // The AR-order gate/up kernel consumes deduplicated tiles, even if the normal
    // throughput crossover would have selected the grouped prefill path.
    const bool batch_dedup = batch_ar_order && m >= 2 && m <= MoeConfig::kVerifyRows;
    const bool two_tiles = batch_dedup && m > MoeConfig::kDecodeThreshold;
    const bool use_dedup = m >= 2 && (m <= dedup_max_m || (ar_order && m <= 8) || batch_dedup);
    const bool single_tile = use_dedup && !two_tiles;
    const size_t router_2k_bytes =
        size_t((m <= 8) ? 1 : ((m + 15) / 16)) * 4u * size_t((m <= 8) ? 8 : 16) *
        size_t(MoeConfig::kNumExperts) * sizeof(float);
    const bool has_router_2k_buf =
        (ws.down_sorted != nullptr) &&
        (ws.layout.shared_up_off >= ws.layout.down_sorted_off) &&
        ((ws.layout.shared_up_off - ws.layout.down_sorted_off) >= router_2k_bytes);
    const bool router_2k = m <= 64 && router_aligned32 && a1_aligned32 &&
                           env_moe_router_2k_enabled() && has_router_2k_buf;
    const auto dedup_layout = two_tiles && router_2k && env_moe_verify_merge32()
        ? MoeDedupLayout::Merged : MoeDedupLayout::PerTile;
    if (router_2k) {
        launch_moe_router_2k_fused(
            x, weights.router, m,
            reinterpret_cast<float*>(ws.down_sorted),
            ws.top_ids, ws.top_weights,
            record_margins ? ws.margins : nullptr,
            ws.a1_q, ws.a1_scales, stream,
            use_dedup ? ws.num_tiles : nullptr,
            two_tiles ? reinterpret_cast<MoeDedupEntry*>(ws.router_scores) :
                (single_tile ? reinterpret_cast<MoeDedupEntry*>(ws.expert_counts) : nullptr),
            pdl_wait_router, dedup_layout);
    } else if (m <= 64 && router_aligned32 && a1_aligned32 && ensure_router_cluster16_ready()) {
        launch_moe_router_topk_and_quant_fused(
            x, weights.router, m,
            ws.top_ids, ws.top_weights,
            record_margins ? ws.margins : nullptr,
            ws.a1_q, ws.a1_scales, stream,
            single_tile ? ws.num_tiles : nullptr,
            single_tile ? reinterpret_cast<MoeDedupEntry*>(ws.expert_counts) : nullptr);
    } else {
        if (m <= 64 && router_aligned32 && ensure_router_cluster16_ready()) {
            launch_moe_router_topk_fused(x, weights.router, m,
                                         ws.top_ids, ws.top_weights,
                                         record_margins ? ws.margins : nullptr, stream);
        } else {
            gemm_bf16_fp32_accum(blas, m, MoeConfig::kNumExperts, MoeConfig::kHiddenSize,
                                 x, weights.router, ws.router_scores, stream);
            launch_moe_router_topk(ws.router_scores, m, ws.top_ids, ws.top_weights,
                                   record_margins ? ws.margins : nullptr, stream);
        }

        if (single_tile) {
            launch_moe_quant_fp8_128_and_dedup(x, m, ws.top_ids, ws, stream);
        } else {
            launch_moe_quant_fp8_128(x, m, MoeConfig::kHiddenSize, ws.a1_q, ws.a1_scales, stream);
        }
    }

    // 3. Routed experts (M=1 direct decode, M=2..dedup_max_m zero-permute dedup, else prefill grouped GEMM).
    if (m == 1) {
        launch_moe_decode(weights.w13, weights.w13_scale_inv,
                          weights.w2, weights.w2_scale_inv,
                          ws.a1_q, ws.a1_scales,
                          ws.top_ids, ws.top_weights, m,
                          ws.a2_q, ws.a2_scales, out.routed, stream);
    } else if (use_dedup) {
        launch_moe_decode_dedup(weights.w13, weights.w13_scale_inv,
                                weights.w2, weights.w2_scale_inv,
                                ws.a1_q, ws.a1_scales,
                                ws.top_ids, ws.top_weights, m,
                                ws, out.routed, stream, /*pre_deduped=*/single_tile || router_2k,
                                /*down_mode=*/0, ar_order, dedup_layout);
    } else {
        launch_moe_prefill(weights.w13, weights.w13_scale_inv,
                           weights.w2, weights.w2_scale_inv,
                           ws.a1_q, ws.a1_scales,
                           ws.top_ids, ws.top_weights, m,
                           ws, out.routed, stream);
    }

    // 4. Shared expert BF16 branch (join if overlapped, else run inline on primary stream).
    if (overlap_shared) {
        Q4_CHECK(cudaStreamWaitEvent(stream, join_event, 0));
    } else {
        launch_moe_shared_expert(blas, x, m, weights, ws,
                                 out.shared, out.shared_gate, stream, batch_ar_order);
    }
}

void moe_forward(cublasHandle_t blas,
                 const __nv_bfloat16* x, int m,
                 const MoeLayerWeights& weights,
                 MoeWorkspace& ws,
                 MoeOutput& out,
                 cudaStream_t stream,
                 bool record_margins,
                 cudaStream_t shared_stream,
                 cublasHandle_t shared_blas,
                 cudaEvent_t fork_event,
                 cudaEvent_t join_event) {
    moe_forward_pdl(blas, x, m, weights, ws, out, stream, record_margins,
                    shared_stream, shared_blas, fork_event, join_event,
                    /*pdl_wait_router=*/false);
}

}  // namespace q4::engine
