// Reusable SM120 OCP MXFP4 (FP4 E2M1 + UE8M0 block-32) Grouped MoE Operator.
//
// Execution regimes (zero host synchronizations, CUDA-Graph safe, deterministic):
// - M == 1 (decode): zero-sort 2D grid streaming 128-bit MXFP4 GEMV with fused
//   paired gate/up GLU, down projection with optional bias, and deterministic
//   weighted reduction with optional residual add.
// - M >= 2 (batched decode and prefill): on-device expert bucketing (single-CTA
//   fused histogram + prefix scan + tile emit + scatter for E <= 1024 and small
//   slot counts; multi-CTA general pipeline otherwise), followed by grouped
//   gate/up+GLU and grouped down+bias kernels using:
//     * Register-tiled streaming GEMV for sparse tiles (count <= 8), reading each
//       16-byte MXFP4 block once across all tokens in the tile.
//     * SM120 BF16 Tensor Core W4A16 MMA (mma.sync.aligned.m16n8k16, strict FP32
//       accumulation, block-32 UE8M0 scale factoring) for dense tiles (count > 8).
//   Final deterministic unpermute-reduce combines routed experts without atomicAdd.

#include "engine/ops/mxfp4_moe.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace q4::engine {

namespace {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM120_FAMILY)
#define Q4_MXFP4_HAS_E2M1_CVT 1
#else
#define Q4_MXFP4_HAS_E2M1_CVT 0
#endif

constexpr int kMxfp4MaxSingleCtaExperts = 1024;
constexpr int kMxfp4FusedBucketMaxSlots = 4096;
constexpr int kMxfp4MaxGridY = 32768;

// ----------------------------------------------------------------------------
// Device memory and conversion primitives (zero local memory, zero stack)
// ----------------------------------------------------------------------------

__device__ __forceinline__ int32_t ld_ca_i32(const int32_t* ptr) noexcept {
    int32_t v;
    asm volatile("ld.global.L1::evict_normal.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_ca_f32(const float* ptr) noexcept {
    float v;
    asm volatile("ld.global.L1::evict_normal.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_ca_u2(const void* ptr) noexcept {
    uint2 v;
    asm volatile("ld.global.L1::evict_normal.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_ca_f4(const void* ptr) noexcept {
    float4 v;
    asm volatile("ld.global.L1::evict_normal.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const void* ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_el_u4(const void* ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// 128-bit streaming weight load bypassing L1 without L2 over-fetch.
__device__ __forceinline__ uint4 ld_na_u4(const void* ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// 128-bit streaming weight load bypassing L1 with 128-byte L2 sector prefetch.
__device__ __forceinline__ uint4 ld_na_128b_u4(const void* ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// 64-bit streaming weight load bypassing L1 with 128-byte L2 sector prefetch.
__device__ __forceinline__ uint2 ld_na_128b_u2(const void* ptr) noexcept {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

// Asynchronous 16-byte global-to-shared copy with hardware zero-fill when invalid.
__device__ __forceinline__ void dev_cp_async16_ca_z(
    void* dst, const void* src, bool valid) noexcept {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ __nv_bfloat162 dev_u32_to_bf162(uint32_t raw) noexcept {
    __nv_bfloat162 v;
    memcpy(&v, &raw, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t dev_bf162_to_u32(__nv_bfloat162 v) noexcept {
    uint32_t raw;
    memcpy(&raw, &v, sizeof(raw));
    return raw;
}

// Exact UE8M0 scale byte -> FP32 (e=0 -> 2^-127, e=255 -> NaN, 1..254 -> 2^(e-127)).
__device__ __forceinline__ float dev_ue8m0_to_f32(uint8_t e) noexcept {
    const uint32_t bits =
        (e == 0u) ? 0x00400000u
                  : ((e == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(e) << 23u));
    return __uint_as_float(bits);
}

// Check if UE8M0 exponent can be applied directly to E2M1 BF16 weights before MMA
// without subnormal flush-to-zero (e < 2) or BF16 overflow on max E2M1 6.0 (e > 250).
__device__ __forceinline__ bool dev_ue8m0_can_prescale_bf16(uint32_t e) noexcept {
    return (e - 2u) <= 248u;
}

// Exact normal BF16x2 power-of-two 2^(e - 127) for 2 <= e <= 250.
__device__ __forceinline__ uint32_t dev_ue8m0_prescale_bf16x2(uint32_t e) noexcept {
    const uint32_t s16 = e << 7;
    return s16 | (s16 << 16);
}

// Multiply 4 unpacked BF16x2 weight registers by an exact power-of-two BF16x2 scale.
__device__ __forceinline__ void dev_scale_bf16x2x4(
    uint32_t s_bf2_u32,
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3) noexcept {
    const __nv_bfloat162 s = dev_u32_to_bf162(s_bf2_u32);
    b0 = dev_bf162_to_u32(__hmul2(dev_u32_to_bf162(b0), s));
    b1 = dev_bf162_to_u32(__hmul2(dev_u32_to_bf162(b1), s));
    b2 = dev_bf162_to_u32(__hmul2(dev_u32_to_bf162(b2), s));
    b3 = dev_bf162_to_u32(__hmul2(dev_u32_to_bf162(b3), s));
}

#if !Q4_MXFP4_HAS_E2M1_CVT
// Bit-exact branchless E2M1 nibble -> BF16 bit pattern (zero lookup table).
__device__ __forceinline__ uint32_t dev_e2m1_nib_to_bf16_u16(uint32_t nib) noexcept {
    const uint32_t m = nib & 7u;
    const uint32_t mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
    return ((nib & 8u) << 12) | mag;
}

__device__ __forceinline__ uint32_t dev_e2m1_byte_to_bf16x2(uint32_t byte_val) noexcept {
    const uint32_t lo = dev_e2m1_nib_to_bf16_u16(byte_val & 0xFu);
    const uint32_t hi = dev_e2m1_nib_to_bf16_u16((byte_val >> 4) & 0xFu);
    return lo | (hi << 16);
}
#endif

// Unpack 8 E2M1 nibbles (4 bytes) into 4 packed registers:
//   On SM120a: 4 FP16x2 values via cvt.rn.f16x2.e2m1x2 (bit-exact for all 16 codes).
//   Fallback:  4 BF16x2 values via branchless integer arithmetic (bit-exact).
__device__ __forceinline__ void dev_unpack_e2m1_u32_native(
    uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) noexcept {
#if Q4_MXFP4_HAS_E2M1_CVT
    asm("{ .reg .b8 c0, c1, c2, c3;\n"
        "  mov.b32 {c0, c1, c2, c3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, c0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, c1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, c2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, c3; }\n"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
        : "r"(w));
#else
    p0 = dev_e2m1_byte_to_bf16x2(w & 0xFFu);
    p1 = dev_e2m1_byte_to_bf16x2((w >> 8) & 0xFFu);
    p2 = dev_e2m1_byte_to_bf16x2((w >> 16) & 0xFFu);
    p3 = dev_e2m1_byte_to_bf16x2((w >> 24) & 0xFFu);
#endif
}

// Unpack 8 E2M1 nibbles (4 bytes) into 4 BF16x2 registers for BF16 Tensor Core MMA.
// Uses pure byte-permute (PRMT) lookup tables: bit-exact for all 16 E2M1 codes,
// zero FP32 conversions, zero subnormal values, and works identically on all SMs.
__device__ __forceinline__ void dev_unpack_e2m1_u32_to_bf16x2x4(
    uint32_t w, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3) noexcept {
    // w bytes hold [n1,n0], [n3,n2], [n5,n4], [n7,n6] (low nibble = even element).
    // Bits [2:0], [6:4], [10:8], [14:12] already match __byte_perm selector slots.
    const uint32_t sel0 = w & 0x00007777u;
    const uint32_t sel1 = (w >> 16) & 0x00007777u;

    // Move each nibble's sign bit to bit 7 of its corresponding output high byte.
    const uint32_t s_ev = (w & 0x08080808u) << 4;
    const uint32_t s_od = (w & 0x80808080u);
    const uint32_t s0 = __byte_perm(s_ev, s_od, 0x5140u);
    const uint32_t s1 = __byte_perm(s_ev, s_od, 0x7362u);

    // BF16 magnitude byte tables for E2M1 codes 0..7:
    //   lo: {0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0}
    //   hi: {0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40}
    const uint32_t lo0 = __byte_perm(0xC0800000u, 0xC0804000u, sel0);
    const uint32_t hi0 = __byte_perm(0x3F3F3F00u, 0x40404040u, sel0) | s0;
    const uint32_t lo1 = __byte_perm(0xC0800000u, 0xC0804000u, sel1);
    const uint32_t hi1 = __byte_perm(0x3F3F3F00u, 0x40404040u, sel1) | s1;

    b0 = __byte_perm(lo0, hi0, 0x5140u);
    b1 = __byte_perm(lo0, hi0, 0x7362u);
    b2 = __byte_perm(lo1, hi1, 0x5140u);
    b3 = __byte_perm(lo1, hi1, 0x7362u);
}

// Pack one lane's 4 MXFP4 bytes (k = 2t..2t+1, 8+2t..9+2t, 16+2t..17+2t, 24+2t..25+2t)
// from four 32-bit words representing one 16-byte block.
__device__ __forceinline__ uint32_t dev_pack_mxfp4_quad_bytes(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int t) noexcept {
    const uint32_t sel_ab = static_cast<uint32_t>(t | ((t + 4) << 4));
    const uint32_t p01 = __byte_perm(w0, w1, sel_ab);
    const uint32_t p23 = __byte_perm(w2, w3, sel_ab);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ float2 dev_native_pair_to_f2(uint32_t p) noexcept {
#if Q4_MXFP4_HAS_E2M1_CVT
    return __half22float2(*reinterpret_cast<const __half2*>(&p));
#else
    return make_float2(__uint_as_float(p << 16), __uint_as_float(p & 0xFFFF0000u));
#endif
}

// Dot 8 pre-unpacked E2M1 weights across 2 rows against 8 BF16 activations in FP32.
__device__ __forceinline__ void dev_dot8_unpacked_2rows_u4(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint4 x_u4,
    float& acc0, float& acc1) noexcept {
    auto pair = [&](uint32_t pa, uint32_t pb, uint32_t x_bf2) {
        const float2 xf = __bfloat1622float2(dev_u32_to_bf162(x_bf2));
        const float2 fa = dev_native_pair_to_f2(pa);
        const float2 fb = dev_native_pair_to_f2(pb);
        acc0 = fmaf(fa.x, xf.x, acc0);
        acc1 = fmaf(fb.x, xf.x, acc1);
        acc0 = fmaf(fa.y, xf.y, acc0);
        acc1 = fmaf(fb.y, xf.y, acc1);
    };
    pair(a0, b0, x_u4.x);
    pair(a1, b1, x_u4.y);
    pair(a2, b2, x_u4.z);
    pair(a3, b3, x_u4.w);
}

__device__ __forceinline__ float dev_mxfp4_eval_glu_f32(
    float gate,
    float up,
    Mxfp4GluKind kind,
    float alpha,
    float limit,
    float up_offset) noexcept {
    float g = gate;
    float u = up;
    float a = 1.0f;
    float u_off = 0.0f;

    if (kind == Mxfp4GluKind::ClampedSwiGLU || kind == Mxfp4GluKind::OaiClampedSwiGLU) {
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        if (kind == Mxfp4GluKind::OaiClampedSwiGLU) {
            a = alpha;
            u_off = up_offset;
        }
    }

    const float ax = a * g;
    float glu = 0.0f;
    if (ax <= -88.0f) {
        glu = 0.0f;
    } else if (ax >= 88.0f) {
        glu = g;
    } else {
        glu = g * __frcp_rn(1.0f + __expf(-ax));
    }
    return glu * (u + u_off);
}

__device__ __forceinline__ float dev_qw_reduce_sum_f32(float v) noexcept {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float dev_hw_reduce_sum_f32(float v) noexcept {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Dot one 32-element MXFP4 block across 2 rows against 32 BF16 inputs (from SMEM or L1).
template <bool kFromSmem>
__device__ __forceinline__ void dev_dot32_mxfp4_2rows_m1_f32(
    uint4 w0, uint4 w1,
    const uint4* __restrict__ x_u4_ptr,
    float& part0, float& part1) noexcept {
    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
    dev_unpack_e2m1_u32_native(w0.x, a0, a1, a2, a3);
    dev_unpack_e2m1_u32_native(w1.x, b0, b1, b2, b3);
    dev_dot8_unpacked_2rows_u4(
        a0, a1, a2, a3, b0, b1, b2, b3, kFromSmem ? x_u4_ptr[0] : ld_el_u4(x_u4_ptr + 0),
        part0, part1);
    dev_unpack_e2m1_u32_native(w0.y, a0, a1, a2, a3);
    dev_unpack_e2m1_u32_native(w1.y, b0, b1, b2, b3);
    dev_dot8_unpacked_2rows_u4(
        a0, a1, a2, a3, b0, b1, b2, b3, kFromSmem ? x_u4_ptr[1] : ld_el_u4(x_u4_ptr + 1),
        part0, part1);
    dev_unpack_e2m1_u32_native(w0.z, a0, a1, a2, a3);
    dev_unpack_e2m1_u32_native(w1.z, b0, b1, b2, b3);
    dev_dot8_unpacked_2rows_u4(
        a0, a1, a2, a3, b0, b1, b2, b3, kFromSmem ? x_u4_ptr[2] : ld_el_u4(x_u4_ptr + 2),
        part0, part1);
    dev_unpack_e2m1_u32_native(w0.w, a0, a1, a2, a3);
    dev_unpack_e2m1_u32_native(w1.w, b0, b1, b2, b3);
    dev_dot8_unpacked_2rows_u4(
        a0, a1, a2, a3, b0, b1, b2, b3, kFromSmem ? x_u4_ptr[3] : ld_el_u4(x_u4_ptr + 3),
        part0, part1);
}

__device__ __forceinline__ float dev_block_reduce_sum_256(float v, float (&s_warp)[8]) noexcept {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) {
        s_warp[wid] = v;
    }
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
        s = warp_reduce_sum_f32(s);
        if (lane == 0) {
            s_warp[0] = s;
        }
    }
    __syncthreads();
    return s_warp[0];
}

__device__ __forceinline__ void dev_accum_u4_bf16_sq(uint4 x, float& sq_acc) noexcept {
    const float2 f0 = __bfloat1622float2(dev_u32_to_bf162(x.x));
    const float2 f1 = __bfloat1622float2(dev_u32_to_bf162(x.y));
    const float2 f2 = __bfloat1622float2(dev_u32_to_bf162(x.z));
    const float2 f3 = __bfloat1622float2(dev_u32_to_bf162(x.w));
    sq_acc = fmaf(f0.x, f0.x, sq_acc);
    sq_acc = fmaf(f0.y, f0.y, sq_acc);
    sq_acc = fmaf(f1.x, f1.x, sq_acc);
    sq_acc = fmaf(f1.y, f1.y, sq_acc);
    sq_acc = fmaf(f2.x, f2.x, sq_acc);
    sq_acc = fmaf(f2.y, f2.y, sq_acc);
    sq_acc = fmaf(f3.x, f3.x, sq_acc);
    sq_acc = fmaf(f3.y, f3.y, sq_acc);
}

template <bool kUnitOffset>
__device__ __forceinline__ uint4 dev_scale_u4_bf16(
    uint4 x, const uint4* __restrict__ w_ptr, int vec_idx, float inv_rms) noexcept {
    const uint4 w = ld_ca_u4(w_ptr + vec_idx);
    auto sp = [&](uint32_t xv, uint32_t wv) -> uint32_t {
        const float2 fx = __bfloat1622float2(dev_u32_to_bf162(xv));
        const float2 fw = __bfloat1622float2(dev_u32_to_bf162(wv));
        const float w0 = kUnitOffset ? (1.0f + fw.x) : fw.x;
        const float w1 = kUnitOffset ? (1.0f + fw.y) : fw.y;
        return dev_bf162_to_u32(__floats2bfloat162_rn(fx.x * inv_rms * w0, fx.y * inv_rms * w1));
    };
    return make_uint4(sp(x.x, w.x), sp(x.y, w.y), sp(x.z, w.z), sp(x.w, w.w));
}

// ============================================================================
// Regime 1: M == 1 Zero-Sort Decode Kernels
// ============================================================================

constexpr int kMxfp4M1MaxSmemDim = 4096;
constexpr int kMxfp4M1SmemBlkStride = 5; // 5 uint4 = 80B = 20 banks -> zero bank conflicts for LDS.128

template <Mxfp4GateUpLayout kLayout, bool kUseSmem>
__global__ void __launch_bounds__(256) mxfp4_moe_m1_gate_up_glu_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ gate_up_blocks,
    const uint8_t* __restrict__ gate_up_scales,
    const __nv_bfloat16* __restrict__ gate_up_bias,
    __nv_bfloat16* __restrict__ act_bf16,
    int hidden_size,
    int intermediate_size,
    int num_experts,
    Mxfp4GluKind glu_kind,
    float swiglu_alpha,
    float swiglu_limit,
    float up_offset,
    bool pdl_wait) {
    constexpr int kLanes = 16;
    __shared__ uint4 s_x[kUseSmem ? ((kMxfp4M1MaxSmemDim >> 5) * kMxfp4M1SmemBlkStride) : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;     // 0..15 output channels per CTA
    const int hlane = tid & 15;  // 0..15 lanes along hidden blocks
    const int j = static_cast<int>(blockIdx.x) * 16 + hw;
    const int slot = static_cast<int>(blockIdx.y);
    const int num_blocks = hidden_size >> 5;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16);

    auto fill_smem_x = [&]() {
        if constexpr (kUseSmem) {
            const int total_u4 = hidden_size >> 3;
            for (int idx = tid; idx < total_u4; idx += 256) {
                s_x[(idx >> 2) * kMxfp4M1SmemBlkStride + (idx & 3)] = ld_el_u4(x_u4 + idx);
            }
            __syncthreads();
        }
    };

    // When waiting on an upstream kernel (such as router_topk), x_bf16 is already ready,
    // so stage x_bf16 into shared memory before blocking on pdl_wait_primary().
    if (pdl_wait) {
        fill_smem_x();
        pdl_wait_primary();
    }

    const int32_t expert_id = ld_ca_i32(topk_ids + slot);
    const bool valid_expert = (expert_id >= 0 && expert_id < num_experts);
    const bool valid_lane = (j < intermediate_size) && valid_expert;

    const int64_t two_I = static_cast<int64_t>(intermediate_size) * 2;
    const int64_t e64 = valid_expert ? static_cast<int64_t>(expert_id) : 0;
    const int64_t j_safe = (j < intermediate_size) ? static_cast<int64_t>(j) : 0;
    const int64_t g_local = (kLayout == Mxfp4GateUpLayout::Interleaved) ? (j_safe * 2) : j_safe;
    const int64_t u_local = (kLayout == Mxfp4GateUpLayout::Interleaved)
                                ? (j_safe * 2 + 1)
                                : (static_cast<int64_t>(intermediate_size) + j_safe);
    const int64_t g_row = e64 * two_I + g_local;
    const int64_t u_row = e64 * two_I + u_local;
    const uint4* blocks_u4 = reinterpret_cast<const uint4*>(gate_up_blocks);
    const uint4* g_blk_ptr = blocks_u4 + g_row * num_blocks;
    const uint4* u_blk_ptr = blocks_u4 + u_row * num_blocks;
    const uint8_t* g_scl_ptr = gate_up_scales + g_row * num_blocks;
    const uint8_t* u_scl_ptr = gate_up_scales + u_row * num_blocks;

    // Issue the first two cold-DRAM weight prefetches before staging x_bf16 when not waiting on PDL.
    uint4 wg{}, wu{}, wg_b{}, wu_b{};
    uint8_t sgb = 127u, sub = 127u, sgb_b = 127u, sub_b = 127u;
    if (valid_lane && hlane < num_blocks) {
        wg = ld_na_u4(g_blk_ptr + hlane);
        wu = ld_na_u4(u_blk_ptr + hlane);
        sgb = __ldg(g_scl_ptr + hlane);
        sub = __ldg(u_scl_ptr + hlane);
        if (hlane + kLanes < num_blocks) {
            wg_b = ld_na_u4(g_blk_ptr + hlane + kLanes);
            wu_b = ld_na_u4(u_blk_ptr + hlane + kLanes);
            sgb_b = __ldg(g_scl_ptr + hlane + kLanes);
            sub_b = __ldg(u_scl_ptr + hlane + kLanes);
        }
    }

    if (!pdl_wait) {
        fill_smem_x();
    }

    if (j >= intermediate_size) {
        pdl_trigger_launch();
        return;
    }

    const int64_t out_pos =
        static_cast<int64_t>(slot) * static_cast<int64_t>(intermediate_size) + j;
    if (!valid_expert) {
        if (hlane == 0) {
            act_bf16[out_pos] = __float2bfloat16_rn(0.0f);
        }
        pdl_trigger_launch();
        return;
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    int blk = hlane;
    if (blk < num_blocks) {
        if (blk + kLanes < num_blocks) {
            float pg = 0.0f, pu = 0.0f;
            if constexpr (kUseSmem) {
                dev_dot32_mxfp4_2rows_m1_f32<true>(
                    wg, wu, s_x + blk * kMxfp4M1SmemBlkStride, pg, pu);
            } else {
                dev_dot32_mxfp4_2rows_m1_f32<false>(wg, wu, x_u4 + blk * 4, pg, pu);
            }
            acc_g = fmaf(pg, dev_ue8m0_to_f32(sgb), acc_g);
            acc_u = fmaf(pu, dev_ue8m0_to_f32(sub), acc_u);
            blk += kLanes;
            wg = wg_b;
            wu = wu_b;
            sgb = sgb_b;
            sub = sub_b;
        }
        #pragma unroll 1
        for (; blk + kLanes < num_blocks; blk += kLanes) {
            const int nblk = blk + kLanes;
            const uint4 nwg = ld_na_u4(g_blk_ptr + nblk);
            const uint4 nwu = ld_na_u4(u_blk_ptr + nblk);
            const uint8_t nsgb = __ldg(g_scl_ptr + nblk);
            const uint8_t nsub = __ldg(u_scl_ptr + nblk);
            float pg = 0.0f, pu = 0.0f;
            if constexpr (kUseSmem) {
                dev_dot32_mxfp4_2rows_m1_f32<true>(
                    wg, wu, s_x + blk * kMxfp4M1SmemBlkStride, pg, pu);
            } else {
                dev_dot32_mxfp4_2rows_m1_f32<false>(wg, wu, x_u4 + blk * 4, pg, pu);
            }
            acc_g = fmaf(pg, dev_ue8m0_to_f32(sgb), acc_g);
            acc_u = fmaf(pu, dev_ue8m0_to_f32(sub), acc_u);
            wg = nwg;
            wu = nwu;
            sgb = nsgb;
            sub = nsub;
        }
        float pg = 0.0f, pu = 0.0f;
        if constexpr (kUseSmem) {
            dev_dot32_mxfp4_2rows_m1_f32<true>(wg, wu, s_x + blk * kMxfp4M1SmemBlkStride, pg, pu);
        } else {
            dev_dot32_mxfp4_2rows_m1_f32<false>(wg, wu, x_u4 + blk * 4, pg, pu);
        }
        acc_g = fmaf(pg, dev_ue8m0_to_f32(sgb), acc_g);
        acc_u = fmaf(pu, dev_ue8m0_to_f32(sub), acc_u);
    }

    acc_g = dev_hw_reduce_sum_f32(acc_g);
    acc_u = dev_hw_reduce_sum_f32(acc_u);

    if (hlane == 0) {
        if (gate_up_bias != nullptr) {
            acc_g += __bfloat162float(__ldg(gate_up_bias + g_row));
            acc_u += __bfloat162float(__ldg(gate_up_bias + u_row));
        }
        const float y = dev_mxfp4_eval_glu_f32(
            acc_g, acc_u, glu_kind, swiglu_alpha, swiglu_limit, up_offset);
        act_bf16[out_pos] = __float2bfloat16_rn(y);
    }
    pdl_trigger_launch();
}

template <bool kUseSmem>
__global__ void __launch_bounds__(128) mxfp4_moe_m1_down_kernel(
    const __nv_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ down_blocks,
    const uint8_t* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ down_bias,
    float* __restrict__ down_partials_f32,
    int hidden_size,
    int intermediate_size,
    int num_experts) {
    constexpr int kLanes = 16;
    __shared__ uint4 s_x[kUseSmem ? ((kMxfp4M1MaxSmemDim >> 5) * kMxfp4M1SmemBlkStride) : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;     // 0..7 half-warps x 2 rows = 16 rows/CTA
    const int hlane = tid & 15;  // 0..15
    const int slot = static_cast<int>(blockIdx.y);
    const int h0 = static_cast<int>(blockIdx.x) * 16 + (hw << 1);
    const int num_blocks = intermediate_size >> 5;

    // topk_ids and down weights are already ready before gate_up finishes; issue the first two
    // weight blocks before pdl_wait_primary() to overlap cold-DRAM ramp-up with gate_up's tail.
    const int32_t expert_id = ld_ca_i32(topk_ids + slot);
    const bool valid_expert = (expert_id >= 0 && expert_id < num_experts);
    const bool valid_lane = (h0 < hidden_size) && valid_expert;

    const int64_t r0 = valid_lane
                           ? (static_cast<int64_t>(expert_id) * static_cast<int64_t>(hidden_size) + h0)
                           : 0;
    const int64_t r1 = valid_lane ? (r0 + 1) : 0;
    const uint4* blocks_u4 = reinterpret_cast<const uint4*>(down_blocks);
    const uint4* w0_ptr = blocks_u4 + r0 * num_blocks;
    const uint4* w1_ptr = blocks_u4 + r1 * num_blocks;
    const uint8_t* s0_ptr = down_scales + r0 * num_blocks;
    const uint8_t* s1_ptr = down_scales + r1 * num_blocks;

    uint4 w0{}, w1{}, w0_b{}, w1_b{};
    uint8_t sb0 = 127u, sb1 = 127u, sb0_b = 127u, sb1_b = 127u;
    if (valid_lane && hlane < num_blocks) {
        w0 = ld_na_u4(w0_ptr + hlane);
        w1 = ld_na_u4(w1_ptr + hlane);
        sb0 = __ldg(s0_ptr + hlane);
        sb1 = __ldg(s1_ptr + hlane);
        if (hlane + kLanes < num_blocks) {
            w0_b = ld_na_u4(w0_ptr + hlane + kLanes);
            w1_b = ld_na_u4(w1_ptr + hlane + kLanes);
            sb0_b = __ldg(s0_ptr + hlane + kLanes);
            sb1_b = __ldg(s1_ptr + hlane + kLanes);
        }
    }

    pdl_wait_primary();

    const uint4* x_u4 = reinterpret_cast<const uint4*>(
        act_bf16 + static_cast<int64_t>(slot) * static_cast<int64_t>(intermediate_size));
    if constexpr (kUseSmem) {
        const int total_u4 = intermediate_size >> 3;
        for (int idx = tid; idx < total_u4; idx += 128) {
            s_x[(idx >> 2) * kMxfp4M1SmemBlkStride + (idx & 3)] = ld_el_u4(x_u4 + idx);
        }
        __syncthreads();
    }

    if (h0 >= hidden_size) {
        pdl_trigger_launch();
        return;
    }

    float* dst = down_partials_f32 +
                 static_cast<int64_t>(slot) * static_cast<int64_t>(hidden_size) + h0;
    if (!valid_expert) {
        if (hlane == 0) {
            *reinterpret_cast<float2*>(dst) = make_float2(0.0f, 0.0f);
        }
        pdl_trigger_launch();
        return;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int blk = hlane;
    if (blk < num_blocks) {
        if (blk + kLanes < num_blocks) {
            float p0 = 0.0f, p1 = 0.0f;
            if constexpr (kUseSmem) {
                dev_dot32_mxfp4_2rows_m1_f32<true>(
                    w0, w1, s_x + blk * kMxfp4M1SmemBlkStride, p0, p1);
            } else {
                dev_dot32_mxfp4_2rows_m1_f32<false>(w0, w1, x_u4 + blk * 4, p0, p1);
            }
            acc0 = fmaf(p0, dev_ue8m0_to_f32(sb0), acc0);
            acc1 = fmaf(p1, dev_ue8m0_to_f32(sb1), acc1);
            blk += kLanes;
            w0 = w0_b;
            w1 = w1_b;
            sb0 = sb0_b;
            sb1 = sb1_b;
        }
        #pragma unroll 1
        for (; blk + kLanes < num_blocks; blk += kLanes) {
            const int nblk = blk + kLanes;
            const uint4 nw0 = ld_na_u4(w0_ptr + nblk);
            const uint4 nw1 = ld_na_u4(w1_ptr + nblk);
            const uint8_t nsb0 = __ldg(s0_ptr + nblk);
            const uint8_t nsb1 = __ldg(s1_ptr + nblk);
            float p0 = 0.0f, p1 = 0.0f;
            if constexpr (kUseSmem) {
                dev_dot32_mxfp4_2rows_m1_f32<true>(
                    w0, w1, s_x + blk * kMxfp4M1SmemBlkStride, p0, p1);
            } else {
                dev_dot32_mxfp4_2rows_m1_f32<false>(w0, w1, x_u4 + blk * 4, p0, p1);
            }
            acc0 = fmaf(p0, dev_ue8m0_to_f32(sb0), acc0);
            acc1 = fmaf(p1, dev_ue8m0_to_f32(sb1), acc1);
            w0 = nw0;
            w1 = nw1;
            sb0 = nsb0;
            sb1 = nsb1;
        }
        float p0 = 0.0f, p1 = 0.0f;
        if constexpr (kUseSmem) {
            dev_dot32_mxfp4_2rows_m1_f32<true>(w0, w1, s_x + blk * kMxfp4M1SmemBlkStride, p0, p1);
        } else {
            dev_dot32_mxfp4_2rows_m1_f32<false>(w0, w1, x_u4 + blk * 4, p0, p1);
        }
        acc0 = fmaf(p0, dev_ue8m0_to_f32(sb0), acc0);
        acc1 = fmaf(p1, dev_ue8m0_to_f32(sb1), acc1);
    }

    acc0 = dev_hw_reduce_sum_f32(acc0);
    acc1 = dev_hw_reduce_sum_f32(acc1);

    if (hlane == 0) {
        if (down_bias != nullptr) {
            acc0 += __bfloat162float(__ldg(down_bias + r0));
            acc1 += __bfloat162float(__ldg(down_bias + r1));
        }
        *reinterpret_cast<float2*>(dst) = make_float2(acc0, acc1);
    }
    pdl_trigger_launch();
}

__global__ void __launch_bounds__(256) mxfp4_moe_m1_reduce_kernel(
    const float* __restrict__ down_partials_f32,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_or_residual_bf16,
    int hidden_size,
    int top_k,
    bool fuse_residual_add,
    bool pdl_trigger) {
    pdl_wait_primary();

    const int num_vec = hidden_size >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int vec_idx = static_cast<int>(blockIdx.x) * 256 + tid;
         vec_idx < num_vec;
         vec_idx += stride) {
        const float4* src = reinterpret_cast<const float4*>(down_partials_f32) + vec_idx;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < top_k; ++k) {
            const float w = ld_ca_f32(topk_weights + k);
            const float4 v = ld_ca_f4(src + static_cast<int64_t>(k) * num_vec);
            sum.x = fmaf(w, v.x, sum.x);
            sum.y = fmaf(w, v.y, sum.y);
            sum.z = fmaf(w, v.z, sum.z);
            sum.w = fmaf(w, v.w, sum.w);
        }
        if (fuse_residual_add) {
            const uint2 res =
                ld_ca_u2(reinterpret_cast<const uint2*>(out_or_residual_bf16) + vec_idx);
            const float2 r0 = __bfloat1622float2(dev_u32_to_bf162(res.x));
            const float2 r1 = __bfloat1622float2(dev_u32_to_bf162(res.y));
            sum.x += r0.x;
            sum.y += r0.y;
            sum.z += r1.x;
            sum.w += r1.y;
        }
        uint2 packed;
        packed.x = dev_bf162_to_u32(__floats2bfloat162_rn(sum.x, sum.y));
        packed.y = dev_bf162_to_u32(__floats2bfloat162_rn(sum.z, sum.w));
        reinterpret_cast<uint2*>(out_or_residual_bf16)[vec_idx] = packed;
    }

    if (pdl_trigger) {
        pdl_trigger_launch();
    }
}

__device__ __forceinline__ uint4 dev_m1_reduce_u4_bf16(
    const float4* __restrict__ src_f4,
    const float* __restrict__ topk_weights,
    uint4* __restrict__ out_u4,
    int nvec_f4,
    int top_k,
    bool fuse_residual_add,
    int v_u4,
    float& sq_acc) noexcept {
    const int f4_lo = v_u4 << 1;
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const float w = ld_ca_f32(topk_weights + k);
        const float4* base = src_f4 + static_cast<int64_t>(k) * nvec_f4 + f4_lo;
        const float4 a = ld_ca_f4(base);
        const float4 b = ld_ca_f4(base + 1);
        s0.x = fmaf(w, a.x, s0.x);
        s0.y = fmaf(w, a.y, s0.y);
        s0.z = fmaf(w, a.z, s0.z);
        s0.w = fmaf(w, a.w, s0.w);
        s1.x = fmaf(w, b.x, s1.x);
        s1.y = fmaf(w, b.y, s1.y);
        s1.z = fmaf(w, b.z, s1.z);
        s1.w = fmaf(w, b.w, s1.w);
    }
    if (fuse_residual_add) {
        const uint4 res = ld_ca_u4(out_u4 + v_u4);
        const float2 r0 = __bfloat1622float2(dev_u32_to_bf162(res.x));
        const float2 r1 = __bfloat1622float2(dev_u32_to_bf162(res.y));
        const float2 r2 = __bfloat1622float2(dev_u32_to_bf162(res.z));
        const float2 r3 = __bfloat1622float2(dev_u32_to_bf162(res.w));
        s0.x += r0.x;
        s0.y += r0.y;
        s0.z += r1.x;
        s0.w += r1.y;
        s1.x += r2.x;
        s1.y += r2.y;
        s1.z += r3.x;
        s1.w += r3.y;
    }
    const uint4 packed = make_uint4(
        dev_bf162_to_u32(__floats2bfloat162_rn(s0.x, s0.y)),
        dev_bf162_to_u32(__floats2bfloat162_rn(s0.z, s0.w)),
        dev_bf162_to_u32(__floats2bfloat162_rn(s1.x, s1.y)),
        dev_bf162_to_u32(__floats2bfloat162_rn(s1.z, s1.w)));
    out_u4[v_u4] = packed;
    dev_accum_u4_bf16_sq(packed, sq_acc);
    return packed;
}

// Single-CTA (256 threads) fused M=1 weighted reduce + optional residual add + RMSNorm.
// Writes both out_or_residual_bf16 and post_rmsnorm_out in one pass (register-resident for H <= 8192).
template <bool kUnitOffset>
__global__ void __launch_bounds__(256, 1) mxfp4_moe_m1_reduce_rmsnorm_kernel(
    const float* __restrict__ down_partials_f32,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_or_residual_bf16,
    const __nv_bfloat16* __restrict__ post_rmsnorm_weight,
    __nv_bfloat16* __restrict__ post_rmsnorm_out,
    int hidden_size,
    int top_k,
    bool fuse_residual_add,
    float eps,
    bool pdl_trigger) {
    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x);
    const int nvec_u4 = hidden_size >> 3; // 8 BF16 per uint4 (H is a multiple of 32)
    const int nvec_f4 = hidden_size >> 2; // 4 FP32 per float4
    const float4* src_f4 = reinterpret_cast<const float4*>(down_partials_f32);
    uint4* out_u4 = reinterpret_cast<uint4*>(out_or_residual_bf16);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(post_rmsnorm_weight);
    uint4* norm_u4 = reinterpret_cast<uint4*>(post_rmsnorm_out);

    __shared__ float s_warp[8];
    float sq_sum = 0.0f;

    if (nvec_u4 <= 1024) {
        const int i0 = tid;
        const int i1 = tid + 256;
        const int i2 = tid + 512;
        const int i3 = tid + 768;
        uint4 r0{}, r1{}, r2{}, r3{};
        if (i0 < nvec_u4) {
            r0 = dev_m1_reduce_u4_bf16(
                src_f4, topk_weights, out_u4, nvec_f4, top_k, fuse_residual_add, i0, sq_sum);
        }
        if (i1 < nvec_u4) {
            r1 = dev_m1_reduce_u4_bf16(
                src_f4, topk_weights, out_u4, nvec_f4, top_k, fuse_residual_add, i1, sq_sum);
        }
        if (i2 < nvec_u4) {
            r2 = dev_m1_reduce_u4_bf16(
                src_f4, topk_weights, out_u4, nvec_f4, top_k, fuse_residual_add, i2, sq_sum);
        }
        if (i3 < nvec_u4) {
            r3 = dev_m1_reduce_u4_bf16(
                src_f4, topk_weights, out_u4, nvec_f4, top_k, fuse_residual_add, i3, sq_sum);
        }

        const float total_sq = dev_block_reduce_sum_256(sq_sum, s_warp);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

        if (i0 < nvec_u4) norm_u4[i0] = dev_scale_u4_bf16<kUnitOffset>(r0, w_u4, i0, inv_rms);
        if (i1 < nvec_u4) norm_u4[i1] = dev_scale_u4_bf16<kUnitOffset>(r1, w_u4, i1, inv_rms);
        if (i2 < nvec_u4) norm_u4[i2] = dev_scale_u4_bf16<kUnitOffset>(r2, w_u4, i2, inv_rms);
        if (i3 < nvec_u4) norm_u4[i3] = dev_scale_u4_bf16<kUnitOffset>(r3, w_u4, i3, inv_rms);
    } else {
        for (int v = tid; v < nvec_u4; v += 256) {
            (void)dev_m1_reduce_u4_bf16(
                src_f4, topk_weights, out_u4, nvec_f4, top_k, fuse_residual_add, v, sq_sum);
        }
        const float total_sq = dev_block_reduce_sum_256(sq_sum, s_warp);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        for (int v = tid; v < nvec_u4; v += 256) {
            norm_u4[v] = dev_scale_u4_bf16<kUnitOffset>(ld_ca_u4(out_u4 + v), w_u4, v, inv_rms);
        }
    }

    if (pdl_trigger) {
        pdl_trigger_launch();
    }
}

// ============================================================================
// Regime 2: Zero-Sync On-Device Expert Bucketing (M >= 2)
// ============================================================================

// Single-CTA fused histogram + 1024-expert parallel prefix scan + tile emit + scatter.
__global__ void __launch_bounds__(1024, 1) mxfp4_moe_fused_bucket_1024_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int total_slots,
    int top_k,
    int num_experts,
    int32_t* __restrict__ num_tiles_ptr,
    Mxfp4MoeTile* __restrict__ tiles,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map,
    int tile_m,
    int tile_shift,
    bool pdl_wait) {
    constexpr int E = kMxfp4MaxSingleCtaExperts;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_offsets[E];
    __shared__ int32_t s_cursors[E];
    __shared__ int32_t s_warp_c[32];
    __shared__ int32_t s_warp_t[32];

    s_counts[tid] = 0;
    s_cursors[tid] = 0;
    __syncthreads();

    if (pdl_wait) {
        pdl_wait_primary();
    }

    for (int p = tid; p < total_slots; p += E) {
        const int32_t e = ld_ca_i32(topk_ids + p);
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int32_t c = (tid < num_experts) ? s_counts[tid] : 0;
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
        int32_t bc = s_warp_c[lane];
        int32_t bt = s_warp_t[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t pbc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
            const int32_t pbt = __shfl_up_sync(0xFFFFFFFFu, bt, off);
            if (lane >= off) {
                bc += pbc;
                bt += pbt;
            }
        }
        s_warp_c[lane] = bc;
        s_warp_t[lane] = bt;
    }
    __syncthreads();

    const int32_t warp_c_base = (warp > 0) ? s_warp_c[warp - 1] : 0;
    const int32_t warp_t_base = (warp > 0) ? s_warp_t[warp - 1] : 0;
    const int32_t my_off = warp_c_base + wc - c;
    const int32_t my_toff = warp_t_base + wt - nt;

    s_offsets[tid] = my_off;
    if (tid == E - 1) {
        *num_tiles_ptr = warp_t_base + wt;
    }

    const int32_t multi_tile = (nt > 1) ? 1 : 0;
    for (int t = 0; t < nt; ++t) {
        const int32_t start_rel = t << tile_shift;
        const int32_t rem = c - start_rel;
        tiles[my_toff + t] = Mxfp4MoeTile{
            tid,
            my_off + start_rel,
            (rem < tile_m) ? rem : tile_m,
            multi_tile};
    }
    __syncthreads();

    for (int p = tid; p < total_slots; p += E) {
        const int32_t e = ld_ca_i32(topk_ids + p);
        if (e >= 0 && e < num_experts) {
            const int32_t pos = atomicAdd(&s_cursors[e], 1);
            const int32_t dst = s_offsets[e] + pos;
            sorted_tok_ids[dst] = p / top_k;
            sorted_weights[dst] = ld_ca_f32(topk_weights + p);
            inverse_map[p] = dst;
        } else {
            inverse_map[p] = -1;
        }
    }
    __syncthreads();
    pdl_trigger_launch();
}

// General multi-CTA bucketing Step 1: zero expert counts and cursors.
__global__ void __launch_bounds__(256) mxfp4_moe_zero_counts_kernel(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ cursors,
    int num_experts,
    bool pdl_wait) {
    if (pdl_wait) {
        pdl_wait_primary();
    }
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < num_experts) {
        counts[idx] = 0;
        cursors[idx] = 0;
    }
    pdl_trigger_launch();
}

// General multi-CTA bucketing Step 2: histogram expert occurrences.
__global__ void __launch_bounds__(256) mxfp4_moe_count_kernel(
    const int32_t* __restrict__ topk_ids,
    int total_slots,
    int num_experts,
    int32_t* __restrict__ counts) {
    __shared__ int32_t s_counts[kMxfp4MaxSingleCtaExperts];
    const int tid = static_cast<int>(threadIdx.x);
    const bool use_smem = (num_experts <= kMxfp4MaxSingleCtaExperts);

    if (use_smem) {
        for (int i = tid; i < num_experts; i += 256) {
            s_counts[i] = 0;
        }
        __syncthreads();
    }

    pdl_wait_primary();

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int p = static_cast<int>(blockIdx.x) * 256 + tid; p < total_slots; p += stride) {
        const int32_t e = ld_ca_i32(topk_ids + p);
        if (e >= 0 && e < num_experts) {
            if (use_smem) {
                atomicAdd(&s_counts[e], 1);
            } else {
                atomicAdd(&counts[e], 1);
            }
        }
    }

    if (use_smem) {
        __syncthreads();
        for (int i = tid; i < num_experts; i += 256) {
            const int32_t v = s_counts[i];
            if (v > 0) {
                atomicAdd(&counts[i], v);
            }
        }
    }
    pdl_trigger_launch();
}

// General multi-CTA bucketing Step 3: single-CTA prefix sum and tile emission
// (chunked over 1024-expert slices to support arbitrary num_experts).
__global__ void __launch_bounds__(1024, 1) mxfp4_moe_prefix_emit_tiles_kernel(
    const int32_t* __restrict__ counts,
    int num_experts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ num_tiles_ptr,
    Mxfp4MoeTile* __restrict__ tiles,
    int tile_m,
    int tile_shift) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_warp_c[32];
    __shared__ int32_t s_warp_t[32];

    pdl_wait_primary();

    int32_t carry_c = 0;
    int32_t carry_t = 0;

    for (int base = 0; base < num_experts; base += 1024) {
        const int e = base + tid;
        const int32_t c = (e < num_experts) ? ld_ca_i32(counts + e) : 0;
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
            int32_t bc = s_warp_c[lane];
            int32_t bt = s_warp_t[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int32_t pbc = __shfl_up_sync(0xFFFFFFFFu, bc, off);
                const int32_t pbt = __shfl_up_sync(0xFFFFFFFFu, bt, off);
                if (lane >= off) {
                    bc += pbc;
                    bt += pbt;
                }
            }
            s_warp_c[lane] = bc;
            s_warp_t[lane] = bt;
        }
        __syncthreads();

        const int32_t warp_c_base = (warp > 0) ? s_warp_c[warp - 1] : 0;
        const int32_t warp_t_base = (warp > 0) ? s_warp_t[warp - 1] : 0;
        const int32_t my_off = carry_c + warp_c_base + wc - c;
        const int32_t my_toff = carry_t + warp_t_base + wt - nt;

        if (e < num_experts) {
            offsets[e] = my_off;
            const int32_t multi_tile = (nt > 1) ? 1 : 0;
            for (int t = 0; t < nt; ++t) {
                const int32_t start_rel = t << tile_shift;
                const int32_t rem = c - start_rel;
                tiles[my_toff + t] = Mxfp4MoeTile{
                    e,
                    my_off + start_rel,
                    (rem < tile_m) ? rem : tile_m,
                    multi_tile};
            }
        }

        carry_c += s_warp_c[31];
        carry_t += s_warp_t[31];
        __syncthreads();
    }

    if (tid == 0) {
        offsets[num_experts] = carry_c;
        *num_tiles_ptr = carry_t;
    }
    pdl_trigger_launch();
}

// General multi-CTA bucketing Step 4: scatter tokens into expert buckets.
__global__ void __launch_bounds__(256) mxfp4_moe_scatter_permute_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ offsets,
    int total_slots,
    int top_k,
    int num_experts,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_tok_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ inverse_map) {
    pdl_wait_primary();

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int p = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         p < total_slots;
         p += stride) {
        const int32_t e = ld_ca_i32(topk_ids + p);
        if (e >= 0 && e < num_experts) {
            const int32_t pos = atomicAdd(&cursors[e], 1);
            const int32_t dst = ld_ca_i32(offsets + e) + pos;
            sorted_tok_ids[dst] = p / top_k;
            sorted_weights[dst] = ld_ca_f32(topk_weights + p);
            inverse_map[p] = dst;
        } else {
            inverse_map[p] = -1;
        }
    }
    pdl_trigger_launch();
}

// ============================================================================
// Regime 2: Sparse Register-Tiled Helpers (count <= 8, explicit scalar regs)
// ============================================================================

// Unpacks one E2M1 word pair (8 elements x 2 rows) once and dots against up to 8
// indexed tokens (used by grouped gate_up where tokens come from s_tok_ids).
__device__ __forceinline__ void dev_dot8_mxfp4_2rows_c18_indexed(
    uint32_t w0, uint32_t w1,
    const uint4* __restrict__ x_u4_base,
    const int32_t* __restrict__ s_tok_ids,
    int64_t x_row_u4_stride,
    int word_off,
    int count,
    float& p0_0, float& p1_0,
    float& p0_1, float& p1_1,
    float& p0_2, float& p1_2,
    float& p0_3, float& p1_3,
    float& p0_4, float& p1_4,
    float& p0_5, float& p1_5,
    float& p0_6, float& p1_6,
    float& p0_7, float& p1_7) noexcept {
    uint32_t a0, a1, a2, a3;
    uint32_t b0, b1, b2, b3;
    dev_unpack_e2m1_u32_native(w0, a0, a1, a2, a3);
    dev_unpack_e2m1_u32_native(w1, b0, b1, b2, b3);
    const uint4* base = x_u4_base + word_off;

    dev_dot8_unpacked_2rows_u4(
        a0, a1, a2, a3, b0, b1, b2, b3,
        ld_el_u4(base + static_cast<int64_t>(s_tok_ids[0]) * x_row_u4_stride), p0_0, p1_0);
    if (count > 1) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3,
            ld_el_u4(base + static_cast<int64_t>(s_tok_ids[1]) * x_row_u4_stride), p0_1, p1_1);
    }
    if (count > 2) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3,
            ld_el_u4(base + static_cast<int64_t>(s_tok_ids[2]) * x_row_u4_stride), p0_2, p1_2);
    }
    if (count > 3) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3,
            ld_el_u4(base + static_cast<int64_t>(s_tok_ids[3]) * x_row_u4_stride), p0_3, p1_3);
    }
    if (count > 4) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3,
            ld_el_u4(base + static_cast<int64_t>(s_tok_ids[4]) * x_row_u4_stride), p0_4, p1_4);
    }
    if (count > 5) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3,
            ld_el_u4(base + static_cast<int64_t>(s_tok_ids[5]) * x_row_u4_stride), p0_5, p1_5);
    }
    if (count > 6) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3,
            ld_el_u4(base + static_cast<int64_t>(s_tok_ids[6]) * x_row_u4_stride), p0_6, p1_6);
    }
    if (count > 7) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3,
            ld_el_u4(base + static_cast<int64_t>(s_tok_ids[7]) * x_row_u4_stride), p0_7, p1_7);
    }
}

// Unpacks one E2M1 word pair once and dots against up to 8 contiguous rows
// (used by grouped down_proj where sorted activations start..start+count-1 are adjacent).
__device__ __forceinline__ void dev_dot8_mxfp4_2rows_c18_contig(
    uint32_t w0, uint32_t w1,
    const uint4* __restrict__ x0_u4,
    int64_t x_row_u4_stride,
    int word_off,
    int count,
    float& p0_0, float& p1_0,
    float& p0_1, float& p1_1,
    float& p0_2, float& p1_2,
    float& p0_3, float& p1_3,
    float& p0_4, float& p1_4,
    float& p0_5, float& p1_5,
    float& p0_6, float& p1_6,
    float& p0_7, float& p1_7) noexcept {
    uint32_t a0, a1, a2, a3;
    uint32_t b0, b1, b2, b3;
    dev_unpack_e2m1_u32_native(w0, a0, a1, a2, a3);
    dev_unpack_e2m1_u32_native(w1, b0, b1, b2, b3);
    const uint4* xp = x0_u4 + word_off;

    dev_dot8_unpacked_2rows_u4(a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp), p0_0, p1_0);
    if (count > 1) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + x_row_u4_stride), p0_1, p1_1);
    }
    if (count > 2) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 2 * x_row_u4_stride), p0_2, p1_2);
    }
    if (count > 3) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 3 * x_row_u4_stride), p0_3, p1_3);
    }
    if (count > 4) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 4 * x_row_u4_stride), p0_4, p1_4);
    }
    if (count > 5) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 5 * x_row_u4_stride), p0_5, p1_5);
    }
    if (count > 6) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 6 * x_row_u4_stride), p0_6, p1_6);
    }
    if (count > 7) {
        dev_dot8_unpacked_2rows_u4(
            a0, a1, a2, a3, b0, b1, b2, b3, ld_el_u4(xp + 7 * x_row_u4_stride), p0_7, p1_7);
    }
}

// ============================================================================
// Regime 2: Grouped Gate+Up+GLU Kernel (32 intermediate channels / CTA)
//   - count <= 8: register-tiled streaming GEMV (zero weight reloads)
//   - count >  8: double-buffered cp.async + SM120 BF16 TC W4A16 MMA
//                 (strict FP32 accumulation, exact block-32 UE8M0 factoring)
// ============================================================================

template <Mxfp4GateUpLayout kLayout>
__global__ void __launch_bounds__(256, 2) mxfp4_moe_grouped_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ gate_up_blocks,
    const uint8_t* __restrict__ gate_up_scales,
    const __nv_bfloat16* __restrict__ gate_up_bias,
    const int32_t* __restrict__ num_tiles_ptr,
    const Mxfp4MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    __nv_bfloat16* __restrict__ act_bf16,
    int hidden_size,
    int intermediate_size,
    Mxfp4GluKind glu_kind,
    float swiglu_alpha,
    float swiglu_limit,
    float up_offset) {
    pdl_wait_primary();

    const int num_tiles = ld_ca_i32(num_tiles_ptr);
    const int tile_j_base = static_cast<int>(blockIdx.x) * 32;
    if (tile_j_base >= intermediate_size) {
        pdl_trigger_launch();
        return;
    }

    __shared__ int32_t s_tok_ids[kMxfp4MoeDefaultTileM];
    __shared__ __align__(16) union {
        uint4 s_x[2][16][8];
        struct {
            float s_up[16][33];
            __nv_bfloat16 s_act[16][32];
        } epi;
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int num_blocks = hidden_size >> 5;
    const int64_t x_row_u4_stride = static_cast<int64_t>(hidden_size >> 3);
    const int64_t two_I = static_cast<int64_t>(intermediate_size) * 2;
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* blocks_u4 = reinterpret_cast<const uint4*>(gate_up_blocks);
    const uint32_t* blocks_u32 = reinterpret_cast<const uint32_t*>(gate_up_blocks);

    for (int tile_idx = static_cast<int>(blockIdx.y);
         tile_idx < num_tiles;
         tile_idx += static_cast<int>(gridDim.y)) {
        const uint4 raw_tile = ld_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
        const int expert_id = static_cast<int>(raw_tile.x);
        const int start = static_cast<int>(raw_tile.y);
        const int count = static_cast<int>(raw_tile.z);
        const int64_t e64 = static_cast<int64_t>(expert_id);

        if (tid < count) {
            s_tok_ids[tid] = ld_ca_i32(sorted_tok_ids + start + tid);
        }
        __syncthreads();

        if (count <= 8) {
            // Sparse register-tiled streaming GEMV: 32 quarter-warps = 32 channels.
            const int qw = tid >> 3;
            const int qlane = tid & 7;
            const int j = tile_j_base + qw;

            const int64_t g_local = (kLayout == Mxfp4GateUpLayout::Interleaved)
                                        ? (static_cast<int64_t>(j) * 2)
                                        : static_cast<int64_t>(j);
            const int64_t u_local = (kLayout == Mxfp4GateUpLayout::Interleaved)
                                        ? (static_cast<int64_t>(j) * 2 + 1)
                                        : (static_cast<int64_t>(intermediate_size) + j);
            const int64_t g_row = e64 * two_I + g_local;
            const int64_t u_row = e64 * two_I + u_local;
            const uint4* g_blk_ptr = blocks_u4 + g_row * num_blocks;
            const uint4* u_blk_ptr = blocks_u4 + u_row * num_blocks;
            const uint8_t* g_scl_ptr = gate_up_scales + g_row * num_blocks;
            const uint8_t* u_scl_ptr = gate_up_scales + u_row * num_blocks;

            float g0 = 0.0f, u0 = 0.0f;
            float g1 = 0.0f, u1 = 0.0f;
            float g2 = 0.0f, u2 = 0.0f;
            float g3 = 0.0f, u3 = 0.0f;
            float g4 = 0.0f, u4 = 0.0f;
            float g5 = 0.0f, u5 = 0.0f;
            float g6 = 0.0f, u6 = 0.0f;
            float g7 = 0.0f, u7 = 0.0f;

            #pragma unroll 1
            for (int blk = qlane; blk < num_blocks; blk += 8) {
                uint4 wg = ld_na_128b_u4(g_blk_ptr + blk);
                uint4 wu = ld_na_128b_u4(u_blk_ptr + blk);
                const float sg = dev_ue8m0_to_f32(__ldg(g_scl_ptr + blk));
                const float su = dev_ue8m0_to_f32(__ldg(u_scl_ptr + blk));

                float pg0 = 0.0f, pu0 = 0.0f;
                float pg1 = 0.0f, pu1 = 0.0f;
                float pg2 = 0.0f, pu2 = 0.0f;
                float pg3 = 0.0f, pu3 = 0.0f;
                float pg4 = 0.0f, pu4 = 0.0f;
                float pg5 = 0.0f, pu5 = 0.0f;
                float pg6 = 0.0f, pu6 = 0.0f;
                float pg7 = 0.0f, pu7 = 0.0f;

                const int blk_u4 = blk << 2;
                dev_dot8_mxfp4_2rows_c18_indexed(
                    wg.x, wu.x, x_u4_base, s_tok_ids, x_row_u4_stride, blk_u4 + 0, count,
                    pg0, pu0, pg1, pu1, pg2, pu2, pg3, pu3,
                    pg4, pu4, pg5, pu5, pg6, pu6, pg7, pu7);
                asm volatile("" : "+r"(wg.y), "+r"(wu.y));
                dev_dot8_mxfp4_2rows_c18_indexed(
                    wg.y, wu.y, x_u4_base, s_tok_ids, x_row_u4_stride, blk_u4 + 1, count,
                    pg0, pu0, pg1, pu1, pg2, pu2, pg3, pu3,
                    pg4, pu4, pg5, pu5, pg6, pu6, pg7, pu7);
                asm volatile("" : "+r"(wg.z), "+r"(wu.z));
                dev_dot8_mxfp4_2rows_c18_indexed(
                    wg.z, wu.z, x_u4_base, s_tok_ids, x_row_u4_stride, blk_u4 + 2, count,
                    pg0, pu0, pg1, pu1, pg2, pu2, pg3, pu3,
                    pg4, pu4, pg5, pu5, pg6, pu6, pg7, pu7);
                asm volatile("" : "+r"(wg.w), "+r"(wu.w));
                dev_dot8_mxfp4_2rows_c18_indexed(
                    wg.w, wu.w, x_u4_base, s_tok_ids, x_row_u4_stride, blk_u4 + 3, count,
                    pg0, pu0, pg1, pu1, pg2, pu2, pg3, pu3,
                    pg4, pu4, pg5, pu5, pg6, pu6, pg7, pu7);

                g0 = fmaf(pg0, sg, g0);
                u0 = fmaf(pu0, su, u0);
                if (count > 1) { g1 = fmaf(pg1, sg, g1); u1 = fmaf(pu1, su, u1); }
                if (count > 2) { g2 = fmaf(pg2, sg, g2); u2 = fmaf(pu2, su, u2); }
                if (count > 3) { g3 = fmaf(pg3, sg, g3); u3 = fmaf(pu3, su, u3); }
                if (count > 4) { g4 = fmaf(pg4, sg, g4); u4 = fmaf(pu4, su, u4); }
                if (count > 5) { g5 = fmaf(pg5, sg, g5); u5 = fmaf(pu5, su, u5); }
                if (count > 6) { g6 = fmaf(pg6, sg, g6); u6 = fmaf(pu6, su, u6); }
                if (count > 7) { g7 = fmaf(pg7, sg, g7); u7 = fmaf(pu7, su, u7); }
            }

            const float gb = (gate_up_bias != nullptr)
                                 ? __bfloat162float(__ldg(gate_up_bias + g_row))
                                 : 0.0f;
            const float ub = (gate_up_bias != nullptr)
                                 ? __bfloat162float(__ldg(gate_up_bias + u_row))
                                 : 0.0f;

            auto emit_sparse = [&](int c_idx, float gv, float uv) {
                gv = dev_qw_reduce_sum_f32(gv);
                uv = dev_qw_reduce_sum_f32(uv);
                if (qlane == 0) {
                    const float y = dev_mxfp4_eval_glu_f32(
                        gv + gb, uv + ub, glu_kind, swiglu_alpha, swiglu_limit, up_offset);
                    smem.epi.s_act[c_idx][qw] = __float2bfloat16_rn(y);
                }
            };
            emit_sparse(0, g0, u0);
            if (count > 1) emit_sparse(1, g1, u1);
            if (count > 2) emit_sparse(2, g2, u2);
            if (count > 3) emit_sparse(3, g3, u3);
            if (count > 4) emit_sparse(4, g4, u4);
            if (count > 5) emit_sparse(5, g5, u5);
            if (count > 6) emit_sparse(6, g6, u6);
            if (count > 7) emit_sparse(7, g7, u7);

            __syncthreads();
            const int total_u4 = count << 2; // 32 BF16 = 4 uint4 per token
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int col = idx >> 2;
                const int u4_col = idx & 3;
                uint4* dst = reinterpret_cast<uint4*>(
                    act_bf16 +
                    static_cast<int64_t>(start + col) * static_cast<int64_t>(intermediate_size) +
                    tile_j_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(smem.epi.s_act[col])[u4_col];
            }
            __syncthreads();
            continue;
        }

        // Dense path (count > 8): SM120 BF16 Tensor Core W4A16 with block-32 UE8M0 factoring.
        const int warp_id = tid >> 5;  // 0..7
        const int lane = tid & 31;
        const int group_id = lane >> 2; // 0..7
        const int t = lane & 3;         // 0..3

        int64_t n_base = 0;
        if constexpr (kLayout == Mxfp4GateUpLayout::Interleaved) {
            n_base = static_cast<int64_t>(tile_j_base) * 2 + static_cast<int64_t>(warp_id) * 8;
        } else {
            const int is_up = warp_id >> 2;
            const int sub_warp = warp_id & 3;
            n_base = static_cast<int64_t>(is_up) * static_cast<int64_t>(intermediate_size) +
                     static_cast<int64_t>(tile_j_base) + static_cast<int64_t>(sub_warp) * 8;
        }

        const int64_t w_row = e64 * two_I + n_base + group_id;
        const uint32_t* w_u32_row_ptr = blocks_u32 + w_row * (static_cast<int64_t>(num_blocks) * 4);
        const uint8_t* sc_row_ptr = gate_up_scales + w_row * num_blocks;

        const int ld_m_row = lane & 15;
        const int ld_k_off = (lane >> 4) & 1;
        const int m_swz = ld_m_row & 7;
        const uint32_t q_base = static_cast<uint32_t>(group_id << 2);
        const int num_k_steps = (num_blocks + 1) >> 1;

        // Prologue: issue async load for blocks 0..1 (BK=64) into stage 0.
        if (tid < 128) {
            const int row = tid >> 3;
            const int c = tid & 7;
            const int swz_c = c ^ (row & 7);
            const bool valid_m = (row < count);
            const bool valid_k = (c >> 2) < num_blocks;
            const int tok = valid_m ? s_tok_ids[row] : 0;
            dev_cp_async16_ca_z(
                &smem.s_x[0][row][swz_c],
                x_u4_base + static_cast<int64_t>(tok) * x_row_u4_stride + c,
                valid_m && valid_k);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        float c0 = 0.0f;
        float c1 = 0.0f;
        float c2 = 0.0f;
        float c3 = 0.0f;

        #pragma unroll 1
        for (int s = 0; s < num_k_steps; ++s) {
            const int blk0 = s << 1;
            const bool has_blk1 = (blk0 + 1 < num_blocks);
            const int cur_stage = s & 1;
            const int nxt_stage = cur_stage ^ 1;
            const bool has_next = (s + 1 < num_k_steps);

            if (has_next) {
                if (tid < 128) {
                    const int row = tid >> 3;
                    const int c = tid & 7;
                    const int swz_c = c ^ (row & 7);
                    const bool valid_m = (row < count);
                    const bool valid_k = (blk0 + 2 + (c >> 2)) < num_blocks;
                    const int tok = valid_m ? s_tok_ids[row] : 0;
                    dev_cp_async16_ca_z(
                        &smem.s_x[nxt_stage][row][swz_c],
                        x_u4_base + static_cast<int64_t>(tok) * x_row_u4_stride +
                            static_cast<int64_t>(blk0 + 2) * 4 + c,
                        valid_m && valid_k);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            // Load 32B MXFP4 block pair (8B per lane across the 4-lane quad) and row scales.
            uint2 my_w = make_uint2(0u, 0u);
            if (has_blk1 || t < 2) {
                my_w = ld_na_128b_u2(w_u32_row_ptr + blk0 * 4 + (t << 1));
            }
            uint32_t my_sc_pack = 0x7F7Fu;
            if (t == 0) {
                const uint32_t s0 = static_cast<uint32_t>(__ldg(sc_row_ptr + blk0));
                const uint32_t s1 =
                    has_blk1 ? static_cast<uint32_t>(__ldg(sc_row_ptr + blk0 + 1)) : 127u;
                my_sc_pack = s0 | (s1 << 8);
            }
            const uint32_t row_sc_pack = __shfl_sync(0xFFFFFFFFu, my_sc_pack, q_base);
            const uint32_t e0 = row_sc_pack & 0xFFu;
            const uint32_t e1 = (row_sc_pack >> 8) & 0xFFu;
            const bool fast_scale = __all_sync(
                0xFFFFFFFFu,
                dev_ue8m0_can_prescale_bf16(e0) && dev_ue8m0_can_prescale_bf16(e1));

            const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 0u);
            const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 0u);
            const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 1u);
            const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 1u);
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            dev_unpack_e2m1_u32_to_bf16x2x4(
                dev_pack_mxfp4_quad_bytes(a0, a1, a2, a3, t), b0_lo, b1_lo, b0_hi, b1_hi);
            if (fast_scale) {
                dev_scale_bf16x2x4(
                    dev_ue8m0_prescale_bf16x2(e0), b0_lo, b1_lo, b0_hi, b1_hi);
            }

            if (has_next) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            uint32_t x0, x1, x2, x3;
            if (__builtin_expect(fast_scale, 1)) {
                ldmatrix_x4_b16(x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][ld_k_off ^ m_swz]);
                mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_lo, b1_lo);
                ldmatrix_x4_b16(
                    x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(2 + ld_k_off) ^ m_swz]);
                mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_hi, b1_hi);
                if (has_blk1) {
                    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 2u);
                    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 2u);
                    const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 3u);
                    const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 3u);
                    dev_unpack_e2m1_u32_to_bf16x2x4(
                        dev_pack_mxfp4_quad_bytes(v0, v1, v2, v3, t), b0_lo, b1_lo, b0_hi, b1_hi);
                    dev_scale_bf16x2x4(
                        dev_ue8m0_prescale_bf16x2(e1), b0_lo, b1_lo, b0_hi, b1_hi);
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(4 + ld_k_off) ^ m_swz]);
                    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_lo, b1_lo);
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(6 + ld_k_off) ^ m_swz]);
                    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_hi, b1_hi);
                }
            } else {
                const uint32_t sc_e = __shfl_sync(0xFFFFFFFFu, my_sc_pack, t << 3);
                const uint32_t sc_o = __shfl_sync(0xFFFFFFFFu, my_sc_pack, (t << 3) | 4);
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                ldmatrix_x4_b16(x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][ld_k_off ^ m_swz]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_lo, b1_lo);
                ldmatrix_x4_b16(
                    x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(2 + ld_k_off) ^ m_swz]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_hi, b1_hi);
                const float se0 = dev_ue8m0_to_f32(static_cast<uint8_t>(sc_e & 0xFFu));
                const float so0 = dev_ue8m0_to_f32(static_cast<uint8_t>(sc_o & 0xFFu));
                c0 = fmaf(t0, se0, c0);
                c1 = fmaf(t1, so0, c1);
                c2 = fmaf(t2, se0, c2);
                c3 = fmaf(t3, so0, c3);
                if (has_blk1) {
                    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 2u);
                    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 2u);
                    const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 3u);
                    const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 3u);
                    dev_unpack_e2m1_u32_to_bf16x2x4(
                        dev_pack_mxfp4_quad_bytes(v0, v1, v2, v3, t), b0_lo, b1_lo, b0_hi, b1_hi);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(4 + ld_k_off) ^ m_swz]);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_lo, b1_lo);
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(6 + ld_k_off) ^ m_swz]);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_hi, b1_hi);
                    const float se1 = dev_ue8m0_to_f32(static_cast<uint8_t>((sc_e >> 8) & 0xFFu));
                    const float so1 = dev_ue8m0_to_f32(static_cast<uint8_t>((sc_o >> 8) & 0xFFu));
                    c0 = fmaf(t0, se1, c0);
                    c1 = fmaf(t1, so1, c1);
                    c2 = fmaf(t2, se1, c2);
                    c3 = fmaf(t3, so1, c3);
                }
            }

            if (has_next) {
                __syncthreads();
            }
        }

        // Epilogue: reuse SMEM union for coalesced 128-bit BF16 output stores.
        __syncthreads();

        const int m0 = group_id;
        const int m1 = group_id + 8;

        if constexpr (kLayout == Mxfp4GateUpLayout::Interleaved) {
            // Zero-shuffle fused GLU: (c0, c1) = (gate, up) for row m0; (c2, c3) for m1.
            const int j_local = warp_id * 4 + t;
            const int64_t g_row = e64 * two_I + static_cast<int64_t>(tile_j_base + j_local) * 2;
            if (gate_up_bias != nullptr) {
                const float gb = __bfloat162float(__ldg(gate_up_bias + g_row));
                const float ub = __bfloat162float(__ldg(gate_up_bias + g_row + 1));
                c0 += gb;
                c1 += ub;
                c2 += gb;
                c3 += ub;
            }
            if (m0 < count) {
                smem.epi.s_act[m0][j_local] = __float2bfloat16_rn(
                    dev_mxfp4_eval_glu_f32(c0, c1, glu_kind, swiglu_alpha, swiglu_limit, up_offset));
            }
            if (m1 < count) {
                smem.epi.s_act[m1][j_local] = __float2bfloat16_rn(
                    dev_mxfp4_eval_glu_f32(c2, c3, glu_kind, swiglu_alpha, swiglu_limit, up_offset));
            }
        } else {
            const int is_up = warp_id >> 2;
            const int sub_warp = warp_id & 3;
            const int j0 = sub_warp * 8 + t * 2;
            const int j1 = j0 + 1;
            const int64_t b_row0 = e64 * two_I + n_base + t * 2;
            if (gate_up_bias != nullptr) {
                const float b0 = __bfloat162float(__ldg(gate_up_bias + b_row0));
                const float b1 = __bfloat162float(__ldg(gate_up_bias + b_row0 + 1));
                c0 += b0;
                c1 += b1;
                c2 += b0;
                c3 += b1;
            }
            if (is_up) {
                if (m0 < count) {
                    smem.epi.s_up[m0][j0] = c0;
                    smem.epi.s_up[m0][j1] = c1;
                }
                if (m1 < count) {
                    smem.epi.s_up[m1][j0] = c2;
                    smem.epi.s_up[m1][j1] = c3;
                }
            }
            __syncthreads();
            if (!is_up) {
                if (m0 < count) {
                    smem.epi.s_act[m0][j0] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                        c0, smem.epi.s_up[m0][j0], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                    smem.epi.s_act[m0][j1] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                        c1, smem.epi.s_up[m0][j1], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                }
                if (m1 < count) {
                    smem.epi.s_act[m1][j0] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                        c2, smem.epi.s_up[m1][j0], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                    smem.epi.s_act[m1][j1] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                        c3, smem.epi.s_up[m1][j1], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                }
            }
        }
        __syncthreads();

        const int total_u4 = count << 2;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int col = idx >> 2;
            const int u4_col = idx & 3;
            uint4* dst = reinterpret_cast<uint4*>(
                act_bf16 +
                static_cast<int64_t>(start + col) * static_cast<int64_t>(intermediate_size) +
                tile_j_base);
            dst[u4_col] = reinterpret_cast<const uint4*>(smem.epi.s_act[col])[u4_col];
        }
        __syncthreads();
    }

    pdl_trigger_launch();
}

// ============================================================================
// Regime 2: Grouped Down+Bias Kernel (64 hidden channels / CTA)
//   - count <= 8: register-tiled streaming GEMV (2 rows per quarter-warp)
//   - count >  8: double-buffered cp.async + SM120 BF16 TC W4A16 MMA
// ============================================================================

template <typename OutT>
__global__ void __launch_bounds__(256, 2) mxfp4_moe_grouped_down_kernel(
    const __nv_bfloat16* __restrict__ act_bf16,
    const uint8_t* __restrict__ down_blocks,
    const uint8_t* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ down_bias,
    const int32_t* __restrict__ num_tiles_ptr,
    const Mxfp4MoeTile* __restrict__ tiles,
    OutT* __restrict__ down_partials,
    int hidden_size,
    int intermediate_size) {
    pdl_wait_primary();

    const int num_tiles = ld_ca_i32(num_tiles_ptr);
    const int tile_h_base = static_cast<int>(blockIdx.x) * 64;
    if (tile_h_base >= hidden_size) {
        pdl_trigger_launch();
        return;
    }
    const int valid_cols =
        (hidden_size - tile_h_base < 64) ? (hidden_size - tile_h_base) : 64;

    __shared__ __align__(16) union {
        uint4 s_x[2][16][8];
        OutT s_out[16][64];
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int num_blocks = intermediate_size >> 5;
    const int64_t act_row_u4_stride = static_cast<int64_t>(intermediate_size >> 3);
    const uint4* act_u4_base = reinterpret_cast<const uint4*>(act_bf16);
    const uint4* blocks_u4 = reinterpret_cast<const uint4*>(down_blocks);
    const uint32_t* blocks_u32 = reinterpret_cast<const uint32_t*>(down_blocks);

    for (int tile_idx = static_cast<int>(blockIdx.y);
         tile_idx < num_tiles;
         tile_idx += static_cast<int>(gridDim.y)) {
        const uint4 raw_tile = ld_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
        const int expert_id = static_cast<int>(raw_tile.x);
        const int start = static_cast<int>(raw_tile.y);
        const int count = static_cast<int>(raw_tile.z);
        const int64_t e64 = static_cast<int64_t>(expert_id);
        const uint4* x0_u4 = act_u4_base + static_cast<int64_t>(start) * act_row_u4_stride;

        if (count <= 8) {
            const int qw = tid >> 3;   // 0..31 quarter-warps x 2 rows = 64 rows
            const int qlane = tid & 7; // 0..7
            const int local_h0 = qw << 1;
            const int h0 = tile_h_base + local_h0;

            if (h0 < hidden_size) {
                const int64_t r0 = e64 * static_cast<int64_t>(hidden_size) + h0;
                const int64_t r1 = r0 + 1;
                const uint4* w0_ptr = blocks_u4 + r0 * num_blocks;
                const uint4* w1_ptr = blocks_u4 + r1 * num_blocks;
                const uint8_t* s0_ptr = down_scales + r0 * num_blocks;
                const uint8_t* s1_ptr = down_scales + r1 * num_blocks;

                float a0 = 0.0f, b0 = 0.0f;
                float a1 = 0.0f, b1 = 0.0f;
                float a2 = 0.0f, b2 = 0.0f;
                float a3 = 0.0f, b3 = 0.0f;
                float a4 = 0.0f, b4 = 0.0f;
                float a5 = 0.0f, b5 = 0.0f;
                float a6 = 0.0f, b6 = 0.0f;
                float a7 = 0.0f, b7 = 0.0f;

                #pragma unroll 1
                for (int blk = qlane; blk < num_blocks; blk += 8) {
                    uint4 w0 = ld_na_128b_u4(w0_ptr + blk);
                    uint4 w1 = ld_na_128b_u4(w1_ptr + blk);
                    const float sc0 = dev_ue8m0_to_f32(__ldg(s0_ptr + blk));
                    const float sc1 = dev_ue8m0_to_f32(__ldg(s1_ptr + blk));

                    float pa0 = 0.0f, pb0 = 0.0f;
                    float pa1 = 0.0f, pb1 = 0.0f;
                    float pa2 = 0.0f, pb2 = 0.0f;
                    float pa3 = 0.0f, pb3 = 0.0f;
                    float pa4 = 0.0f, pb4 = 0.0f;
                    float pa5 = 0.0f, pb5 = 0.0f;
                    float pa6 = 0.0f, pb6 = 0.0f;
                    float pa7 = 0.0f, pb7 = 0.0f;

                    const int blk_u4 = blk << 2;
                    dev_dot8_mxfp4_2rows_c18_contig(
                        w0.x, w1.x, x0_u4, act_row_u4_stride, blk_u4 + 0, count,
                        pa0, pb0, pa1, pb1, pa2, pb2, pa3, pb3,
                        pa4, pb4, pa5, pb5, pa6, pb6, pa7, pb7);
                    asm volatile("" : "+r"(w0.y), "+r"(w1.y));
                    dev_dot8_mxfp4_2rows_c18_contig(
                        w0.y, w1.y, x0_u4, act_row_u4_stride, blk_u4 + 1, count,
                        pa0, pb0, pa1, pb1, pa2, pb2, pa3, pb3,
                        pa4, pb4, pa5, pb5, pa6, pb6, pa7, pb7);
                    asm volatile("" : "+r"(w0.z), "+r"(w1.z));
                    dev_dot8_mxfp4_2rows_c18_contig(
                        w0.z, w1.z, x0_u4, act_row_u4_stride, blk_u4 + 2, count,
                        pa0, pb0, pa1, pb1, pa2, pb2, pa3, pb3,
                        pa4, pb4, pa5, pb5, pa6, pb6, pa7, pb7);
                    asm volatile("" : "+r"(w0.w), "+r"(w1.w));
                    dev_dot8_mxfp4_2rows_c18_contig(
                        w0.w, w1.w, x0_u4, act_row_u4_stride, blk_u4 + 3, count,
                        pa0, pb0, pa1, pb1, pa2, pb2, pa3, pb3,
                        pa4, pb4, pa5, pb5, pa6, pb6, pa7, pb7);

                    a0 = fmaf(pa0, sc0, a0);
                    b0 = fmaf(pb0, sc1, b0);
                    if (count > 1) { a1 = fmaf(pa1, sc0, a1); b1 = fmaf(pb1, sc1, b1); }
                    if (count > 2) { a2 = fmaf(pa2, sc0, a2); b2 = fmaf(pb2, sc1, b2); }
                    if (count > 3) { a3 = fmaf(pa3, sc0, a3); b3 = fmaf(pb3, sc1, b3); }
                    if (count > 4) { a4 = fmaf(pa4, sc0, a4); b4 = fmaf(pb4, sc1, b4); }
                    if (count > 5) { a5 = fmaf(pa5, sc0, a5); b5 = fmaf(pb5, sc1, b5); }
                    if (count > 6) { a6 = fmaf(pa6, sc0, a6); b6 = fmaf(pb6, sc1, b6); }
                    if (count > 7) { a7 = fmaf(pa7, sc0, a7); b7 = fmaf(pb7, sc1, b7); }
                }

                const float bias0 = (down_bias != nullptr)
                                        ? __bfloat162float(__ldg(down_bias + r0))
                                        : 0.0f;
                const float bias1 = (down_bias != nullptr)
                                        ? __bfloat162float(__ldg(down_bias + r1))
                                        : 0.0f;

                auto emit_dn = [&](int c_idx, float v0, float v1) {
                    v0 = dev_qw_reduce_sum_f32(v0);
                    v1 = dev_qw_reduce_sum_f32(v1);
                    if (qlane == 0) {
                        if constexpr (std::is_same_v<OutT, float>) {
                            smem.s_out[c_idx][local_h0 + 0] = v0 + bias0;
                            smem.s_out[c_idx][local_h0 + 1] = v1 + bias1;
                        } else {
                            smem.s_out[c_idx][local_h0 + 0] = __float2bfloat16_rn(v0 + bias0);
                            smem.s_out[c_idx][local_h0 + 1] = __float2bfloat16_rn(v1 + bias1);
                        }
                    }
                };
                emit_dn(0, a0, b0);
                if (count > 1) emit_dn(1, a1, b1);
                if (count > 2) emit_dn(2, a2, b2);
                if (count > 3) emit_dn(3, a3, b3);
                if (count > 4) emit_dn(4, a4, b4);
                if (count > 5) emit_dn(5, a5, b5);
                if (count > 6) emit_dn(6, a6, b6);
                if (count > 7) emit_dn(7, a7, b7);
            }

            __syncthreads();
            if constexpr (std::is_same_v<OutT, float>) {
                const int vec_per_row = valid_cols >> 2;
                const int total_f4 = count * vec_per_row;
                for (int idx = tid; idx < total_f4; idx += 256) {
                    const int col = idx / vec_per_row;
                    const int f4_col = idx - col * vec_per_row;
                    float4* dst = reinterpret_cast<float4*>(
                        down_partials +
                        static_cast<int64_t>(start + col) * static_cast<int64_t>(hidden_size) +
                        tile_h_base);
                    dst[f4_col] = reinterpret_cast<const float4*>(smem.s_out[col])[f4_col];
                }
            } else {
                const int vec_per_row = valid_cols >> 3;
                const int total_u4 = count * vec_per_row;
                for (int idx = tid; idx < total_u4; idx += 256) {
                    const int col = idx / vec_per_row;
                    const int u4_col = idx - col * vec_per_row;
                    uint4* dst = reinterpret_cast<uint4*>(
                        down_partials +
                        static_cast<int64_t>(start + col) * static_cast<int64_t>(hidden_size) +
                        tile_h_base);
                    dst[u4_col] = reinterpret_cast<const uint4*>(smem.s_out[col])[u4_col];
                }
            }
            __syncthreads();
            continue;
        }

        // Dense path (count > 8): SM120 BF16 Tensor Core W4A16 with block-32 UE8M0 factoring.
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int group_id = lane >> 2;
        const int t = lane & 3;
        const int n_local = warp_id * 8;
        const bool warp_active = (n_local < valid_cols);

        const int64_t w_row =
            e64 * static_cast<int64_t>(hidden_size) + tile_h_base + n_local + group_id;
        const uint32_t* w_u32_row_ptr =
            blocks_u32 + w_row * (static_cast<int64_t>(num_blocks) * 4);
        const uint8_t* sc_row_ptr = down_scales + w_row * num_blocks;

        const int ld_m_row = lane & 15;
        const int ld_k_off = (lane >> 4) & 1;
        const int m_swz = ld_m_row & 7;
        const uint32_t q_base = static_cast<uint32_t>(group_id << 2);
        const int num_k_steps = (num_blocks + 1) >> 1;

        // Prologue: issue async load for blocks 0..1 (BK=64) into stage 0.
        if (tid < 128) {
            const int row = tid >> 3;
            const int c = tid & 7;
            const int swz_c = c ^ (row & 7);
            const bool valid_m = (row < count);
            const bool valid_k = (c >> 2) < num_blocks;
            const int row_safe = valid_m ? row : 0;
            dev_cp_async16_ca_z(
                &smem.s_x[0][row][swz_c],
                x0_u4 + static_cast<int64_t>(row_safe) * act_row_u4_stride + c,
                valid_m && valid_k);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        float c0 = 0.0f;
        float c1 = 0.0f;
        float c2 = 0.0f;
        float c3 = 0.0f;

        #pragma unroll 1
        for (int s = 0; s < num_k_steps; ++s) {
            const int blk0 = s << 1;
            const bool has_blk1 = (blk0 + 1 < num_blocks);
            const int cur_stage = s & 1;
            const int nxt_stage = cur_stage ^ 1;
            const bool has_next = (s + 1 < num_k_steps);

            if (has_next) {
                if (tid < 128) {
                    const int row = tid >> 3;
                    const int c = tid & 7;
                    const int swz_c = c ^ (row & 7);
                    const bool valid_m = (row < count);
                    const bool valid_k = (blk0 + 2 + (c >> 2)) < num_blocks;
                    const int row_safe = valid_m ? row : 0;
                    dev_cp_async16_ca_z(
                        &smem.s_x[nxt_stage][row][swz_c],
                        x0_u4 + static_cast<int64_t>(row_safe) * act_row_u4_stride +
                            static_cast<int64_t>(blk0 + 2) * 4 + c,
                        valid_m && valid_k);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }

            uint2 my_w = make_uint2(0u, 0u);
            uint32_t my_sc_pack = 0x7F7Fu;
            uint32_t b0_lo = 0u, b1_lo = 0u, b0_hi = 0u, b1_hi = 0u;
            uint32_t e1 = 127u;
            bool fast_scale = true;
            if (warp_active) {
                if (has_blk1 || t < 2) {
                    my_w = ld_na_128b_u2(w_u32_row_ptr + blk0 * 4 + (t << 1));
                }
                if (t == 0) {
                    const uint32_t s0 = static_cast<uint32_t>(__ldg(sc_row_ptr + blk0));
                    const uint32_t s1 =
                        has_blk1 ? static_cast<uint32_t>(__ldg(sc_row_ptr + blk0 + 1)) : 127u;
                    my_sc_pack = s0 | (s1 << 8);
                }
                const uint32_t row_sc_pack = __shfl_sync(0xFFFFFFFFu, my_sc_pack, q_base);
                const uint32_t e0 = row_sc_pack & 0xFFu;
                e1 = (row_sc_pack >> 8) & 0xFFu;
                fast_scale = __all_sync(
                    0xFFFFFFFFu,
                    dev_ue8m0_can_prescale_bf16(e0) && dev_ue8m0_can_prescale_bf16(e1));
                const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 0u);
                const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 0u);
                const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 1u);
                const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 1u);
                dev_unpack_e2m1_u32_to_bf16x2x4(
                    dev_pack_mxfp4_quad_bytes(a0, a1, a2, a3, t), b0_lo, b1_lo, b0_hi, b1_hi);
                if (fast_scale) {
                    dev_scale_bf16x2x4(
                        dev_ue8m0_prescale_bf16x2(e0), b0_lo, b1_lo, b0_hi, b1_hi);
                }
            }

            if (has_next) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            if (warp_active) {
                uint32_t x0, x1, x2, x3;
                if (__builtin_expect(fast_scale, 1)) {
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][ld_k_off ^ m_swz]);
                    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_lo, b1_lo);
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(2 + ld_k_off) ^ m_swz]);
                    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_hi, b1_hi);
                    if (has_blk1) {
                        const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 2u);
                        const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 2u);
                        const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 3u);
                        const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 3u);
                        dev_unpack_e2m1_u32_to_bf16x2x4(
                            dev_pack_mxfp4_quad_bytes(v0, v1, v2, v3, t),
                            b0_lo, b1_lo, b0_hi, b1_hi);
                        dev_scale_bf16x2x4(
                            dev_ue8m0_prescale_bf16x2(e1), b0_lo, b1_lo, b0_hi, b1_hi);
                        ldmatrix_x4_b16(
                            x0, x1, x2, x3,
                            &smem.s_x[cur_stage][ld_m_row][(4 + ld_k_off) ^ m_swz]);
                        mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_lo, b1_lo);
                        ldmatrix_x4_b16(
                            x0, x1, x2, x3,
                            &smem.s_x[cur_stage][ld_m_row][(6 + ld_k_off) ^ m_swz]);
                        mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0, x1, x2, x3, b0_hi, b1_hi);
                    }
                } else {
                    const uint32_t sc_e = __shfl_sync(0xFFFFFFFFu, my_sc_pack, t << 3);
                    const uint32_t sc_o = __shfl_sync(0xFFFFFFFFu, my_sc_pack, (t << 3) | 4);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][ld_k_off ^ m_swz]);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_lo, b1_lo);
                    ldmatrix_x4_b16(
                        x0, x1, x2, x3, &smem.s_x[cur_stage][ld_m_row][(2 + ld_k_off) ^ m_swz]);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_hi, b1_hi);
                    const float se0 = dev_ue8m0_to_f32(static_cast<uint8_t>(sc_e & 0xFFu));
                    const float so0 = dev_ue8m0_to_f32(static_cast<uint8_t>(sc_o & 0xFFu));
                    c0 = fmaf(t0, se0, c0);
                    c1 = fmaf(t1, so0, c1);
                    c2 = fmaf(t2, se0, c2);
                    c3 = fmaf(t3, so0, c3);
                    if (has_blk1) {
                        const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 2u);
                        const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 2u);
                        const uint32_t v2 = __shfl_sync(0xFFFFFFFFu, my_w.x, q_base | 3u);
                        const uint32_t v3 = __shfl_sync(0xFFFFFFFFu, my_w.y, q_base | 3u);
                        dev_unpack_e2m1_u32_to_bf16x2x4(
                            dev_pack_mxfp4_quad_bytes(v0, v1, v2, v3, t),
                            b0_lo, b1_lo, b0_hi, b1_hi);
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                        ldmatrix_x4_b16(
                            x0, x1, x2, x3,
                            &smem.s_x[cur_stage][ld_m_row][(4 + ld_k_off) ^ m_swz]);
                        mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_lo, b1_lo);
                        ldmatrix_x4_b16(
                            x0, x1, x2, x3,
                            &smem.s_x[cur_stage][ld_m_row][(6 + ld_k_off) ^ m_swz]);
                        mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_hi, b1_hi);
                        const float se1 =
                            dev_ue8m0_to_f32(static_cast<uint8_t>((sc_e >> 8) & 0xFFu));
                        const float so1 =
                            dev_ue8m0_to_f32(static_cast<uint8_t>((sc_o >> 8) & 0xFFu));
                        c0 = fmaf(t0, se1, c0);
                        c1 = fmaf(t1, so1, c1);
                        c2 = fmaf(t2, se1, c2);
                        c3 = fmaf(t3, so1, c3);
                    }
                }
            }

            if (has_next) {
                __syncthreads();
            }
        }

        __syncthreads();

        if (warp_active) {
            const int r0_local = n_local + t * 2;
            const int r1_local = r0_local + 1;
            const int m0 = group_id;
            const int m1 = group_id + 8;

            if (down_bias != nullptr) {
                const int64_t b_base =
                    e64 * static_cast<int64_t>(hidden_size) + tile_h_base + r0_local;
                const float b0 = __bfloat162float(__ldg(down_bias + b_base));
                const float b1 = __bfloat162float(__ldg(down_bias + b_base + 1));
                c0 += b0;
                c1 += b1;
                c2 += b0;
                c3 += b1;
            }

            if constexpr (std::is_same_v<OutT, float>) {
                if (m0 < count) {
                    smem.s_out[m0][r0_local] = c0;
                    smem.s_out[m0][r1_local] = c1;
                }
                if (m1 < count) {
                    smem.s_out[m1][r0_local] = c2;
                    smem.s_out[m1][r1_local] = c3;
                }
            } else {
                if (m0 < count) {
                    smem.s_out[m0][r0_local] = __float2bfloat16_rn(c0);
                    smem.s_out[m0][r1_local] = __float2bfloat16_rn(c1);
                }
                if (m1 < count) {
                    smem.s_out[m1][r0_local] = __float2bfloat16_rn(c2);
                    smem.s_out[m1][r1_local] = __float2bfloat16_rn(c3);
                }
            }
        }
        __syncthreads();

        if constexpr (std::is_same_v<OutT, float>) {
            const int vec_per_row = valid_cols >> 2;
            const int total_f4 = count * vec_per_row;
            for (int idx = tid; idx < total_f4; idx += 256) {
                const int col = idx / vec_per_row;
                const int f4_col = idx - col * vec_per_row;
                float4* dst = reinterpret_cast<float4*>(
                    down_partials +
                    static_cast<int64_t>(start + col) * static_cast<int64_t>(hidden_size) +
                    tile_h_base);
                dst[f4_col] = reinterpret_cast<const float4*>(smem.s_out[col])[f4_col];
            }
        } else {
            const int vec_per_row = valid_cols >> 3;
            const int total_u4 = count * vec_per_row;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int col = idx / vec_per_row;
                const int u4_col = idx - col * vec_per_row;
                uint4* dst = reinterpret_cast<uint4*>(
                    down_partials +
                    static_cast<int64_t>(start + col) * static_cast<int64_t>(hidden_size) +
                    tile_h_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(smem.s_out[col])[u4_col];
            }
        }
        __syncthreads();
    }

    pdl_trigger_launch();
}

// ============================================================================
// Regime 2B: High-Throughput Prefill W4A16 BF16 Tensor Core Kernels
//   - Block tile: kBlockM in {32, 64}, BN = 128 raw rows, BK = 128 (4 MXFP4 blocks)
//   - Warp layout: 8 warps (1 x 8); each warp computes (kMaxMmaM x 2) m16n8 tiles
//   - 2-stage cp.async pipeline for activations (XOR-swizzled, 32 KiB SMEM for BM=64 ->
//     3 CTAs/SM = 24 warps/SM on SM120 with half the barriers of BK=64)
//   - 64B coalesced streaming weight loads (uint4/lane across 4-lane quad)
//   - Peeled K-tail (num_blocks & 3) removes tail branches from the hot main loop
//   - Pure byte-permute (PRMT) E2M1 -> BF16x2 unpack + exact UE8M0 BF16 pre-scaling
//     (with exact FP32 post-scale fallback when any lane exponent is < 2 or > 250)
//   - Strict IEEE FP32 accumulation (zero TF32)
// ============================================================================

template <bool kSplitHalf, int kRows>
struct PrefillGuEpiSmem {
    __nv_bfloat16 s_act[kRows][64];
};

template <int kRows>
struct PrefillGuEpiSmem<true, kRows> {
    float s_up[kRows][65];
    __nv_bfloat16 s_act[kRows][64];
};

// Issue async 16B loads for one [active_rows, 128] BF16 stage with XOR bank swizzle.
template <int kMaxMmaM, bool kIndexed, bool kCheckK>
__device__ __forceinline__ void dev_prefill_cp_async_a_bk128(
    uint4 (&s_x)[2][kMaxMmaM * 16][16],
    int stage,
    const uint4* __restrict__ x_base,
    int64_t x_row_u4_stride,
    const int32_t* __restrict__ s_tok_ids,
    int blk_base,
    int num_blocks,
    int count,
    int active_rows,
    int tid) noexcept {
    const int total_u4 = active_rows << 4; // 16 uint4 = 128 BF16 per row
    const int blk_u4 = blk_base << 2;
    for (int idx = tid; idx < total_u4; idx += 256) {
        const int row = idx >> 4;
        const int col = idx & 15;
        const int swz_col = (col & 8) | ((col & 7) ^ (row & 7));
        const bool valid_m = (row < count);
        const bool valid = kCheckK ? (valid_m && ((blk_base + (col >> 2)) < num_blocks)) : valid_m;
        const int src_row = kIndexed ? (valid ? s_tok_ids[row] : 0)
                                     : (valid ? row : 0);
        dev_cp_async16_ca_z(
            &s_x[stage][row][swz_col],
            x_base + static_cast<int64_t>(src_row) * x_row_u4_stride + blk_u4 + col,
            valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Execute one exact FP32 post-scaled 32-element block (both N=8 tiles) for fallback or K-tail.
template <int kMaxMmaM>
__device__ __forceinline__ void dev_prefill_bk128_postscale_block(
    const uint4 (&s_x)[2][kMaxMmaM * 16][16],
    int cur_stage,
    int kb,
    const uint4& my_w0,
    const uint4& my_w1,
    uint32_t my_sc0,
    uint32_t my_sc1,
    uint32_t q_base,
    int m_tiles,
    int ld_row16,
    int ld_k_off,
    int t,
    float (&c)[kMaxMmaM][4],
    float (&d)[kMaxMmaM][4]) noexcept {
    const int col_hi_bit = (kb & 2) << 2;
    const int col_lo_base = (kb & 1) << 2;
    const uint32_t kb_u = static_cast<uint32_t>(kb);
    {
        const float se = dev_ue8m0_to_f32(
            static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, my_sc0, (t << 3) | kb)));
        const float so = dev_ue8m0_to_f32(
            static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, my_sc0, ((t << 3) | 4) | kb)));
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, my_w0.x, q_base | kb_u);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, my_w0.y, q_base | kb_u);
        const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, my_w0.z, q_base | kb_u);
        const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, my_w0.w, q_base | kb_u);
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        dev_unpack_e2m1_u32_to_bf16x2x4(
            dev_pack_mxfp4_quad_bytes(a0, a1, a2, a3, t), b0_lo, b1_lo, b0_hi, b1_hi);
        #pragma unroll
        for (int m = 0; m < kMaxMmaM; ++m) {
            if (m < m_tiles) {
                const int mr = m * 16 + ld_row16;
                uint32_t x0, x1, x2, x3;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                ldmatrix_x4_b16(
                    x0, x1, x2, x3,
                    &s_x[cur_stage][mr][col_hi_bit | ((col_lo_base + ld_k_off) ^ (mr & 7))]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_lo, b1_lo);
                ldmatrix_x4_b16(
                    x0, x1, x2, x3,
                    &s_x[cur_stage][mr][col_hi_bit | ((col_lo_base + 2 + ld_k_off) ^ (mr & 7))]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_hi, b1_hi);
                c[m][0] = fmaf(t0, se, c[m][0]);
                c[m][1] = fmaf(t1, so, c[m][1]);
                c[m][2] = fmaf(t2, se, c[m][2]);
                c[m][3] = fmaf(t3, so, c[m][3]);
            }
        }
    }
    {
        const float se = dev_ue8m0_to_f32(
            static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, my_sc1, (t << 3) | kb)));
        const float so = dev_ue8m0_to_f32(
            static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, my_sc1, ((t << 3) | 4) | kb)));
        const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, my_w1.x, q_base | kb_u);
        const uint32_t u1 = __shfl_sync(0xFFFFFFFFu, my_w1.y, q_base | kb_u);
        const uint32_t u2 = __shfl_sync(0xFFFFFFFFu, my_w1.z, q_base | kb_u);
        const uint32_t u3 = __shfl_sync(0xFFFFFFFFu, my_w1.w, q_base | kb_u);
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        dev_unpack_e2m1_u32_to_bf16x2x4(
            dev_pack_mxfp4_quad_bytes(u0, u1, u2, u3, t), b0_lo, b1_lo, b0_hi, b1_hi);
        #pragma unroll
        for (int m = 0; m < kMaxMmaM; ++m) {
            if (m < m_tiles) {
                const int mr = m * 16 + ld_row16;
                uint32_t x0, x1, x2, x3;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                ldmatrix_x4_b16(
                    x0, x1, x2, x3,
                    &s_x[cur_stage][mr][col_hi_bit | ((col_lo_base + ld_k_off) ^ (mr & 7))]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_lo, b1_lo);
                ldmatrix_x4_b16(
                    x0, x1, x2, x3,
                    &s_x[cur_stage][mr][col_hi_bit | ((col_lo_base + 2 + ld_k_off) ^ (mr & 7))]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, x0, x1, x2, x3, b0_hi, b1_hi);
                d[m][0] = fmaf(t0, se, d[m][0]);
                d[m][1] = fmaf(t1, so, d[m][1]);
                d[m][2] = fmaf(t2, se, d[m][2]);
                d[m][3] = fmaf(t3, so, d[m][3]);
            }
        }
    }
}

// Run one BK=128 2-stage prefill K-loop for up to kMaxMmaM M-tiles x 2 N=8 tiles per warp.
// Peels the trailing (num_blocks & 3) remainder outside the main loop so every hot iteration
// issues unconditional 16B weight loads and zero tail branches at <= 80 regs (3 CTAs/SM, STACK:0).
template <int kMaxMmaM, bool kIndexed, bool kFullN>
__device__ __forceinline__ void dev_prefill_w4a16_kloop_bk128(
    uint4 (&s_x)[2][kMaxMmaM * 16][16],
    const uint4* __restrict__ x_base,
    int64_t x_row_u4_stride,
    const int32_t* __restrict__ s_tok_ids,
    const uint4* __restrict__ w0_u4_row,
    const uint8_t* __restrict__ sc0_row,
    bool warp_active,
    int num_blocks,
    int count,
    int tid,
    int group_id,
    int t,
    float (&c)[kMaxMmaM][4],
    float (&d)[kMaxMmaM][4]) noexcept {
    const int full_steps = num_blocks >> 2;
    const int rem_blocks = num_blocks & 3;
    const int m_tiles = (count + 15) >> 4;
    const int active_rows = m_tiles << 4;
    const int ld_m_row = (group_id << 2) | t;
    const int ld_row16 = ld_m_row & 15;
    const int ld_k_off = (ld_m_row >> 4) & 1;
    const uint32_t q_base = static_cast<uint32_t>(group_id << 2);
    const int64_t row_n1_off = static_cast<int64_t>(num_blocks) << 3;

    // Prologue: enqueue stage 0 (either first full BK=128 chunk or sole tail chunk).
    if (full_steps > 0) {
        dev_prefill_cp_async_a_bk128<kMaxMmaM, kIndexed, false>(
            s_x, 0, x_base, x_row_u4_stride, s_tok_ids, 0, num_blocks, count, active_rows, tid);
    } else if (rem_blocks > 0) {
        dev_prefill_cp_async_a_bk128<kMaxMmaM, kIndexed, true>(
            s_x, 0, x_base, x_row_u4_stride, s_tok_ids, 0, num_blocks, count, active_rows, tid);
    }

    #pragma unroll 1
    for (int s = 0; s < full_steps; ++s) {
        const int blk0 = s << 2;
        const int cur_stage = s & 1;
        const bool has_next_full = (s + 1 < full_steps);
        const bool has_next_any = has_next_full || (rem_blocks > 0);

        if (has_next_full) {
            dev_prefill_cp_async_a_bk128<kMaxMmaM, kIndexed, false>(
                s_x, cur_stage ^ 1, x_base, x_row_u4_stride, s_tok_ids,
                blk0 + 4, num_blocks, count, active_rows, tid);
        } else if (rem_blocks > 0) {
            dev_prefill_cp_async_a_bk128<kMaxMmaM, kIndexed, true>(
                s_x, cur_stage ^ 1, x_base, x_row_u4_stride, s_tok_ids,
                blk0 + 4, num_blocks, count, active_rows, tid);
        }

        uint4 my_w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 my_w1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t my_sc0 = 127u;
        uint32_t my_sc1 = 127u;

        if (kFullN || warp_active) {
            my_w0 = ld_na_128b_u4(w0_u4_row + blk0 + t);
            my_w1 = ld_na_128b_u4((w0_u4_row + row_n1_off) + blk0 + t);
            my_sc0 = static_cast<uint32_t>(__ldg(sc0_row + blk0 + t));
            my_sc1 = static_cast<uint32_t>(__ldg((sc0_row + row_n1_off) + blk0 + t));
        }

        if (has_next_any) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (kFullN || warp_active) {
            const bool fast_all = __all_sync(
                0xFFFFFFFFu,
                dev_ue8m0_can_prescale_bf16(my_sc0) && dev_ue8m0_can_prescale_bf16(my_sc1));

            if (__builtin_expect(fast_all, 1)) {
                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const uint32_t kb_u = static_cast<uint32_t>(kb);
                    const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, my_w0.x, q_base | kb_u);
                    const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, my_w0.y, q_base | kb_u);
                    const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, my_w0.z, q_base | kb_u);
                    const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, my_w0.w, q_base | kb_u);
                    const uint32_t e0 = __shfl_sync(0xFFFFFFFFu, my_sc0, q_base | kb_u);
                    uint32_t b0_lo0, b1_lo0, b0_hi0, b1_hi0;
                    dev_unpack_e2m1_u32_to_bf16x2x4(
                        dev_pack_mxfp4_quad_bytes(a0, a1, a2, a3, t),
                        b0_lo0, b1_lo0, b0_hi0, b1_hi0);
                    dev_scale_bf16x2x4(
                        dev_ue8m0_prescale_bf16x2(e0), b0_lo0, b1_lo0, b0_hi0, b1_hi0);

                    const uint32_t u0 = __shfl_sync(0xFFFFFFFFu, my_w1.x, q_base | kb_u);
                    const uint32_t u1 = __shfl_sync(0xFFFFFFFFu, my_w1.y, q_base | kb_u);
                    const uint32_t u2 = __shfl_sync(0xFFFFFFFFu, my_w1.z, q_base | kb_u);
                    const uint32_t u3 = __shfl_sync(0xFFFFFFFFu, my_w1.w, q_base | kb_u);
                    const uint32_t e1 = __shfl_sync(0xFFFFFFFFu, my_sc1, q_base | kb_u);
                    uint32_t b0_lo1, b1_lo1, b0_hi1, b1_hi1;
                    dev_unpack_e2m1_u32_to_bf16x2x4(
                        dev_pack_mxfp4_quad_bytes(u0, u1, u2, u3, t),
                        b0_lo1, b1_lo1, b0_hi1, b1_hi1);
                    dev_scale_bf16x2x4(
                        dev_ue8m0_prescale_bf16x2(e1), b0_lo1, b1_lo1, b0_hi1, b1_hi1);

                    const int col_hi_bit = (kb & 2) << 2;
                    const int col_lo_base = (kb & 1) << 2;
                    #pragma unroll
                    for (int m = 0; m < kMaxMmaM; ++m) {
                        if (m < m_tiles) {
                            const int mr = m * 16 + ld_row16;
                            uint32_t x0, x1, x2, x3;
                            ldmatrix_x4_b16(
                                x0, x1, x2, x3,
                                &s_x[cur_stage][mr][col_hi_bit | ((col_lo_base + ld_k_off) ^ (mr & 7))]);
                            mma_m16n8k16_bf16_f32(
                                c[m][0], c[m][1], c[m][2], c[m][3], x0, x1, x2, x3, b0_lo0, b1_lo0);
                            mma_m16n8k16_bf16_f32(
                                d[m][0], d[m][1], d[m][2], d[m][3], x0, x1, x2, x3, b0_lo1, b1_lo1);
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < kMaxMmaM; ++m) {
                        if (m < m_tiles) {
                            const int mr = m * 16 + ld_row16;
                            uint32_t x0, x1, x2, x3;
                            ldmatrix_x4_b16(
                                x0, x1, x2, x3,
                                &s_x[cur_stage][mr][col_hi_bit | ((col_lo_base + 2 + ld_k_off) ^ (mr & 7))]);
                            mma_m16n8k16_bf16_f32(
                                c[m][0], c[m][1], c[m][2], c[m][3], x0, x1, x2, x3, b0_hi0, b1_hi0);
                            mma_m16n8k16_bf16_f32(
                                d[m][0], d[m][1], d[m][2], d[m][3], x0, x1, x2, x3, b0_hi1, b1_hi1);
                        }
                    }
                }
            } else {
                #pragma unroll 1
                for (int kb = 0; kb < 4; ++kb) {
                    dev_prefill_bk128_postscale_block<kMaxMmaM>(
                        s_x, cur_stage, kb, my_w0, my_w1, my_sc0, my_sc1,
                        q_base, m_tiles, ld_row16, ld_k_off, t, c, d);
                }
            }
        }

        if (has_next_any) {
            __syncthreads();
        }
    }

    // Peeled K-tail (1..3 blocks): exact FP32 post-scaled path handles all UE8M0 exponents.
    if (rem_blocks > 0) {
        const int blk0 = full_steps << 2;
        const int cur_stage = full_steps & 1;
        uint4 my_w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 my_w1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t my_sc0 = 127u;
        uint32_t my_sc1 = 127u;
        if ((kFullN || warp_active) && (t < rem_blocks)) {
            my_w0 = ld_na_128b_u4(w0_u4_row + blk0 + t);
            my_w1 = ld_na_128b_u4((w0_u4_row + row_n1_off) + blk0 + t);
            my_sc0 = static_cast<uint32_t>(__ldg(sc0_row + blk0 + t));
            my_sc1 = static_cast<uint32_t>(__ldg((sc0_row + row_n1_off) + blk0 + t));
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (kFullN || warp_active) {
            #pragma unroll 1
            for (int kb = 0; kb < rem_blocks; ++kb) {
                dev_prefill_bk128_postscale_block<kMaxMmaM>(
                    s_x, cur_stage, kb, my_w0, my_w1, my_sc0, my_sc1,
                    q_base, m_tiles, ld_row16, ld_k_off, t, c, d);
            }
        }
    }
}

template <Mxfp4GateUpLayout kLayout, int kMaxMmaM, bool kFullN>
__global__ void __launch_bounds__(
    256, (kLayout == Mxfp4GateUpLayout::SplitHalf && kMaxMmaM == 4 && !kFullN) ? 2 : 3)
mxfp4_moe_prefill_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ gate_up_blocks,
    const uint8_t* __restrict__ gate_up_scales,
    const __nv_bfloat16* __restrict__ gate_up_bias,
    const int32_t* __restrict__ num_tiles_ptr,
    const Mxfp4MoeTile* __restrict__ tiles,
    const int32_t* __restrict__ sorted_tok_ids,
    __nv_bfloat16* __restrict__ act_bf16,
    int hidden_size,
    int intermediate_size,
    Mxfp4GluKind glu_kind,
    float swiglu_alpha,
    float swiglu_limit,
    float up_offset) {
    pdl_wait_primary();

    const int num_tiles = ld_ca_i32(num_tiles_ptr);
    const int tile_j_base = static_cast<int>(blockIdx.x) * 64;
    if (tile_j_base >= intermediate_size) {
        pdl_trigger_launch();
        return;
    }
    const int valid_j_cols =
        kFullN ? 64
               : ((intermediate_size - tile_j_base < 64) ? (intermediate_size - tile_j_base) : 64);

    constexpr int kRows = kMaxMmaM * 16;
    __shared__ int32_t s_tok_ids[kRows];
    __shared__ __align__(16) union {
        uint4 s_x[2][kRows][16];
        PrefillGuEpiSmem<kLayout == Mxfp4GateUpLayout::SplitHalf, kRows> epi;
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t = lane & 3;
    const int num_blocks = hidden_size >> 5;
    const int64_t x_row_u4_stride = static_cast<int64_t>(hidden_size >> 3);
    const int64_t two_I = static_cast<int64_t>(intermediate_size) * 2;
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* blocks_u4 = reinterpret_cast<const uint4*>(gate_up_blocks);

    int64_t n0_base = 0;
    bool warp_active = true;
    if constexpr (kLayout == Mxfp4GateUpLayout::Interleaved) {
        const int local0 = warp_id * 16;
        n0_base = static_cast<int64_t>(tile_j_base) * 2 + local0;
        if constexpr (!kFullN) {
            warp_active = (local0 < valid_j_cols * 2);
        }
    } else {
        const int is_up = warp_id >> 2;
        const int sub_warp = warp_id & 3;
        const int j0_base = sub_warp * 16;
        n0_base = static_cast<int64_t>(is_up) * static_cast<int64_t>(intermediate_size) +
                  static_cast<int64_t>(tile_j_base) + j0_base;
        if constexpr (!kFullN) {
            warp_active = (j0_base < valid_j_cols);
        }
    }

    for (int tile_idx = static_cast<int>(blockIdx.y);
         tile_idx < num_tiles;
         tile_idx += static_cast<int>(gridDim.y)) {
        const uint4 raw_tile = ld_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
        const int expert_id = static_cast<int>(raw_tile.x);
        const int start = static_cast<int>(raw_tile.y);
        const int count = static_cast<int>(raw_tile.z);
        const int64_t e64 = static_cast<int64_t>(expert_id);

        if (tid < count) {
            s_tok_ids[tid] = ld_ca_i32(sorted_tok_ids + start + tid);
        }
        __syncthreads();

        const int64_t w0_row = e64 * two_I + n0_base + group_id;
        const uint4* w0_u4_row = blocks_u4 + w0_row * num_blocks;
        const uint8_t* sc0_row = gate_up_scales + w0_row * num_blocks;

        float c[kMaxMmaM][4];
        float d[kMaxMmaM][4];
        #pragma unroll
        for (int m = 0; m < kMaxMmaM; ++m) {
            c[m][0] = 0.0f; c[m][1] = 0.0f; c[m][2] = 0.0f; c[m][3] = 0.0f;
            d[m][0] = 0.0f; d[m][1] = 0.0f; d[m][2] = 0.0f; d[m][3] = 0.0f;
        }

        dev_prefill_w4a16_kloop_bk128<kMaxMmaM, true, kFullN>(
            smem.s_x, x_u4_base, x_row_u4_stride, s_tok_ids,
            w0_u4_row, sc0_row, warp_active,
            num_blocks, count, tid, group_id, t, c, d);

        // Reuse shared memory for coalesced 128-bit epilogue stores.
        __syncthreads();

        if constexpr (kLayout == Mxfp4GateUpLayout::Interleaved) {
            if (kFullN || warp_active) {
                const int j0_local = warp_id * 8 + t;
                const int j1_local = j0_local + 4;
                float gb0 = 0.0f, ub0 = 0.0f, gb1 = 0.0f, ub1 = 0.0f;
                if (gate_up_bias != nullptr) {
                    const int64_t g_row0 = e64 * two_I + static_cast<int64_t>(tile_j_base + j0_local) * 2;
                    gb0 = __bfloat162float(__ldg(gate_up_bias + g_row0));
                    ub0 = __bfloat162float(__ldg(gate_up_bias + g_row0 + 1));
                    const int64_t g_row1 = e64 * two_I + static_cast<int64_t>(tile_j_base + j1_local) * 2;
                    gb1 = __bfloat162float(__ldg(gate_up_bias + g_row1));
                    ub1 = __bfloat162float(__ldg(gate_up_bias + g_row1 + 1));
                }
                #pragma unroll
                for (int m = 0; m < kMaxMmaM; ++m) {
                    const int m0 = m * 16 + group_id;
                    const int m1 = m0 + 8;
                    if (m0 < count) {
                        smem.epi.s_act[m0][j0_local] = __float2bfloat16_rn(
                            dev_mxfp4_eval_glu_f32(
                                c[m][0] + gb0, c[m][1] + ub0,
                                glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m0][j1_local] = __float2bfloat16_rn(
                            dev_mxfp4_eval_glu_f32(
                                d[m][0] + gb1, d[m][1] + ub1,
                                glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                    }
                    if (m1 < count) {
                        smem.epi.s_act[m1][j0_local] = __float2bfloat16_rn(
                            dev_mxfp4_eval_glu_f32(
                                c[m][2] + gb0, c[m][3] + ub0,
                                glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m1][j1_local] = __float2bfloat16_rn(
                            dev_mxfp4_eval_glu_f32(
                                d[m][2] + gb1, d[m][3] + ub1,
                                glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                    }
                }
            }
        } else {
            const int is_up = warp_id >> 2;
            const int sub_warp = warp_id & 3;
            const int j0 = sub_warp * 16 + t * 2;
            if ((kFullN || warp_active) && gate_up_bias != nullptr) {
                const int64_t b_base =
                    e64 * two_I +
                    static_cast<int64_t>(is_up) * static_cast<int64_t>(intermediate_size) +
                    static_cast<int64_t>(tile_j_base) + j0;
                const float ba0 = __bfloat162float(__ldg(gate_up_bias + b_base));
                const float ba1 = __bfloat162float(__ldg(gate_up_bias + b_base + 1));
                const float bb0 = __bfloat162float(__ldg(gate_up_bias + b_base + 8));
                const float bb1 = __bfloat162float(__ldg(gate_up_bias + b_base + 9));
                #pragma unroll
                for (int m = 0; m < kMaxMmaM; ++m) {
                    c[m][0] += ba0; c[m][1] += ba1; c[m][2] += ba0; c[m][3] += ba1;
                    d[m][0] += bb0; d[m][1] += bb1; d[m][2] += bb0; d[m][3] += bb1;
                }
            }
            if (is_up && (kFullN || warp_active)) {
                #pragma unroll
                for (int m = 0; m < kMaxMmaM; ++m) {
                    const int m0 = m * 16 + group_id;
                    const int m1 = m0 + 8;
                    if (m0 < count) {
                        smem.epi.s_up[m0][j0] = c[m][0]; smem.epi.s_up[m0][j0 + 1] = c[m][1];
                        smem.epi.s_up[m0][j0 + 8] = d[m][0]; smem.epi.s_up[m0][j0 + 9] = d[m][1];
                    }
                    if (m1 < count) {
                        smem.epi.s_up[m1][j0] = c[m][2]; smem.epi.s_up[m1][j0 + 1] = c[m][3];
                        smem.epi.s_up[m1][j0 + 8] = d[m][2]; smem.epi.s_up[m1][j0 + 9] = d[m][3];
                    }
                }
            }
            __syncthreads();
            if (!is_up && (kFullN || warp_active)) {
                #pragma unroll
                for (int m = 0; m < kMaxMmaM; ++m) {
                    const int m0 = m * 16 + group_id;
                    const int m1 = m0 + 8;
                    if (m0 < count) {
                        smem.epi.s_act[m0][j0] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            c[m][0], smem.epi.s_up[m0][j0], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m0][j0 + 1] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            c[m][1], smem.epi.s_up[m0][j0 + 1], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m0][j0 + 8] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            d[m][0], smem.epi.s_up[m0][j0 + 8], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m0][j0 + 9] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            d[m][1], smem.epi.s_up[m0][j0 + 9], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                    }
                    if (m1 < count) {
                        smem.epi.s_act[m1][j0] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            c[m][2], smem.epi.s_up[m1][j0], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m1][j0 + 1] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            c[m][3], smem.epi.s_up[m1][j0 + 1], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m1][j0 + 8] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            d[m][2], smem.epi.s_up[m1][j0 + 8], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                        smem.epi.s_act[m1][j0 + 9] = __float2bfloat16_rn(dev_mxfp4_eval_glu_f32(
                            d[m][3], smem.epi.s_up[m1][j0 + 9], glu_kind, swiglu_alpha, swiglu_limit, up_offset));
                    }
                }
            }
        }
        __syncthreads();

        if (kFullN || valid_j_cols == 64) {
            const int total_u4 = count << 3;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int row = idx >> 3;
                const int u4_col = idx & 7;
                uint4* dst = reinterpret_cast<uint4*>(
                    act_bf16 +
                    static_cast<int64_t>(start + row) * static_cast<int64_t>(intermediate_size) +
                    tile_j_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(smem.epi.s_act[row])[u4_col];
            }
        } else {
            const int total_u4 = count << 2; // tail valid_j_cols == 32
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int row = idx >> 2;
                const int u4_col = idx & 3;
                uint4* dst = reinterpret_cast<uint4*>(
                    act_bf16 +
                    static_cast<int64_t>(start + row) * static_cast<int64_t>(intermediate_size) +
                    tile_j_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(smem.epi.s_act[row])[u4_col];
            }
        }
        __syncthreads();
    }

    pdl_trigger_launch();
}

template <int kMaxMmaM, bool kFullN>
__global__ void __launch_bounds__(256, 3) mxfp4_moe_prefill_down_kernel(
    const __nv_bfloat16* __restrict__ act_bf16,
    const uint8_t* __restrict__ down_blocks,
    const uint8_t* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ down_bias,
    const int32_t* __restrict__ num_tiles_ptr,
    const Mxfp4MoeTile* __restrict__ tiles,
    __nv_bfloat16* __restrict__ down_partials_bf16,
    int hidden_size,
    int intermediate_size) {
    pdl_wait_primary();

    const int num_tiles = ld_ca_i32(num_tiles_ptr);
    const int tile_h_base = static_cast<int>(blockIdx.x) * 128;
    if (tile_h_base >= hidden_size) {
        pdl_trigger_launch();
        return;
    }
    const int valid_cols =
        kFullN ? 128 : ((hidden_size - tile_h_base < 128) ? (hidden_size - tile_h_base) : 128);

    constexpr int kRows = kMaxMmaM * 16;
    __shared__ __align__(16) union {
        uint4 s_x[2][kRows][16];
        __nv_bfloat16 s_out[kRows][128];
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t = lane & 3;
    const int num_blocks = intermediate_size >> 5;
    const int64_t act_row_u4_stride = static_cast<int64_t>(intermediate_size >> 3);
    const uint4* act_u4_base = reinterpret_cast<const uint4*>(act_bf16);
    const uint4* blocks_u4 = reinterpret_cast<const uint4*>(down_blocks);

    const int n0_local = warp_id * 16;
    const int n1_local = n0_local + 8;
    const bool warp_active = kFullN ? true : (n0_local < valid_cols);

    for (int tile_idx = static_cast<int>(blockIdx.y);
         tile_idx < num_tiles;
         tile_idx += static_cast<int>(gridDim.y)) {
        const uint4 raw_tile = ld_ca_u4(reinterpret_cast<const uint4*>(tiles) + tile_idx);
        const int expert_id = static_cast<int>(raw_tile.x);
        const int start = static_cast<int>(raw_tile.y);
        const int count = static_cast<int>(raw_tile.z);
        const int64_t e64 = static_cast<int64_t>(expert_id);
        const uint4* x0_u4 = act_u4_base + static_cast<int64_t>(start) * act_row_u4_stride;

        const int64_t w0_row =
            e64 * static_cast<int64_t>(hidden_size) + tile_h_base + n0_local + group_id;
        const uint4* w0_u4_row = blocks_u4 + w0_row * num_blocks;
        const uint8_t* sc0_row = down_scales + w0_row * num_blocks;

        float c[kMaxMmaM][4];
        float d[kMaxMmaM][4];
        #pragma unroll
        for (int m = 0; m < kMaxMmaM; ++m) {
            c[m][0] = 0.0f; c[m][1] = 0.0f; c[m][2] = 0.0f; c[m][3] = 0.0f;
            d[m][0] = 0.0f; d[m][1] = 0.0f; d[m][2] = 0.0f; d[m][3] = 0.0f;
        }

        dev_prefill_w4a16_kloop_bk128<kMaxMmaM, false, kFullN>(
            smem.s_x, x0_u4, act_row_u4_stride, nullptr,
            w0_u4_row, sc0_row, warp_active,
            num_blocks, count, tid, group_id, t, c, d);

        __syncthreads();

        if (kFullN || warp_active) {
            const int r0_local = n0_local + t * 2;
            const int r1_local = r0_local + 1;
            const int r2_local = n1_local + t * 2;
            const int r3_local = r2_local + 1;

            float ba0 = 0.0f, ba1 = 0.0f, bb0 = 0.0f, bb1 = 0.0f;
            if (down_bias != nullptr) {
                const int64_t b0 = e64 * static_cast<int64_t>(hidden_size) + tile_h_base + r0_local;
                ba0 = __bfloat162float(__ldg(down_bias + b0));
                ba1 = __bfloat162float(__ldg(down_bias + b0 + 1));
                const int64_t b1 = e64 * static_cast<int64_t>(hidden_size) + tile_h_base + r2_local;
                bb0 = __bfloat162float(__ldg(down_bias + b1));
                bb1 = __bfloat162float(__ldg(down_bias + b1 + 1));
            }

            #pragma unroll
            for (int m = 0; m < kMaxMmaM; ++m) {
                const int m0 = m * 16 + group_id;
                const int m1 = m0 + 8;
                if (m0 < count) {
                    smem.s_out[m0][r0_local] = __float2bfloat16_rn(c[m][0] + ba0);
                    smem.s_out[m0][r1_local] = __float2bfloat16_rn(c[m][1] + ba1);
                    smem.s_out[m0][r2_local] = __float2bfloat16_rn(d[m][0] + bb0);
                    smem.s_out[m0][r3_local] = __float2bfloat16_rn(d[m][1] + bb1);
                }
                if (m1 < count) {
                    smem.s_out[m1][r0_local] = __float2bfloat16_rn(c[m][2] + ba0);
                    smem.s_out[m1][r1_local] = __float2bfloat16_rn(c[m][3] + ba1);
                    smem.s_out[m1][r2_local] = __float2bfloat16_rn(d[m][2] + bb0);
                    smem.s_out[m1][r3_local] = __float2bfloat16_rn(d[m][3] + bb1);
                }
            }
        }
        __syncthreads();

        if (kFullN || valid_cols == 128) {
            const int total_u4 = count << 4;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int row = idx >> 4;
                const int u4_col = idx & 15;
                uint4* dst = reinterpret_cast<uint4*>(
                    down_partials_bf16 +
                    static_cast<int64_t>(start + row) * static_cast<int64_t>(hidden_size) +
                    tile_h_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(smem.s_out[row])[u4_col];
            }
        } else {
            const int vec_per_row = valid_cols >> 3;
            const int total_u4 = count * vec_per_row;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int row = idx / vec_per_row;
                const int u4_col = idx - row * vec_per_row;
                uint4* dst = reinterpret_cast<uint4*>(
                    down_partials_bf16 +
                    static_cast<int64_t>(start + row) * static_cast<int64_t>(hidden_size) +
                    tile_h_base);
                dst[u4_col] = reinterpret_cast<const uint4*>(smem.s_out[row])[u4_col];
            }
        }
        __syncthreads();
    }

    pdl_trigger_launch();
}

// ============================================================================
// Regime 2: Deterministic Unpermute-Reduce + Optional Residual Add
// ============================================================================

template <typename PartialT>
__global__ void __launch_bounds__(256) mxfp4_moe_unpermute_reduce_kernel(
    const PartialT* __restrict__ down_partials,
    const int32_t* __restrict__ inverse_map,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_or_residual_bf16,
    int hidden_size,
    int top_k,
    bool fuse_residual_add,
    bool pdl_trigger) {
    pdl_wait_primary();

    const int tok = static_cast<int>(blockIdx.x);
    const int num_vec = hidden_size >> 2;
    const int vec_idx = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);

    if (vec_idx < num_vec) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int64_t slot_base = static_cast<int64_t>(tok) * static_cast<int64_t>(top_k);

        for (int k = 0; k < top_k; ++k) {
            const int32_t src_slot = ld_ca_i32(inverse_map + slot_base + k);
            if (src_slot < 0) {
                continue;
            }
            const float w = ld_ca_f32(topk_weights + slot_base + k);
            if constexpr (std::is_same_v<PartialT, float>) {
                const float4 v = ld_ca_f4(
                    reinterpret_cast<const float4*>(down_partials) +
                    static_cast<int64_t>(src_slot) * num_vec + vec_idx);
                sum.x = fmaf(w, v.x, sum.x);
                sum.y = fmaf(w, v.y, sum.y);
                sum.z = fmaf(w, v.z, sum.z);
                sum.w = fmaf(w, v.w, sum.w);
            } else {
                const uint2 raw = ld_ca_u2(
                    reinterpret_cast<const uint2*>(down_partials) +
                    static_cast<int64_t>(src_slot) * num_vec + vec_idx);
                const float2 v0 = __bfloat1622float2(dev_u32_to_bf162(raw.x));
                const float2 v1 = __bfloat1622float2(dev_u32_to_bf162(raw.y));
                sum.x = fmaf(w, v0.x, sum.x);
                sum.y = fmaf(w, v0.y, sum.y);
                sum.z = fmaf(w, v1.x, sum.z);
                sum.w = fmaf(w, v1.y, sum.w);
            }
        }

        uint2* out_row_u2 = reinterpret_cast<uint2*>(
            out_or_residual_bf16 + static_cast<int64_t>(tok) * static_cast<int64_t>(hidden_size));
        if (fuse_residual_add) {
            const uint2 res = ld_ca_u2(out_row_u2 + vec_idx);
            const float2 r0 = __bfloat1622float2(dev_u32_to_bf162(res.x));
            const float2 r1 = __bfloat1622float2(dev_u32_to_bf162(res.y));
            sum.x += r0.x;
            sum.y += r0.y;
            sum.z += r1.x;
            sum.w += r1.y;
        }
        uint2 packed;
        packed.x = dev_bf162_to_u32(__floats2bfloat162_rn(sum.x, sum.y));
        packed.y = dev_bf162_to_u32(__floats2bfloat162_rn(sum.z, sum.w));
        out_row_u2[vec_idx] = packed;
    }

    if (pdl_trigger) {
        pdl_trigger_launch();
    }
}

template <typename PartialT>
__device__ __forceinline__ uint4 dev_unpermute_reduce_u4_bf16(
    const PartialT* __restrict__ down_partials,
    const int32_t* __restrict__ inverse_map,
    const float* __restrict__ topk_weights,
    uint4* __restrict__ out_row_u4,
    int64_t slot_base,
    int nvec_u4,
    int nvec_f4,
    int top_k,
    bool fuse_residual_add,
    int v_u4,
    float& sq_acc) noexcept {
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const int32_t src_slot = ld_ca_i32(inverse_map + slot_base + k);
        if (src_slot < 0) {
            continue;
        }
        const float w = ld_ca_f32(topk_weights + slot_base + k);
        if constexpr (std::is_same_v<PartialT, float>) {
            const float4* base = reinterpret_cast<const float4*>(down_partials) +
                                 static_cast<int64_t>(src_slot) * nvec_f4 + (v_u4 << 1);
            const float4 a = ld_ca_f4(base);
            const float4 b = ld_ca_f4(base + 1);
            s0.x = fmaf(w, a.x, s0.x);
            s0.y = fmaf(w, a.y, s0.y);
            s0.z = fmaf(w, a.z, s0.z);
            s0.w = fmaf(w, a.w, s0.w);
            s1.x = fmaf(w, b.x, s1.x);
            s1.y = fmaf(w, b.y, s1.y);
            s1.z = fmaf(w, b.z, s1.z);
            s1.w = fmaf(w, b.w, s1.w);
        } else {
            const uint4 raw = ld_ca_u4(
                reinterpret_cast<const uint4*>(down_partials) +
                static_cast<int64_t>(src_slot) * nvec_u4 + v_u4);
            const float2 v0 = __bfloat1622float2(dev_u32_to_bf162(raw.x));
            const float2 v1 = __bfloat1622float2(dev_u32_to_bf162(raw.y));
            const float2 v2 = __bfloat1622float2(dev_u32_to_bf162(raw.z));
            const float2 v3 = __bfloat1622float2(dev_u32_to_bf162(raw.w));
            s0.x = fmaf(w, v0.x, s0.x);
            s0.y = fmaf(w, v0.y, s0.y);
            s0.z = fmaf(w, v1.x, s0.z);
            s0.w = fmaf(w, v1.y, s0.w);
            s1.x = fmaf(w, v2.x, s1.x);
            s1.y = fmaf(w, v2.y, s1.y);
            s1.z = fmaf(w, v3.x, s1.z);
            s1.w = fmaf(w, v3.y, s1.w);
        }
    }
    if (fuse_residual_add) {
        const uint4 res = ld_ca_u4(out_row_u4 + v_u4);
        const float2 r0 = __bfloat1622float2(dev_u32_to_bf162(res.x));
        const float2 r1 = __bfloat1622float2(dev_u32_to_bf162(res.y));
        const float2 r2 = __bfloat1622float2(dev_u32_to_bf162(res.z));
        const float2 r3 = __bfloat1622float2(dev_u32_to_bf162(res.w));
        s0.x += r0.x;
        s0.y += r0.y;
        s0.z += r1.x;
        s0.w += r1.y;
        s1.x += r2.x;
        s1.y += r2.y;
        s1.z += r3.x;
        s1.w += r3.y;
    }
    const uint4 packed = make_uint4(
        dev_bf162_to_u32(__floats2bfloat162_rn(s0.x, s0.y)),
        dev_bf162_to_u32(__floats2bfloat162_rn(s0.z, s0.w)),
        dev_bf162_to_u32(__floats2bfloat162_rn(s1.x, s1.y)),
        dev_bf162_to_u32(__floats2bfloat162_rn(s1.z, s1.w)));
    out_row_u4[v_u4] = packed;
    dev_accum_u4_bf16_sq(packed, sq_acc);
    return packed;
}

// Single-CTA-per-token (256 threads) fused unpermute-reduce + optional residual add + RMSNorm.
// Writes both out_or_residual_bf16 and post_rmsnorm_out in one pass (register-resident for H <= 8192).
template <typename PartialT, bool kUnitOffset>
__global__ void __launch_bounds__(256, 4) mxfp4_moe_unpermute_reduce_rmsnorm_kernel(
    const PartialT* __restrict__ down_partials,
    const int32_t* __restrict__ inverse_map,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_or_residual_bf16,
    const __nv_bfloat16* __restrict__ post_rmsnorm_weight,
    __nv_bfloat16* __restrict__ post_rmsnorm_out,
    int hidden_size,
    int top_k,
    bool fuse_residual_add,
    float eps,
    bool pdl_trigger) {
    pdl_wait_primary();

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec_u4 = hidden_size >> 3;
    const int nvec_f4 = hidden_size >> 2;
    const int64_t slot_base = static_cast<int64_t>(tok) * static_cast<int64_t>(top_k);

    uint4* out_row_u4 = reinterpret_cast<uint4*>(
        out_or_residual_bf16 + static_cast<int64_t>(tok) * static_cast<int64_t>(hidden_size));
    const uint4* w_u4 = reinterpret_cast<const uint4*>(post_rmsnorm_weight);
    uint4* norm_row_u4 = reinterpret_cast<uint4*>(
        post_rmsnorm_out + static_cast<int64_t>(tok) * static_cast<int64_t>(hidden_size));

    __shared__ float s_warp[8];
    float sq_sum = 0.0f;

    if (nvec_u4 <= 1024) {
        const int i0 = tid;
        const int i1 = tid + 256;
        const int i2 = tid + 512;
        const int i3 = tid + 768;
        uint4 r0{}, r1{}, r2{}, r3{};
        if (i0 < nvec_u4) {
            r0 = dev_unpermute_reduce_u4_bf16<PartialT>(
                down_partials, inverse_map, topk_weights, out_row_u4, slot_base,
                nvec_u4, nvec_f4, top_k, fuse_residual_add, i0, sq_sum);
        }
        if (i1 < nvec_u4) {
            r1 = dev_unpermute_reduce_u4_bf16<PartialT>(
                down_partials, inverse_map, topk_weights, out_row_u4, slot_base,
                nvec_u4, nvec_f4, top_k, fuse_residual_add, i1, sq_sum);
        }
        if (i2 < nvec_u4) {
            r2 = dev_unpermute_reduce_u4_bf16<PartialT>(
                down_partials, inverse_map, topk_weights, out_row_u4, slot_base,
                nvec_u4, nvec_f4, top_k, fuse_residual_add, i2, sq_sum);
        }
        if (i3 < nvec_u4) {
            r3 = dev_unpermute_reduce_u4_bf16<PartialT>(
                down_partials, inverse_map, topk_weights, out_row_u4, slot_base,
                nvec_u4, nvec_f4, top_k, fuse_residual_add, i3, sq_sum);
        }

        const float total_sq = dev_block_reduce_sum_256(sq_sum, s_warp);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

        if (i0 < nvec_u4) norm_row_u4[i0] = dev_scale_u4_bf16<kUnitOffset>(r0, w_u4, i0, inv_rms);
        if (i1 < nvec_u4) norm_row_u4[i1] = dev_scale_u4_bf16<kUnitOffset>(r1, w_u4, i1, inv_rms);
        if (i2 < nvec_u4) norm_row_u4[i2] = dev_scale_u4_bf16<kUnitOffset>(r2, w_u4, i2, inv_rms);
        if (i3 < nvec_u4) norm_row_u4[i3] = dev_scale_u4_bf16<kUnitOffset>(r3, w_u4, i3, inv_rms);
    } else {
        for (int v = tid; v < nvec_u4; v += 256) {
            (void)dev_unpermute_reduce_u4_bf16<PartialT>(
                down_partials, inverse_map, topk_weights, out_row_u4, slot_base,
                nvec_u4, nvec_f4, top_k, fuse_residual_add, v, sq_sum);
        }
        const float total_sq = dev_block_reduce_sum_256(sq_sum, s_warp);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        for (int v = tid; v < nvec_u4; v += 256) {
            norm_row_u4[v] =
                dev_scale_u4_bf16<kUnitOffset>(ld_ca_u4(out_row_u4 + v), w_u4, v, inv_rms);
        }
    }

    if (pdl_trigger) {
        pdl_trigger_launch();
    }
}

void validate_mxfp4_moe_params(
    const Mxfp4MoeParams& params,
    const Mxfp4MoeWorkspaceLayout& layout) {
    if (params.num_tokens < 0 || params.top_k < 0) {
        throw std::invalid_argument("launch_mxfp4_moe: num_tokens and top_k must be non-negative");
    }
    if (params.weights.num_experts <= 0 ||
        params.weights.hidden_size <= 0 ||
        params.weights.intermediate_size <= 0) {
        throw std::invalid_argument(
            "launch_mxfp4_moe: num_experts, hidden_size, and intermediate_size must be positive");
    }
    if ((params.weights.hidden_size % kMxfp4BlockSize) != 0 ||
        (params.weights.intermediate_size % kMxfp4BlockSize) != 0) {
        throw std::invalid_argument(
            "launch_mxfp4_moe: hidden_size and intermediate_size must be multiples of 32");
    }
    if (params.x_bf16 == nullptr ||
        params.out_or_residual_bf16 == nullptr ||
        params.topk_ids == nullptr ||
        params.topk_weights == nullptr ||
        params.weights.gate_up_blocks == nullptr ||
        params.weights.gate_up_scales == nullptr ||
        params.weights.down_blocks == nullptr ||
        params.weights.down_scales == nullptr ||
        params.workspace == nullptr) {
        throw std::invalid_argument("launch_mxfp4_moe: null required buffer pointer");
    }
    if (params.post_rmsnorm_out != nullptr && params.post_rmsnorm_weight == nullptr) {
        throw std::invalid_argument(
            "launch_mxfp4_moe: post_rmsnorm_weight must be non-null when post_rmsnorm_out is set");
    }
    if (params.post_rmsnorm_weight != nullptr && params.post_rmsnorm_out != nullptr &&
        (!std::isfinite(params.post_rmsnorm_eps) || params.post_rmsnorm_eps < 0.0f)) {
        throw std::invalid_argument(
            "launch_mxfp4_moe: post_rmsnorm_eps must be finite and >= 0");
    }
    if (params.workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument(
            "launch_mxfp4_moe: workspace_bytes (" + std::to_string(params.workspace_bytes) +
            ") is smaller than required (" + std::to_string(layout.total_bytes) + ")");
    }
}

template <typename PartialT>
void dispatch_unpermute_reduce_or_rmsnorm(
    const PartialT* down_partials,
    const int32_t* inverse_map,
    const Mxfp4MoeParams& params,
    int M, int H, int K,
    cudaStream_t stream) {
    const bool do_post_rmsnorm =
        (params.post_rmsnorm_weight != nullptr && params.post_rmsnorm_out != nullptr);
    if (do_post_rmsnorm) {
        const dim3 norm_grid(static_cast<unsigned>(M));
        if (params.post_rmsnorm_add_unit_offset) {
            launch_pdl_kernel_ex(
                mxfp4_moe_unpermute_reduce_rmsnorm_kernel<PartialT, true>,
                norm_grid, dim3(256), stream,
                down_partials,
                inverse_map,
                params.topk_weights,
                params.out_or_residual_bf16,
                params.post_rmsnorm_weight,
                params.post_rmsnorm_out,
                H, K,
                params.fuse_residual_add,
                params.post_rmsnorm_eps,
                params.pdl_trigger);
        } else {
            launch_pdl_kernel_ex(
                mxfp4_moe_unpermute_reduce_rmsnorm_kernel<PartialT, false>,
                norm_grid, dim3(256), stream,
                down_partials,
                inverse_map,
                params.topk_weights,
                params.out_or_residual_bf16,
                params.post_rmsnorm_weight,
                params.post_rmsnorm_out,
                H, K,
                params.fuse_residual_add,
                params.post_rmsnorm_eps,
                params.pdl_trigger);
        }
    } else {
        const int num_vec = H >> 2;
        const dim3 red_grid(
            static_cast<unsigned>(M),
            static_cast<unsigned>((num_vec + 255) / 256));
        launch_pdl_kernel_ex(
            mxfp4_moe_unpermute_reduce_kernel<PartialT>,
            red_grid, dim3(256), stream,
            down_partials,
            inverse_map,
            params.topk_weights,
            params.out_or_residual_bf16,
            H, K,
            params.fuse_residual_add,
            params.pdl_trigger);
    }
}

} // namespace

void launch_mxfp4_moe(const Mxfp4MoeParams& params, cudaStream_t stream) {
    if (params.num_tokens == 0 || params.top_k == 0) {
        return;
    }

    const int H = params.weights.hidden_size;
    const int I = params.weights.intermediate_size;
    const int E = params.weights.num_experts;
    const int M = params.num_tokens;
    const int K = params.top_k;

    const Mxfp4MoeWorkspaceLayout layout = compute_mxfp4_moe_workspace_layout(
        M, K, H, I, E, kMxfp4MoeDefaultTileM);
    validate_mxfp4_moe_params(params, layout);

    auto* ws = static_cast<uint8_t*>(params.workspace);
    auto* act_bf16 = reinterpret_cast<__nv_bfloat16*>(ws + layout.act_offset);

    if (M == 1) {
        auto* down_partials_f32 = reinterpret_cast<float*>(ws + layout.down_partial_offset);

        const dim3 gu_grid(static_cast<unsigned>((I + 15) / 16), static_cast<unsigned>(K));
        const bool gu_use_smem = (H <= kMxfp4M1MaxSmemDim);
        if (params.gate_up_layout == Mxfp4GateUpLayout::Interleaved) {
            if (gu_use_smem) {
                launch_pdl_kernel_ex(
                    mxfp4_moe_m1_gate_up_glu_kernel<Mxfp4GateUpLayout::Interleaved, true>,
                    gu_grid, dim3(256), stream,
                    params.x_bf16, params.topk_ids,
                    params.weights.gate_up_blocks, params.weights.gate_up_scales,
                    params.weights.gate_up_bias, act_bf16,
                    H, I, E, params.glu_kind, params.swiglu_alpha, params.swiglu_limit,
                    params.up_offset, params.pdl_wait);
            } else {
                launch_pdl_kernel_ex(
                    mxfp4_moe_m1_gate_up_glu_kernel<Mxfp4GateUpLayout::Interleaved, false>,
                    gu_grid, dim3(256), stream,
                    params.x_bf16, params.topk_ids,
                    params.weights.gate_up_blocks, params.weights.gate_up_scales,
                    params.weights.gate_up_bias, act_bf16,
                    H, I, E, params.glu_kind, params.swiglu_alpha, params.swiglu_limit,
                    params.up_offset, params.pdl_wait);
            }
        } else {
            if (gu_use_smem) {
                launch_pdl_kernel_ex(
                    mxfp4_moe_m1_gate_up_glu_kernel<Mxfp4GateUpLayout::SplitHalf, true>,
                    gu_grid, dim3(256), stream,
                    params.x_bf16, params.topk_ids,
                    params.weights.gate_up_blocks, params.weights.gate_up_scales,
                    params.weights.gate_up_bias, act_bf16,
                    H, I, E, params.glu_kind, params.swiglu_alpha, params.swiglu_limit,
                    params.up_offset, params.pdl_wait);
            } else {
                launch_pdl_kernel_ex(
                    mxfp4_moe_m1_gate_up_glu_kernel<Mxfp4GateUpLayout::SplitHalf, false>,
                    gu_grid, dim3(256), stream,
                    params.x_bf16, params.topk_ids,
                    params.weights.gate_up_blocks, params.weights.gate_up_scales,
                    params.weights.gate_up_bias, act_bf16,
                    H, I, E, params.glu_kind, params.swiglu_alpha, params.swiglu_limit,
                    params.up_offset, params.pdl_wait);
            }
        }

        const dim3 dn_grid(static_cast<unsigned>((H + 15) / 16), static_cast<unsigned>(K));
        const bool dn_use_smem = (I <= kMxfp4M1MaxSmemDim);
        if (dn_use_smem) {
            launch_pdl_kernel_ex(
                mxfp4_moe_m1_down_kernel<true>,
                dn_grid, dim3(128), stream,
                act_bf16, params.topk_ids,
                params.weights.down_blocks, params.weights.down_scales,
                params.weights.down_bias, down_partials_f32, H, I, E);
        } else {
            launch_pdl_kernel_ex(
                mxfp4_moe_m1_down_kernel<false>,
                dn_grid, dim3(128), stream,
                act_bf16, params.topk_ids,
                params.weights.down_blocks, params.weights.down_scales,
                params.weights.down_bias, down_partials_f32, H, I, E);
        }

        const bool do_post_rmsnorm =
            (params.post_rmsnorm_weight != nullptr && params.post_rmsnorm_out != nullptr);
        if (do_post_rmsnorm) {
            if (params.post_rmsnorm_add_unit_offset) {
                launch_pdl_kernel_ex(
                    mxfp4_moe_m1_reduce_rmsnorm_kernel<true>,
                    dim3(1), dim3(256), stream,
                    down_partials_f32, params.topk_weights, params.out_or_residual_bf16,
                    params.post_rmsnorm_weight, params.post_rmsnorm_out,
                    H, K, params.fuse_residual_add, params.post_rmsnorm_eps, params.pdl_trigger);
            } else {
                launch_pdl_kernel_ex(
                    mxfp4_moe_m1_reduce_rmsnorm_kernel<false>,
                    dim3(1), dim3(256), stream,
                    down_partials_f32, params.topk_weights, params.out_or_residual_bf16,
                    params.post_rmsnorm_weight, params.post_rmsnorm_out,
                    H, K, params.fuse_residual_add, params.post_rmsnorm_eps, params.pdl_trigger);
            }
        } else {
            const dim3 red_grid(1u);
            launch_pdl_kernel_ex(
                mxfp4_moe_m1_reduce_kernel,
                red_grid, dim3(256), stream,
                down_partials_f32, params.topk_weights, params.out_or_residual_bf16,
                H, K, params.fuse_residual_add, params.pdl_trigger);
        }
        return;
    }

    // Regime 2: M >= 2 zero-sync GPU grouped expert bucketing + grouped GEMV / TC MMA.
    const int total_slots = M * K;
    const bool use_prefill_large = (M >= 128) && !layout.down_partial_fp32;
    const bool allow_tile64 = (static_cast<int64_t>(total_slots) >= static_cast<int64_t>(E) * 48);
    const int emit_tile_m = use_prefill_large ? (allow_tile64 ? 64 : 32) : kMxfp4MoeDefaultTileM;
    const int emit_tile_shift = use_prefill_large ? (allow_tile64 ? 6 : 5) : 4;
    const int max_emit_tiles = std::min(
        total_slots,
        (total_slots + emit_tile_m - 1) / emit_tile_m + E);

    auto* counts = reinterpret_cast<int32_t*>(ws + layout.counts_offset);
    auto* offsets = reinterpret_cast<int32_t*>(ws + layout.offsets_offset);
    auto* cursors = reinterpret_cast<int32_t*>(ws + layout.cursors_offset);
    auto* num_tiles_ptr = reinterpret_cast<int32_t*>(ws + layout.num_tiles_offset);
    auto* sorted_tok_ids = reinterpret_cast<int32_t*>(ws + layout.sorted_tok_offset);
    auto* sorted_weights = reinterpret_cast<float*>(ws + layout.sorted_w_offset);
    auto* inverse_map = reinterpret_cast<int32_t*>(ws + layout.inverse_map_offset);
    auto* tiles = reinterpret_cast<Mxfp4MoeTile*>(ws + layout.tiles_offset);

    if (E <= kMxfp4MaxSingleCtaExperts && total_slots <= kMxfp4FusedBucketMaxSlots) {
        launch_pdl_kernel_ex(
            mxfp4_moe_fused_bucket_1024_kernel,
            dim3(1), dim3(1024), stream,
            params.topk_ids, params.topk_weights, total_slots, K, E,
            num_tiles_ptr, tiles, sorted_tok_ids, sorted_weights, inverse_map,
            emit_tile_m, emit_tile_shift, params.pdl_wait);
    } else {
        launch_pdl_kernel_ex(
            mxfp4_moe_zero_counts_kernel,
            dim3(static_cast<unsigned>((E + 255) / 256)), dim3(256), stream,
            counts, cursors, E, params.pdl_wait);

        const int count_ctas = std::min(std::max((total_slots + 255) / 256, 1), 128);
        launch_pdl_kernel_ex(
            mxfp4_moe_count_kernel,
            dim3(static_cast<unsigned>(count_ctas)), dim3(256), stream,
            params.topk_ids, total_slots, E, counts);

        launch_pdl_kernel_ex(
            mxfp4_moe_prefix_emit_tiles_kernel,
            dim3(1), dim3(1024), stream,
            counts, E, offsets, num_tiles_ptr, tiles, emit_tile_m, emit_tile_shift);

        const int scatter_ctas = std::min(std::max((total_slots + 255) / 256, 1), 256);
        launch_pdl_kernel_ex(
            mxfp4_moe_scatter_permute_kernel,
            dim3(static_cast<unsigned>(scatter_ctas)), dim3(256), stream,
            params.topk_ids, params.topk_weights, offsets, total_slots, K, E,
            cursors, sorted_tok_ids, sorted_weights, inverse_map);
    }

    const int tile_grid_y = std::min(std::max(max_emit_tiles, 1), kMxfp4MaxGridY);

    if (use_prefill_large) {
        const dim3 gu_grid(
            static_cast<unsigned>((I + 63) / 64), static_cast<unsigned>(tile_grid_y));
        const dim3 dn_grid(
            static_cast<unsigned>((H + 127) / 128), static_cast<unsigned>(tile_grid_y));
        auto* down_partials_bf16 =
            reinterpret_cast<__nv_bfloat16*>(ws + layout.down_partial_offset);

        const bool gu_full_n = ((I & 63) == 0);
        const bool dn_full_n = ((H & 127) == 0);
        auto launch_prefill_gu = [&]<Mxfp4GateUpLayout kL, int kM>() {
            if (gu_full_n) {
                launch_pdl_kernel_ex(
                    mxfp4_moe_prefill_gate_up_kernel<kL, kM, true>,
                    gu_grid, dim3(256), stream,
                    params.x_bf16, params.weights.gate_up_blocks, params.weights.gate_up_scales,
                    params.weights.gate_up_bias, num_tiles_ptr, tiles, sorted_tok_ids, act_bf16,
                    H, I, params.glu_kind, params.swiglu_alpha, params.swiglu_limit, params.up_offset);
            } else {
                launch_pdl_kernel_ex(
                    mxfp4_moe_prefill_gate_up_kernel<kL, kM, false>,
                    gu_grid, dim3(256), stream,
                    params.x_bf16, params.weights.gate_up_blocks, params.weights.gate_up_scales,
                    params.weights.gate_up_bias, num_tiles_ptr, tiles, sorted_tok_ids, act_bf16,
                    H, I, params.glu_kind, params.swiglu_alpha, params.swiglu_limit, params.up_offset);
            }
        };
        auto launch_prefill_dn = [&]<int kM>() {
            if (dn_full_n) {
                launch_pdl_kernel_ex(
                    mxfp4_moe_prefill_down_kernel<kM, true>,
                    dn_grid, dim3(256), stream,
                    act_bf16, params.weights.down_blocks, params.weights.down_scales,
                    params.weights.down_bias, num_tiles_ptr, tiles, down_partials_bf16, H, I);
            } else {
                launch_pdl_kernel_ex(
                    mxfp4_moe_prefill_down_kernel<kM, false>,
                    dn_grid, dim3(256), stream,
                    act_bf16, params.weights.down_blocks, params.weights.down_scales,
                    params.weights.down_bias, num_tiles_ptr, tiles, down_partials_bf16, H, I);
            }
        };

        if (emit_tile_m == 64) {
            if (params.gate_up_layout == Mxfp4GateUpLayout::Interleaved) {
                launch_prefill_gu.template operator()<Mxfp4GateUpLayout::Interleaved, 4>();
            } else {
                launch_prefill_gu.template operator()<Mxfp4GateUpLayout::SplitHalf, 4>();
            }
            launch_prefill_dn.template operator()<4>();
        } else {
            if (params.gate_up_layout == Mxfp4GateUpLayout::Interleaved) {
                launch_prefill_gu.template operator()<Mxfp4GateUpLayout::Interleaved, 2>();
            } else {
                launch_prefill_gu.template operator()<Mxfp4GateUpLayout::SplitHalf, 2>();
            }
            launch_prefill_dn.template operator()<2>();
        }

        dispatch_unpermute_reduce_or_rmsnorm(down_partials_bf16, inverse_map, params, M, H, K, stream);
        return;
    }

    const dim3 gu_grid(static_cast<unsigned>((I + 31) / 32), static_cast<unsigned>(tile_grid_y));
    if (params.gate_up_layout == Mxfp4GateUpLayout::Interleaved) {
        launch_pdl_kernel_ex(
            mxfp4_moe_grouped_gate_up_kernel<Mxfp4GateUpLayout::Interleaved>,
            gu_grid, dim3(256), stream,
            params.x_bf16, params.weights.gate_up_blocks, params.weights.gate_up_scales,
            params.weights.gate_up_bias, num_tiles_ptr, tiles, sorted_tok_ids, act_bf16,
            H, I, params.glu_kind, params.swiglu_alpha, params.swiglu_limit, params.up_offset);
    } else {
        launch_pdl_kernel_ex(
            mxfp4_moe_grouped_gate_up_kernel<Mxfp4GateUpLayout::SplitHalf>,
            gu_grid, dim3(256), stream,
            params.x_bf16, params.weights.gate_up_blocks, params.weights.gate_up_scales,
            params.weights.gate_up_bias, num_tiles_ptr, tiles, sorted_tok_ids, act_bf16,
            H, I, params.glu_kind, params.swiglu_alpha, params.swiglu_limit, params.up_offset);
    }

    const dim3 dn_grid(static_cast<unsigned>((H + 63) / 64), static_cast<unsigned>(tile_grid_y));

    if (layout.down_partial_fp32) {
        auto* down_partials_f32 = reinterpret_cast<float*>(ws + layout.down_partial_offset);
        launch_pdl_kernel_ex(
            mxfp4_moe_grouped_down_kernel<float>,
            dn_grid, dim3(256), stream,
            act_bf16, params.weights.down_blocks, params.weights.down_scales,
            params.weights.down_bias, num_tiles_ptr, tiles, down_partials_f32, H, I);

        dispatch_unpermute_reduce_or_rmsnorm(down_partials_f32, inverse_map, params, M, H, K, stream);
    } else {
        auto* down_partials_bf16 =
            reinterpret_cast<__nv_bfloat16*>(ws + layout.down_partial_offset);
        launch_pdl_kernel_ex(
            mxfp4_moe_grouped_down_kernel<__nv_bfloat16>,
            dn_grid, dim3(256), stream,
            act_bf16, params.weights.down_blocks, params.weights.down_scales,
            params.weights.down_bias, num_tiles_ptr, tiles, down_partials_bf16, H, I);

        dispatch_unpermute_reduce_or_rmsnorm(down_partials_bf16, inverse_map, params, M, H, K, stream);
    }
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
