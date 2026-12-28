#pragma once

#include "engine/ops/cublas_lt_runtime.hpp"
#include "engine/ops/nvfp4_gemm.hpp"
#include "engine/ops/nvfp4_lt_runtime.hpp"
#include "cuda.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace q4::engine {

namespace nvfp4_w4a16_detail {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM120_FAMILY)
#define Q4_NVFP4_HAS_E2M1_CVT 1
#else
#define Q4_NVFP4_HAS_E2M1_CVT 0
#endif

// -----------------------------------------------------------------------------
// Alignment & SM120 PTX Memory Primitives (ZERO STG.E.EF, ZERO TF32)
// -----------------------------------------------------------------------------
using nvfp4_detail::ptr_aligned;

template <typename KernelFn, typename... Args>
inline void launch_pdl_ex(KernelFn fn,
                          dim3 grid,
                          dim3 block,
                          size_t smem_bytes,
                          cudaStream_t stream,
                          bool enable_pdl_attr,
                          Args... args) {
    Q4_CHECK(nvfp4_detail::launch_pdl_kernel(
        fn, grid, block, smem_bytes, stream, enable_pdl_attr, args...));
}

__device__ __forceinline__ int32_t ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.L1::evict_normal.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_ca_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.L1::evict_normal.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_el_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

using nvfp4_detail::ld_el_v8;

// Streaming 32/64/128-bit loads (.cs = cache-streaming evict-first on SM120;
// PTX restricts .L2::evict_first exclusively to 256-bit .v8.b32/.v4.b64 loads).
__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_ca_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.L1::evict_normal.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// Native SM120 256-bit streaming loads (32B = 64 FP4 weights per lane).
__device__ __forceinline__ void ld_na_ef_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ void ld_na_ef_128b_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ void ld_en_efl2_128b_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::evict_normal.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// -----------------------------------------------------------------------------
// SM120 Strict IEEE FP32 Accumulation BF16 Tensor Core MMA & ldmatrix
// -----------------------------------------------------------------------------
using nvfp4_detail::mma_m16n8k16_bf16_f32;

__device__ __forceinline__ void mma4_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 wa, uint4 wb) {
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, wa.x, wa.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, wa.z, wa.w);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, wb.x, wb.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, wb.z, wb.w);
}

__device__ __forceinline__ void mma4_m8_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b,
    uint4 wa, uint4 wb) {
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, 0u, x0a.y, 0u, wa.x, wa.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, 0u, x0a.w, 0u, wa.z, wa.w);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, 0u, x0b.y, 0u, wb.x, wb.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, 0u, x0b.w, 0u, wb.z, wb.w);
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

// -----------------------------------------------------------------------------
// SM120 / SM120a Bit-Exact NVFP4 E2M1 x FP8 E4M3FN Dequantization
// -----------------------------------------------------------------------------
// Dual-mode bit-exact dequantization:
// - On sm_120a / sm_120f (Q4_NVFP4_HAS_E2M1_CVT == 1):
//     * Uses native Blackwell PTX `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` +
//       `__hmul2` (100% bit-exact FP16 product across all 4064 finite pairs!).
//     * Zero bias needed for GEMV (direct FP16->FP32) and direct BF16x2 pack for TC.
// - On plain sm_120 (`120-real`, Q4_NVFP4_HAS_E2M1_CVT == 0):
//     * Uses register-only `lop3` + `prmt` + single `mul.rn.bf16x2` with exact 2^118
//       scale bias (`(e2m1 * 2^-126) * (e4m3fn * 2^118) = (e2m1 * e4m3fn) * 2^-8`),
//       verified 100% bit-exact across all 4064 finite pairs with ZERO overflow/underflow.
//     * Epilogue multiplies the FP32 accumulator ONCE by `256.0f * weight_scale_2`.
static constexpr float kNvfp4ScaleBias2p118 = 3.3230699894622897e+35f; // exact 2^118
static constexpr float kNvfp4AccumUnbias = 256.0f;                     // exact 2^8

__device__ __forceinline__ float nvfp4_tc_eff_scale(float weight_scale_2) {
#if Q4_NVFP4_HAS_E2M1_CVT
    return weight_scale_2;
#else
    return weight_scale_2 * kNvfp4AccumUnbias;
#endif
}

__device__ __forceinline__ uint32_t f32_to_bf16x2_dup(float v) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(out) : "f"(v));
    return out;
}

using nvfp4_detail::cvt_e4m3_to_f32_dev;

__device__ __forceinline__ uint32_t cvt_e4m3_to_scale_u32(uint8_t b) {
#if Q4_NVFP4_HAS_E2M1_CVT
    const uint16_t h_in = static_cast<uint16_t>(b);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(h_in));
    const __half2 s = __low2half2(*reinterpret_cast<const __half2*>(&h2));
    return *reinterpret_cast<const uint32_t*>(&s);
#else
    return f32_to_bf16x2_dup(cvt_e4m3_to_f32_dev(b) * kNvfp4ScaleBias2p118);
#endif
}

__device__ __forceinline__ void cvt_e4m3x2_to_scale_u32x2(
    uint16_t sf16, uint32_t& s0, uint32_t& s1) {
    uint32_t h01;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(sf16));
    const __half2 hh = *reinterpret_cast<const __half2*>(&h01);
#if Q4_NVFP4_HAS_E2M1_CVT
    const __half2 a = __low2half2(hh);
    const __half2 b = __high2half2(hh);
    s0 = *reinterpret_cast<const uint32_t*>(&a);
    s1 = *reinterpret_cast<const uint32_t*>(&b);
#else
    const float2 f = __half22float2(hh);
    s0 = f32_to_bf16x2_dup(f.x * kNvfp4ScaleBias2p118);
    s1 = f32_to_bf16x2_dup(f.y * kNvfp4ScaleBias2p118);
#endif
}

__device__ __forceinline__ void cvt_e4m3x4_to_scale_u32x4(
    uint32_t sf4, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3) {
    uint32_t h01, h23;
    asm("{ .reg .b16 lo, hi;\n"
        "  mov.b32 {lo, hi}, %2;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, hi; }\n"
        : "=r"(h01), "=r"(h23)
        : "r"(sf4));
    const __half2 hh01 = *reinterpret_cast<const __half2*>(&h01);
    const __half2 hh23 = *reinterpret_cast<const __half2*>(&h23);
#if Q4_NVFP4_HAS_E2M1_CVT
    const __half2 a = __low2half2(hh01);
    const __half2 b = __high2half2(hh01);
    const __half2 c = __low2half2(hh23);
    const __half2 d = __high2half2(hh23);
    s0 = *reinterpret_cast<const uint32_t*>(&a);
    s1 = *reinterpret_cast<const uint32_t*>(&b);
    s2 = *reinterpret_cast<const uint32_t*>(&c);
    s3 = *reinterpret_cast<const uint32_t*>(&d);
#else
    const float2 f01 = __half22float2(hh01);
    const float2 f23 = __half22float2(hh23);
    s0 = f32_to_bf16x2_dup(f01.x * kNvfp4ScaleBias2p118);
    s1 = f32_to_bf16x2_dup(f01.y * kNvfp4ScaleBias2p118);
    s2 = f32_to_bf16x2_dup(f23.x * kNvfp4ScaleBias2p118);
    s3 = f32_to_bf16x2_dup(f23.y * kNvfp4ScaleBias2p118);
#endif
}

#if Q4_NVFP4_HAS_E2M1_CVT
using nvfp4_detail::unpack_nvfp4_u32_to_h2x4;

__device__ __forceinline__ uint32_t h2_to_bf16x2_u32(__half2 h) {
    const float2 f = __half22float2(h);
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f.x), "f"(f.y));
    return out;
}
#else
__device__ __forceinline__ void unpack_nvfp4_u32_raw(
    uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    auto make_pair = [](uint32_t m_raw, uint32_t s_raw) -> uint32_t {
        uint32_t m, p;
        asm("lop3.b32 %0, %1, 0x01C001C0, 0, 0xC0;" : "=r"(m) : "r"(m_raw));
        asm("lop3.b32 %0, %1, %2, 0x80008000, 0xF8;" : "=r"(p) : "r"(m), "r"(s_raw));
        return p;
    };
    const uint32_t p04 = make_pair(w << 6, w << 12);
    const uint32_t p15 = make_pair(w << 2, w << 8);
    const uint32_t p26 = make_pair(w >> 2, w << 4);
    const uint32_t p37 = make_pair(w >> 6, w);

    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r0) : "r"(p04), "r"(p15));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r1) : "r"(p26), "r"(p37));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(r2) : "r"(p04), "r"(p15));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(r3) : "r"(p26), "r"(p37));
}

__device__ __forceinline__ void unpack_nvfp4_u32_perm_raw(
    uint32_t w, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    auto make_pair = [](uint32_t m_raw, uint32_t s_raw) -> uint32_t {
        uint32_t m, p;
        asm("lop3.b32 %0, %1, 0x01C001C0, 0, 0xC0;" : "=r"(m) : "r"(m_raw));
        asm("lop3.b32 %0, %1, %2, 0x80008000, 0xF8;" : "=r"(p) : "r"(m), "r"(s_raw));
        return p;
    };
    r0 = make_pair(w << 6, w << 12);
    r1 = make_pair(w << 2, w << 8);
    r2 = make_pair(w >> 2, w << 4);
    r3 = make_pair(w >> 6, w);
}
#endif

// Canonical order BF16x8 (uint4) dequantization for Tensor Core MMA / SMEM staging.
__device__ __forceinline__ uint4 dequant_fp4_u32_to_bf16_u4(uint32_t w, uint32_t scale_u32) {
#if Q4_NVFP4_HAS_E2M1_CVT
    uint32_t h0, h1, h2, h3;
    nvfp4_detail::dequant_nvfp4_u32_to_f16x8(w, scale_u32, h0, h1, h2, h3);
    return make_uint4(h2_to_bf16x2_u32(*reinterpret_cast<const __half2*>(&h0)),
                      h2_to_bf16x2_u32(*reinterpret_cast<const __half2*>(&h1)),
                      h2_to_bf16x2_u32(*reinterpret_cast<const __half2*>(&h2)),
                      h2_to_bf16x2_u32(*reinterpret_cast<const __half2*>(&h3)));
#else
    uint32_t r0, r1, r2, r3;
    unpack_nvfp4_u32_raw(w, r0, r1, r2, r3);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(scale_u32));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(scale_u32));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r2) : "r"(r2), "r"(scale_u32));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r3) : "r"(r3), "r"(scale_u32));
    return make_uint4(r0, r1, r2, r3);
#endif
}

// Unpack 8 NVFP4 weights directly to 4 float2s in canonical order (0,1)(2,3)(4,5)(6,7)
// on sm_120a (via native cvt.rn.f16x2.e2m1x2 + __hmul2), or permuted (0,4)(1,5)(2,6)(3,7)
// on plain sm_120 (zero PRMT!).
__device__ __forceinline__ void dequant_fp4_u32_to_f32_pairs(
    uint32_t w, uint32_t scale_u32,
    float2& p0, float2& p1, float2& p2, float2& p3) {
#if Q4_NVFP4_HAS_E2M1_CVT
    uint32_t h0, h1, h2, h3;
    nvfp4_detail::dequant_nvfp4_u32_to_f16x8(w, scale_u32, h0, h1, h2, h3);
    p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    p2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    p3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
#else
    uint32_t r0, r1, r2, r3;
    unpack_nvfp4_u32_perm_raw(w, r0, r1, r2, r3);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(scale_u32));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(scale_u32));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r2) : "r"(r2), "r"(scale_u32));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r3) : "r"(r3), "r"(scale_u32));
    p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0));
    p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1));
    p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r2));
    p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r3));
#endif
}

__device__ __forceinline__ float fma8_pairs(
    float acc,
    float2 x01, float2 x23, float2 x45, float2 x67,
    float2 w0, float2 w1, float2 w2, float2 w3) {
#if Q4_NVFP4_HAS_E2M1_CVT
    acc = fmaf(x01.x, w0.x, acc);
    acc = fmaf(x01.y, w0.y, acc);
    acc = fmaf(x23.x, w1.x, acc);
    acc = fmaf(x23.y, w1.y, acc);
    acc = fmaf(x45.x, w2.x, acc);
    acc = fmaf(x45.y, w2.y, acc);
    acc = fmaf(x67.x, w3.x, acc);
    acc = fmaf(x67.y, w3.y, acc);
#else
    acc = fmaf(x01.x, w0.x, acc);
    acc = fmaf(x45.x, w0.y, acc);
    acc = fmaf(x01.y, w1.x, acc);
    acc = fmaf(x45.y, w1.y, acc);
    acc = fmaf(x23.x, w2.x, acc);
    acc = fmaf(x67.x, w2.y, acc);
    acc = fmaf(x23.y, w3.x, acc);
    acc = fmaf(x67.y, w3.y, acc);
#endif
    return acc;
}

template <int kMTile>
__device__ __forceinline__ void accum_fp4_16_1row(
    uint32_t w_lo,
    uint32_t w_hi,
    uint32_t scale_u32,
    const uint4* __restrict__ x_base,
    int64_t k_u4,
    int ku4_off,
    float (&acc)[kMTile]) {
    float2 a0, a1, a2, a3;
    float2 b0, b1, b2, b3;
    dequant_fp4_u32_to_f32_pairs(w_lo, scale_u32, a0, a1, a2, a3);
    dequant_fp4_u32_to_f32_pairs(w_hi, scale_u32, b0, b1, b2, b3);
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        uint4 x0, x1;
        ld_el_v8(x_base + static_cast<int64_t>(m) * k_u4 + ku4_off, x0, x1);
        const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float s = acc[m];
        s = fma8_pairs(s,
                       __bfloat1622float2(xp0[0]), __bfloat1622float2(xp0[1]),
                       __bfloat1622float2(xp0[2]), __bfloat1622float2(xp0[3]),
                       a0, a1, a2, a3);
        s = fma8_pairs(s,
                       __bfloat1622float2(xp1[0]), __bfloat1622float2(xp1[1]),
                       __bfloat1622float2(xp1[2]), __bfloat1622float2(xp1[3]),
                       b0, b1, b2, b3);
        acc[m] = s;
    }
}

template <int kMTile>
__device__ __forceinline__ void accum_fp4_8_2rows(
    uint32_t w0_u32,
    uint32_t s0_u32,
    uint32_t w1_u32,
    uint32_t s1_u32,
    const uint4* __restrict__ x_base,
    int64_t k_u4,
    int ku4_off,
    float (&acc0)[kMTile],
    float (&acc1)[kMTile]) {
    float2 a0, a1, a2, a3;
    float2 b0, b1, b2, b3;
    dequant_fp4_u32_to_f32_pairs(w0_u32, s0_u32, a0, a1, a2, a3);
    dequant_fp4_u32_to_f32_pairs(w1_u32, s1_u32, b0, b1, b2, b3);
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const uint4 xv = ld_el_u4(x_base + static_cast<int64_t>(m) * k_u4 + ku4_off);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 x01 = __bfloat1622float2(xp[0]);
        const float2 x23 = __bfloat1622float2(xp[1]);
        const float2 x45 = __bfloat1622float2(xp[2]);
        const float2 x67 = __bfloat1622float2(xp[3]);
        acc0[m] = fma8_pairs(acc0[m], x01, x23, x45, x67, a0, a1, a2, a3);
        acc1[m] = fma8_pairs(acc1[m], x01, x23, x45, x67, b0, b1, b2, b3);
    }
}

// -----------------------------------------------------------------------------
// Fast SM120 Math, Warp Reduction & Top-K Primitives (ZERO CALL.REL, STACK:0)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float fast_tanh_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    return t;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * fmaf(0.5f, fast_tanh_f32(0.5f * x), 0.5f);
}

__device__ __forceinline__ float apply_lm_head_epilogue_dev(
    float raw_logit, float output_multiplier, float logit_softcap, float inv_softcap) {
    float v = raw_logit * output_multiplier;
    if (logit_softcap > 0.0f) {
        v = logit_softcap * fast_tanh_f32(v * inv_softcap);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ bool better_tok(float a_val, int32_t a_id,
                                           float b_val, int32_t b_id) {
    return (a_val > b_val) || (a_val == b_val && a_id < b_id);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& id) {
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

__device__ __forceinline__ void warp_merge_top64_from_128(
    float* __restrict__ vals, int32_t* __restrict__ ids, int lane) {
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

__device__ __forceinline__ void warp_merge_top32_reg(
    float& best_v, int32_t& best_id, float cand_v, int32_t cand_id, int lane) {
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
    if (better_tok(cand_v, cand_id, best_v, best_id)) {
        best_v = cand_v;
        best_id = cand_id;
    }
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

// =============================================================================
// 1A. SM120 NVFP4 W4A16 Streaming GEMV Fast Path (M = 1..6, K % 64 == 0)
// =============================================================================
// Variant 1A-i: 2 rows per warp, 4 warps/CTA = 8 rows/CTA (ZERO SMEM, ZERO __syncthreads()!)
// Issues 2 concurrent 256-bit weight loads (64 FP4 each) + 2x 32-bit scale loads per lane,
// reusing every X load & unpack across both rows. Ideal for wide N >= 4096, M = 1..4.
template <int kMTile, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(128, (kMTile <= 2 ? 6 : 4))
void nvfp4_gemv_2row_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k,
    float weight_scale_2) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= n) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }
    const bool has_row1 = (row0 + 1 < n);
    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);

    const uint4* __restrict__ w0_u4 =
        reinterpret_cast<const uint4*>(w_data) + static_cast<int64_t>(row0) * (k_chunks64 * 2);
    const uint4* __restrict__ w1_u4 =
        has_row1 ? (w0_u4 + k_chunks64 * 2) : w0_u4;
    const uint32_t* __restrict__ s0_u32 =
        reinterpret_cast<const uint32_t*>(w_scale) + static_cast<int64_t>(row0) * k_chunks64;
    const uint32_t* __restrict__ s1_u32 =
        has_row1 ? (s0_u32 + k_chunks64) : s0_u32;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x);

    float acc0[kMTile];
    float acc1[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    auto process_chunk = [&](uint4 wa_lo, uint4 wa_hi, uint32_t sfa,
                             uint4 wb_lo, uint4 wb_hi, uint32_t sfb,
                             int c_idx) {
        uint32_t sa0, sa1, sa2, sa3;
        uint32_t sb0, sb1, sb2, sb3;
        cvt_e4m3x4_to_scale_u32x4(sfa, sa0, sa1, sa2, sa3);
        cvt_e4m3x4_to_scale_u32x4(sfb, sb0, sb1, sb2, sb3);
        const int ku4 = c_idx << 3;
        accum_fp4_8_2rows<kMTile>(wa_lo.x, sa0, wb_lo.x, sb0, x_u4, k_u4, ku4 + 0, acc0, acc1);
        accum_fp4_8_2rows<kMTile>(wa_lo.y, sa0, wb_lo.y, sb0, x_u4, k_u4, ku4 + 1, acc0, acc1);
        accum_fp4_8_2rows<kMTile>(wa_lo.z, sa1, wb_lo.z, sb1, x_u4, k_u4, ku4 + 2, acc0, acc1);
        accum_fp4_8_2rows<kMTile>(wa_lo.w, sa1, wb_lo.w, sb1, x_u4, k_u4, ku4 + 3, acc0, acc1);
        accum_fp4_8_2rows<kMTile>(wa_hi.x, sa2, wb_hi.x, sb2, x_u4, k_u4, ku4 + 4, acc0, acc1);
        accum_fp4_8_2rows<kMTile>(wa_hi.y, sa2, wb_hi.y, sb2, x_u4, k_u4, ku4 + 5, acc0, acc1);
        accum_fp4_8_2rows<kMTile>(wa_hi.z, sa3, wb_hi.z, sb3, x_u4, k_u4, ku4 + 6, acc0, acc1);
        accum_fp4_8_2rows<kMTile>(wa_hi.w, sa3, wb_hi.w, sb3, x_u4, k_u4, ku4 + 7, acc0, acc1);
    };

    int c = lane;
    if constexpr (kPdlWait) {
        uint4 wa_lo{0, 0, 0, 0}, wa_hi{0, 0, 0, 0};
        uint4 wb_lo{0, 0, 0, 0}, wb_hi{0, 0, 0, 0};
        uint32_t sfa = 0u, sfb = 0u;
        const bool has_first = (c < k_chunks64);
        if (has_first) {
            ld_na_ef_128b_v8(w0_u4 + c * 2, wa_lo, wa_hi);
            sfa = ld_cs_u32(s0_u32 + c);
            ld_na_ef_128b_v8(w1_u4 + c * 2, wb_lo, wb_hi);
            sfb = ld_cs_u32(s1_u32 + c);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            process_chunk(wa_lo, wa_hi, sfa, wb_lo, wb_hi, sfb, c);
            c += 32;
            #pragma unroll 1
            for (; c < k_chunks64; c += 32) {
                ld_na_ef_128b_v8(w0_u4 + c * 2, wa_lo, wa_hi);
                sfa = ld_cs_u32(s0_u32 + c);
                ld_na_ef_128b_v8(w1_u4 + c * 2, wb_lo, wb_hi);
                sfb = ld_cs_u32(s1_u32 + c);
                process_chunk(wa_lo, wa_hi, sfa, wb_lo, wb_hi, sfb, c);
            }
        }
    } else {
        #pragma unroll 1
        for (; c < k_chunks64; c += 32) {
            uint4 wa_lo, wa_hi, wb_lo, wb_hi;
            ld_na_ef_128b_v8(w0_u4 + c * 2, wa_lo, wa_hi);
            const uint32_t sfa = ld_cs_u32(s0_u32 + c);
            ld_na_ef_128b_v8(w1_u4 + c * 2, wb_lo, wb_hi);
            const uint32_t sfb = ld_cs_u32(s1_u32 + c);
            process_chunk(wa_lo, wa_hi, sfa, wb_lo, wb_hi, sfb, c);
        }
    }

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float sum0 = warp_reduce_sum(acc0[m]) * eff_scale;
        const float sum1 = warp_reduce_sum(acc1[m]) * eff_scale;
        if (lane == 0) {
            const int64_t dst = static_cast<int64_t>(m) * n + row0;
            y[dst] = __float2bfloat16_rn(sum0);
            if (has_row1) {
                y[dst + 1] = __float2bfloat16_rn(sum1);
            }
        }
    }
}

// Variant 1A-ii: 1 row per warp, 4 warps/CTA = 4 rows/CTA (ZERO SMEM, ZERO __syncthreads()!)
// Ultra-lean register footprint for M = 5..6 and medium-wide N, with 256-bit W + X loads.
template <int kMTile, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(128, (kMTile <= 4 ? 6 : 4))
void nvfp4_gemv_1row_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k,
    float weight_scale_2) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    const uint4* __restrict__ w_u4 =
        reinterpret_cast<const uint4*>(w_data) + static_cast<int64_t>(row) * (k_chunks64 * 2);
    const uint32_t* __restrict__ s_u32 =
        reinterpret_cast<const uint32_t*>(w_scale) + static_cast<int64_t>(row) * k_chunks64;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x);

    float acc[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc[m] = 0.0f;
    }

    auto process_chunk = [&](uint4 w_lo, uint4 w_hi, uint32_t sf4, int c_idx) {
        uint32_t sb0, sb1, sb2, sb3;
        cvt_e4m3x4_to_scale_u32x4(sf4, sb0, sb1, sb2, sb3);
        const int ku4 = c_idx << 3;
        accum_fp4_16_1row<kMTile>(w_lo.x, w_lo.y, sb0, x_u4, k_u4, ku4 + 0, acc);
        accum_fp4_16_1row<kMTile>(w_lo.z, w_lo.w, sb1, x_u4, k_u4, ku4 + 2, acc);
        accum_fp4_16_1row<kMTile>(w_hi.x, w_hi.y, sb2, x_u4, k_u4, ku4 + 4, acc);
        accum_fp4_16_1row<kMTile>(w_hi.z, w_hi.w, sb3, x_u4, k_u4, ku4 + 6, acc);
    };

    int c = lane;
    if constexpr (kPdlWait) {
        uint4 w_lo{0, 0, 0, 0}, w_hi{0, 0, 0, 0};
        uint32_t sf4 = 0u;
        const bool has_first = (c < k_chunks64);
        if (has_first) {
            ld_na_ef_128b_v8(w_u4 + c * 2, w_lo, w_hi);
            sf4 = ld_cs_u32(s_u32 + c);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            process_chunk(w_lo, w_hi, sf4, c);
            c += 32;
            #pragma unroll 1
            for (; c < k_chunks64; c += 32) {
                ld_na_ef_128b_v8(w_u4 + c * 2, w_lo, w_hi);
                sf4 = ld_cs_u32(s_u32 + c);
                process_chunk(w_lo, w_hi, sf4, c);
            }
        }
    } else {
        #pragma unroll 1
        for (; c < k_chunks64; c += 32) {
            uint4 w_lo, w_hi;
            ld_na_ef_128b_v8(w_u4 + c * 2, w_lo, w_hi);
            const uint32_t sf4 = ld_cs_u32(s_u32 + c);
            process_chunk(w_lo, w_hi, sf4, c);
        }
    }

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float sum = warp_reduce_sum(acc[m]) * eff_scale;
        if (lane == 0) {
            y[static_cast<int64_t>(m) * n + row] = __float2bfloat16_rn(sum);
        }
    }
}

// Variant 1A-iii: Multi-warp cooperative 1-row/CTA K-reduction for narrow/medium N <= 2560
// (e.g. [2048, 6656], [256, 6656]) so all 188 SMs stay saturated without Split-K overhead.
template <int kMTile, int kWarpsPerRow, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(kWarpsPerRow * 32, (kWarpsPerRow <= 2 ? 6 : 4))
void nvfp4_gemv_coop_row_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k,
    float weight_scale_2) {
    __shared__ float s_acc[kMTile][kWarpsPerRow];
    const int row = blockIdx.x;
    if (row >= n) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    constexpr int kStride = kWarpsPerRow * 32;

    const uint4* __restrict__ w_u4 =
        reinterpret_cast<const uint4*>(w_data) + static_cast<int64_t>(row) * (k_chunks64 * 2);
    const uint32_t* __restrict__ s_u32 =
        reinterpret_cast<const uint32_t*>(w_scale) + static_cast<int64_t>(row) * k_chunks64;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x);

    float acc[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc[m] = 0.0f;
    }

    auto process_chunk = [&](uint4 w_lo, uint4 w_hi, uint32_t sf4, int c_idx) {
        uint32_t sb0, sb1, sb2, sb3;
        cvt_e4m3x4_to_scale_u32x4(sf4, sb0, sb1, sb2, sb3);
        const int ku4 = c_idx << 3;
        accum_fp4_16_1row<kMTile>(w_lo.x, w_lo.y, sb0, x_u4, k_u4, ku4 + 0, acc);
        accum_fp4_16_1row<kMTile>(w_lo.z, w_lo.w, sb1, x_u4, k_u4, ku4 + 2, acc);
        accum_fp4_16_1row<kMTile>(w_hi.x, w_hi.y, sb2, x_u4, k_u4, ku4 + 4, acc);
        accum_fp4_16_1row<kMTile>(w_hi.z, w_hi.w, sb3, x_u4, k_u4, ku4 + 6, acc);
    };

    int c = warp_id * 32 + lane;
    if constexpr (kPdlWait) {
        uint4 w_lo{0, 0, 0, 0}, w_hi{0, 0, 0, 0};
        uint32_t sf4 = 0u;
        const bool has_first = (c < k_chunks64);
        if (has_first) {
            ld_na_ef_v8(w_u4 + c * 2, w_lo, w_hi);
            sf4 = ld_cs_u32(s_u32 + c);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            process_chunk(w_lo, w_hi, sf4, c);
            c += kStride;
            #pragma unroll 1
            for (; c < k_chunks64; c += kStride) {
                ld_na_ef_v8(w_u4 + c * 2, w_lo, w_hi);
                sf4 = ld_cs_u32(s_u32 + c);
                process_chunk(w_lo, w_hi, sf4, c);
            }
        }
    } else {
        #pragma unroll 1
        for (; c < k_chunks64; c += kStride) {
            uint4 w_lo, w_hi;
            ld_na_ef_v8(w_u4 + c * 2, w_lo, w_hi);
            const uint32_t sf4 = ld_cs_u32(s_u32 + c);
            process_chunk(w_lo, w_hi, sf4, c);
        }
    }

    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            s_acc[m][warp_id] = sum;
        }
    }
    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
        #pragma unroll
        for (int m = 0; m < kMTile; ++m) {
            float total = s_acc[m][0];
            #pragma unroll
            for (int kw = 1; kw < kWarpsPerRow; ++kw) {
                total += s_acc[m][kw];
            }
            y[static_cast<int64_t>(m) * n + row] = __float2bfloat16_rn(total * eff_scale);
        }
    }
}

// =============================================================================
// 1B. SM120 Zero-Spill BF16 Tensor Core W4A16 GEMM (M = 7..8192, K % 64 == 0)
// =============================================================================
template <int kMChunks, bool kM8Only>
__device__ __forceinline__ void mma16_nvfp4_chunk64(
    float (&c)[kMChunks][4],
    uint4 w_lo,
    uint4 w_hi,
    uint32_t sf4,
    const uint4* __restrict__ x_base_g,
    int64_t stride8_u4,
    int ku4_base,
    int m_off,
    int g,
    int m) {
    uint32_t sb[4];
    cvt_e4m3x4_to_scale_u32x4(sf4, sb[0], sb[1], sb[2], sb[3]);
    const uint32_t wu[8] = {
        w_lo.x, w_lo.y, w_lo.z, w_lo.w,
        w_hi.x, w_hi.y, w_hi.z, w_hi.w
    };
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        const uint4 wa = dequant_fp4_u32_to_bf16_u4(wu[blk * 2 + 0], sb[blk]);
        const uint4 wb = dequant_fp4_u32_to_bf16_u4(wu[blk * 2 + 1], sb[blk]);
        const int ku4 = ku4_base + blk * 2;
        if constexpr (kM8Only) {
            uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
            if (m_off + g < m) {
                ld_el_v8(x_base_g + ku4, x0a, x0b);
            }
            mma4_m8_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3], x0a, x0b, wa, wb);
        } else {
            const uint4* x_cur = x_base_g + ku4;
            #pragma unroll
            for (int mc = 0; mc < kMChunks; ++mc) {
                uint4 x0a{0u, 0u, 0u, 0u}, x0b{0u, 0u, 0u, 0u};
                uint4 x1a{0u, 0u, 0u, 0u}, x1b{0u, 0u, 0u, 0u};
                if (m_off + mc * 16 + g < m) {
                    ld_el_v8(x_cur, x0a, x0b);
                }
                x_cur += stride8_u4;
                if (m_off + mc * 16 + g + 8 < m) {
                    ld_el_v8(x_cur, x1a, x1b);
                }
                x_cur += stride8_u4;
                mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                 x0a, x0b, x1a, x1b, wa, wb);
            }
        }
    }
}

template <int kMChunks, bool kM8Only, int kWarpsK, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(kWarpsK * 32, (kWarpsK <= 4 ? 4 : 2))
void nvfp4_w4a16_tc_smallm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k,
    float weight_scale_2) {
    constexpr int kRowsM = kM8Only ? 8 : (kMChunks * 16);
    alignas(16) __shared__ float s_red[kWarpsK][kRowsM][8];

    const int n_base = blockIdx.x * 8;
    const int m_off = blockIdx.y * kRowsM;
    if (n_base >= n || m_off >= m) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int wk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    const int64_t stride8_u4 = static_cast<int64_t>(8) * k_u4;

    const int r = n_base + g;
    const int safe_r = (r < n) ? r : (n - 1);
    const uint4* __restrict__ w_u4 =
        reinterpret_cast<const uint4*>(w_data) + static_cast<int64_t>(safe_r) * (k_chunks64 * 2);
    const uint32_t* __restrict__ s_u32 =
        reinterpret_cast<const uint32_t*>(w_scale) + static_cast<int64_t>(safe_r) * k_chunks64;
    const uint4* __restrict__ x_base_g =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(m_off + g) * k_u4;

    float c[kMChunks][4];
    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        c[mc][0] = 0.0f; c[mc][1] = 0.0f; c[mc][2] = 0.0f; c[mc][3] = 0.0f;
    }

    constexpr int kChunkStride = kWarpsK * 4;
    int chunk = wk * 4 + t;

    auto load_w = [&](int c_idx, uint4& w_lo, uint4& w_hi, uint32_t& sf4) {
        if (c_idx < k_chunks64) {
            ld_na_ef_128b_v8(w_u4 + c_idx * 2, w_lo, w_hi);
            sf4 = ld_cs_u32(s_u32 + c_idx);
        } else {
            w_lo = make_uint4(0u, 0u, 0u, 0u);
            w_hi = make_uint4(0u, 0u, 0u, 0u);
            sf4 = 0u;
        }
    };

    if constexpr (kPdlWait) {
        uint4 w_lo{0u, 0u, 0u, 0u}, w_hi{0u, 0u, 0u, 0u};
        uint32_t sf4 = 0u;
        const bool warp_has_first = ((wk * 4) < k_chunks64);
        if (warp_has_first) {
            load_w(chunk, w_lo, w_hi, sf4);
        }
        cudaGridDependencySynchronize();
        if (warp_has_first) {
            if (chunk < k_chunks64) {
                mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                    c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
            } else {
                const uint4 z{0u, 0u, 0u, 0u};
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    if constexpr (kM8Only) {
                        mma4_m8_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3], z, z, z, z);
                    } else {
                        #pragma unroll
                        for (int mc = 0; mc < kMChunks; ++mc) {
                            mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                             z, z, z, z, z, z);
                        }
                    }
                }
            }
            chunk += kChunkStride;
        }
    }

    const int full_end = k_chunks64 & ~3;
    #pragma unroll 1
    for (; chunk < full_end; chunk += kChunkStride) {
        uint4 w_lo, w_hi;
        ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
        const uint32_t sf4 = ld_cs_u32(s_u32 + chunk);
        mma16_nvfp4_chunk64<kMChunks, kM8Only>(
            c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
    }

    if ((chunk - t) < k_chunks64) {
        uint4 w_lo, w_hi;
        uint32_t sf4;
        load_w(chunk, w_lo, w_hi, sf4);
        if (chunk < k_chunks64) {
            mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
        } else {
            const uint4 z{0u, 0u, 0u, 0u};
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                if constexpr (kM8Only) {
                    mma4_m8_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3], z, z, z, z);
                } else {
                    #pragma unroll
                    for (int mc = 0; mc < kMChunks; ++mc) {
                        mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                         z, z, z, z, z, z);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        s_red[wk][mc * 16 + g][2 * t + 0] = c[mc][0];
        s_red[wk][mc * 16 + g][2 * t + 1] = c[mc][1];
        if constexpr (!kM8Only) {
            s_red[wk][mc * 16 + g + 8][2 * t + 0] = c[mc][2];
            s_red[wk][mc * 16 + g + 8][2 * t + 1] = c[mc][3];
        }
    }
    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    __syncthreads();

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    constexpr int kTotalOut = kRowsM * 8;
    for (int idx = threadIdx.x; idx < kTotalOut; idx += kWarpsK * 32) {
        const int rm = idx >> 3;
        const int rn = idx & 7;
        const int gm = m_off + rm;
        const int gn = n_base + rn;
        if (gm < m && gn < n) {
            float sum = s_red[0][rm][rn];
            #pragma unroll
            for (int w = 1; w < kWarpsK; ++w) {
                sum += s_red[w][rm][rn];
            }
            y[static_cast<int64_t>(gm) * n + gn] = __float2bfloat16_rn(sum * eff_scale);
        }
    }
}

// Fast Path B2: High-Throughput SMEM-Tiled SM120 BF16 Tensor Core W4A16 GEMM (M = 33..8192).
template <int kBM, int kBN, bool kPdlWait, bool kPdlTrigger, bool kLmHeadMode = false>
__global__ __launch_bounds__((kBM == 128 ? 256 : 128), (kBM == 128 ? 2 : 3))
void nvfp4_w4a16_tc_smem_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int m,
    int n,
    int k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kBK = 64;
    constexpr int kSmemStride = kBK + 8;
    constexpr int kThreads = (kBM == 128) ? 256 : 128;
    constexpr int kRowsPerPassA = kThreads / 8;
    constexpr int kPassesA = kBM / kRowsPerPassA;
    constexpr int kWarpNTiles = (kBN / 2) / 8;

    alignas(16) __shared__ __nv_bfloat16 sA[kBM][kSmemStride];
    alignas(16) __shared__ __nv_bfloat16 sB[kBN][kSmemStride];

    const int cta_n = blockIdx.x * kBN;
    const int cta_m = blockIdx.y * kBM;
    if (cta_n >= n || cta_m >= m) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int m_off = warp_m * 32;
    const int n_off = warp_n * (kBN / 2);

    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    const int64_t k_fp4_u2 = static_cast<int64_t>(k >> 4);
    const int64_t k_fp4_u4 = static_cast<int64_t>(k >> 5);
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x);

    float c[2][kWarpNTiles][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < kWarpNTiles; ++nt) {
            c[mt][nt][0] = 0.0f; c[mt][nt][1] = 0.0f; c[mt][nt][2] = 0.0f; c[mt][nt][3] = 0.0f;
        }
    }

    const int row_a_in_pass = threadIdx.x >> 3;
    const int col_a_u4 = threadIdx.x & 7;

    auto load_tile_a = [&](int k_base) {
        const int64_t ku4_base = static_cast<int64_t>(k_base >> 3) + col_a_u4;
        #pragma unroll
        for (int p = 0; p < kPassesA; ++p) {
            const int lm = p * kRowsPerPassA + row_a_in_pass;
            const int gm = cta_m + lm;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gm < m) {
                v = ld_ca_u4(x_u4 + static_cast<int64_t>(gm) * k_u4 + ku4_base);
            }
            *reinterpret_cast<uint4*>(&sA[lm][col_a_u4 * 8]) = v;
        }
    };

    auto load_dequant_tile_b = [&](int k_base) {
        if constexpr (kBN == 64 && kThreads == 128) {
            const int ln = threadIdx.x >> 1;
            const int half = threadIdx.x & 1;
            const int gn = cta_n + ln;
            uint4* dst = reinterpret_cast<uint4*>(&sB[ln][half * 32]);
            if (gn < n) {
                const uint4* w_ptr =
                    reinterpret_cast<const uint4*>(w_data) +
                    static_cast<int64_t>(gn) * k_fp4_u4 + (k_base >> 5) + half;
                const uint4 pk = ld_cs_u4(w_ptr);
                const uint16_t sf16 = *reinterpret_cast<const uint16_t*>(
                    w_scale + static_cast<int64_t>(gn) * k_fp4_u2 + (k_base >> 4) + half * 2);
                uint32_t sb0, sb1;
                cvt_e4m3x2_to_scale_u32x2(sf16, sb0, sb1);
                dst[0] = dequant_fp4_u32_to_bf16_u4(pk.x, sb0);
                dst[1] = dequant_fp4_u32_to_bf16_u4(pk.y, sb0);
                dst[2] = dequant_fp4_u32_to_bf16_u4(pk.z, sb1);
                dst[3] = dequant_fp4_u32_to_bf16_u4(pk.w, sb1);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
            }
        } else {
            const int ln = threadIdx.x >> 2;
            const int q = threadIdx.x & 3;
            const int gn = cta_n + ln;
            uint4* dst = reinterpret_cast<uint4*>(&sB[ln][q * 16]);
            if (gn < n) {
                const uint2* w_ptr =
                    reinterpret_cast<const uint2*>(w_data) +
                    static_cast<int64_t>(gn) * k_fp4_u2 + (k_base >> 4) + q;
                const uint2 pk = ld_cs_u2(w_ptr);
                const uint8_t sf8 =
                    w_scale[static_cast<int64_t>(gn) * k_fp4_u2 + (k_base >> 4) + q];
                const uint32_t sb = cvt_e4m3_to_scale_u32(sf8);
                dst[0] = dequant_fp4_u32_to_bf16_u4(pk.x, sb);
                dst[1] = dequant_fp4_u32_to_bf16_u4(pk.y, sb);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst[0] = z; dst[1] = z;
            }
        }
    };

    auto compute_tile_mma = [&]() {
        const int a_row_rel = lane & 15;
        const int a_col_rel = (lane >> 4) * 8;
        const int b_row_rel = ((lane >> 4) * 8) + (lane & 7);
        const int b_col_rel = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int ks = 0; ks < kBK; ks += 16) {
            uint32_t a0[4], a1[4];
            ldmatrix_x4_b16(a0[0], a0[1], a0[2], a0[3], &sA[m_off + a_row_rel][ks + a_col_rel]);
            ldmatrix_x4_b16(a1[0], a1[1], a1[2], a1[3], &sA[m_off + 16 + a_row_rel][ks + a_col_rel]);
            #pragma unroll
            for (int np = 0; np < kWarpNTiles / 2; ++np) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_b16(b0, b1, b2, b3, &sB[n_off + np * 16 + b_row_rel][ks + b_col_rel]);
                mma_m16n8k16_bf16_f32(c[0][np * 2 + 0][0], c[0][np * 2 + 0][1],
                                      c[0][np * 2 + 0][2], c[0][np * 2 + 0][3],
                                      a0[0], a0[1], a0[2], a0[3], b0, b1);
                mma_m16n8k16_bf16_f32(c[0][np * 2 + 1][0], c[0][np * 2 + 1][1],
                                      c[0][np * 2 + 1][2], c[0][np * 2 + 1][3],
                                      a0[0], a0[1], a0[2], a0[3], b2, b3);
                mma_m16n8k16_bf16_f32(c[1][np * 2 + 0][0], c[1][np * 2 + 0][1],
                                      c[1][np * 2 + 0][2], c[1][np * 2 + 0][3],
                                      a1[0], a1[1], a1[2], a1[3], b0, b1);
                mma_m16n8k16_bf16_f32(c[1][np * 2 + 1][0], c[1][np * 2 + 1][1],
                                      c[1][np * 2 + 1][2], c[1][np * 2 + 1][3],
                                      a1[0], a1[1], a1[2], a1[3], b2, b3);
            }
        }
    };

    int k_start = 0;
    if constexpr (kPdlWait) {
        if (k > 0) {
            load_dequant_tile_b(0);
        }
        cudaGridDependencySynchronize();
        if (k > 0) {
            load_tile_a(0);
            __syncthreads();
            compute_tile_mma();
            __syncthreads();
            k_start = kBK;
        }
    }

    #pragma unroll 1
    for (int k_base = k_start; k_base < k; k_base += kBK) {
        load_tile_a(k_base);
        load_dequant_tile_b(k_base);
        __syncthreads();
        compute_tile_mma();
        __syncthreads();
    }

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int row0 = cta_m + m_off + mt * 16 + g;
        const int row1 = row0 + 8;
        #pragma unroll
        for (int nt = 0; nt < kWarpNTiles; ++nt) {
            const int col0 = cta_n + n_off + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            auto emit_val = [&](int r, int col, float acc_v) {
                float v = acc_v * eff_scale;
                if constexpr (kLmHeadMode) {
                    v = apply_lm_head_epilogue_dev(v, output_multiplier, logit_softcap, inv_softcap);
                    const int64_t idx = static_cast<int64_t>(r) * n + col;
                    if (y_f32 != nullptr) y_f32[idx] = v;
                    if (y_bf16 != nullptr) y_bf16[idx] = __float2bfloat16_rn(v);
                } else {
                    y_bf16[static_cast<int64_t>(r) * n + col] = __float2bfloat16_rn(v);
                }
            };
            if (row0 < m) {
                if (col0 < n) emit_val(row0, col0, c[mt][nt][0]);
                if (col1 < n) emit_val(row0, col1, c[mt][nt][1]);
            }
            if (row1 < m) {
                if (col0 < n) emit_val(row1, col0, c[mt][nt][2]);
                if (col1 < n) emit_val(row1, col1, c[mt][nt][3]);
            }
        }
    }
}

// =============================================================================
// 1C. Safe General Fallback for ANY K % 16 == 0, arbitrary N, M, alignment
// =============================================================================
__device__ __forceinline__ float fp4_nibble_to_f32_dev(uint8_t nibble) {
    const uint32_t s = (static_cast<uint32_t>(nibble) & 8u) << 28;
    const uint32_t mag = static_cast<uint32_t>(nibble) & 7u;
    float v = 0.0f;
    if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else if (mag == 7u) v = 6.0f;
    const uint32_t bits = __float_as_uint(v) | s;
    return __uint_as_float(bits);
}

template <bool kPdlWait, bool kPdlTrigger, bool kLmHeadMode = false>
__global__ __launch_bounds__(128, 4)
void nvfp4_w4a16_fallback_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    int m,
    int n,
    int k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_n = blockIdx.x * 4 + warp_id;
    const int row_m = blockIdx.y;

    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    if (row_n >= n || row_m >= m) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int k_blocks16 = k >> 4;
    const uint8_t* __restrict__ w_row = w_data + static_cast<int64_t>(row_n) * (k >> 1);
    const uint8_t* __restrict__ s_row = w_scale + static_cast<int64_t>(row_n) * k_blocks16;
    const __nv_bfloat16* __restrict__ x_row = x + static_cast<int64_t>(row_m) * k;

    float acc = 0.0f;
    for (int b = lane; b < k_blocks16; b += 32) {
        const float sf = cvt_e4m3_to_f32_dev(s_row[b]);
        const int col0 = b << 4;
        const int byte0 = b << 3;
        float blk_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint8_t packed = w_row[byte0 + i];
            const float w0 = fp4_nibble_to_f32_dev(packed & 0xFu);
            const float w1 = fp4_nibble_to_f32_dev((packed >> 4) & 0xFu);
            const float x0 = __bfloat162float(x_row[col0 + i * 2 + 0]);
            const float x1 = __bfloat162float(x_row[col0 + i * 2 + 1]);
            blk_sum = fmaf(x0, w0, blk_sum);
            blk_sum = fmaf(x1, w1, blk_sum);
        }
        acc = fmaf(blk_sum, sf, acc);
    }

    const float raw = warp_reduce_sum(acc) * weight_scale_2;
    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
    if (lane == 0) {
        const int64_t idx = static_cast<int64_t>(row_m) * n + row_n;
        if constexpr (kLmHeadMode) {
            const float v = apply_lm_head_epilogue_dev(
                raw, output_multiplier, logit_softcap, inv_softcap);
            if (y_f32 != nullptr) y_f32[idx] = v;
            if (y_bf16 != nullptr) y_bf16[idx] = __float2bfloat16_rn(v);
        } else {
            y_bf16[idx] = __float2bfloat16_rn(raw);
        }
    }
}

// =============================================================================
// 2. Fused SwiGLU -> BF16 (128-bit vectorized + scalar fallback, PDL support)
// =============================================================================
template <bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256, 4)
void fused_swiglu_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out_bf16,
    int m,
    int intermediate_size) {
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    const int i_u4 = intermediate_size >> 3;
    const int64_t total_u4 = static_cast<int64_t>(m) * i_u4;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    const uint4* __restrict__ src_u4 = reinterpret_cast<const uint4*>(gate_up);
    uint4* __restrict__ dst_u4 = reinterpret_cast<uint4*>(out_bf16);

    for (int64_t idx = tid; idx < total_u4; idx += stride) {
        const int64_t row = idx / i_u4;
        const int64_t col = idx - row * i_u4;
        const int64_t row_base = row * (static_cast<int64_t>(i_u4) * 2);
        const uint4 g_u4 = ld_ca_u4(src_u4 + row_base + col);
        const uint4 u_u4 = ld_ca_u4(src_u4 + row_base + i_u4 + col);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g_u4);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u_u4);
        uint4 out_u4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __bfloat1622float2(gp[j]);
            const float2 uf = __bfloat1622float2(up[j]);
            op[j] = __floats2bfloat162_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
        }
        dst_u4[idx] = out_u4;
    }

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

template <bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256, 4)
void fused_swiglu_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out_bf16,
    int m,
    int intermediate_size) {
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    const int64_t total = static_cast<int64_t>(m) * intermediate_size;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = tid; idx < total; idx += stride) {
        const int64_t row = idx / intermediate_size;
        const int64_t col = idx - row * intermediate_size;
        const int64_t base = row * (static_cast<int64_t>(intermediate_size) * 2);
        const float g = __bfloat162float(gate_up[base + col]);
        const float u = __bfloat162float(gate_up[base + intermediate_size + col]);
        out_bf16[idx] = __float2bfloat16_rn(silu_f32(g) * u);
    }
    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

// =============================================================================
// 3. W4A16 NVFP4 embed_tokens Gather-Dequant (128-bit stores + OOB zero safety)
// =============================================================================
template <bool kPdlTrigger>
__global__ __launch_bounds__(256, 4)
void nvfp4_embed_tokens_gather_vec16_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int m,
    int vocab,
    int k,
    float weight_scale_2,
    float embed_scale) {
    const int row = blockIdx.y;
    const int blk16 = blockIdx.x * blockDim.x + threadIdx.x;
    const int k_blocks16 = k >> 4;
    if (row >= m || blk16 >= k_blocks16) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int32_t tid = ld_ca_s32(token_ids + row);
    uint4* __restrict__ dst =
        reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(row) * k + (blk16 << 4));

    if (tid < 0 || tid >= vocab) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst[0] = z;
        dst[1] = z;
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const uint2 pk = ld_cs_u2(
        reinterpret_cast<const uint2*>(w_data) +
        static_cast<int64_t>(tid) * k_blocks16 + blk16);
    const uint8_t sf8 = w_scale[static_cast<int64_t>(tid) * k_blocks16 + blk16];
    const float s_total = (cvt_e4m3_to_f32_dev(sf8) * weight_scale_2) * embed_scale;

    auto dequant8 = [&](uint32_t packed) -> uint4 {
        uint4 out_u4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#if Q4_NVFP4_HAS_E2M1_CVT
        uint32_t h0, h1, h2, h3;
        unpack_nvfp4_u32_to_h2x4(packed, h0, h1, h2, h3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        op[0] = __floats2bfloat162_rn(f0.x * s_total, f0.y * s_total);
        op[1] = __floats2bfloat162_rn(f1.x * s_total, f1.y * s_total);
        op[2] = __floats2bfloat162_rn(f2.x * s_total, f2.y * s_total);
        op[3] = __floats2bfloat162_rn(f3.x * s_total, f3.y * s_total);
#else
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t byte = static_cast<uint8_t>((packed >> (j * 8)) & 0xFFu);
            const float f0 = fp4_nibble_to_f32_dev(byte & 0xFu) * s_total;
            const float f1 = fp4_nibble_to_f32_dev((byte >> 4) & 0xFu) * s_total;
            op[j] = __floats2bfloat162_rn(f0, f1);
        }
#endif
        return out_u4;
    };

    dst[0] = dequant8(pk.x);
    dst[1] = dequant8(pk.y);

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

template <bool kPdlTrigger>
__global__ __launch_bounds__(256, 4)
void nvfp4_embed_tokens_gather_fallback_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int m,
    int vocab,
    int k,
    float weight_scale_2,
    float embed_scale) {
    const int row = blockIdx.y;
    const int blk16 = blockIdx.x * blockDim.x + threadIdx.x;
    const int k_blocks16 = k >> 4;
    if (row >= m || blk16 >= k_blocks16) {
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const int32_t tid = ld_ca_s32(token_ids + row);
    __nv_bfloat16* __restrict__ dst = out_bf16 + static_cast<int64_t>(row) * k + (blk16 << 4);
    if (tid < 0 || tid >= vocab) {
        const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[i] = zero_bf;
        }
        if constexpr (kPdlTrigger) {
            cudaTriggerProgrammaticLaunchCompletion();
        }
        return;
    }

    const uint8_t* __restrict__ w_row =
        w_data + static_cast<int64_t>(tid) * (k >> 1) + (blk16 << 3);
    const uint8_t sf8 = w_scale[static_cast<int64_t>(tid) * k_blocks16 + blk16];
    const float s_total = (cvt_e4m3_to_f32_dev(sf8) * weight_scale_2) * embed_scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t packed = w_row[i];
        dst[i * 2 + 0] = __float2bfloat16_rn(fp4_nibble_to_f32_dev(packed & 0xFu) * s_total);
        dst[i * 2 + 1] = __float2bfloat16_rn(fp4_nibble_to_f32_dev((packed >> 4) & 0xFu) * s_total);
    }

    if constexpr (kPdlTrigger) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

// =============================================================================
// 4A. Fused W4A16 NVFP4 lm_head Full Logits (GEMV M=1..6 + TC M=7..32 + SMEM M>32)
// =============================================================================
template <int kMTile, bool kPdlWait>
__global__ __launch_bounds__(128, (kMTile <= 4 ? 6 : 4))
void nvfp4_lm_head_logits_gemv_v8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int n,
    int k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        return;
    }

    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    const uint4* __restrict__ w_u4 =
        reinterpret_cast<const uint4*>(w_data) + static_cast<int64_t>(row) * (k_chunks64 * 2);
    const uint32_t* __restrict__ s_u32 =
        reinterpret_cast<const uint32_t*>(w_scale) + static_cast<int64_t>(row) * k_chunks64;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x);

    float acc[kMTile];
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        acc[m] = 0.0f;
    }

    auto process_chunk = [&](uint4 w_lo, uint4 w_hi, uint32_t sf4, int c_idx) {
        uint32_t sb0, sb1, sb2, sb3;
        cvt_e4m3x4_to_scale_u32x4(sf4, sb0, sb1, sb2, sb3);
        const int ku4 = c_idx << 3;
        accum_fp4_16_1row<kMTile>(w_lo.x, w_lo.y, sb0, x_u4, k_u4, ku4 + 0, acc);
        accum_fp4_16_1row<kMTile>(w_lo.z, w_lo.w, sb1, x_u4, k_u4, ku4 + 2, acc);
        accum_fp4_16_1row<kMTile>(w_hi.x, w_hi.y, sb2, x_u4, k_u4, ku4 + 4, acc);
        accum_fp4_16_1row<kMTile>(w_hi.z, w_hi.w, sb3, x_u4, k_u4, ku4 + 6, acc);
    };

    int c = lane;
    if constexpr (kPdlWait) {
        uint4 w_lo{0u, 0u, 0u, 0u}, w_hi{0u, 0u, 0u, 0u};
        uint32_t sf4 = 0u;
        const bool has_first = (c < k_chunks64);
        if (has_first) {
            ld_na_ef_128b_v8(w_u4 + c * 2, w_lo, w_hi);
            sf4 = ld_cs_u32(s_u32 + c);
        }
        cudaGridDependencySynchronize();
        if (has_first) {
            process_chunk(w_lo, w_hi, sf4, c);
            c += 32;
            #pragma unroll 1
            for (; c < k_chunks64; c += 32) {
                ld_na_ef_128b_v8(w_u4 + c * 2, w_lo, w_hi);
                sf4 = ld_cs_u32(s_u32 + c);
                process_chunk(w_lo, w_hi, sf4, c);
            }
        }
    } else {
        #pragma unroll 1
        for (; c < k_chunks64; c += 32) {
            uint4 w_lo, w_hi;
            ld_na_ef_128b_v8(w_u4 + c * 2, w_lo, w_hi);
            const uint32_t sf4 = ld_cs_u32(s_u32 + c);
            process_chunk(w_lo, w_hi, sf4, c);
        }
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    #pragma unroll
    for (int m = 0; m < kMTile; ++m) {
        const float raw = warp_reduce_sum(acc[m]) * eff_scale;
        if (lane == 0) {
            const float v = apply_lm_head_epilogue_dev(
                raw, output_multiplier, logit_softcap, inv_softcap);
            const int64_t idx = static_cast<int64_t>(m) * n + row;
            if (out_f32 != nullptr) out_f32[idx] = v;
            if (out_bf16 != nullptr) out_bf16[idx] = __float2bfloat16_rn(v);
        }
    }
}

template <int kMChunks, bool kM8Only, bool kPdlWait>
__global__ __launch_bounds__(256, (kMChunks == 1 ? 3 : 2))
void nvfp4_lm_head_logits_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int m,
    int n,
    int k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kWarps = 8;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = (blockIdx.x * kWarps + warp_id) * 8;
    const int m_off = blockIdx.y * (kM8Only ? 8 : kMChunks * 16);
    if (n_base >= n || m_off >= m) {
        if constexpr (kPdlWait) {
            cudaGridDependencySynchronize();
        }
        return;
    }

    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    const int64_t stride8_u4 = static_cast<int64_t>(8) * k_u4;
    const int r = n_base + g;
    const int safe_r = (r < n) ? r : (n - 1);
    const uint4* __restrict__ w_u4 =
        reinterpret_cast<const uint4*>(w_data) + static_cast<int64_t>(safe_r) * (k_chunks64 * 2);
    const uint32_t* __restrict__ s_u32 =
        reinterpret_cast<const uint32_t*>(w_scale) + static_cast<int64_t>(safe_r) * k_chunks64;
    const uint4* __restrict__ x_base_g =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(m_off + g) * k_u4;

    float c[kMChunks][4];
    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        c[mc][0] = 0.0f; c[mc][1] = 0.0f; c[mc][2] = 0.0f; c[mc][3] = 0.0f;
    }

    int chunk = t;
    if constexpr (kPdlWait) {
        uint4 w_lo{0u, 0u, 0u, 0u}, w_hi{0u, 0u, 0u, 0u};
        uint32_t sf4 = 0u;
        if (chunk < k_chunks64) {
            ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
            sf4 = ld_cs_u32(s_u32 + chunk);
        }
        cudaGridDependencySynchronize();
        if (k_chunks64 > 0) {
            if (chunk < k_chunks64) {
                mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                    c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
            } else {
                const uint4 z{0u, 0u, 0u, 0u};
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    if constexpr (kM8Only) {
                        mma4_m8_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3], z, z, z, z);
                    } else {
                        #pragma unroll
                        for (int mc = 0; mc < kMChunks; ++mc) {
                            mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                             z, z, z, z, z, z);
                        }
                    }
                }
            }
            chunk += 4;
        }
    }

    const int full_end = k_chunks64 & ~3;
    #pragma unroll 1
    for (; chunk < full_end; chunk += 4) {
        uint4 w_lo, w_hi;
        ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
        const uint32_t sf4 = ld_cs_u32(s_u32 + chunk);
        mma16_nvfp4_chunk64<kMChunks, kM8Only>(
            c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
    }
    if ((chunk - t) < k_chunks64) {
        if (chunk < k_chunks64) {
            uint4 w_lo, w_hi;
            ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
            const uint32_t sf4 = ld_cs_u32(s_u32 + chunk);
            mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
        } else {
            const uint4 z{0u, 0u, 0u, 0u};
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                if constexpr (kM8Only) {
                    mma4_m8_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3], z, z, z, z);
                } else {
                    #pragma unroll
                    for (int mc = 0; mc < kMChunks; ++mc) {
                        mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                         z, z, z, z, z, z);
                    }
                }
            }
        }
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    const int col0 = n_base + 2 * t;
    const int col1 = col0 + 1;
    auto emit_val = [&](int rm, int col, float acc_v) {
        const float v = apply_lm_head_epilogue_dev(
            acc_v * eff_scale, output_multiplier, logit_softcap, inv_softcap);
        const int64_t idx = static_cast<int64_t>(rm) * n + col;
        if (out_f32 != nullptr) out_f32[idx] = v;
        if (out_bf16 != nullptr) out_bf16[idx] = __float2bfloat16_rn(v);
    };
    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        const int rm0 = m_off + mc * 16 + g;
        if (rm0 < m) {
            if (col0 < n) emit_val(rm0, col0, c[mc][0]);
            if (col1 < n) emit_val(rm0, col1, c[mc][1]);
        }
        if constexpr (!kM8Only) {
            const int rm1 = rm0 + 8;
            if (rm1 < m) {
                if (col0 < n) emit_val(rm1, col0, c[mc][2]);
                if (col1 < n) emit_val(rm1, col1, c[mc][3]);
            }
        }
    }
}

// =============================================================================
// 4B. Fused W4A16 NVFP4 lm_head Greedy Argmax (M = 1..128, ZERO logits DRAM!)
// =============================================================================
template <int kWarpsM, int kWarpsN, int kMChunks, bool kM8Only, bool kPdlWait>
__global__ __launch_bounds__(256, ((kWarpsM == 1 && kMChunks == 1) ? 3 : (kMChunks == 1 ? 2 : 1)))
void nvfp4_lm_head_argmax_tc_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m,
    int n,
    int k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kMaxRows = kM8Only ? 8 : (kWarpsM * kMChunks * 16);
    __shared__ float s_val[kMaxRows][kWarpsN];
    __shared__ int32_t s_id[kMaxRows][kWarpsN];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = warp_id % kWarpsN;
    const int wm = warp_id / kWarpsN;
    const int m_off = wm * (kM8Only ? 8 : kMChunks * 16);

    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    const int64_t stride8_u4 = static_cast<int64_t>(8) * k_u4;
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_data);
    const uint32_t* __restrict__ s_base = reinterpret_cast<const uint32_t*>(w_scale);
    const uint4* __restrict__ x_base_g =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(m_off + g) * k_u4;

    float best0_v[kMChunks];
    int32_t best0_id[kMChunks];
    float best1_v[kMChunks];
    int32_t best1_id[kMChunks];
    #pragma unroll
    for (int mc = 0; mc < kMChunks; ++mc) {
        best0_v[mc] = -INFINITY;
        best0_id[mc] = 0x7FFFFFFF;
        best1_v[mc] = -INFINITY;
        best1_id[mc] = 0x7FFFFFFF;
    }

    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    const int tile_stride = gridDim.x * kWarpsN * 8;
    const int full_end = k_chunks64 & ~3;

    for (int n_base = (blockIdx.x * kWarpsN + wn) * 8; n_base < n; n_base += tile_stride) {
        const int r = n_base + g;
        const int safe_r = (r < n) ? r : (n - 1);
        const uint4* __restrict__ w_u4 = w_base + static_cast<int64_t>(safe_r) * (k_chunks64 * 2);
        const uint32_t* __restrict__ s_u32 = s_base + static_cast<int64_t>(safe_r) * k_chunks64;

        float c[kMChunks][4];
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            c[mc][0] = 0.0f; c[mc][1] = 0.0f; c[mc][2] = 0.0f; c[mc][3] = 0.0f;
        }

        int chunk = t;
        #pragma unroll 1
        for (; chunk < full_end; chunk += 4) {
            uint4 w_lo, w_hi;
            uint32_t sf4;
            if constexpr (kWarpsM > 1) {
                ld_en_efl2_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
                sf4 = ld_ca_u32(s_u32 + chunk);
            } else {
                ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
                sf4 = ld_cs_u32(s_u32 + chunk);
            }
            mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
        }
        if ((chunk - t) < k_chunks64) {
            if (chunk < k_chunks64) {
                uint4 w_lo, w_hi;
                uint32_t sf4;
                if constexpr (kWarpsM > 1) {
                    ld_en_efl2_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
                    sf4 = ld_ca_u32(s_u32 + chunk);
                } else {
                    ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
                    sf4 = ld_cs_u32(s_u32 + chunk);
                }
                mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                    c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, m_off, g, m);
            } else {
                const uint4 z{0u, 0u, 0u, 0u};
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    if constexpr (kM8Only) {
                        mma4_m8_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3], z, z, z, z);
                    } else {
                        #pragma unroll
                        for (int mc = 0; mc < kMChunks; ++mc) {
                            mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                             z, z, z, z, z, z);
                        }
                    }
                }
            }
        }

        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            if (m_off + mc * 16 + g < m) {
                if (col0 < n) {
                    const float l0 = apply_lm_head_epilogue_dev(
                        c[mc][0] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                    if (better_tok(l0, col0, best0_v[mc], best0_id[mc])) {
                        best0_v[mc] = l0;
                        best0_id[mc] = col0;
                    }
                }
                if (col1 < n) {
                    const float l1 = apply_lm_head_epilogue_dev(
                        c[mc][1] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                    if (better_tok(l1, col1, best0_v[mc], best0_id[mc])) {
                        best0_v[mc] = l1;
                        best0_id[mc] = col1;
                    }
                }
            }
            if constexpr (!kM8Only) {
                if (m_off + mc * 16 + g + 8 < m) {
                    if (col0 < n) {
                        const float l2 = apply_lm_head_epilogue_dev(
                            c[mc][2] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                        if (better_tok(l2, col0, best1_v[mc], best1_id[mc])) {
                            best1_v[mc] = l2;
                            best1_id[mc] = col0;
                        }
                    }
                    if (col1 < n) {
                        const float l3 = apply_lm_head_epilogue_dev(
                            c[mc][3] * eff_scale, output_multiplier, logit_softcap, inv_softcap);
                        if (better_tok(l3, col1, best1_v[mc], best1_id[mc])) {
                            best1_v[mc] = l3;
                            best1_id[mc] = col1;
                        }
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
            if constexpr (!kM8Only) {
                const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, best1_v[mc], off);
                const int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, best1_id[mc], off);
                if (better_tok(ov1, oi1, best1_v[mc], best1_id[mc])) {
                    best1_v[mc] = ov1;
                    best1_id[mc] = oi1;
                }
            }
        }
        if (t == 0) {
            s_val[m_off + mc * 16 + g][wn] = best0_v[mc];
            s_id[m_off + mc * 16 + g][wn] = best0_id[mc];
            if constexpr (!kM8Only) {
                s_val[m_off + mc * 16 + g + 8][wn] = best1_v[mc];
                s_id[m_off + mc * 16 + g + 8][wn] = best1_id[mc];
            }
        }
    }
    __syncthreads();

    for (int rm = warp_id; rm < m; rm += 8) {
        float v = (lane < kWarpsN) ? s_val[rm][lane] : -INFINITY;
        int32_t id = (lane < kWarpsN) ? s_id[rm][lane] : 0x7FFFFFFF;
        warp_reduce_argmax(v, id);
        if (lane == 0) {
            const size_t out_idx = static_cast<size_t>(rm) * gridDim.x + blockIdx.x;
            partial_vals[out_idx] = v;
            partial_ids[out_idx] = id;
        }
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

template <bool kPdlWait>
__global__ __launch_bounds__(256, 2)
void nvfp4_lm_head_argmax_fallback_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m_chunk,
    int n,
    int k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kWarps = 8;
    __shared__ float s_val[8][kWarps];
    __shared__ int32_t s_id[8][kWarps];

    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_blocks16 = k >> 4;
    const int stride = gridDim.x * kWarps;

    if (lane == 0) {
        #pragma unroll
        for (int rm = 0; rm < 8; ++rm) {
            s_val[rm][warp_id] = -INFINITY;
            s_id[rm][warp_id] = 0x7FFFFFFF;
        }
    }

    for (int col = blockIdx.x * kWarps + warp_id; col < n; col += stride) {
        const uint8_t* __restrict__ w_row = w_data + static_cast<int64_t>(col) * (k >> 1);
        const uint8_t* __restrict__ s_row = w_scale + static_cast<int64_t>(col) * k_blocks16;
        for (int rm = 0; rm < m_chunk; ++rm) {
            const __nv_bfloat16* __restrict__ x_row = x + static_cast<int64_t>(rm) * k;
            float acc = 0.0f;
            for (int b = lane; b < k_blocks16; b += 32) {
                const float sf = cvt_e4m3_to_f32_dev(s_row[b]);
                const int col0 = b << 4;
                const int byte0 = b << 3;
                float blk = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t packed = w_row[byte0 + i];
                    blk = fmaf(__bfloat162float(x_row[col0 + i * 2 + 0]),
                               fp4_nibble_to_f32_dev(packed & 0xFu), blk);
                    blk = fmaf(__bfloat162float(x_row[col0 + i * 2 + 1]),
                               fp4_nibble_to_f32_dev((packed >> 4) & 0xFu), blk);
                }
                acc = fmaf(blk, sf, acc);
            }
            const float raw = warp_reduce_sum(acc) * weight_scale_2;
            if (lane == 0) {
                const float v = apply_lm_head_epilogue_dev(
                    raw, output_multiplier, logit_softcap, inv_softcap);
                if (better_tok(v, col, s_val[rm][warp_id], s_id[rm][warp_id])) {
                    s_val[rm][warp_id] = v;
                    s_id[rm][warp_id] = col;
                }
            }
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int rm = 0; rm < m_chunk; ++rm) {
            float v = (lane < kWarps) ? s_val[rm][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[rm][lane] : 0x7FFFFFFF;
            warp_reduce_argmax(v, id);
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

template <bool kPdl = true>
__global__ __launch_bounds__(256, 2)
void nvfp4_lm_head_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_token_ids,
    int m,
    int num_partials) {
    constexpr int kWarps = 8;
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_id[kWarps];

    const int rm = blockIdx.x;
    if constexpr (kPdl) {
        cudaGridDependencySynchronize();
    }
    if (rm >= m) {
        return;
    }

    const float* pvals = partial_vals + static_cast<size_t>(rm) * num_partials;
    const int32_t* pids = partial_ids + static_cast<size_t>(rm) * num_partials;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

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
    warp_reduce_argmax(best_val, best_id);
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kWarps) ? s_val[lane] : -INFINITY;
        int32_t id = (lane < kWarps) ? s_id[lane] : 0x7FFFFFFF;
        warp_reduce_argmax(v, id);
        if (lane == 0) {
            out_token_ids[rm] = id;
        }
    }
}

// =============================================================================
// 4C. Fused W4A16 NVFP4 lm_head Exact Top-K (M = 1..128, 1 <= top_k <= 64)
// =============================================================================
template <int kMChunks, bool kM8Only, bool kPdlWait>
__global__ __launch_bounds__(256, (kM8Only ? 3 : 2))
void nvfp4_lm_head_topk_tc_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m_chunk,
    int n,
    int k,
    int top_k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kWarps = 8;
    constexpr int kMaxRows = kM8Only ? 8 : (kMChunks * 16);
    __shared__ float s_val[kMaxRows][128];
    __shared__ int32_t s_id[kMaxRows][128];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_chunks64 = k >> 6;
    const int64_t k_u4 = static_cast<int64_t>(k >> 3);
    const int64_t stride8_u4 = static_cast<int64_t>(8) * k_u4;

    for (int rm = warp_id; rm < m_chunk; rm += kWarps) {
        s_val[rm][lane] = -INFINITY;
        s_id[rm][lane] = 0x7FFFFFFF;
        s_val[rm][lane + 32] = -INFINITY;
        s_id[rm][lane + 32] = 0x7FFFFFFF;
    }
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    __syncthreads();

    const float eff_scale = nvfp4_tc_eff_scale(weight_scale_2);
    const uint4* __restrict__ w_base = reinterpret_cast<const uint4*>(w_data);
    const uint32_t* __restrict__ s_base = reinterpret_cast<const uint32_t*>(w_scale);
    const uint4* __restrict__ x_base_g =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(g) * k_u4;

    const int blk_stride = gridDim.x * 64;
    const int full_end = k_chunks64 & ~3;

    for (int blk_n = blockIdx.x * 64; blk_n < n; blk_n += blk_stride) {
        const int n_base = blk_n + warp_id * 8;
        float c[kMChunks][4];
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            c[mc][0] = 0.0f; c[mc][1] = 0.0f; c[mc][2] = 0.0f; c[mc][3] = 0.0f;
        }
        if (n_base < n) {
            const int r = n_base + g;
            const int safe_r = (r < n) ? r : (n - 1);
            const uint4* __restrict__ w_u4 =
                w_base + static_cast<int64_t>(safe_r) * (k_chunks64 * 2);
            const uint32_t* __restrict__ s_u32 =
                s_base + static_cast<int64_t>(safe_r) * k_chunks64;
            int chunk = t;
            #pragma unroll 1
            for (; chunk < full_end; chunk += 4) {
                uint4 w_lo, w_hi;
                ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
                const uint32_t sf4 = ld_cs_u32(s_u32 + chunk);
                mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                    c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, 0, g, m_chunk);
            }
            if ((chunk - t) < k_chunks64) {
                if (chunk < k_chunks64) {
                    uint4 w_lo, w_hi;
                    ld_na_ef_128b_v8(w_u4 + chunk * 2, w_lo, w_hi);
                    const uint32_t sf4 = ld_cs_u32(s_u32 + chunk);
                    mma16_nvfp4_chunk64<kMChunks, kM8Only>(
                        c, w_lo, w_hi, sf4, x_base_g, stride8_u4, chunk << 3, 0, g, m_chunk);
                } else {
                    const uint4 z{0u, 0u, 0u, 0u};
                    #pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        if constexpr (kM8Only) {
                            mma4_m8_v8_bf16_f32(c[0][0], c[0][1], c[0][2], c[0][3], z, z, z, z);
                        } else {
                            #pragma unroll
                            for (int mc = 0; mc < kMChunks; ++mc) {
                                mma4_v8_bf16_f32(c[mc][0], c[mc][1], c[mc][2], c[mc][3],
                                                 z, z, z, z, z, z);
                            }
                        }
                    }
                }
            }
        }

        const int local_col0 = warp_id * 8 + 2 * t;
        const int col0 = n_base + 2 * t;
        const int col1 = col0 + 1;
        #pragma unroll
        for (int mc = 0; mc < kMChunks; ++mc) {
            const int rm0 = mc * 16 + g;
            if (rm0 < m_chunk) {
                s_val[rm0][64 + local_col0] =
                    (col0 < n)
                        ? apply_lm_head_epilogue_dev(
                              c[mc][0] * eff_scale, output_multiplier, logit_softcap, inv_softcap)
                        : -INFINITY;
                s_id[rm0][64 + local_col0] = (col0 < n) ? col0 : 0x7FFFFFFF;
                s_val[rm0][64 + local_col0 + 1] =
                    (col1 < n)
                        ? apply_lm_head_epilogue_dev(
                              c[mc][1] * eff_scale, output_multiplier, logit_softcap, inv_softcap)
                        : -INFINITY;
                s_id[rm0][64 + local_col0 + 1] = (col1 < n) ? col1 : 0x7FFFFFFF;
            }
            if constexpr (!kM8Only) {
                const int rm1 = rm0 + 8;
                if (rm1 < m_chunk) {
                    s_val[rm1][64 + local_col0] =
                        (col0 < n)
                            ? apply_lm_head_epilogue_dev(
                                  c[mc][2] * eff_scale, output_multiplier, logit_softcap, inv_softcap)
                            : -INFINITY;
                    s_id[rm1][64 + local_col0] = (col0 < n) ? col0 : 0x7FFFFFFF;
                    s_val[rm1][64 + local_col0 + 1] =
                        (col1 < n)
                            ? apply_lm_head_epilogue_dev(
                                  c[mc][3] * eff_scale, output_multiplier, logit_softcap, inv_softcap)
                            : -INFINITY;
                    s_id[rm1][64 + local_col0 + 1] = (col1 < n) ? col1 : 0x7FFFFFFF;
                }
            }
        }
        __syncthreads();

        for (int rm = warp_id; rm < m_chunk; rm += kWarps) {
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

    for (int rm = warp_id; rm < m_chunk; rm += kWarps) {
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

template <bool kPdlWait>
__global__ __launch_bounds__(256, 2)
void nvfp4_lm_head_topk_fallback_stage1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int m_chunk,
    int n,
    int k,
    int top_k,
    float weight_scale_2,
    float output_multiplier,
    float logit_softcap,
    float inv_softcap) {
    constexpr int kWarps = 8;
    __shared__ float s_val[8][128];
    __shared__ int32_t s_id[8][128];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_blocks16 = k >> 4;

    for (int rm = warp_id; rm < m_chunk; rm += kWarps) {
        s_val[rm][lane] = -INFINITY;
        s_id[rm][lane] = 0x7FFFFFFF;
        s_val[rm][lane + 32] = -INFINITY;
        s_id[rm][lane + 32] = 0x7FFFFFFF;
    }
    if constexpr (kPdlWait) {
        cudaGridDependencySynchronize();
    }
    __syncthreads();

    const int blk_stride = gridDim.x * 64;
    for (int blk_n = blockIdx.x * 64; blk_n < n; blk_n += blk_stride) {
        for (int sub = 0; sub < 8; ++sub) {
            const int local_col = warp_id * 8 + sub;
            const int col = blk_n + local_col;
            if (col < n) {
                const uint8_t* __restrict__ w_row = w_data + static_cast<int64_t>(col) * (k >> 1);
                const uint8_t* __restrict__ s_row = w_scale + static_cast<int64_t>(col) * k_blocks16;
                for (int rm = 0; rm < m_chunk; ++rm) {
                    const __nv_bfloat16* __restrict__ x_row = x + static_cast<int64_t>(rm) * k;
                    float acc = 0.0f;
                    for (int b = lane; b < k_blocks16; b += 32) {
                        const float sf = cvt_e4m3_to_f32_dev(s_row[b]);
                        const int col0 = b << 4;
                        const int byte0 = b << 3;
                        float blk = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint8_t packed = w_row[byte0 + i];
                            blk = fmaf(__bfloat162float(x_row[col0 + i * 2 + 0]),
                                       fp4_nibble_to_f32_dev(packed & 0xFu), blk);
                            blk = fmaf(__bfloat162float(x_row[col0 + i * 2 + 1]),
                                       fp4_nibble_to_f32_dev((packed >> 4) & 0xFu), blk);
                        }
                        acc = fmaf(blk, sf, acc);
                    }
                    const float raw = warp_reduce_sum(acc) * weight_scale_2;
                    if (lane == 0) {
                        s_val[rm][64 + local_col] = apply_lm_head_epilogue_dev(
                            raw, output_multiplier, logit_softcap, inv_softcap);
                        s_id[rm][64 + local_col] = col;
                    }
                }
            } else if (lane == 0) {
                for (int rm = 0; rm < m_chunk; ++rm) {
                    s_val[rm][64 + local_col] = -INFINITY;
                    s_id[rm][64 + local_col] = 0x7FFFFFFF;
                }
            }
        }
        __syncthreads();

        for (int rm = warp_id; rm < m_chunk; rm += kWarps) {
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

    for (int rm = warp_id; rm < m_chunk; rm += kWarps) {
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

template <bool kPdl = true>
__global__ __launch_bounds__(256, 2)
void nvfp4_lm_head_topk_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int m,
    int num_partials,
    int top_k) {
    constexpr int kWarps = 8;
    const int rm = blockIdx.x;
    if constexpr (kPdl) {
        cudaGridDependencySynchronize();
    }
    if (rm >= m) {
        return;
    }

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* __restrict__ pv = partial_vals + static_cast<size_t>(rm) * num_partials;
    const int32_t* __restrict__ pi = partial_ids + static_cast<size_t>(rm) * num_partials;

    __shared__ float s_val[kWarps][128];
    __shared__ int32_t s_id[kWarps][128];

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
        warp_reduce_argmax(bv, bi);
        if (lane == 0) {
            s_val[0][warp_id] = bv;
            s_id[0][warp_id] = bi;
        }
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < kWarps) ? s_val[0][lane] : -INFINITY;
            int32_t id = (lane < kWarps) ? s_id[0][lane] : 0x7FFFFFFF;
            warp_reduce_argmax(v, id);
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
        for (int base = warp_id * 32; base < num_partials; base += kWarps * 32) {
            const int idx = base + lane;
            const float cv = (idx < num_partials) ? ld_ca_f32(pv + idx) : -INFINITY;
            const int32_t ci = (idx < num_partials) ? ld_ca_s32(pi + idx) : 0x7FFFFFFF;
            const float kth_v = __shfl_sync(0xFFFFFFFFu, best_v, top_k - 1);
            const int32_t kth_id = __shfl_sync(0xFFFFFFFFu, best_id, top_k - 1);
            if (__any_sync(0xFFFFFFFFu, better_tok(cv, ci, kth_v, kth_id))) {
                warp_merge_top32_reg(best_v, best_id, cv, ci, lane);
            }
        }
        s_val[warp_id][lane] = best_v;
        s_id[warp_id][lane] = best_id;
        __syncthreads();

        #pragma unroll
        for (int step = 4; step >= 1; step >>= 1) {
            if (warp_id < step) {
                const int partner = warp_id + step;
                const float cv = s_val[partner][lane];
                const int32_t ci = s_id[partner][lane];
                warp_merge_top32_reg(best_v, best_id, cv, ci, lane);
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

// -----------------------------------------------------------------------------
// Internal Dispatch Helpers
// -----------------------------------------------------------------------------
template <int kMTile, bool kPdlWait, bool kPdlTrigger>
inline void dispatch_nvfp4_gemv_m(
    const __nv_bfloat16* x,
    const uint8_t* w_data,
    const uint8_t* w_scale,
    __nv_bfloat16* y,
    int n,
    int k,
    float weight_scale_2,
    cudaStream_t stream) {
    if (n <= 1024 && k >= 2048) {
        launch_pdl_ex(nvfp4_gemv_coop_row_v8_kernel<kMTile, 4, kPdlWait, kPdlTrigger>,
                      dim3(static_cast<unsigned int>(n)), dim3(128), 0, stream, kPdlWait,
                      x, w_data, w_scale, y, n, k, weight_scale_2);
        return;
    }
    if (n <= 2560 && k >= 2048) {
        launch_pdl_ex(nvfp4_gemv_coop_row_v8_kernel<kMTile, 2, kPdlWait, kPdlTrigger>,
                      dim3(static_cast<unsigned int>(n)), dim3(64), 0, stream, kPdlWait,
                      x, w_data, w_scale, y, n, k, weight_scale_2);
        return;
    }
    if constexpr (kMTile <= 4) {
        if (n >= 4096) {
            const dim3 grid(static_cast<unsigned int>((n + 7) / 8));
            launch_pdl_ex(nvfp4_gemv_2row_v8_kernel<kMTile, kPdlWait, kPdlTrigger>,
                          grid, dim3(128), 0, stream, kPdlWait,
                          x, w_data, w_scale, y, n, k, weight_scale_2);
            return;
        }
    }
    const dim3 grid(static_cast<unsigned int>((n + 3) / 4));
    launch_pdl_ex(nvfp4_gemv_1row_v8_kernel<kMTile, kPdlWait, kPdlTrigger>,
                  grid, dim3(128), 0, stream, kPdlWait,
                  x, w_data, w_scale, y, n, k, weight_scale_2);
}

// =============================================================================
// High-Throughput SM120a Kernels (Small-M, LM Head, Medium/Large-M)
// =============================================================================
#include "engine/ops/nvfp4_w4a16_w2_kernels.cuh"
#include "engine/ops/nvfp4_w3_lmhead_detail.cuh"

template <bool kPdlWait, bool kPdlTrigger>
inline void dispatch_nvfp4_gemm_w4a16_pdl(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    int num_sms,
    cudaStream_t stream) {
    const bool k64 = ((k & 63) == 0);
    const bool k256 = ((k & 255) == 0);
    const bool w_aligned32 = ptr_aligned(w.data, 32) && ptr_aligned(w.scale, 4);
    const bool x_aligned16 = ptr_aligned(x, 16);
    const bool x_aligned32 = ptr_aligned(x, 32);

    // Aligned caller workspace helper (256B aligned)
    uint8_t* ws_base = nullptr;
    size_t ws_avail = 0u;
    if (workspace != nullptr && workspace_bytes > 0u) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned = nvfp4_align_up(static_cast<size_t>(raw), 256u);
        const size_t pad = static_cast<size_t>(aligned - raw);
        if (workspace_bytes > pad) {
            ws_base = reinterpret_cast<uint8_t*>(aligned);
            ws_avail = workspace_bytes - pad;
        }
    }

    // Fast Path A: M = 1..2
    if (m == 1 && k64 && w_aligned32 && x_aligned32) {
        if (n >= 4096 && k <= 8192) {
            if constexpr (kPdlWait || kPdlTrigger) {
                // 3xSM persistent double-buffered overlapped-launch G16.
                const int max_ctas = (n + 7) / 8;
                const int p_ctas = std::max(1, std::min(max_ctas, std::max(num_sms, 1) * 3));
                launch_pdl_ex(w2::nvfp4_w4_subwarp16_pdl_gemv_kernel<kPdlWait, kPdlTrigger>,
                              dim3(static_cast<unsigned int>(p_ctas)), dim3(128), 0, stream, kPdlWait,
                              reinterpret_cast<const uint4*>(x),
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, n, k, w.weight_scale_2);
                return;
            } else {
                // G16 16-lane subwarp GEMV (isolated non-overlapped launches)
                const dim3 grid(static_cast<unsigned int>((n + 7) / 8));
                launch_pdl_ex(w2::nvfp4_w2_subwarp16_gemv_kernel,
                              grid, dim3(128), 0, stream, false,
                              reinterpret_cast<const uint4*>(x),
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, n, k, w.weight_scale_2);
                return;
            }
        }
        dispatch_nvfp4_gemv_m<1, kPdlWait, kPdlTrigger>(
            x, w.data, w.scale, y, n, k, w.weight_scale_2, stream);
        return;
    }

    // Fast Path B1: M = 2..16 SM120a Tensor Core W4A16 GEMM (G16/F4/D4/P4/P6)
    if (m >= 2 && m <= 16 && k256 && w_aligned32 && x_aligned32) {
        const dim3 grid_n8(static_cast<unsigned int>((n + 7) / 8), 1u);
        const int m_pad = (m <= 8) ? 8 : 16;
        const size_t pack_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(k) * sizeof(__nv_bfloat16);
        const bool can_pack = (ws_base != nullptr && ws_avail >= pack_bytes);

        if (m <= 8) {
            if (k >= 16384 && n >= 2048) {
                // Long-K (Down, DF2 fc) uses pack_x(8) and P6.
                if (can_pack) {
                    auto* x_pk = reinterpret_cast<uint4*>(ws_base);
                    const int pk_blocks = static_cast<int>((static_cast<int64_t>(m_pad) * (k >> 4) + 127) / 128);
                    launch_pdl_ex(w2::nvfp4_w2_pack_x_kernel<kPdlWait>,
                                  dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, kPdlWait,
                                  reinterpret_cast<const uint4*>(x), x_pk, m, m_pad, k);
                    launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<8, 6, true, true, true, kPdlTrigger>,
                                  grid_n8, dim3(192), 0, stream, true,
                                  x_pk,
                                  reinterpret_cast<const uint4*>(w.data),
                                  reinterpret_cast<const uint32_t*>(w.scale),
                                  y, m, n, k, w.weight_scale_2);
                    return;
                }
                // Without workspace, fall through to GEMV (M=2) or tc_smallm (M=3..8).
            } else if (k == 6656 && n >= 4096) {
                if (can_pack && n < 16384) {
                    auto* x_pk = reinterpret_cast<uint4*>(ws_base);
                    const int pk_blocks = static_cast<int>((static_cast<int64_t>(m_pad) * (k >> 4) + 127) / 128);
                    launch_pdl_ex(w2::nvfp4_w2_pack_x_kernel<kPdlWait>,
                                  dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, kPdlWait,
                                  reinterpret_cast<const uint4*>(x), x_pk, m, m_pad, k);
                    launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<8, 4, true, true, true, kPdlTrigger>,
                                  grid_n8, dim3(128), 0, stream, true,
                                  x_pk,
                                  reinterpret_cast<const uint4*>(w.data),
                                  reinterpret_cast<const uint32_t*>(w.scale),
                                  y, m, n, k, w.weight_scale_2);
                    return;
                }
                launch_pdl_ex(w2::nvfp4_w2_front_tc_kernel<8, 4, 6656, kPdlWait, kPdlTrigger>,
                              grid_n8, dim3(128), 0, stream, kPdlWait,
                              reinterpret_cast<const uint4*>(x),
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, m, n, w.weight_scale_2);
                return;
            } else if (k == 4096 && n >= 4096) {
                if (m >= 3 && can_pack) {
                    auto* x_pk = reinterpret_cast<uint4*>(ws_base);
                    const int pk_blocks = static_cast<int>((static_cast<int64_t>(m_pad) * (k >> 4) + 127) / 128);
                    launch_pdl_ex(w2::nvfp4_w2_pack_x_kernel<kPdlWait>,
                                  dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, kPdlWait,
                                  reinterpret_cast<const uint4*>(x), x_pk, m, m_pad, k);
                    launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<8, 4, true, true, true, kPdlTrigger>,
                                  grid_n8, dim3(128), 0, stream, true,
                                  x_pk,
                                  reinterpret_cast<const uint4*>(w.data),
                                  reinterpret_cast<const uint32_t*>(w.scale),
                                  y, m, n, k, w.weight_scale_2);
                    return;
                }
                if (m <= 4) {
                    launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<8, 4, false, false, kPdlWait, kPdlTrigger>,
                                  grid_n8, dim3(128), 0, stream, kPdlWait,
                                  reinterpret_cast<const uint4*>(x),
                                  reinterpret_cast<const uint4*>(w.data),
                                  reinterpret_cast<const uint32_t*>(w.scale),
                                  y, m, n, k, w.weight_scale_2);
                    return;
                }
            }
        } else {
            // M = 9..16 uses pack_x and P4/P6.
            if (can_pack && n >= 2048) {
                auto* x_pk = reinterpret_cast<uint4*>(ws_base);
                const int pk_blocks = static_cast<int>((static_cast<int64_t>(m_pad) * (k >> 4) + 127) / 128);
                launch_pdl_ex(w2::nvfp4_w2_pack_x_kernel<kPdlWait>,
                              dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, kPdlWait,
                              reinterpret_cast<const uint4*>(x), x_pk, m, m_pad, k);
                if (n >= 16384 || k >= 32768) {
                    launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<16, 6, true, true, true, kPdlTrigger>,
                                  grid_n8, dim3(192), 0, stream, true,
                                  x_pk,
                                  reinterpret_cast<const uint4*>(w.data),
                                  reinterpret_cast<const uint32_t*>(w.scale),
                                  y, m, n, k, w.weight_scale_2);
                } else {
                    launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<16, 4, true, true, true, kPdlTrigger>,
                                  grid_n8, dim3(128), 0, stream, true,
                                  x_pk,
                                  reinterpret_cast<const uint4*>(w.data),
                                  reinterpret_cast<const uint32_t*>(w.scale),
                                  y, m, n, k, w.weight_scale_2);
                }
                return;
            }
            if (k == 4096 && n >= 4096) {
                launch_pdl_ex(w2::nvfp4_w2_front_tc_kernel<16, 4, 4096, kPdlWait, kPdlTrigger>,
                              grid_n8, dim3(128), 0, stream, kPdlWait,
                              reinterpret_cast<const uint4*>(x),
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, m, n, w.weight_scale_2);
                return;
            }
            if (k == 6656 && n >= 4096) {
                launch_pdl_ex(w2::nvfp4_w2_front_tc_kernel<16, 4, 6656, kPdlWait, kPdlTrigger>,
                              grid_n8, dim3(128), 0, stream, kPdlWait,
                              reinterpret_cast<const uint4*>(x),
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, m, n, w.weight_scale_2);
                return;
            }
            if (n >= 2048) {
                launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<16, 6, false, true, kPdlWait, kPdlTrigger>,
                              grid_n8, dim3(192), 0, stream, kPdlWait,
                              reinterpret_cast<const uint4*>(x),
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, m, n, k, w.weight_scale_2);
                return;
            }
        }
    }

    // Fallback for M = 2..16 when k % 256 != 0 or n < 2048.
    if (m <= 2 && k64 && w_aligned32 && x_aligned32) {
        dispatch_nvfp4_gemv_m<2, kPdlWait, kPdlTrigger>(
            x, w.data, w.scale, y, n, k, w.weight_scale_2, stream);
        return;
    }
    if (m <= 16 && k64 && w_aligned32 && x_aligned32) {
        const dim3 grid_n8(static_cast<unsigned int>((n + 7) / 8), 1u);
        const bool use_8w = (n <= 1024 && k >= 2048);
        if (m <= 8) {
            if (use_8w) {
                launch_pdl_ex(
                    nvfp4_w4a16_tc_smallm_kernel<1, true, 8, kPdlWait, kPdlTrigger>,
                    grid_n8, dim3(256), 0, stream, kPdlWait,
                    x, w.data, w.scale, y, m, n, k, w.weight_scale_2);
            } else {
                launch_pdl_ex(
                    nvfp4_w4a16_tc_smallm_kernel<1, true, 4, kPdlWait, kPdlTrigger>,
                    grid_n8, dim3(128), 0, stream, kPdlWait,
                    x, w.data, w.scale, y, m, n, k, w.weight_scale_2);
            }
            return;
        }
        if (use_8w) {
            launch_pdl_ex(
                nvfp4_w4a16_tc_smallm_kernel<1, false, 8, kPdlWait, kPdlTrigger>,
                grid_n8, dim3(256), 0, stream, kPdlWait,
                x, w.data, w.scale, y, m, n, k, w.weight_scale_2);
        } else {
            launch_pdl_ex(
                nvfp4_w4a16_tc_smallm_kernel<1, false, 4, kPdlWait, kPdlTrigger>,
                grid_n8, dim3(128), 0, stream, kPdlWait,
                x, w.data, w.scale, y, m, n, k, w.weight_scale_2);
        }
        return;
    }

    // M = 17..32 uses packed-X P4/P6 for K < 16384.
    if (m >= 17 && m <= 32 && k256 && k < 16384 && w_aligned32 && x_aligned32 && n >= 2048) {
        const int m_pad = 32;
        const size_t pack_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(k) * sizeof(__nv_bfloat16);
        if (ws_base != nullptr && ws_avail >= pack_bytes) {
            const dim3 grid_n8(static_cast<unsigned int>((n + 7) / 8), 1u);
            auto* x_pk = reinterpret_cast<uint4*>(ws_base);
            const int pk_blocks = static_cast<int>((static_cast<int64_t>(m_pad) * (k >> 4) + 127) / 128);
            launch_pdl_ex(w2::nvfp4_w2_pack_x_kernel<kPdlWait>,
                          dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, kPdlWait,
                          reinterpret_cast<const uint4*>(x), x_pk, m, m_pad, k);
            if (n >= 16384) {
                launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<32, 6, true, true, true, kPdlTrigger>,
                              grid_n8, dim3(192), 0, stream, true,
                              x_pk,
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, m, n, k, w.weight_scale_2);
            } else {
                launch_pdl_ex(w2::nvfp4_w2_small_tc_kernel<32, 4, true, true, true, kPdlTrigger>,
                              grid_n8, dim3(128), 0, stream, true,
                              x_pk,
                              reinterpret_cast<const uint4*>(w.data),
                              reinterpret_cast<const uint32_t*>(w.scale),
                              y, m, n, k, w.weight_scale_2);
            }
            return;
        }
    }

    // Fast Path B2a: Medium-M (M = 17..64) AR32 zero-SMEM-B LDG.256 + cp.async X + Split-K
    if (m >= 17 && m <= 64 && k256 && ((n & 31) == 0) && w_aligned32 && x_aligned16) {
        const size_t elem_mn = static_cast<size_t>(m) * static_cast<size_t>(n);
        int splits = 1;
        if (ws_base != nullptr && ((elem_mn & 3u) == 0u)) {
            int want = 4;
            if (m <= 32) {
                want = (k >= 16384 || n <= 6656) ? 8 : 4;
            } else {
                want = (k >= 16384 || n >= 16384 || n <= 8704) ? 4 : 2;
            }
            while (want > 1 && (k < want * 256 || static_cast<size_t>(want) * elem_mn * sizeof(float) > ws_avail)) {
                want >>= 1;
            }
            splits = std::max(1, want);
        }
        const dim3 grid(static_cast<unsigned int>(n / 32),
                        static_cast<unsigned int>((m + 31) / 32),
                        static_cast<unsigned int>(splits));
        if (splits > 1) {
            auto* parts = reinterpret_cast<float*>(ws_base);
            launch_pdl_ex(w2::nvfp4_w2_reg_b_32x32_kernel<true, kPdlWait, false>,
                          grid, dim3(128), 0, stream, kPdlWait,
                          x, w.data, w.scale, y, parts, m, n, k, w.weight_scale_2);
            const int red_blocks = static_cast<int>((elem_mn + 1023u) / 1024u);
            w2::nvfp4_w2_reduce_parts_kernel<<<red_blocks, 256, 0, stream>>>(
                parts, y, static_cast<int64_t>(elem_mn), splits, w.weight_scale_2);
            Q4_CHECK(cudaGetLastError());
        } else {
            launch_pdl_ex(w2::nvfp4_w2_reg_b_32x32_kernel<false, kPdlWait, kPdlTrigger>,
                          grid, dim3(128), 0, stream, kPdlWait,
                          x, w.data, w.scale, y, static_cast<float*>(nullptr),
                          m, n, k, w.weight_scale_2);
        }
        return;
    }

    // Fast Path B2b: Large-M Prefill (M >= 1024) B8tile streaming expand8 + strict-FP32 cublasLt BF16
    if (m >= 1024 && k64 && ((n & 127) == 0) && ptr_aligned(w.data, 4) && x_aligned16) {
        if (w2::try_run_w2_b8tile_prefill(x, w, y, m, n, k, workspace, workspace_bytes, stream)) {
            return;
        }
    }

    // Fast Path B2c: Large-M (M >= 65) AL128x64 cp.async 2-stage TC + Split-K
    if (m >= 65 && k64 && ((n & 63) == 0) && ptr_aligned(w.data, 8) && x_aligned16) {
        const size_t elem_mn = static_cast<size_t>(m) * static_cast<size_t>(n);
        const int base_ctas = ((m + 127) / 128) * (n / 64);
        int splits = 1;
        if (ws_base != nullptr && ((elem_mn & 3u) == 0u) && m <= 512 && base_ctas < std::max(num_sms, 1) * 2) {
            int want = (m <= 128) ? ((k >= 16384) ? 8 : 4)
                                  : ((m <= 256) ? ((k >= 16384) ? 4 : 2) : 2);
            while (want > 1 && (k < want * 64 || static_cast<size_t>(want) * elem_mn * sizeof(float) > ws_avail)) {
                want >>= 1;
            }
            splits = std::max(1, want);
        }
        const dim3 grid(static_cast<unsigned int>(n / 64),
                        static_cast<unsigned int>((m + 127) / 128),
                        static_cast<unsigned int>(splits));
        if (splits > 1) {
            auto* parts = reinterpret_cast<float*>(ws_base);
            w2::nvfp4_w2_smem_b_128x64_kernel<true><<<grid, 256, 0, stream>>>(
                x, w.data, w.scale, y, parts, m, n, k, w.weight_scale_2);
            Q4_CHECK(cudaGetLastError());
            const int red_blocks = static_cast<int>((elem_mn + 1023u) / 1024u);
            w2::nvfp4_w2_reduce_parts_kernel<<<red_blocks, 256, 0, stream>>>(
                parts, y, static_cast<int64_t>(elem_mn), splits, w.weight_scale_2);
            Q4_CHECK(cudaGetLastError());
        } else {
            w2::nvfp4_w2_smem_b_128x64_kernel<false><<<grid, 256, 0, stream>>>(
                x, w.data, w.scale, y, static_cast<float*>(nullptr), m, n, k, w.weight_scale_2);
            Q4_CHECK(cudaGetLastError());
        }
        return;
    }

    // Fallback for widths not divisible by 64 or 32.
    if (k64 && ptr_aligned(w.data, 16) && ptr_aligned(w.scale, 2) && x_aligned16) {
        const int sms = std::max(num_sms, 1);
        const int ctas_128x64 = ((m + 127) / 128) * ((n + 63) / 64);
        const int ctas_64x64 = ((m + 63) / 64) * ((n + 63) / 64);
        const int ctas_64x32 = ((m + 63) / 64) * ((n + 31) / 32);

        if (m >= 256 && ctas_128x64 >= sms) {
            const dim3 grid(static_cast<unsigned int>((n + 63) / 64),
                            static_cast<unsigned int>((m + 127) / 128));
            launch_pdl_ex(
                nvfp4_w4a16_tc_smem_kernel<128, 64, kPdlWait, kPdlTrigger, false>,
                grid, dim3(256), 0, stream, kPdlWait,
                x, w.data, w.scale, y, static_cast<float*>(nullptr),
                m, n, k, w.weight_scale_2, 1.0f, 0.0f, 0.0f);
            return;
        }
        if (ctas_64x64 >= sms) {
            const dim3 grid(static_cast<unsigned int>((n + 63) / 64),
                            static_cast<unsigned int>((m + 63) / 64));
            launch_pdl_ex(
                nvfp4_w4a16_tc_smem_kernel<64, 64, kPdlWait, kPdlTrigger, false>,
                grid, dim3(128), 0, stream, kPdlWait,
                x, w.data, w.scale, y, static_cast<float*>(nullptr),
                m, n, k, w.weight_scale_2, 1.0f, 0.0f, 0.0f);
            return;
        }
        if (ctas_64x32 >= sms || !w_aligned32 || !x_aligned32) {
            const dim3 grid(static_cast<unsigned int>((n + 31) / 32),
                            static_cast<unsigned int>((m + 63) / 64));
            launch_pdl_ex(
                nvfp4_w4a16_tc_smem_kernel<64, 32, kPdlWait, kPdlTrigger, false>,
                grid, dim3(128), 0, stream, kPdlWait,
                x, w.data, w.scale, y, static_cast<float*>(nullptr),
                m, n, k, w.weight_scale_2, 1.0f, 0.0f, 0.0f);
            return;
        }
        const dim3 grid(static_cast<unsigned int>((n + 7) / 8),
                        static_cast<unsigned int>((m + 15) / 16));
        launch_pdl_ex(
            nvfp4_w4a16_tc_smallm_kernel<1, false, 4, kPdlWait, kPdlTrigger>,
            grid, dim3(128), 0, stream, kPdlWait,
            x, w.data, w.scale, y, m, n, k, w.weight_scale_2);
        return;
    }

    // Safe Fallback: any K % 16 == 0, arbitrary alignment, arbitrary N and M.
    const dim3 grid(static_cast<unsigned int>((n + 3) / 4), static_cast<unsigned int>(m));
    launch_pdl_ex(
        nvfp4_w4a16_fallback_kernel<kPdlWait, kPdlTrigger, false>,
        grid, dim3(128), 0, stream, kPdlWait,
        x, w.data, w.scale, y, static_cast<float*>(nullptr),
        m, n, k, w.weight_scale_2, 1.0f, 0.0f, 0.0f);
}

template <bool kPdlWait>
inline void dispatch_nvfp4_lm_head_logits_pdl(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    float* out_f32,
    __nv_bfloat16* out_bf16,
    int m,
    int n,
    int k,
    const Nvfp4LmHeadEpilogue& ep,
    cudaStream_t stream) {
    const float inv_softcap = (ep.logit_softcap > 0.0f) ? (1.0f / ep.logit_softcap) : 0.0f;
    const bool k64 = ((k & 63) == 0);
    const bool w_aligned32 = ptr_aligned(w.data, 32) && ptr_aligned(w.scale, 4);
    const bool x_aligned16 = ptr_aligned(x, 16);
    const bool x_aligned32 = ptr_aligned(x, 32);

    if (m <= 2 && k64 && w_aligned32 && x_aligned32) {
        const dim3 grid(static_cast<unsigned int>((n + 3) / 4));
        auto launch_gemv = [&]<int kM>() {
            launch_pdl_ex(nvfp4_lm_head_logits_gemv_v8_kernel<kM, kPdlWait>,
                          grid, dim3(128), 0, stream, kPdlWait,
                          x, w.data, w.scale, out_f32, out_bf16, n, k, w.weight_scale_2,
                          ep.output_multiplier, ep.logit_softcap, inv_softcap);
        };
        if (m == 1) { launch_gemv.template operator()<1>(); return; }
        launch_gemv.template operator()<2>();
        return;
    }

    if (m <= 32 && k64 && w_aligned32 && x_aligned32) {
        const dim3 grid(static_cast<unsigned int>((n + 63) / 64), 1u);
        if (m <= 8) {
            launch_pdl_ex(nvfp4_lm_head_logits_tc_kernel<1, true, kPdlWait>,
                          grid, dim3(256), 0, stream, kPdlWait,
                          x, w.data, w.scale, out_f32, out_bf16, m, n, k, w.weight_scale_2,
                          ep.output_multiplier, ep.logit_softcap, inv_softcap);
        } else if (m <= 16) {
            launch_pdl_ex(nvfp4_lm_head_logits_tc_kernel<1, false, kPdlWait>,
                          grid, dim3(256), 0, stream, kPdlWait,
                          x, w.data, w.scale, out_f32, out_bf16, m, n, k, w.weight_scale_2,
                          ep.output_multiplier, ep.logit_softcap, inv_softcap);
        } else {
            launch_pdl_ex(nvfp4_lm_head_logits_tc_kernel<2, false, kPdlWait>,
                          grid, dim3(256), 0, stream, kPdlWait,
                          x, w.data, w.scale, out_f32, out_bf16, m, n, k, w.weight_scale_2,
                          ep.output_multiplier, ep.logit_softcap, inv_softcap);
        }
        return;
    }

    if (k64 && ptr_aligned(w.data, 16) && ptr_aligned(w.scale, 2) && x_aligned16) {
        const dim3 grid(static_cast<unsigned int>((n + 63) / 64),
                        static_cast<unsigned int>((m + 63) / 64));
        launch_pdl_ex(nvfp4_w4a16_tc_smem_kernel<64, 64, kPdlWait, false, true>,
                      grid, dim3(128), 0, stream, kPdlWait,
                      x, w.data, w.scale, out_bf16, out_f32,
                      m, n, k, w.weight_scale_2, ep.output_multiplier, ep.logit_softcap, inv_softcap);
        return;
    }

    const dim3 grid(static_cast<unsigned int>((n + 3) / 4), static_cast<unsigned int>(m));
    launch_pdl_ex(nvfp4_w4a16_fallback_kernel<kPdlWait, false, true>,
                  grid, dim3(128), 0, stream, kPdlWait,
                  x, w.data, w.scale, out_bf16, out_f32,
                  m, n, k, w.weight_scale_2, ep.output_multiplier, ep.logit_softcap, inv_softcap);
}

template <bool kPdlWait>
inline void launch_argmax_tc_stage1(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    float* partial_vals,
    int32_t* partial_ids,
    int m,
    int n,
    int k,
    int grid_blocks,
    const Nvfp4LmHeadEpilogue& ep,
    float inv_softcap,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(grid_blocks));
    if (m <= 8) {
        launch_pdl_ex(nvfp4_lm_head_argmax_tc_stage1_kernel<1, 8, 1, true, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m, n, k, w.weight_scale_2,
                      ep.output_multiplier, ep.logit_softcap, inv_softcap);
    } else if (m <= 16) {
        launch_pdl_ex(nvfp4_lm_head_argmax_tc_stage1_kernel<1, 8, 1, false, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m, n, k, w.weight_scale_2,
                      ep.output_multiplier, ep.logit_softcap, inv_softcap);
    } else if (m <= 32) {
        launch_pdl_ex(nvfp4_lm_head_argmax_tc_stage1_kernel<2, 4, 1, false, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m, n, k, w.weight_scale_2,
                      ep.output_multiplier, ep.logit_softcap, inv_softcap);
    } else if (m <= 64) {
        launch_pdl_ex(nvfp4_lm_head_argmax_tc_stage1_kernel<2, 4, 2, false, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m, n, k, w.weight_scale_2,
                      ep.output_multiplier, ep.logit_softcap, inv_softcap);
    } else {
        launch_pdl_ex(nvfp4_lm_head_argmax_tc_stage1_kernel<4, 2, 2, false, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m, n, k, w.weight_scale_2,
                      ep.output_multiplier, ep.logit_softcap, inv_softcap);
    }
}

template <bool kPdlWait>
inline void launch_topk_tc_stage1(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    float* partial_vals,
    int32_t* partial_ids,
    int m_chunk,
    int n,
    int k,
    int top_k,
    int grid_blocks,
    const Nvfp4LmHeadEpilogue& ep,
    float inv_softcap,
    cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(grid_blocks));
    if (m_chunk <= 8) {
        launch_pdl_ex(nvfp4_lm_head_topk_tc_stage1_kernel<1, true, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m_chunk, n, k, top_k,
                      w.weight_scale_2, ep.output_multiplier, ep.logit_softcap, inv_softcap);
    } else if (m_chunk <= 16) {
        launch_pdl_ex(nvfp4_lm_head_topk_tc_stage1_kernel<1, false, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m_chunk, n, k, top_k,
                      w.weight_scale_2, ep.output_multiplier, ep.logit_softcap, inv_softcap);
    } else {
        launch_pdl_ex(nvfp4_lm_head_topk_tc_stage1_kernel<2, false, kPdlWait>,
                      grid, dim3(256), 0, stream, kPdlWait,
                      x, w.data, w.scale, partial_vals, partial_ids, m_chunk, n, k, top_k,
                      w.weight_scale_2, ep.output_multiplier, ep.logit_softcap, inv_softcap);
    }
}

} // namespace nvfp4_w4a16_detail

// =============================================================================
// Public API Implementations (namespace q4::engine)
// =============================================================================
void nvfp4_gemm_w4a16(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y,
    int m,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    if (m <= 0 || w.rows == 0 || w.cols == 0) {
        return;
    }
    const int n = static_cast<int>(w.rows);
    const int k = static_cast<int>(w.cols);
    if ((k % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument("nvfp4_gemm_w4a16: K must be a multiple of 16");
    }
    if (x == nullptr || w.data == nullptr || w.scale == nullptr || y == nullptr) {
        throw std::invalid_argument("nvfp4_gemm_w4a16: null pointer argument");
    }

    // Guarded SM120a FP16-MMA path for M = 17..64.
    if (m >= nvfp4_detail::kW4A16Fp16MmaMinM && m <= nvfp4_detail::kW4A16Fp16MmaMaxM) {
        if (nvfp4_detail::launch_w4a16_fp16mma_gemm(
                x, w, y, m, workspace, workspace_bytes, stream, pdl_wait, pdl_trigger, num_sms)) {
            Q4_CHECK(cudaGetLastError());
            return;
        }
    }

    if (pdl_wait && pdl_trigger) {
        nvfp4_w4a16_detail::dispatch_nvfp4_gemm_w4a16_pdl<true, true>(
            x, w, y, m, n, k, workspace, workspace_bytes, num_sms, stream);
    } else if (pdl_wait) {
        nvfp4_w4a16_detail::dispatch_nvfp4_gemm_w4a16_pdl<true, false>(
            x, w, y, m, n, k, workspace, workspace_bytes, num_sms, stream);
    } else if (pdl_trigger) {
        nvfp4_w4a16_detail::dispatch_nvfp4_gemm_w4a16_pdl<false, true>(
            x, w, y, m, n, k, workspace, workspace_bytes, num_sms, stream);
    } else {
        nvfp4_w4a16_detail::dispatch_nvfp4_gemm_w4a16_pdl<false, false>(
            x, w, y, m, n, k, workspace, workspace_bytes, num_sms, stream);
    }
}

void fused_swiglu_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out_bf16,
    int m,
    int intermediate_size,
    cudaStream_t stream,
    bool pdl_wait,
    bool pdl_trigger) {
    if (m <= 0 || intermediate_size <= 0) {
        return;
    }
    if (gate_up == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("fused_swiglu_bf16: null pointer argument");
    }

    const bool vec8 =
        ((intermediate_size & 7) == 0) &&
        nvfp4_w4a16_detail::ptr_aligned(gate_up, 16) &&
        nvfp4_w4a16_detail::ptr_aligned(out_bf16, 16);

    auto launch_vec = [&]<bool kW, bool kT>() {
        const int64_t total_u4 = static_cast<int64_t>(m) * (intermediate_size >> 3);
        const int blocks = static_cast<int>(
            std::min<int64_t>((total_u4 + 255) / 256, int64_t{65535}));
        nvfp4_w4a16_detail::launch_pdl_ex(
            nvfp4_w4a16_detail::fused_swiglu_bf16_vec8_kernel<kW, kT>,
            dim3(static_cast<unsigned int>(std::max(1, blocks))), dim3(256), 0, stream, kW,
            gate_up, out_bf16, m, intermediate_size);
    };
    auto launch_scalar = [&]<bool kW, bool kT>() {
        const int64_t total = static_cast<int64_t>(m) * intermediate_size;
        const int blocks = static_cast<int>(
            std::min<int64_t>((total + 255) / 256, int64_t{65535}));
        nvfp4_w4a16_detail::launch_pdl_ex(
            nvfp4_w4a16_detail::fused_swiglu_bf16_scalar_kernel<kW, kT>,
            dim3(static_cast<unsigned int>(std::max(1, blocks))), dim3(256), 0, stream, kW,
            gate_up, out_bf16, m, intermediate_size);
    };

    if (vec8) {
        if (pdl_wait && pdl_trigger) launch_vec.template operator()<true, true>();
        else if (pdl_wait)           launch_vec.template operator()<true, false>();
        else if (pdl_trigger)        launch_vec.template operator()<false, true>();
        else                         launch_vec.template operator()<false, false>();
    } else {
        if (pdl_wait && pdl_trigger) launch_scalar.template operator()<true, true>();
        else if (pdl_wait)           launch_scalar.template operator()<true, false>();
        else if (pdl_trigger)        launch_scalar.template operator()<false, true>();
        else                         launch_scalar.template operator()<false, false>();
    }
}

void nvfp4_embed_tokens_gather(
    const int32_t* token_ids,
    const Nvfp4WeightView& embed_w,
    __nv_bfloat16* out_bf16,
    int m,
    float embed_scale,
    cudaStream_t stream,
    bool pdl_trigger) {
    if (m <= 0 || embed_w.rows == 0 || embed_w.cols == 0) {
        return;
    }
    const int vocab = static_cast<int>(embed_w.rows);
    const int k = static_cast<int>(embed_w.cols);
    if ((k % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument("nvfp4_embed_tokens_gather: hidden dim must be mult of 16");
    }
    if (token_ids == nullptr || embed_w.data == nullptr ||
        embed_w.scale == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("nvfp4_embed_tokens_gather: null pointer argument");
    }

    const int k_blocks16 = k >> 4;
    const dim3 grid(static_cast<unsigned int>((k_blocks16 + 255) / 256),
                    static_cast<unsigned int>(m));
    const bool vec16 =
        nvfp4_w4a16_detail::ptr_aligned(embed_w.data, 8) &&
        nvfp4_w4a16_detail::ptr_aligned(out_bf16, 16);

    if (vec16) {
        if (pdl_trigger) {
            nvfp4_w4a16_detail::nvfp4_embed_tokens_gather_vec16_kernel<true>
                <<<grid, 256, 0, stream>>>(
                    token_ids, embed_w.data, embed_w.scale, out_bf16,
                    m, vocab, k, embed_w.weight_scale_2, embed_scale);
        } else {
            nvfp4_w4a16_detail::nvfp4_embed_tokens_gather_vec16_kernel<false>
                <<<grid, 256, 0, stream>>>(
                    token_ids, embed_w.data, embed_w.scale, out_bf16,
                    m, vocab, k, embed_w.weight_scale_2, embed_scale);
        }
    } else {
        if (pdl_trigger) {
            nvfp4_w4a16_detail::nvfp4_embed_tokens_gather_fallback_kernel<true>
                <<<grid, 256, 0, stream>>>(
                    token_ids, embed_w.data, embed_w.scale, out_bf16,
                    m, vocab, k, embed_w.weight_scale_2, embed_scale);
        } else {
            nvfp4_w4a16_detail::nvfp4_embed_tokens_gather_fallback_kernel<false>
                <<<grid, 256, 0, stream>>>(
                    token_ids, embed_w.data, embed_w.scale, out_bf16,
                    m, vocab, k, embed_w.weight_scale_2, embed_scale);
        }
    }
    Q4_CHECK(cudaGetLastError());
}

void nvfp4_lm_head_logits(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& lm_head_w,
    float* out_logits_f32,
    __nv_bfloat16* out_logits_bf16,
    int m,
    const Nvfp4LmHeadEpilogue& epilogue,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    int num_sms) {
    (void)workspace;
    (void)workspace_bytes;
    (void)num_sms;
    if (m <= 0 || lm_head_w.rows == 0 || lm_head_w.cols == 0) {
        return;
    }
    const int n = static_cast<int>(lm_head_w.rows);
    const int k = static_cast<int>(lm_head_w.cols);
    if ((k % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument("nvfp4_lm_head_logits: K must be a multiple of 16");
    }
    if (x == nullptr || lm_head_w.data == nullptr || lm_head_w.scale == nullptr ||
        (out_logits_f32 == nullptr && out_logits_bf16 == nullptr)) {
        throw std::invalid_argument("nvfp4_lm_head_logits: invalid null pointer");
    }

    if (pdl_wait) {
        nvfp4_w4a16_detail::dispatch_nvfp4_lm_head_logits_pdl<true>(
            x, lm_head_w, out_logits_f32, out_logits_bf16, m, n, k, epilogue, stream);
    } else {
        nvfp4_w4a16_detail::dispatch_nvfp4_lm_head_logits_pdl<false>(
            x, lm_head_w, out_logits_f32, out_logits_bf16, m, n, k, epilogue, stream);
    }
}

void nvfp4_lm_head_greedy_argmax(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& lm_head_w,
    int32_t* out_token_ids,
    int m,
    const Nvfp4LmHeadEpilogue& epilogue,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    int num_sms) {
    if (m <= 0 || lm_head_w.rows == 0 || lm_head_w.cols == 0) {
        return;
    }
    const int n = static_cast<int>(lm_head_w.rows);
    const int k = static_cast<int>(lm_head_w.cols);
    if (m > kNvfp4LmHeadMaxBatchM) {
        throw std::invalid_argument("nvfp4_lm_head_greedy_argmax: M must be in [1, 128]");
    }
    if ((k % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument("nvfp4_lm_head_greedy_argmax: K must be a multiple of 16");
    }
    if (x == nullptr || lm_head_w.data == nullptr || lm_head_w.scale == nullptr ||
        out_token_ids == nullptr) {
        throw std::invalid_argument("nvfp4_lm_head_greedy_argmax: null pointer argument");
    }
    const int sm_count = std::max(1, q4_get_device_sm_count(kSm120DefaultSms));
    const int ws_sms = (num_sms > 0) ? num_sms : sm_count;
    const size_t needed_ws = nvfp4_lm_head_workspace_bytes(
        static_cast<size_t>(m), static_cast<size_t>(n), 1u, ws_sms);
    if (workspace == nullptr || workspace_bytes < needed_ws) {
        throw std::invalid_argument("nvfp4_lm_head_greedy_argmax: insufficient workspace");
    }

    const int max_blocks_ws = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(std::max(ws_sms * 4, kSm120DefaultSms * 4)),
        std::max<size_t>(1u, (static_cast<size_t>(n) + 63u) / 64u)));
    const int target_blocks = (m <= 16) ? (sm_count * 3) : (sm_count * 2);
    const int grid_blocks = std::max(1, std::min(max_blocks_ws, target_blocks));

    const size_t vals_bytes = align_up_bytes(
        static_cast<size_t>(m) * static_cast<size_t>(grid_blocks) * sizeof(float), 256u);
    auto* base = static_cast<uint8_t*>(workspace);
    auto* partial_vals = reinterpret_cast<float*>(base);
    auto* partial_ids = reinterpret_cast<int32_t*>(base + vals_bytes);

    const float inv_softcap =
        (epilogue.logit_softcap > 0.0f) ? (1.0f / epilogue.logit_softcap) : 0.0f;

    const bool use_tc =
        ((k & 63) == 0) &&
        nvfp4_w4a16_detail::ptr_aligned(lm_head_w.data, 32) &&
        nvfp4_w4a16_detail::ptr_aligned(lm_head_w.scale, 4) &&
        nvfp4_w4a16_detail::ptr_aligned(x, 32);

    // Single-pass FP16-MMA path for M = 33..128.
    if (use_tc && ((k & 255) == 0) && m >= 33) {
        if (nvfp4_w4a16_detail::w3_lm::try_run_w3_lm_head<1>(
                x, lm_head_w, nullptr, out_token_ids, m, n, k, 1,
                epilogue, inv_softcap, workspace, workspace_bytes, stream, pdl_wait)) {
            return;
        }
    }

    // Register-only argmax for M = 9..128 using pack_x and 16-row groups.
    if (use_tc && ((k & 255) == 0) && m >= 9) {
        const int max_n_tiles = std::max(1, (n + 63) / 64);
        const int chunk_m_w2 = 64;
        const int first_mc = std::min(m, chunk_m_w2);
        const int half_sms = std::max(1, sm_count / 2);
        const int target_parts = (first_mc <= 16) ? (sm_count * 2) : ((first_mc <= 32) ? sm_count : half_sms);
        const int parts_w2 = std::max(1, std::min({max_n_tiles, max_blocks_ws, target_parts}));
        const size_t w2_vals_bytes = nvfp4_align_up(
            static_cast<size_t>(first_mc) * static_cast<size_t>(parts_w2) * sizeof(float), 256u);
        const size_t w2_ids_bytes = nvfp4_align_up(
            static_cast<size_t>(first_mc) * static_cast<size_t>(parts_w2) * sizeof(int32_t), 256u);
        // Guaranteed by nvfp4_lm_head_workspace_bytes check above (parts_w2 <= max_blocks_ws).
        auto* base_w2 = static_cast<uint8_t*>(workspace);
        auto* p_vals = reinterpret_cast<float*>(base_w2);
        auto* p_ids = reinterpret_cast<int32_t*>(base_w2 + w2_vals_bytes);
        uint8_t* pack_ptr = base_w2 + w2_vals_bytes + w2_ids_bytes;
        const size_t pack_avail = workspace_bytes - (w2_vals_bytes + w2_ids_bytes);

        for (int m0 = 0; m0 < m; m0 += chunk_m_w2) {
            const int mc = std::min(chunk_m_w2, m - m0);
            const bool first_pdl = (m0 == 0) && pdl_wait;
            const int cur_target = (mc <= 16) ? (sm_count * 2) : ((mc <= 32) ? sm_count : half_sms);
            const int cur_parts = std::max(1, std::min({max_n_tiles, max_blocks_ws, cur_target}));
            const int m_pad = (mc + 15) & ~15;
            const size_t pack_need =
                static_cast<size_t>(m_pad) * static_cast<size_t>(k) * sizeof(__nv_bfloat16);
            const bool want_pack = (pack_avail >= pack_need);

            const uint4* x_in = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m0) * k);
            if (want_pack) {
                auto* x_pk = reinterpret_cast<uint4*>(pack_ptr);
                const int pk_blocks = static_cast<int>((static_cast<int64_t>(m_pad) * (k >> 4) + 127) / 128);
                if (first_pdl) {
                    nvfp4_w4a16_detail::launch_pdl_ex(
                        nvfp4_w4a16_detail::w2::nvfp4_w2_pack_x_kernel<true>,
                        dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, true,
                        x_in, x_pk, mc, m_pad, k);
                } else {
                    nvfp4_w4a16_detail::launch_pdl_ex(
                        nvfp4_w4a16_detail::w2::nvfp4_w2_pack_x_kernel<false>,
                        dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, false,
                        x_in, x_pk, mc, m_pad, k);
                }
                x_in = x_pk;
            }

            const int groups = (mc + 15) / 16;
            const dim3 grid(static_cast<unsigned int>(groups * cur_parts));
            if (want_pack) {
                nvfp4_w4a16_detail::launch_pdl_ex(
                    nvfp4_w4a16_detail::w2::nvfp4_w2_lm_head_argmax_stage1_kernel<16, true, false, true>,
                    grid, dim3(256), 0, stream, true,
                    x_in, reinterpret_cast<const uint4*>(lm_head_w.data),
                    reinterpret_cast<const uint32_t*>(lm_head_w.scale),
                    p_vals, p_ids, mc, n, k, groups,
                    lm_head_w.weight_scale_2, epilogue.output_multiplier,
                    epilogue.logit_softcap, inv_softcap);
            } else if (first_pdl) {
                nvfp4_w4a16_detail::launch_pdl_ex(
                    nvfp4_w4a16_detail::w2::nvfp4_w2_lm_head_argmax_stage1_kernel<16, false, true, true>,
                    grid, dim3(256), 0, stream, true,
                    x_in, reinterpret_cast<const uint4*>(lm_head_w.data),
                    reinterpret_cast<const uint32_t*>(lm_head_w.scale),
                    p_vals, p_ids, mc, n, k, groups,
                    lm_head_w.weight_scale_2, epilogue.output_multiplier,
                    epilogue.logit_softcap, inv_softcap);
            } else {
                nvfp4_w4a16_detail::launch_pdl_ex(
                    nvfp4_w4a16_detail::w2::nvfp4_w2_lm_head_argmax_stage1_kernel<16, false, true, false>,
                    grid, dim3(256), 0, stream, false,
                    x_in, reinterpret_cast<const uint4*>(lm_head_w.data),
                    reinterpret_cast<const uint32_t*>(lm_head_w.scale),
                    p_vals, p_ids, mc, n, k, groups,
                    lm_head_w.weight_scale_2, epilogue.output_multiplier,
                    epilogue.logit_softcap, inv_softcap);
            }
            nvfp4_w4a16_detail::launch_pdl_ex(
                nvfp4_w4a16_detail::nvfp4_lm_head_argmax_stage2_kernel<true>,
                dim3(static_cast<unsigned int>(mc)), dim3(256), 0, stream, true,
                p_vals, p_ids, out_token_ids + m0, mc, cur_parts);
        }
        return;
    }

    if (use_tc) {
        if (pdl_wait) {
            nvfp4_w4a16_detail::launch_argmax_tc_stage1<true>(
                x, lm_head_w, partial_vals, partial_ids, m, n, k, grid_blocks,
                epilogue, inv_softcap, stream);
        } else {
            nvfp4_w4a16_detail::launch_argmax_tc_stage1<false>(
                x, lm_head_w, partial_vals, partial_ids, m, n, k, grid_blocks,
                epilogue, inv_softcap, stream);
        }
        nvfp4_w4a16_detail::launch_pdl_ex(
            nvfp4_w4a16_detail::nvfp4_lm_head_argmax_stage2_kernel<true>,
            dim3(static_cast<unsigned int>(m)), dim3(256), 0, stream, true,
            partial_vals, partial_ids, out_token_ids, m, grid_blocks);
        return;
    }

    for (int m0 = 0; m0 < m; m0 += 8) {
        const int mc = std::min(8, m - m0);
        const bool first_pdl = (m0 == 0) && pdl_wait;
        if (first_pdl) {
            nvfp4_w4a16_detail::launch_pdl_ex(
                nvfp4_w4a16_detail::nvfp4_lm_head_argmax_fallback_stage1_kernel<true>,
                dim3(static_cast<unsigned int>(grid_blocks)), dim3(256), 0, stream, true,
                x + static_cast<int64_t>(m0) * k, lm_head_w.data, lm_head_w.scale,
                partial_vals, partial_ids, mc, n, k, lm_head_w.weight_scale_2,
                epilogue.output_multiplier, epilogue.logit_softcap, inv_softcap);
        } else {
            nvfp4_w4a16_detail::launch_pdl_ex(
                nvfp4_w4a16_detail::nvfp4_lm_head_argmax_fallback_stage1_kernel<false>,
                dim3(static_cast<unsigned int>(grid_blocks)), dim3(256), 0, stream, false,
                x + static_cast<int64_t>(m0) * k, lm_head_w.data, lm_head_w.scale,
                partial_vals, partial_ids, mc, n, k, lm_head_w.weight_scale_2,
                epilogue.output_multiplier, epilogue.logit_softcap, inv_softcap);
        }
        nvfp4_w4a16_detail::launch_pdl_ex(
            nvfp4_w4a16_detail::nvfp4_lm_head_argmax_stage2_kernel<true>,
            dim3(static_cast<unsigned int>(mc)), dim3(256), 0, stream, true,
            partial_vals, partial_ids, out_token_ids + m0, mc, grid_blocks);
    }
}

void nvfp4_lm_head_topk(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& lm_head_w,
    float* out_vals,
    int32_t* out_ids,
    int m,
    int top_k,
    const Nvfp4LmHeadEpilogue& epilogue,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool pdl_wait,
    int num_sms) {
    if (m <= 0 || lm_head_w.rows == 0 || lm_head_w.cols == 0) {
        return;
    }
    const int n = static_cast<int>(lm_head_w.rows);
    const int k = static_cast<int>(lm_head_w.cols);
    if (m > kNvfp4LmHeadMaxBatchM) {
        throw std::invalid_argument("nvfp4_lm_head_topk: M must be in [1, 128]");
    }
    if ((k % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument("nvfp4_lm_head_topk: K must be a multiple of 16");
    }
    if (top_k < 1 || top_k > kNvfp4LmHeadMaxTopK || top_k > n) {
        throw std::invalid_argument("nvfp4_lm_head_topk: top_k must be in [1, min(64, N)]");
    }
    if (x == nullptr || lm_head_w.data == nullptr || lm_head_w.scale == nullptr ||
        out_vals == nullptr || out_ids == nullptr) {
        throw std::invalid_argument("nvfp4_lm_head_topk: null pointer argument");
    }
    const int sm_count = std::max(1, q4_get_device_sm_count(kSm120DefaultSms));
    const int ws_sms = (num_sms > 0) ? num_sms : sm_count;
    const size_t needed_ws = nvfp4_lm_head_workspace_bytes(
        static_cast<size_t>(m), static_cast<size_t>(n), static_cast<size_t>(top_k), ws_sms);
    if (workspace == nullptr || workspace_bytes < needed_ws) {
        throw std::invalid_argument("nvfp4_lm_head_topk: insufficient workspace");
    }

    const int max_blocks_ws = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(std::max(ws_sms * 4, kSm120DefaultSms * 4)),
        std::max<size_t>(1u, (static_cast<size_t>(n) + 63u) / 64u)));
    const int grid_blocks = std::max(1, std::min(max_blocks_ws, sm_count * 2));
    const int num_partials = grid_blocks * top_k;

    const float inv_softcap =
        (epilogue.logit_softcap > 0.0f) ? (1.0f / epilogue.logit_softcap) : 0.0f;

    const bool use_tc =
        ((k & 63) == 0) &&
        nvfp4_w4a16_detail::ptr_aligned(lm_head_w.data, 32) &&
        nvfp4_w4a16_detail::ptr_aligned(lm_head_w.scale, 4) &&
        nvfp4_w4a16_detail::ptr_aligned(x, 32);

    // Single-pass FP16-MMA path for M = 33..128 with Top-16 or Top-64.
    if (use_tc && ((k & 255) == 0) && m >= 33) {
        const bool ran_w3 = (top_k <= 16)
            ? nvfp4_w4a16_detail::w3_lm::try_run_w3_lm_head<16>(
                  x, lm_head_w, out_vals, out_ids, m, n, k, top_k,
                  epilogue, inv_softcap, workspace, workspace_bytes, stream, pdl_wait)
            : nvfp4_w4a16_detail::w3_lm::try_run_w3_lm_head<64>(
                  x, lm_head_w, out_vals, out_ids, m, n, k, top_k,
                  epilogue, inv_softcap, workspace, workspace_bytes, stream, pdl_wait);
        if (ran_w3) {
            return;
        }
    }

    // Register-only ballot-filtered Top-16 and Top-64.
    const bool use_w2_topk = use_tc && ((k & 255) == 0);
    if (use_w2_topk) {
        const int tk_bucket = (top_k <= 16) ? 16 : 64;
        const int max_n_tiles = std::max(1, (n + 63) / 64);
        const int chunk_m_w2 = 64;
        const int first_mc = std::min(m, chunk_m_w2);
        const int half_sms = std::max(1, sm_count / 2);
        const int target_parts = (first_mc <= 16) ? (sm_count * 2) : ((first_mc <= 32) ? sm_count : half_sms);
        const int parts_w2 = std::max(1, std::min({max_n_tiles, max_blocks_ws, target_parts}));
        const size_t w2_vals_bytes = nvfp4_align_up(
            static_cast<size_t>(first_mc) * static_cast<size_t>(parts_w2) *
                static_cast<size_t>(tk_bucket) * sizeof(float), 256u);
        const size_t w2_ids_bytes = nvfp4_align_up(
            static_cast<size_t>(first_mc) * static_cast<size_t>(parts_w2) *
                static_cast<size_t>(tk_bucket) * sizeof(int32_t), 256u);
        if (workspace_bytes >= w2_vals_bytes + w2_ids_bytes) {
            auto* base_w2 = static_cast<uint8_t*>(workspace);
            auto* p_vals = reinterpret_cast<float*>(base_w2);
            auto* p_ids = reinterpret_cast<int32_t*>(base_w2 + w2_vals_bytes);
            uint8_t* pack_ptr = base_w2 + w2_vals_bytes + w2_ids_bytes;
            const size_t pack_avail = workspace_bytes - (w2_vals_bytes + w2_ids_bytes);

            for (int m0 = 0; m0 < m; m0 += chunk_m_w2) {
                const int mc = std::min(chunk_m_w2, m - m0);
                const bool first_pdl = (m0 == 0) && pdl_wait;
                const int cur_target = (mc <= 16) ? (sm_count * 2) : ((mc <= 32) ? sm_count : half_sms);
                const int cur_parts = std::max(1, std::min({max_n_tiles, max_blocks_ws, cur_target}));
                const int m_pad = (mc + 15) & ~15;
                const size_t pack_need = static_cast<size_t>(m_pad) * static_cast<size_t>(k) * sizeof(__nv_bfloat16);
                const bool want_pack = (mc > 8 || tk_bucket == 64) && (pack_avail >= pack_need);

                const __nv_bfloat16* x_chunk = x + static_cast<int64_t>(m0) * k;
                float* vals_chunk = out_vals + static_cast<int64_t>(m0) * top_k;
                int32_t* ids_chunk = out_ids + static_cast<int64_t>(m0) * top_k;
                const uint4* x_in = reinterpret_cast<const uint4*>(x_chunk);

                if (want_pack) {
                    auto* x_pk = reinterpret_cast<uint4*>(pack_ptr);
                    const int pk_blocks = static_cast<int>((static_cast<int64_t>(m_pad) * (k >> 4) + 127) / 128);
                    if (first_pdl) {
                        nvfp4_w4a16_detail::launch_pdl_ex(
                            nvfp4_w4a16_detail::w2::nvfp4_w2_pack_x_kernel<true>,
                            dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, true,
                            x_in, x_pk, mc, m_pad, k);
                    } else {
                        nvfp4_w4a16_detail::launch_pdl_ex(
                            nvfp4_w4a16_detail::w2::nvfp4_w2_pack_x_kernel<false>,
                            dim3(static_cast<unsigned int>(pk_blocks)), dim3(128), 0, stream, false,
                            x_in, x_pk, mc, m_pad, k);
                    }
                    x_in = x_pk;
                }

                auto launch_s1 = [&]<int kR, int kTK, bool kPack, bool kPipe>() {
                    const int groups = (mc + kR - 1) / kR;
                    const dim3 grid(static_cast<unsigned int>(groups * cur_parts));
                    if constexpr (kPack) {
                        nvfp4_w4a16_detail::launch_pdl_ex(
                            nvfp4_w4a16_detail::w2::nvfp4_w2_lm_head_topk_stage1_kernel<kR, kTK, true, kPipe, true>,
                            grid, dim3(256), 0, stream, true,
                            x_in, reinterpret_cast<const uint4*>(lm_head_w.data),
                            reinterpret_cast<const uint32_t*>(lm_head_w.scale),
                            p_vals, p_ids, mc, n, k, groups,
                            lm_head_w.weight_scale_2, epilogue.output_multiplier,
                            epilogue.logit_softcap, inv_softcap);
                    } else if (first_pdl) {
                        nvfp4_w4a16_detail::launch_pdl_ex(
                            nvfp4_w4a16_detail::w2::nvfp4_w2_lm_head_topk_stage1_kernel<kR, kTK, false, kPipe, true>,
                            grid, dim3(256), 0, stream, true,
                            x_in, reinterpret_cast<const uint4*>(lm_head_w.data),
                            reinterpret_cast<const uint32_t*>(lm_head_w.scale),
                            p_vals, p_ids, mc, n, k, groups,
                            lm_head_w.weight_scale_2, epilogue.output_multiplier,
                            epilogue.logit_softcap, inv_softcap);
                    } else {
                        nvfp4_w4a16_detail::launch_pdl_ex(
                            nvfp4_w4a16_detail::w2::nvfp4_w2_lm_head_topk_stage1_kernel<kR, kTK, false, kPipe, false>,
                            grid, dim3(256), 0, stream, false,
                            x_in, reinterpret_cast<const uint4*>(lm_head_w.data),
                            reinterpret_cast<const uint32_t*>(lm_head_w.scale),
                            p_vals, p_ids, mc, n, k, groups,
                            lm_head_w.weight_scale_2, epilogue.output_multiplier,
                            epilogue.logit_softcap, inv_softcap);
                    }
                    nvfp4_w4a16_detail::launch_pdl_ex(
                        nvfp4_w4a16_detail::w2::nvfp4_w2_lm_head_topk_stage2_kernel<kTK>,
                        dim3(static_cast<unsigned int>(mc)), dim3(256), 0, stream, true,
                        p_vals, p_ids, vals_chunk, ids_chunk, cur_parts, top_k);
                };

                if (tk_bucket == 16) {
                    if (mc <= 8) {
                        launch_s1.template operator()<8, 16, false, true>();
                    } else if (want_pack) {
                        launch_s1.template operator()<16, 16, true, false>();
                    } else {
                        launch_s1.template operator()<16, 16, false, true>();
                    }
                } else {
                    if (mc <= 8) {
                        if (want_pack) launch_s1.template operator()<8, 64, true, true>();
                        else           launch_s1.template operator()<8, 64, false, true>();
                    } else if (want_pack) {
                        launch_s1.template operator()<16, 64, true, false>();
                    } else {
                        launch_s1.template operator()<16, 64, false, true>();
                    }
                }
            }
            return;
        }
    }

    const int chunk_m_limit = use_tc ? 32 : 8;
    const size_t chunk_vals_bytes = align_up_bytes(
        static_cast<size_t>(std::min(m, chunk_m_limit)) *
            static_cast<size_t>(num_partials) * sizeof(float),
        256u);
    auto* base = static_cast<uint8_t*>(workspace);
    auto* partial_vals = reinterpret_cast<float*>(base);
    auto* partial_ids = reinterpret_cast<int32_t*>(base + chunk_vals_bytes);

    for (int m0 = 0; m0 < m; m0 += chunk_m_limit) {
        const int mc = std::min(chunk_m_limit, m - m0);
        const bool first_pdl = (m0 == 0) && pdl_wait;
        const __nv_bfloat16* x_chunk = x + static_cast<int64_t>(m0) * k;
        float* vals_chunk = out_vals + static_cast<int64_t>(m0) * top_k;
        int32_t* ids_chunk = out_ids + static_cast<int64_t>(m0) * top_k;

        if (use_tc) {
            if (first_pdl) {
                nvfp4_w4a16_detail::launch_topk_tc_stage1<true>(
                    x_chunk, lm_head_w, partial_vals, partial_ids, mc, n, k, top_k,
                    grid_blocks, epilogue, inv_softcap, stream);
            } else {
                nvfp4_w4a16_detail::launch_topk_tc_stage1<false>(
                    x_chunk, lm_head_w, partial_vals, partial_ids, mc, n, k, top_k,
                    grid_blocks, epilogue, inv_softcap, stream);
            }
        } else {
            if (first_pdl) {
                nvfp4_w4a16_detail::launch_pdl_ex(
                    nvfp4_w4a16_detail::nvfp4_lm_head_topk_fallback_stage1_kernel<true>,
                    dim3(static_cast<unsigned int>(grid_blocks)), dim3(256), 0, stream, true,
                    x_chunk, lm_head_w.data, lm_head_w.scale, partial_vals, partial_ids,
                    mc, n, k, top_k, lm_head_w.weight_scale_2,
                    epilogue.output_multiplier, epilogue.logit_softcap, inv_softcap);
            } else {
                nvfp4_w4a16_detail::launch_pdl_ex(
                    nvfp4_w4a16_detail::nvfp4_lm_head_topk_fallback_stage1_kernel<false>,
                    dim3(static_cast<unsigned int>(grid_blocks)), dim3(256), 0, stream, false,
                    x_chunk, lm_head_w.data, lm_head_w.scale, partial_vals, partial_ids,
                    mc, n, k, top_k, lm_head_w.weight_scale_2,
                    epilogue.output_multiplier, epilogue.logit_softcap, inv_softcap);
            }
        }

        nvfp4_w4a16_detail::launch_pdl_ex(
            nvfp4_w4a16_detail::nvfp4_lm_head_topk_stage2_kernel<true>,
            dim3(static_cast<unsigned int>(mc)), dim3(256), 0, stream, true,
            partial_vals, partial_ids, vals_chunk, ids_chunk, mc, num_partials, top_k);
    }
}

#undef Q4_NVFP4_HAS_E2M1_CVT

} // namespace q4::engine
