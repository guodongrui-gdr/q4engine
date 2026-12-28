#pragma once

// Internal SM120 PTX & device primitives shared across paged_gqa_*.cuh.
// Included by native/engine/ops/paged_gqa_{rmsnorm,prep,prefill,decode}.cu.
// Strictly satisfies SASS red lines: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/paged_gqa_attn.hpp"
#include "engine/ops/sm120_primitives.cuh"
#include "cuda.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace q4::engine::gqa_detail {

using BF16 = __nv_bfloat16;
using Word = uint32_t;

inline constexpr float kLog2E = 1.4426950408889634074f;

// ============================================================================
// SM120 PDL (Programmatic Dependent Launch) Helpers
// ============================================================================
static __device__ __forceinline__ void pdl_wait_primary() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
    asm volatile("" ::: "memory");
#endif
}

static __device__ __forceinline__ void pdl_trigger_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" ::: "memory");
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <typename KernelFn, typename... Args>
inline void launch_gqa_kernel(KernelFn fn,
                              dim3 grid,
                              dim3 block,
                              size_t smem_bytes,
                              cudaStream_t stream,
                              bool use_pdl,
                              Args... args) {
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem_bytes;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        Q4_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
    } else {
        fn<<<grid, block, smem_bytes, stream>>>(args...);
        Q4_CHECK(cudaGetLastError());
    }
}

// ============================================================================
// SM120 Vectorized Global Memory Loads (NEVER STG.E.EF!)
// ============================================================================
static __device__ __forceinline__ uint4 ld_global_ca_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::evict_normal.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint2 ld_global_ca_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.L1::evict_normal.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

// Streaming load bypassing L1 while retaining L2 (default L2 = evict_normal, 128B prefetch).
static __device__ __forceinline__ uint4 ld_global_na_en_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint2 ld_global_na_en_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

struct alignas(32) u32x8 {
    uint32_t u[8];
};

static __device__ __forceinline__ u32x8 ld_global_ca_v8(const void* ptr) {
    u32x8 v;
    asm volatile("ld.global.L1::evict_normal.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]),
                   "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]), "=r"(v.u[7])
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ void st_global_v8(void* ptr, const u32x8& v) {
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(v.u[0]), "r"(v.u[1]), "r"(v.u[2]), "r"(v.u[3]),
                    "r"(v.u[4]), "r"(v.u[5]), "r"(v.u[6]), "r"(v.u[7])
                 : "memory");
}

// ============================================================================
// Fast SM120 Math & Reduction Primitives (zero CALL.REL, strict FP32)
// ============================================================================
static __device__ __forceinline__ float warp_sum(float v) {
    return ::q4::engine::warp_reduce_sum_f32(v);
}

static __device__ __forceinline__ float warp_max(float v) {
    return ::q4::engine::warp_reduce_max_f32(v);
}

static __device__ __forceinline__ float ex2_approx_ftz_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float fast_rcp_pos_f32(float d) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = r * fmaf(-d, r, 2.0f);
    return r;
}

static __device__ __forceinline__ float sigmoid_dev(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

static __device__ __forceinline__ float silu_dev(float x) {
    return x * sigmoid_dev(x);
}

static __device__ __forceinline__ float apply_gate_act_dev(float g, GqaGateActivation act) {
    if (act == GqaGateActivation::Sigmoid) return sigmoid_dev(g);
    if (act == GqaGateActivation::SiLU) return silu_dev(g);
    return 1.0f;
}

// ============================================================================
// SM120 BF16 / FP16 Tensor Core MMA & ldmatrix (strict FP32 accumulation, TF32:0)
// ============================================================================
template <bool kHalf>
static __device__ __forceinline__ Word pack_pair(float a, float b) {
    Word out;
    if constexpr (kHalf) {
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    } else {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    }
    return out;
}

static __device__ __forceinline__ Word max_abs_bf16x2(Word v) {
    // Nonzero BF16 below 2^-17 may lose precision in FP16 subnormals -> stay BF16.
    const Word a = v & 0x7FFFu;
    const Word b = (v >> 16) & 0x7FFFu;
    return ((a != 0u && a < 0x3700u) || (b != 0u && b < 0x3700u)) ? 0x7FFFu : max(a, b);
}

static __device__ __forceinline__ Word bf16x2_to_f16x2(Word v) {
    return pack_pair<true>(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
}

static __device__ __forceinline__ void ldmatrix_x4_b16(
    Word& r0, Word& r1, Word& r2, Word& r3, const void* smem_ptr) {
    ::q4::engine::ldmatrix_x4_b16(r0, r1, r2, r3, smem_ptr);
}

static __device__ __forceinline__ void ldmatrix_x4_trans_b16(
    Word& r0, Word& r1, Word& r2, Word& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

static __device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    Word a0, Word a1, Word a2, Word a3,
    Word b0, Word b1) {
    ::q4::engine::mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

template <bool kHalf>
static __device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    Word a0, Word a1, Word a2, Word a3,
    Word b0, Word b1) {
    if constexpr (kHalf) {
        ::q4::engine::mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    } else {
        ::q4::engine::mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
}

// ============================================================================
// SM120 Bit-Exact NVFP4 E2M1 + FP8 E4M3FN Unit-Scale Pack / Dequant
// Native sm_120a PTX (`cvt.rn.f16x2.e2m1x2` / `cvt.rn.satfinite.e2m1x2.f32`)
// with automatic bit-exact software fallback on plain sm_120 (`120-real`).
// ============================================================================
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM120_FAMILY)
#define Q4_GQA_HAS_E2M1_CVT 1
#else
#define Q4_GQA_HAS_E2M1_CVT 0
#endif

static __device__ __forceinline__ float e4m3fn_to_f32_dev(uint8_t b) {
    return ::q4::engine::cvt_e4m3_to_f32_dev(b);
}

static __device__ __forceinline__ uint8_t f32_to_e4m3fn_dev(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

static __device__ __forceinline__ uint32_t e4m3fn_to_bf16x2_u32_dev(uint8_t b) {
    const float f = e4m3fn_to_f32_dev(b);
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(out) : "f"(f));
    return out;
}

#if Q4_GQA_HAS_E2M1_CVT
static __device__ __forceinline__ uint4 expand8_f16(Word data, Word scale_h2) {
    uint4 o;
    asm("{ .reg .b8 b0,b1,b2,b3; .reg .b32 a,b,c,d,sf; mov.b32 sf,%5; mov.b32 {b0,b1,b2,b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 a,b0; cvt.rn.f16x2.e2m1x2 b,b1;\n"
        "  cvt.rn.f16x2.e2m1x2 c,b2; cvt.rn.f16x2.e2m1x2 d,b3;\n"
        "  mul.rn.f16x2 %0,a,sf; mul.rn.f16x2 %1,b,sf;\n"
        "  mul.rn.f16x2 %2,c,sf; mul.rn.f16x2 %3,d,sf; }"
        : "=r"(o.x), "=r"(o.y), "=r"(o.z), "=r"(o.w)
        : "r"(data), "r"(scale_h2));
    return o;
}

static __device__ __forceinline__ uint32_t gqa_h2_to_bf16x2_u32(__half2 h) {
    const float2 f = __half22float2(h);
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f.x), "f"(f.y));
    return out;
}

// Native SM120a bit-exact E2M1x8 -> BF16x8 given duplicated FP16x2 scale.
static __device__ __forceinline__ uint4 dequant_nvfp4_u32_to_bf16_u4_sm120a(
    uint32_t w, __half2 scale_h2) {
    uint32_t h0, h1, h2, h3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(w));
    const __half2 p0 = __hmul2(*reinterpret_cast<const __half2*>(&h0), scale_h2);
    const __half2 p1 = __hmul2(*reinterpret_cast<const __half2*>(&h1), scale_h2);
    const __half2 p2 = __hmul2(*reinterpret_cast<const __half2*>(&h2), scale_h2);
    const __half2 p3 = __hmul2(*reinterpret_cast<const __half2*>(&h3), scale_h2);
    return make_uint4(gqa_h2_to_bf16x2_u32(p0), gqa_h2_to_bf16x2_u32(p1),
                      gqa_h2_to_bf16x2_u32(p2), gqa_h2_to_bf16x2_u32(p3));
}
#endif

// Unpack 8 FP4 E2M1 nibbles in u32 `w` into 4 unscaled BF16x2 words (need * 2^126 * scale).
static __device__ __forceinline__ void unpack_nvfp4_u32_raw(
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

template <bool kFastScale>
static __device__ __forceinline__ uint4 dequant_nvfp4_u32_to_bf16_u4_t(uint32_t w, uint32_t sf2_u) {
    constexpr uint32_t kBias = 0x7E807E80u; // 2^126 in BF16x2
    uint32_t r0, r1, r2, r3;
    unpack_nvfp4_u32_raw(w, r0, r1, r2, r3);
    if constexpr (!kFastScale) {
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r2) : "r"(r2), "r"(kBias));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r3) : "r"(r3), "r"(kBias));
    }
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r0) : "r"(r0), "r"(sf2_u));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r1) : "r"(r1), "r"(sf2_u));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r2) : "r"(r2), "r"(sf2_u));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r3) : "r"(r3), "r"(sf2_u));
    return make_uint4(r0, r1, r2, r3);
}

#if !Q4_GQA_HAS_E2M1_CVT
// Dequantize 16 NVFP4 elements (uint2 = 8 bytes) + 1 FP8 E4M3FN scale into 16 BF16 (2 x uint4).
// Software fallback path for plain sm_120 (`120-real`).
static __device__ __forceinline__ void dequant_nvfp4_16_to_bf16(
    uint2 pk, uint8_t sf_b, uint4& out_lo8, uint4& out_hi8) {
    constexpr uint32_t kBias = 0x7E807E80u;
    uint32_t sf2_u = e4m3fn_to_bf16x2_u32_dev(sf_b);
    if ((sf_b & 0x7Fu) < 0x48u) {
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(sf2_u) : "r"(sf2_u), "r"(kBias));
        out_lo8 = dequant_nvfp4_u32_to_bf16_u4_t<true>(pk.x, sf2_u);
        out_hi8 = dequant_nvfp4_u32_to_bf16_u4_t<true>(pk.y, sf2_u);
    } else {
        out_lo8 = dequant_nvfp4_u32_to_bf16_u4_t<false>(pk.x, sf2_u);
        out_hi8 = dequant_nvfp4_u32_to_bf16_u4_t<false>(pk.y, sf2_u);
    }
}
#endif

// Dequantize 32 NVFP4 elements (uint4 = 16 bytes) + 2 FP8 E4M3FN scales into 32 BF16 (4 x uint4).
static __device__ __forceinline__ void dequant_nvfp4_32_to_bf16(
    uint4 pk, uint8_t sf0, uint8_t sf1, uint4 dst[4]) {
#if Q4_GQA_HAS_E2M1_CVT
    const uint16_t sf16 = static_cast<uint16_t>(sf0) | (static_cast<uint16_t>(sf1) << 8);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(sf16));
    const __half2 pair = *reinterpret_cast<const __half2*>(&h2);
    const __half2 s0 = __low2half2(pair);
    const __half2 s1 = __high2half2(pair);
    dst[0] = dequant_nvfp4_u32_to_bf16_u4_sm120a(pk.x, s0);
    dst[1] = dequant_nvfp4_u32_to_bf16_u4_sm120a(pk.y, s0);
    dst[2] = dequant_nvfp4_u32_to_bf16_u4_sm120a(pk.z, s1);
    dst[3] = dequant_nvfp4_u32_to_bf16_u4_sm120a(pk.w, s1);
#else
    dequant_nvfp4_16_to_bf16(make_uint2(pk.x, pk.y), sf0, dst[0], dst[1]);
    dequant_nvfp4_16_to_bf16(make_uint2(pk.z, pk.w), sf1, dst[2], dst[3]);
#endif
}

// Quantize & pack 4 floats held by each of 32 lanes (= 128 elements = 1 full head)
// into 64 data bytes + 8 FP8 E4M3FN scale bytes (unit global scale = 1.0).
// Group g in [0, 7] is owned by lanes [4*g .. 4*g + 3] (4 lanes x 4 floats = 16 elements).
static __device__ __forceinline__ void pack_nvfp4_head128_warp(
    const float vals[4],
    int lane,
    uint8_t* dst_data64,
    uint8_t* dst_scale8) {
    float amax = 0.0f;
    bool has_nan = false;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float ax = fabsf(vals[i]);
        if (ax != ax) {
            has_nan = true;
        } else if (ax > amax) {
            amax = ax;
        }
    }
    // Reduce across 4-lane group (lane ^ 1, lane ^ 2).
    const float a1 = __shfl_xor_sync(0xffffffffu, amax, 1);
    const int n1 = __shfl_xor_sync(0xffffffffu, static_cast<int>(has_nan), 1);
    amax = fmaxf(amax, a1);
    has_nan = has_nan || (n1 != 0);

    const float a2 = __shfl_xor_sync(0xffffffffu, amax, 2);
    const int n2 = __shfl_xor_sync(0xffffffffu, static_cast<int>(has_nan), 2);
    amax = fmaxf(amax, a2);
    has_nan = has_nan || (n2 != 0);

    uint8_t sf = 0x7Fu;
    if (!has_nan) {
        const float raw_scale = fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f);
        sf = f32_to_e4m3fn_dev(raw_scale);
    }
    const float s = e4m3fn_to_f32_dev(sf);
    const float t0 = 0.25f * s;
    const float t1 = 0.75f * s;
    const float t2 = 1.25f * s;
    const float t3 = 1.75f * s;
    const float t4 = 2.50f * s;
    const float t5 = 3.50f * s;
    const float t6 = 5.00f * s;

    uint16_t packed2 = 0u;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v0 = vals[2 * i];
        const float ax0 = fabsf(v0);
        const uint32_t c0 = (ax0 > t0) + (ax0 >= t1) + (ax0 > t2) + (ax0 >= t3) +
                            (ax0 > t4) + (ax0 >= t5) + (ax0 > t6);
        const uint8_t lo = static_cast<uint8_t>(c0 | ((__float_as_uint(v0) >> 28) & 8u));

        const float v1 = vals[2 * i + 1];
        const float ax1 = fabsf(v1);
        const uint32_t c1 = (ax1 > t0) + (ax1 >= t1) + (ax1 > t2) + (ax1 >= t3) +
                            (ax1 > t4) + (ax1 >= t5) + (ax1 > t6);
        const uint8_t hi = static_cast<uint8_t>(c1 | ((__float_as_uint(v1) >> 28) & 8u));
        packed2 |= static_cast<uint16_t>(lo | (hi << 4)) << (8 * i);
    }

    // Coalesce 2 lanes -> 1 uint32_t store (16 x 4B = 64B coalesced 1-transaction store!).
    const uint32_t neighbor_p2 = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(packed2), 1);
    if ((lane & 1) == 0) {
        const uint32_t p4 = static_cast<uint32_t>(packed2) | (neighbor_p2 << 16);
        *reinterpret_cast<uint32_t*>(dst_data64 + (lane >> 1) * 4) = p4;
    }

    // Coalesce 8 group scales (lanes 0,4,8,12,16,20,24,28) into 2 x uint32_t stores (8 bytes).
    const uint32_t sf0 = static_cast<uint32_t>(sf);
    const uint32_t sf1 = __shfl_down_sync(0xffffffffu, sf0, 4);
    const uint32_t sf2 = __shfl_down_sync(0xffffffffu, sf0, 8);
    const uint32_t sf3 = __shfl_down_sync(0xffffffffu, sf0, 12);
    if (lane == 0 || lane == 16) {
        const uint32_t sf_pack4 = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        *reinterpret_cast<uint32_t*>(dst_scale8 + (lane >> 2)) = sf_pack4;
    }
}

// ============================================================================
// KV Pointer Resolution Helpers
// ============================================================================
static __device__ __forceinline__ const BF16* swa_k_ptr(
    const SwaRingKvView& kv, int32_t slot, int32_t pos, int32_t kvh) {
    const int32_t ring_pos = pos % kv.window_size;
    const int64_t off = static_cast<int64_t>(slot) * kv.slot_stride_elems +
                        static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                        static_cast<int64_t>(ring_pos) * kv.token_stride_elems +
                        static_cast<int64_t>(kvh) * kv.head_stride_elems;
    return static_cast<const BF16*>(kv.k_base) + off;
}

static __device__ __forceinline__ const BF16* swa_v_ptr(
    const SwaRingKvView& kv, int32_t slot, int32_t pos, int32_t kvh) {
    const int32_t ring_pos = pos % kv.window_size;
    const int64_t off = static_cast<int64_t>(slot) * kv.slot_stride_elems +
                        static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                        static_cast<int64_t>(ring_pos) * kv.token_stride_elems +
                        static_cast<int64_t>(kvh) * kv.head_stride_elems;
    return static_cast<const BF16*>(kv.v_base) + off;
}

static __device__ __forceinline__ const BF16* paged_bf16_k_ptr(
    const PagedBf16KvView& kv, int32_t slot, int32_t pos, int32_t kvh) {
    const int32_t logical_page = pos / kv.page_tokens;
    const int32_t page_off = pos - logical_page * kv.page_tokens;
    const int32_t phys_page = kv.page_table[slot * kv.max_pages_per_seq + logical_page];
    const int64_t off = static_cast<int64_t>(phys_page) * kv.page_stride_elems +
                        static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                        static_cast<int64_t>(page_off) * kv.token_stride_elems +
                        static_cast<int64_t>(kvh) * kv.head_stride_elems;
    return static_cast<const BF16*>(kv.k_base) + off;
}

static __device__ __forceinline__ const BF16* paged_bf16_v_ptr(
    const PagedBf16KvView& kv, int32_t slot, int32_t pos, int32_t kvh) {
    const int32_t logical_page = pos / kv.page_tokens;
    const int32_t page_off = pos - logical_page * kv.page_tokens;
    const int32_t phys_page = kv.page_table[slot * kv.max_pages_per_seq + logical_page];
    const int64_t off = static_cast<int64_t>(phys_page) * kv.page_stride_elems +
                        static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                        static_cast<int64_t>(page_off) * kv.token_stride_elems +
                        static_cast<int64_t>(kvh) * kv.head_stride_elems;
    return static_cast<const BF16*>(kv.v_base) + off;
}

static __device__ __forceinline__ const uint8_t* paged_nvfp4_entry_ptr(
    const PagedNvfp4KvView& kv, int32_t slot, int32_t pos, int32_t kvh) {
    const int32_t logical_page = pos / kv.page_tokens;
    const int32_t page_off = pos - logical_page * kv.page_tokens;
    const int32_t phys_page = kv.page_table[slot * kv.max_pages_per_seq + logical_page];
    const int64_t off = static_cast<int64_t>(phys_page) * kv.page_stride_bytes +
                        static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_bytes +
                        static_cast<int64_t>(page_off) * kv.token_stride_bytes +
                        static_cast<int64_t>(kvh) * kv.head_stride_bytes;
    return kv.kv_base + off;
}

} // namespace q4::engine::gqa_detail
