#include "engine/models/hy41/fp8_linear.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#endif

#if defined(__CUDACC__)

namespace q4::engine::hy41 {

namespace {

inline bool is_aligned(const void* ptr, size_t alignment) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1u)) == 0u;
}

// Static device partial buffer for Split-K / Stream-K FP32 reduction when the caller
// passes no external workspace (zero cudaMalloc, zero leaks, 100% CUDA Graph safe).
// 3M floats = 12 MiB (covers M=64 o_proj up to split_k=16, linear_gate up to split_k=6,
// and fused gate+up M=64 N=9216 up to split_k=2).
inline constexpr size_t kHy41Fp8StaticSplitKFloats = size_t{3} << 20;
__device__ alignas(256) float g_fp8_splitk_partials[kHy41Fp8StaticSplitKFloats];

// Host-computed exact unsigned 32-bit FastDivMod (zero device division instructions).
struct HostFastDivMod {
    uint32_t d = 1u;
    uint32_t mul = 0u;
    uint32_t shift = 0u;
    uint32_t is_pow2 = 1u;

    static HostFastDivMod make(uint32_t divisor) noexcept {
        HostFastDivMod fm{};
        fm.d = (divisor > 0u) ? divisor : 1u;
        if ((fm.d & (fm.d - 1u)) == 0u) {
            fm.is_pow2 = 1u;
            uint32_t s = 0u;
            while ((1u << s) < fm.d) {
                ++s;
            }
            fm.shift = s;
            fm.mul = 0u;
        } else {
            fm.is_pow2 = 0u;
            uint32_t l = 0u;
            while ((uint64_t{1} << l) < static_cast<uint64_t>(fm.d)) {
                ++l;
            }
            const uint64_t two_32_l = uint64_t{1} << (32u + l);
            const uint64_t m_full =
                (two_32_l + static_cast<uint64_t>(fm.d) - 1u) / static_cast<uint64_t>(fm.d);
            fm.mul = static_cast<uint32_t>(m_full - (uint64_t{1} << 32));
            fm.shift = l - 1u;
        }
        return fm;
    }

    __device__ __forceinline__ uint32_t div(uint32_t n) const noexcept {
        if (is_pow2) {
            return n >> shift;
        }
        const uint32_t t = __umulhi(mul, n);
        return (t + ((n - t) >> 1)) >> shift;
    }

    __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const noexcept {
        q = div(n);
        r = n - q * d;
    }
};

// ============================================================================
// Low-level SM120 load, conversion, SwiGLU, and shared-memory swizzle helpers
// ============================================================================

// Read-only BF16 scalar load converted directly to FP32.
__device__ __forceinline__ float load_bf16_ro_f32(const __nv_bfloat16* ptr) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(ptr));
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// SM120 128-bit streaming global load (L1 bypass + L2 128B prefetch hint) for read-once weights.
__device__ __forceinline__ uint4 ld_na_128b_u4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::128B.v4.u32 "
        "{%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

// SM120 256-bit streaming global load with L2 128B prefetch hint (32B aligned).
__device__ __forceinline__ void ld_na_ef_128b_v8(const void* ptr, uint4& a, uint4& b) {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.L2::128B.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// SM120 64-bit streaming global load (L1 bypass + L2 128B prefetch hint) for read-once weights.
__device__ __forceinline__ uint2 ld_na_64b_u2(const void* ptr) {
    uint2 v;
    asm volatile(
        "ld.global.L1::no_allocate.L2::128B.v2.u32 "
        "{%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
}

// Asynchronous 16-byte global-to-shared copy with hardware zero-fill when invalid.
__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, bool valid) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(addr), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

// XOR-swizzled shared-memory index for 32-BF16 rows (4 chunks of 16 bytes per row).
// Guarantees zero bank conflicts for cp.async, STS.128, and ldmatrix.m8n8.x4 on both A and B.
__device__ __forceinline__ int index_swz32(int row, int chunk) {
    return (row << 2) + (chunk ^ ((row >> 1) & 3));
}

// XOR-swizzled shared-memory index for 64-BF16 rows (8 chunks of 16 bytes per row).
// Guarantees zero bank conflicts for both cp.async stores and ldmatrix.m8n8.x4 loads.
__device__ __forceinline__ int index_swz64(int row, int chunk) {
    return (row << 3) + (chunk ^ (row & 7));
}

// XOR-swizzled shared-memory index for 128-BF16 rows (16 chunks of 16 bytes per row).
// Guarantees zero bank conflicts for both cp.async stores and quarter-warp LDS.128 loads.
__device__ __forceinline__ int index_swz128(int row, int chunk) {
    const int hi = chunk & 8;
    const int lo = (chunk & 7) ^ ((hi >> 2) ^ (row & 1));
    return (row << 4) + hi + lo;
}

// Convert 2 packed FP8 E4M3FN bytes to 2 FP32 values via hardware PTX.
__device__ __forceinline__ float2 cvt_e4m3x2_to_f32x2(uint16_t raw2) {
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(raw2));
    __half2_raw h2;
    h2.x = static_cast<unsigned short>(h2_bits & 0xFFFFu);
    h2.y = static_cast<unsigned short>(h2_bits >> 16);
    return __half22float2(__half2(h2));
}

// Convert 4 packed FP8 E4M3FN bytes to 4 FP32 values via two hardware PTX instructions.
__device__ __forceinline__ float4 cvt_e4m3x4_to_f32x4(uint32_t raw4) {
    uint32_t h01_bits;
    uint32_t h23_bits;
    asm("{ .reg .b16 lo, hi;\n"
        "  mov.b32 {lo, hi}, %2;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, hi; }\n"
        : "=r"(h01_bits), "=r"(h23_bits)
        : "r"(raw4));
    __half2_raw h01;
    h01.x = static_cast<unsigned short>(h01_bits & 0xFFFFu);
    h01.y = static_cast<unsigned short>(h01_bits >> 16);
    __half2_raw h23;
    h23.x = static_cast<unsigned short>(h23_bits & 0xFFFFu);
    h23.y = static_cast<unsigned short>(h23_bits >> 16);
    const float2 f01 = __half22float2(__half2(h01));
    const float2 f23 = __half22float2(__half2(h23));
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

// Round and pack two FP32 values into one 32-bit word of two BF16 values (lo in bits 0..15).
__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// Exact conversion of 4 unscaled FP8 E4M3FN bytes into 2 packed BF16x2 words.
// Every finite E4M3FN value (including subnormals down to 2^-9) is bit-exact in BF16.
__device__ __forceinline__ void cvt_e4m3x4_to_bf16x4(
    uint32_t raw4, uint32_t& bf01, uint32_t& bf23) {
    const float4 f = cvt_e4m3x4_to_f32x4(raw4);
    bf01 = pack_f32x2_to_bf16x2(f.x, f.y);
    bf23 = pack_f32x2_to_bf16x2(f.z, f.w);
}

// Pack (scale * 2^112) as BF16x2 for bit-exact fast FP8->BF16 scaled dequantization.
// Every finite E4M3FN value converted via cvt.rn.f16x2.e4m3x2 has lower 7 bits = 0 and
// FP16 exponent in [6..23] (or 0 for +-0), so shifting bits [14:0] right by 3 yields
// exact BF16 value (e4m3 * 2^-112). One mul.rn.bf16x2 by (scale * 2^112) cancels 2^-112
// and applies the BF16 block scale bit-for-bit identically to FP32 multiply -> RN BF16,
// eliminating all HADD2.F32, FMUL, and F2FP.BF16.F32 instructions.
__device__ __forceinline__ uint32_t make_scale112_bf2(float scale) {
    constexpr float kPow2_112 = 5.1922968585348276285304963292201e33f;
    const float s112 = scale * kPow2_112;
    return pack_f32x2_to_bf16x2(s112, s112);
}

// Convert 2 packed FP8 E4M3FN bytes scaled by pre-packed scale112_bf2 into 1 BF16x2 word.
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2_scaled_fast(
    uint16_t raw2, uint32_t scale112_bf2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    const uint32_t raw_bf = (h2 & 0x80008000u) | ((h2 >> 3) & 0x0FFF0FFFu);
    uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(raw_bf), "r"(scale112_bf2));
    return out;
}

// Convert 4 packed FP8 E4M3FN bytes scaled by scale112_bf2 into 2 BF16x2 words.
__device__ __forceinline__ void cvt_e4m3x4_to_bf16x4_scaled_fast(
    uint32_t raw4, uint32_t scale112_bf2, uint32_t& bf01, uint32_t& bf23) {
    bf01 = cvt_e4m3x2_to_bf16x2_scaled_fast(static_cast<uint16_t>(raw4 & 0xFFFFu), scale112_bf2);
    bf23 = cvt_e4m3x2_to_bf16x2_scaled_fast(static_cast<uint16_t>(raw4 >> 16), scale112_bf2);
}

// Convert 8 packed FP8 E4M3FN bytes scaled by scale112_bf2 into 8 BF16 (uint4).
__device__ __forceinline__ uint4 cvt_e4m3x8_scaled_to_bf16_u4_fast(
    uint32_t w_lo, uint32_t w_hi, uint32_t scale112_bf2) {
    uint4 out8;
    cvt_e4m3x4_to_bf16x4_scaled_fast(w_lo, scale112_bf2, out8.x, out8.y);
    cvt_e4m3x4_to_bf16x4_scaled_fast(w_hi, scale112_bf2, out8.z, out8.w);
    return out8;
}

// Convert 8 packed FP8 E4M3FN bytes (2 uint32 words) multiplied by scale into 8 BF16 (uint4).
__device__ __forceinline__ uint4 cvt_e4m3x8_scaled_to_bf16_u4(
    uint32_t w_lo, uint32_t w_hi, float scale) {
    const float4 f0 = cvt_e4m3x4_to_f32x4(w_lo);
    const float4 f1 = cvt_e4m3x4_to_f32x4(w_hi);
    uint4 out8;
    out8.x = pack_f32x2_to_bf16x2(f0.x * scale, f0.y * scale);
    out8.y = pack_f32x2_to_bf16x2(f0.z * scale, f0.w * scale);
    out8.z = pack_f32x2_to_bf16x2(f1.x * scale, f1.y * scale);
    out8.w = pack_f32x2_to_bf16x2(f1.z * scale, f1.w * scale);
    return out8;
}

// Strict FP32 unscaled dot product of 4 BF16 activations (x01, x23) against 4 FP8 weights.
__device__ __forceinline__ float dot_e4m3x4_bf16x4_f32(
    uint32_t w4, uint32_t x01, uint32_t x23, float acc) {
    const float4 wf = cvt_e4m3x4_to_f32x4(w4);
    const float x0 = __uint_as_float(x01 << 16);
    const float x1 = __uint_as_float(x01 & 0xFFFF0000u);
    const float x2 = __uint_as_float(x23 << 16);
    const float x3 = __uint_as_float(x23 & 0xFFFF0000u);
    acc = fmaf(x0, wf.x, acc);
    acc = fmaf(x1, wf.y, acc);
    acc = fmaf(x2, wf.z, acc);
    acc = fmaf(x3, wf.w, acc);
    return acc;
}

// Unpack 4 BF16 activations once and accumulate unscaled FP32 dot products against two FP8 rows.
__device__ __forceinline__ void dot_e4m3x4_2rows_bf16x4_f32(
    uint32_t wa4, uint32_t wb4, uint32_t x01, uint32_t x23, float& acc_a, float& acc_b) {
    const float4 fa = cvt_e4m3x4_to_f32x4(wa4);
    const float4 fb = cvt_e4m3x4_to_f32x4(wb4);
    const float x0 = __uint_as_float(x01 << 16);
    const float x1 = __uint_as_float(x01 & 0xFFFF0000u);
    const float x2 = __uint_as_float(x23 << 16);
    const float x3 = __uint_as_float(x23 & 0xFFFF0000u);
    acc_a = fmaf(x0, fa.x, acc_a); acc_b = fmaf(x0, fb.x, acc_b);
    acc_a = fmaf(x1, fa.y, acc_a); acc_b = fmaf(x1, fb.y, acc_b);
    acc_a = fmaf(x2, fa.z, acc_a); acc_b = fmaf(x2, fb.z, acc_b);
    acc_a = fmaf(x3, fa.w, acc_a); acc_b = fmaf(x3, fb.w, acc_b);
}

// Fast device SwiGLU matching dense_swiglu BF16 semantics via SFU MUFU.EX2 + MUFU.RCP
// (zero external library calls, ~2^-21 relative accuracy vs 2^-7 BF16 ULP).
__device__ __forceinline__ float swiglu_f32_from_accs(float gate_f32, float up_f32) {
    const float gb = __bfloat162float(__float2bfloat16_rn(gate_f32));
    const float ub = __bfloat162float(__float2bfloat16_rn(up_f32));
    float e_neg_g;
    const float neg_g_log2e = -gb * 1.4426950408889634f;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e_neg_g) : "f"(neg_g_log2e));
    float inv_denom;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv_denom) : "f"(1.0f + e_neg_g));
    const float silu = (gb <= -80.0f) ? 0.0f : (gb * inv_denom);
    return silu * ub;
}

// Vectorized 2-element BF16 store with safe unaligned / odd-N fallback.
__device__ __forceinline__ void store_bf16_pair(
    __nv_bfloat16* __restrict__ y, int m, int n, int row, int col, float v0, float v1) {
    if (row >= m || col >= n) {
        return;
    }
    __nv_bfloat16* dst = y + static_cast<int64_t>(row) * static_cast<int64_t>(n) + col;
    if (col + 1 < n && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
    } else {
        dst[0] = __float2bfloat16_rn(v0);
        if (col + 1 < n) {
            dst[1] = __float2bfloat16_rn(v1);
        }
    }
}

// Vectorized 2-element FP32 store with safe unaligned / odd-N fallback (for Split-K partials).
__device__ __forceinline__ void store_f32_pair(
    float* __restrict__ buf, int m, int n, int row, int col, float v0, float v1) {
    if (row >= m || col >= n) {
        return;
    }
    float* dst = buf + static_cast<int64_t>(row) * static_cast<int64_t>(n) + col;
    if (col + 1 < n && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
    } else {
        dst[0] = v0;
        if (col + 1 < n) {
            dst[1] = v1;
        }
    }
}

// Zero-shuffle 64-K (4x mma.sync.m16n8k16) step from 16 contiguous FP8 weights (uint4)
// and matching 16 BF16 activations per row. Unscaled exact BF16 weights accumulate into
// block-local FP32 accumulators so scale is applied once per 128-K block.
__device__ __forceinline__ void mma4_fp8_m8_f32(
    float& b0, float& b1, float& b2, float& b3,
    uint4 x0a, uint4 x0b, uint4 w16) {
    uint32_t wb0, wb1;
    cvt_e4m3x4_to_bf16x4(w16.x, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0a.x, 0u, x0a.y, 0u, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.y, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0a.z, 0u, x0a.w, 0u, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.z, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0b.x, 0u, x0b.y, 0u, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.w, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0b.z, 0u, x0b.w, 0u, wb0, wb1);
}

__device__ __forceinline__ void mma4_fp8_m16_f32(
    float& b0, float& b1, float& b2, float& b3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b, uint4 w16) {
    uint32_t wb0, wb1;
    cvt_e4m3x4_to_bf16x4(w16.x, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0a.x, x1a.x, x0a.y, x1a.y, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.y, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0a.z, x1a.z, x0a.w, x1a.w, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.z, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0b.x, x1b.x, x0b.y, x1b.y, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.w, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0b.z, x1b.z, x0b.w, x1b.w, wb0, wb1);
}

// Unpack each 4-byte FP8 word once and reuse across two 16-row M tiles (M in [17, 32]).
__device__ __forceinline__ void mma4_fp8_m32_f32(
    float& b0, float& b1, float& b2, float& b3,
    float& b4, float& b5, float& b6, float& b7,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 x2a, uint4 x2b, uint4 x3a, uint4 x3b,
    uint4 w16) {
    uint32_t wb0, wb1;
    cvt_e4m3x4_to_bf16x4(w16.x, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0a.x, x1a.x, x0a.y, x1a.y, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b4, b5, b6, b7, x2a.x, x3a.x, x2a.y, x3a.y, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.y, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0a.z, x1a.z, x0a.w, x1a.w, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b4, b5, b6, b7, x2a.z, x3a.z, x2a.w, x3a.w, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.z, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0b.x, x1b.x, x0b.y, x1b.y, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b4, b5, b6, b7, x2b.x, x3b.x, x2b.y, x3b.y, wb0, wb1);
    cvt_e4m3x4_to_bf16x4(w16.w, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b0, b1, b2, b3, x0b.z, x1b.z, x0b.w, x1b.w, wb0, wb1);
    q4::engine::mma_m16n8k16_bf16_f32(b4, b5, b6, b7, x2b.z, x3b.z, x2b.w, x3b.w, wb0, wb1);
}

// ============================================================================
// 1. Block-128 FP8 E4M3FN -> BF16 dequantization kernels
// ============================================================================

// 128-bit streaming dequantization: each thread loads 16 FP8 bytes (one 128-bit load)
// within one 128-column scale block and writes 16 BF16 outputs (two 128-bit stores).
__global__ __launch_bounds__(256, 2) void hy41_fp8_dequantize_vec16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16_out,
    int k,
    int row_offset,
    int scale_cols) {
    const int r = static_cast<int>(blockIdx.x);
    const int global_r = row_offset + r;
    const size_t scale_row_off =
        static_cast<size_t>(global_r >> 7) * static_cast<size_t>(scale_cols);
    const uint8_t* w_row =
        w_fp8 + static_cast<size_t>(global_r) * static_cast<size_t>(k);
    __nv_bfloat16* out_row =
        w_bf16_out + static_cast<size_t>(r) * static_cast<size_t>(k);

    const int k_vecs = k >> 4;
    const int stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.x);
    for (int vec_c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x);
         vec_c < k_vecs;
         vec_c += stride) {
        const int c = vec_c << 4;
        const float scale =
            load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(c >> 7));
        const uint4 raw16 = ld_na_128b_u4(w_row + c);
        uint4* dst = reinterpret_cast<uint4*>(out_row + c);
        dst[0] = cvt_e4m3x8_scaled_to_bf16_u4(raw16.x, raw16.y, scale);
        dst[1] = cvt_e4m3x8_scaled_to_bf16_u4(raw16.z, raw16.w, scale);
    }
}

// 64-bit vectorized fallback when K % 8 == 0 but K % 16 != 0.
__global__ __launch_bounds__(256, 2) void hy41_fp8_dequantize_vec8_kernel(
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16_out,
    int k,
    int row_offset,
    int scale_cols) {
    const int r = static_cast<int>(blockIdx.x);
    const int global_r = row_offset + r;
    const size_t scale_row_off =
        static_cast<size_t>(global_r >> 7) * static_cast<size_t>(scale_cols);
    const uint8_t* w_row =
        w_fp8 + static_cast<size_t>(global_r) * static_cast<size_t>(k);
    __nv_bfloat16* out_row =
        w_bf16_out + static_cast<size_t>(r) * static_cast<size_t>(k);

    const int k_vecs = k >> 3;
    const int stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.x);
    for (int vec_c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x);
         vec_c < k_vecs;
         vec_c += stride) {
        const int c = vec_c << 3;
        const float scale =
            load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(c >> 7));
        const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(w_row + c));
        *reinterpret_cast<uint4*>(out_row + c) =
            cvt_e4m3x8_scaled_to_bf16_u4(raw8.x, raw8.y, scale);
    }
}

// General fallback dequantization supporting any n_rows, k, row_offset, and alignment.
__global__ __launch_bounds__(256, 2) void hy41_fp8_dequantize_general_kernel(
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16_out,
    int k,
    int row_offset,
    int scale_cols) {
    const int r = static_cast<int>(blockIdx.x);
    const int global_r = row_offset + r;
    const size_t scale_row_off =
        static_cast<size_t>(global_r >> 7) * static_cast<size_t>(scale_cols);
    const uint8_t* w_row =
        w_fp8 + static_cast<size_t>(global_r) * static_cast<size_t>(k);
    __nv_bfloat16* out_row =
        w_bf16_out + static_cast<size_t>(r) * static_cast<size_t>(k);

    const int stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.x);
    for (int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                 static_cast<int>(threadIdx.x);
         c < k;
         c += stride) {
        const float scale =
            load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(c >> 7));
        const float w_f32 = q4::engine::cvt_e4m3_to_f32_dev(__ldg(w_row + c)) * scale;
        out_row[c] = __float2bfloat16_rn(w_f32);
    }
}

// ============================================================================
// 2. M = 1..4 Decode FP8 GEMV (128-bit streaming loads, 2 rows/warp,
//    hoisted block-128 scale, cooperative Split-K, overlapped launch)
// ============================================================================

template <int kMTile, int kWarpsN, int kWarpsK, int kMinBlocks>
__global__ __launch_bounds__(kWarpsN * kWarpsK * 32, kMinBlocks)
void hy41_fp8_gemv_m1_4_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int n,
    int k,
    int scale_cols) {
    __shared__ float s_red[kWarpsK > 1 ? kWarpsN : 1][kWarpsK > 1 ? kWarpsK : 1][kMTile][2];

    const int cta_row0 = static_cast<int>(blockIdx.x) * (kWarpsN * 2);
    if (cta_row0 >= n) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wn = (kWarpsN > 1) ? (warp_id / kWarpsK) : 0;
    const int wk = (kWarpsN > 1) ? (warp_id % kWarpsK) : warp_id;

    // 4 groups of 8 lanes per warp: each group reads 8 * 16B = 128B (one complete scale block).
    const int grp = lane >> 3;
    const int l = lane & 7;

    const int row0 = cta_row0 + wn * 2;
    const bool has_row0 = (row0 < n);
    const bool has_row1 = (row0 + 1 < n);

    const size_t k_sz = static_cast<size_t>(k);
    // row0 is always even, so row0 and row0 + 1 always share the same 128-row scale block.
    const size_t scale_row_off =
        static_cast<size_t>(row0 >> 7) * static_cast<size_t>(scale_cols);
    const uint8_t* w0_row =
        has_row0 ? (w_fp8 + static_cast<size_t>(row0) * k_sz) : w_fp8;
    const uint8_t* w1_row = has_row1 ? (w0_row + k_sz) : w0_row;

    constexpr int kStep = kWarpsK * 512;
    const int k_aligned128 = k & ~127;
    int blk_c = (wk * 4 + grp) * 128;

    // Prefetch first immutable weight pair and block scale before waiting on upstream kernel.
    uint4 w0_p{0, 0, 0, 0};
    uint4 w1_p{0, 0, 0, 0};
    float scale_p = 0.0f;
    const bool has_first = has_row0 && (blk_c < k_aligned128);
    if (has_first) {
        const int c = blk_c + (l << 4);
        w0_p = ld_na_128b_u4(w0_row + c);
        if (has_row1) {
            w1_p = ld_na_128b_u4(w1_row + c);
        }
        scale_p = load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(blk_c >> 7));
    }

    q4::engine::pdl_wait_primary();

    float acc0[kMTile];
    float acc1[kMTile];
    #pragma unroll
    for (int m_i = 0; m_i < kMTile; ++m_i) {
        acc0[m_i] = 0.0f;
        acc1[m_i] = 0.0f;
    }

    auto process_16 = [&](uint4 w0v, uint4 w1v, float sc, int c_col) {
        #pragma unroll
        for (int m_i = 0; m_i < kMTile; ++m_i) {
            uint4 x_lo, x_hi;
            q4::engine::ld_el_v8(
                x + static_cast<size_t>(m_i) * k_sz + static_cast<size_t>(c_col), x_lo, x_hi);
            float b0 = 0.0f;
            float b1 = 0.0f;
            if (has_row1) {
                dot_e4m3x4_2rows_bf16x4_f32(w0v.x, w1v.x, x_lo.x, x_lo.y, b0, b1);
                dot_e4m3x4_2rows_bf16x4_f32(w0v.y, w1v.y, x_lo.z, x_lo.w, b0, b1);
                dot_e4m3x4_2rows_bf16x4_f32(w0v.z, w1v.z, x_hi.x, x_hi.y, b0, b1);
                dot_e4m3x4_2rows_bf16x4_f32(w0v.w, w1v.w, x_hi.z, x_hi.w, b0, b1);
                acc0[m_i] = fmaf(b0, sc, acc0[m_i]);
                acc1[m_i] = fmaf(b1, sc, acc1[m_i]);
            } else {
                b0 = dot_e4m3x4_bf16x4_f32(w0v.x, x_lo.x, x_lo.y, b0);
                b0 = dot_e4m3x4_bf16x4_f32(w0v.y, x_lo.z, x_lo.w, b0);
                b0 = dot_e4m3x4_bf16x4_f32(w0v.z, x_hi.x, x_hi.y, b0);
                b0 = dot_e4m3x4_bf16x4_f32(w0v.w, x_hi.z, x_hi.w, b0);
                acc0[m_i] = fmaf(b0, sc, acc0[m_i]);
            }
        }
    };

    if (has_first) {
        process_16(w0_p, w1_p, scale_p, blk_c + (l << 4));
        blk_c += kStep;
        #pragma unroll 1
        for (; blk_c < k_aligned128; blk_c += kStep) {
            const int c = blk_c + (l << 4);
            const uint4 w0v = ld_na_128b_u4(w0_row + c);
            const uint4 w1v = has_row1 ? ld_na_128b_u4(w1_row + c) : make_uint4(0, 0, 0, 0);
            const float sc =
                load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(blk_c >> 7));
            process_16(w0v, w1v, sc, c);
        }
    }

    // Optional trailing partial 128-block when K % 16 == 0 and K % 128 != 0.
    if (has_row0 && k_aligned128 < k && blk_c == k_aligned128) {
        const int c = blk_c + (l << 4);
        if (c < k) {
            const uint4 w0v = ld_na_128b_u4(w0_row + c);
            const uint4 w1v = has_row1 ? ld_na_128b_u4(w1_row + c) : make_uint4(0, 0, 0, 0);
            const float sc =
                load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(blk_c >> 7));
            process_16(w0v, w1v, sc, c);
        }
    }

    #pragma unroll
    for (int m_i = 0; m_i < kMTile; ++m_i) {
        acc0[m_i] = q4::engine::warp_reduce_sum_f32(acc0[m_i]);
        if (has_row1) {
            acc1[m_i] = q4::engine::warp_reduce_sum_f32(acc1[m_i]);
        }
    }

    if constexpr (kWarpsK == 1) {
        q4::engine::pdl_trigger_launch();
        if (lane == 0 && has_row0) {
            const size_t n_sz = static_cast<size_t>(n);
            #pragma unroll
            for (int m_i = 0; m_i < kMTile; ++m_i) {
                const size_t out_off =
                    static_cast<size_t>(m_i) * n_sz + static_cast<size_t>(row0);
                if (has_row1 && ((reinterpret_cast<uintptr_t>(y + out_off) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(y + out_off) =
                        __floats2bfloat162_rn(acc0[m_i], acc1[m_i]);
                } else {
                    y[out_off] = __float2bfloat16_rn(acc0[m_i]);
                    if (has_row1) {
                        y[out_off + 1] = __float2bfloat16_rn(acc1[m_i]);
                    }
                }
            }
        }
    } else {
        if (lane == 0 && has_row0) {
            #pragma unroll
            for (int m_i = 0; m_i < kMTile; ++m_i) {
                s_red[wn][wk][m_i][0] = acc0[m_i];
                s_red[wn][wk][m_i][1] = acc1[m_i];
            }
        }
        q4::engine::pdl_trigger_launch();
        __syncthreads();
        if (wk == 0 && lane == 0 && has_row0) {
            const size_t n_sz = static_cast<size_t>(n);
            #pragma unroll
            for (int m_i = 0; m_i < kMTile; ++m_i) {
                float sum0 = s_red[wn][0][m_i][0];
                float sum1 = s_red[wn][0][m_i][1];
                #pragma unroll
                for (int kw = 1; kw < kWarpsK; ++kw) {
                    sum0 += s_red[wn][kw][m_i][0];
                    sum1 += s_red[wn][kw][m_i][1];
                }
                const size_t out_off =
                    static_cast<size_t>(m_i) * n_sz + static_cast<size_t>(row0);
                if (has_row1 && ((reinterpret_cast<uintptr_t>(y + out_off) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(y + out_off) =
                        __floats2bfloat162_rn(sum0, sum1);
                } else {
                    y[out_off] = __float2bfloat16_rn(sum0);
                    if (has_row1) {
                        y[out_off + 1] = __float2bfloat16_rn(sum1);
                    }
                }
            }
        }
    }
}

// General online-dequantize fallback kernel for arbitrary k (including odd k or unaligned ptrs).
// Uses 2D grid (n_blocks, m_blocks) to avoid integer division and hoists block-128 scale.
__global__ __launch_bounds__(128, 4) void hy41_fp8_gemv_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k,
    int scale_cols) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (row >= n) {
        return;
    }

    const int m_base = static_cast<int>(blockIdx.y) * 4;
    const int m_count = (m - m_base < 4) ? (m - m_base) : 4;
    const size_t k_sz = static_cast<size_t>(k);

    const __nv_bfloat16* x0 = x + static_cast<size_t>(m_base) * k_sz;
    const __nv_bfloat16* x1 = (m_count >= 2) ? (x0 + k_sz) : x0;
    const __nv_bfloat16* x2 = (m_count >= 3) ? (x0 + 2 * k_sz) : x0;
    const __nv_bfloat16* x3 = (m_count >= 4) ? (x0 + 3 * k_sz) : x0;

    const size_t scale_row_off =
        static_cast<size_t>(row >> 7) * static_cast<size_t>(scale_cols);
    const uint8_t* w_row = w_fp8 + static_cast<size_t>(row) * k_sz;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int blk_c = 0; blk_c < k; blk_c += 128) {
        const float scale =
            load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(blk_c >> 7));
        const int blk_len = (k - blk_c < 128) ? (k - blk_c) : 128;
        float b0 = 0.0f;
        float b1 = 0.0f;
        float b2 = 0.0f;
        float b3 = 0.0f;

        for (int off = lane * 2; off < blk_len; off += 64) {
            const int c = blk_c + off;
            if (off + 1 < blk_len) {
                const uint16_t raw2 =
                    static_cast<uint16_t>(__ldg(w_row + c)) |
                    static_cast<uint16_t>(static_cast<uint16_t>(__ldg(w_row + c + 1)) << 8);
                const float2 wf = cvt_e4m3x2_to_f32x2(raw2);
                b0 = fmaf(__bfloat162float(x0[c]), wf.x, b0);
                b0 = fmaf(__bfloat162float(x0[c + 1]), wf.y, b0);
                if (m_count >= 2) {
                    b1 = fmaf(__bfloat162float(x1[c]), wf.x, b1);
                    b1 = fmaf(__bfloat162float(x1[c + 1]), wf.y, b1);
                }
                if (m_count >= 3) {
                    b2 = fmaf(__bfloat162float(x2[c]), wf.x, b2);
                    b2 = fmaf(__bfloat162float(x2[c + 1]), wf.y, b2);
                }
                if (m_count >= 4) {
                    b3 = fmaf(__bfloat162float(x3[c]), wf.x, b3);
                    b3 = fmaf(__bfloat162float(x3[c + 1]), wf.y, b3);
                }
            } else {
                const float w0 = q4::engine::cvt_e4m3_to_f32_dev(__ldg(w_row + c));
                b0 = fmaf(__bfloat162float(x0[c]), w0, b0);
                if (m_count >= 2) b1 = fmaf(__bfloat162float(x1[c]), w0, b1);
                if (m_count >= 3) b2 = fmaf(__bfloat162float(x2[c]), w0, b2);
                if (m_count >= 4) b3 = fmaf(__bfloat162float(x3[c]), w0, b3);
            }
        }
        acc0 = fmaf(b0, scale, acc0);
        if (m_count >= 2) acc1 = fmaf(b1, scale, acc1);
        if (m_count >= 3) acc2 = fmaf(b2, scale, acc2);
        if (m_count >= 4) acc3 = fmaf(b3, scale, acc3);
    }

    acc0 = q4::engine::warp_reduce_sum_f32(acc0);
    if (m_count >= 2) acc1 = q4::engine::warp_reduce_sum_f32(acc1);
    if (m_count >= 3) acc2 = q4::engine::warp_reduce_sum_f32(acc2);
    if (m_count >= 4) acc3 = q4::engine::warp_reduce_sum_f32(acc3);

    if (lane == 0) {
        const size_t n_sz = static_cast<size_t>(n);
        const size_t base_out =
            static_cast<size_t>(m_base) * n_sz + static_cast<size_t>(row);
        y[base_out] = __float2bfloat16_rn(acc0);
        if (m_count >= 2) y[base_out + n_sz] = __float2bfloat16_rn(acc1);
        if (m_count >= 3) y[base_out + 2 * n_sz] = __float2bfloat16_rn(acc2);
        if (m_count >= 4) y[base_out + 3 * n_sz] = __float2bfloat16_rn(acc3);
    }
}

// ============================================================================
// 3. M = 5..32 Single-Pass SM120 HMMA Tensor Core GEMM (mma.sync.m16n8k16)
//    - 256-bit streaming FP8 loads (4 lanes x 32B = 128B = 1 exact scale block)
//    - Exact unscaled FP8->BF16 in registers + hoisted block-128 scale in FP32
//    - Single pass over weights for M <= 8, M = 9..16, and M = 17..32
//    - Cooperative kWarpsK Split-K with zero external workspace + overlapped launch
// ============================================================================

template <int kMTiles, int kWarpsN, int kWarpsK, int kMinBlocks, bool kM8Only>
__global__ __launch_bounds__(kWarpsN * kWarpsK * 32, kMinBlocks)
void hy41_fp8_gemm_smallm_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k,
    int scale_cols) {
    static_assert(kMTiles == 1 || kMTiles == 2);
    static_assert(!kM8Only || kMTiles == 1);
    constexpr int kRows = kM8Only ? 8 : (kMTiles * 16);
    alignas(16) __shared__ float
        s_red[kWarpsK > 1 ? kWarpsN : 1][kWarpsK > 1 ? kWarpsK : 1]
             [kWarpsK > 1 ? kRows : 1][kWarpsK > 1 ? 8 : 1];

    const int cta_n_base = static_cast<int>(blockIdx.x) * (kWarpsN * 8);
    if (cta_n_base >= n) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3
    const int wn = (kWarpsN > 1) ? (warp_id / kWarpsK) : 0;
    const int wk = (kWarpsN > 1) ? (warp_id % kWarpsK) : warp_id;

    const int n_base = cta_n_base + wn * 8;
    const bool warp_active = (n_base < n);
    const int r = n_base + g;
    const size_t k_sz = static_cast<size_t>(k);
    const uint8_t* w_row =
        w_fp8 + static_cast<size_t>(r < n ? r : (n - 1)) * k_sz;
    // n_base is a multiple of 8, so all 8 rows n_base..n_base+7 share one 128-row scale block.
    const size_t scale_row_off =
        static_cast<size_t>(n_base >> 7) * static_cast<size_t>(scale_cols);
    const int k_blocks = k >> 7;

    // Prefetch first immutable 32B FP8 weight chunk and scale before waiting on upstream kernel.
    uint4 wa{0, 0, 0, 0}, wb{0, 0, 0, 0};
    float scale = 0.0f;
    const bool has_first = warp_active && (wk < k_blocks);
    if (has_first) {
        const size_t off0 = static_cast<size_t>((wk << 7) + (t << 5));
        ld_na_ef_128b_v8(w_row + off0, wa, wb);
        scale = load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(wk));
    }

    q4::engine::pdl_wait_primary();

    const bool valid_m0 = warp_active && (g < m);
    const __nv_bfloat16* x0_row = valid_m0 ? (x + static_cast<size_t>(g) * k_sz) : x;
    const bool valid_m1 = (!kM8Only) && warp_active && (g + 8 < m);
    const __nv_bfloat16* x1_row = valid_m1 ? (x + static_cast<size_t>(g + 8) * k_sz) : x;
    const bool valid_m2 = (kMTiles == 2) && warp_active && (g + 16 < m);
    const __nv_bfloat16* x2_row = valid_m2 ? (x + static_cast<size_t>(g + 16) * k_sz) : x;
    const bool valid_m3 = (kMTiles == 2) && warp_active && (g + 24 < m);
    const __nv_bfloat16* x3_row = valid_m3 ? (x + static_cast<size_t>(g + 24) * k_sz) : x;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

    auto consume_block = [&](uint4 cur_wa, uint4 cur_wb, float cur_scale, int bk_idx) {
        const size_t x_off0 = static_cast<size_t>((bk_idx << 7) + (t << 5));
        const size_t x_off1 = x_off0 + 16u;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if constexpr (kM8Only) {
            uint4 xa0{0, 0, 0, 0}, xb0{0, 0, 0, 0};
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off0, xa0, xb0);
            mma4_fp8_m8_f32(b0, b1, b2, b3, xa0, xb0, cur_wa);
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off1, xa0, xb0);
            mma4_fp8_m8_f32(b0, b1, b2, b3, xa0, xb0, cur_wb);
            c0 = fmaf(b0, cur_scale, c0);
            c1 = fmaf(b1, cur_scale, c1);
        } else if constexpr (kMTiles == 1) {
            uint4 xa0{0, 0, 0, 0}, xb0{0, 0, 0, 0};
            uint4 xa1{0, 0, 0, 0}, xb1{0, 0, 0, 0};
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off0, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off0, xa1, xb1);
            mma4_fp8_m16_f32(b0, b1, b2, b3, xa0, xb0, xa1, xb1, cur_wa);
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off1, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off1, xa1, xb1);
            mma4_fp8_m16_f32(b0, b1, b2, b3, xa0, xb0, xa1, xb1, cur_wb);
            c0 = fmaf(b0, cur_scale, c0);
            c1 = fmaf(b1, cur_scale, c1);
            c2 = fmaf(b2, cur_scale, c2);
            c3 = fmaf(b3, cur_scale, c3);
        } else {
            float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
            uint4 xa0{0, 0, 0, 0}, xb0{0, 0, 0, 0};
            uint4 xa1{0, 0, 0, 0}, xb1{0, 0, 0, 0};
            uint4 xa2{0, 0, 0, 0}, xb2{0, 0, 0, 0};
            uint4 xa3{0, 0, 0, 0}, xb3{0, 0, 0, 0};
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off0, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off0, xa1, xb1);
            if (valid_m2) q4::engine::ld_el_v8(x2_row + x_off0, xa2, xb2);
            if (valid_m3) q4::engine::ld_el_v8(x3_row + x_off0, xa3, xb3);
            mma4_fp8_m32_f32(b0, b1, b2, b3, b4, b5, b6, b7,
                             xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3, cur_wa);
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off1, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off1, xa1, xb1);
            if (valid_m2) q4::engine::ld_el_v8(x2_row + x_off1, xa2, xb2);
            if (valid_m3) q4::engine::ld_el_v8(x3_row + x_off1, xa3, xb3);
            mma4_fp8_m32_f32(b0, b1, b2, b3, b4, b5, b6, b7,
                             xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3, cur_wb);
            c0 = fmaf(b0, cur_scale, c0);
            c1 = fmaf(b1, cur_scale, c1);
            c2 = fmaf(b2, cur_scale, c2);
            c3 = fmaf(b3, cur_scale, c3);
            c4 = fmaf(b4, cur_scale, c4);
            c5 = fmaf(b5, cur_scale, c5);
            c6 = fmaf(b6, cur_scale, c6);
            c7 = fmaf(b7, cur_scale, c7);
        }
    };

    if (has_first) {
        if constexpr (kMTiles == 1) {
            // Double-buffered weight prefetch hides GDDR7 latency across the 8 HMMAs.
            int bk = wk;
            #pragma unroll 1
            for (; bk + kWarpsK < k_blocks; bk += kWarpsK) {
                uint4 nwa, nwb;
                const int next_bk = bk + kWarpsK;
                ld_na_ef_128b_v8(
                    w_row + static_cast<size_t>((next_bk << 7) + (t << 5)), nwa, nwb);
                const float nscale =
                    load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(next_bk));
                consume_block(wa, wb, scale, bk);
                wa = nwa;
                wb = nwb;
                scale = nscale;
            }
            consume_block(wa, wb, scale, bk);
        } else {
            consume_block(wa, wb, scale, wk);
            #pragma unroll 1
            for (int bk = wk + kWarpsK; bk < k_blocks; bk += kWarpsK) {
                ld_na_ef_128b_v8(w_row + static_cast<size_t>((bk << 7) + (t << 5)), wa, wb);
                scale = load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(bk));
                consume_block(wa, wb, scale, bk);
            }
        }
    }

    if constexpr (kWarpsK == 1) {
        q4::engine::pdl_trigger_launch();
        if (!warp_active) {
            return;
        }
        const int col = n_base + 2 * t;
        store_bf16_pair(y, m, n, g, col, c0, c1);
        if constexpr (!kM8Only) {
            store_bf16_pair(y, m, n, g + 8, col, c2, c3);
        }
        if constexpr (kMTiles == 2) {
            store_bf16_pair(y, m, n, g + 16, col, c4, c5);
            store_bf16_pair(y, m, n, g + 24, col, c6, c7);
        }
    } else {
        if (warp_active) {
            s_red[wn][wk][g][2 * t] = c0;
            s_red[wn][wk][g][2 * t + 1] = c1;
            if constexpr (!kM8Only) {
                s_red[wn][wk][g + 8][2 * t] = c2;
                s_red[wn][wk][g + 8][2 * t + 1] = c3;
            }
            if constexpr (kMTiles == 2) {
                s_red[wn][wk][g + 16][2 * t] = c4;
                s_red[wn][wk][g + 16][2 * t + 1] = c5;
                s_red[wn][wk][g + 24][2 * t] = c6;
                s_red[wn][wk][g + 24][2 * t + 1] = c7;
            }
        }
        q4::engine::pdl_trigger_launch();
        __syncthreads();
        if (warp_active) {
            const int group_tid = wk * 32 + lane;
            constexpr int group_threads = kWarpsK * 32;
            constexpr int total_pairs = (kRows * 8) / 2; // 32 (M<=8), 64 (M<=16), 128 (M<=32)
            for (int pidx = group_tid; pidx < total_pairs; pidx += group_threads) {
                const int rm = pidx >> 2;
                const int rn = (pidx & 3) << 1;
                if (rm < m && n_base + rn < n) {
                    float2 sum = *reinterpret_cast<const float2*>(&s_red[wn][0][rm][rn]);
                    #pragma unroll
                    for (int kw = 1; kw < kWarpsK; ++kw) {
                        const float2 v = *reinterpret_cast<const float2*>(&s_red[wn][kw][rm][rn]);
                        sum.x += v.x;
                        sum.y += v.y;
                    }
                    store_bf16_pair(y, m, n, rm, n_base + rn, sum.x, sum.y);
                }
            }
        }
    }
}

// ============================================================================
// 4A. M = 33..64 High-Occupancy Register-B + Split-K SM120 HMMA GEMM
//     - Tile: BM = 48 or 64, BN = 32, BK = 128 (4 warps = 128 threads, 3-4 CTAs/SM)
//     - Zero shared memory for W: 256-bit streaming FP8 loads (ld.v8) -> register BF16
//     - 2-stage cp.async X into bank-conflict-free XOR-swizzled SMEM (24-32 KiB)
//     - Exact bit-level fast FP8->BF16 scaled dequant reused across 3-4 M-tiles
//     - Wave-aware contiguous Split-K with strict FP32 reduction + overlapped launch
// ============================================================================

template <int kBM, int kThreads>
__device__ __forceinline__ void stage_x_128_cpasync(
    const __nv_bfloat16* __restrict__ x,
    int m,
    int k,
    uint4* __restrict__ buf,
    int k_off) {
    constexpr int kVecs = 16; // 128 BF16 = 16 uint4
    const size_t k_sz = static_cast<size_t>(k);
    #pragma unroll
    for (int i = 0; i < kBM * kVecs; i += kThreads) {
        const int idx = i + static_cast<int>(threadIdx.x);
        const int row = idx >> 4;
        const int vec = idx & 15;
        const size_t src_off =
            static_cast<size_t>(row < m ? row : 0) * k_sz +
            static_cast<size_t>(k_off + (vec << 3));
        cp_async16_z(buf + index_swz128(row, vec), x + src_off, row < m);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kBM, bool kSplitK>
__global__ __launch_bounds__(128, (kBM == 48) ? 4 : 3)
void hy41_fp8_gemm_medm_regb_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ partials,
    int m,
    int n,
    int k,
    int scale_cols,
    int base_kb,
    int rem_kb) {
    static_assert(kBM == 48 || kBM == 64);
    constexpr int kMTiles = kBM / 16; // 3 or 4
    constexpr int kBN = 32;
    constexpr int kThreads = 128;

    __shared__ uint4 ax[2][kBM * 16];

    const int n0 = static_cast<int>(blockIdx.x) * kBN;
    if (n0 >= n) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int kb_begin =
        kSplitK ? (static_cast<int>(blockIdx.z) * base_kb +
                   (static_cast<int>(blockIdx.z) < rem_kb ? static_cast<int>(blockIdx.z) : rem_kb))
                : 0;
    const int kb_count =
        kSplitK ? (base_kb + (static_cast<int>(blockIdx.z) < rem_kb ? 1 : 0))
                : (k >> 7);
    const int kb_end = kb_begin + kb_count;
    if (kb_begin >= kb_end) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2; // 0..7
    const int t = lane & 3;  // 0..3

    const int n_base = n0 + warp * 8;
    const bool warp_active = (n_base < n);
    const int gn = n_base + g;
    const size_t k_sz = static_cast<size_t>(k);
    const uint8_t* w_row =
        w_fp8 + static_cast<size_t>(gn < n ? gn : (n - 1)) * k_sz + static_cast<size_t>(t << 5);
    // n_base is a multiple of 8, so all 8 rows n_base..n_base+7 share one 128-row scale block.
    const size_t scale_row_off =
        static_cast<size_t>(n_base >> 7) * static_cast<size_t>(scale_cols);

    // Prefetch first immutable 32B FP8 weight chunk and block scale before waiting on upstream kernel.
    uint4 wa{0, 0, 0, 0};
    uint4 wb{0, 0, 0, 0};
    float scale = 0.0f;
    if (warp_active) {
        ld_na_ef_128b_v8(w_row + (static_cast<size_t>(kb_begin) << 7), wa, wb);
        scale = load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(kb_begin));
    }

    q4::engine::pdl_wait_primary();

    stage_x_128_cpasync<kBM, kThreads>(x, m, k, ax[0], kb_begin << 7);

    float c[kMTiles][4];
    #pragma unroll
    for (int r_i = 0; r_i < kMTiles; ++r_i) {
        c[r_i][0] = 0.0f;
        c[r_i][1] = 0.0f;
        c[r_i][2] = 0.0f;
        c[r_i][3] = 0.0f;
    }

    #pragma unroll 1
    for (int kb = kb_begin, b = 0; kb < kb_end; ++kb, b ^= 1) {
        const int next_kb = kb + 1;
        if (next_kb < kb_end) {
            stage_x_128_cpasync<kBM, kThreads>(x, m, k, ax[b ^ 1], next_kb << 7);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const uint32_t w_words[8] = {
            wa.x, wa.y, wa.z, wa.w,
            wb.x, wb.y, wb.z, wb.w
        };
        const uint32_t cur_s112 = make_scale112_bf2(scale);

        if (next_kb < kb_end && warp_active) {
            ld_na_ef_128b_v8(w_row + (static_cast<size_t>(next_kb) << 7), wa, wb);
            scale = load_bf16_ro_f32(w_scale + scale_row_off + static_cast<size_t>(next_kb));
        }

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t v0, v1, v2, v3;
                cvt_e4m3x4_to_bf16x4_scaled_fast(w_words[2 * u], cur_s112, v0, v1);
                cvt_e4m3x4_to_bf16x4_scaled_fast(w_words[2 * u + 1], cur_s112, v2, v3);
                const int vec = (t << 2) + u;
                #pragma unroll
                for (int r_i = 0; r_i < kMTiles; ++r_i) {
                    const uint4 a = ax[b][index_swz128(r_i * 16 + g, vec)];
                    const uint4 d = ax[b][index_swz128(r_i * 16 + g + 8, vec)];
                    q4::engine::mma_m16n8k16_bf16_f32(
                        c[r_i][0], c[r_i][1], c[r_i][2], c[r_i][3],
                        a.x, d.x, a.y, d.y, v0, v1);
                    q4::engine::mma_m16n8k16_bf16_f32(
                        c[r_i][0], c[r_i][1], c[r_i][2], c[r_i][3],
                        a.z, d.z, a.w, d.w, v2, v3);
                }
            }
        }
        __syncthreads();
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    q4::engine::pdl_trigger_launch();

    if (!warp_active) {
        return;
    }

    const int cn = n_base + t * 2;
    if constexpr (kSplitK) {
        float* dst_base = (partials != nullptr) ? partials : g_fp8_splitk_partials;
        float* dst_split =
            dst_base + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(m) * static_cast<size_t>(n);
        #pragma unroll
        for (int r_i = 0; r_i < kMTiles; ++r_i) {
            const int rm = r_i * 16 + g;
            store_f32_pair(dst_split, m, n, rm, cn, c[r_i][0], c[r_i][1]);
            store_f32_pair(dst_split, m, n, rm + 8, cn, c[r_i][2], c[r_i][3]);
        }
    } else {
        #pragma unroll
        for (int r_i = 0; r_i < kMTiles; ++r_i) {
            const int rm = r_i * 16 + g;
            store_bf16_pair(y, m, n, rm, cn, c[r_i][0], c[r_i][1]);
            store_bf16_pair(y, m, n, rm + 8, cn, c[r_i][2], c[r_i][3]);
        }
    }
}

// Strict FP32 Split-K reduction kernel (Stage 2) with overlapped launch support.
__global__ __launch_bounds__(256, 4)
void hy41_fp8_splitk_reduce_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ y,
    uint32_t total,
    int splits) {
    q4::engine::pdl_wait_primary();

    const float* src = (partials != nullptr) ? partials : g_fp8_splitk_partials;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const size_t total_sz = static_cast<size_t>(total);

    const bool vec4_ok = ((total & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & 7u) == 0u);
    if (vec4_ok) {
        const uint32_t total_v4 = total >> 2;
        #pragma unroll 1
        for (uint32_t idx = tid; idx < total_v4; idx += stride) {
            const size_t elem = static_cast<size_t>(idx) << 2;
            float4 sum = *reinterpret_cast<const float4*>(src + elem);
            #pragma unroll 1
            for (int s = 1; s < splits; ++s) {
                const float4 v =
                    *reinterpret_cast<const float4*>(src + static_cast<size_t>(s) * total_sz + elem);
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
            auto* out2 = reinterpret_cast<__nv_bfloat162*>(y + elem);
            out2[0] = __floats2bfloat162_rn(sum.x, sum.y);
            out2[1] = __floats2bfloat162_rn(sum.z, sum.w);
        }
    } else {
        #pragma unroll 1
        for (uint32_t elem = tid; elem < total; elem += stride) {
            float sum = src[elem];
            #pragma unroll 1
            for (int s = 1; s < splits; ++s) {
                sum += src[static_cast<size_t>(s) * total_sz + static_cast<size_t>(elem)];
            }
            y[elem] = __float2bfloat16_rn(sum);
        }
    }

    q4::engine::pdl_trigger_launch();
}

// ============================================================================
// 4B. M > 64 High-TFLOPS Prefill SM120 HMMA GEMM (BK=64, Raw-FP8 SMEM + Direct Reg-B)
//     - Eliminates the BF16 shared-memory weight round-trip: raw FP8 weights flow directly
//       from global memory into compact shared memory via hardware cp.async (half the SMEM
//       bytes and zero STS.128), then dequantize straight into MMA B-registers via
//       cvt_e4m3x4_to_bf16x4_scaled_fast right before HMMA.16816.F32.BF16.
//     - Warp tile WM=64, WN=64 (4M x 8N = 32 output tiles, 128 FP32 accumulators) reuses
//       each dequantized B-fragment across 4 M-tiles and each A-fragment across 8 N-tiles.
//     - BK=64 cuts __syncthreads() frequency by 2x, gives 128-byte full cache-line X loads
//       and 64-byte coalesced W loads, and uses zero-bank-conflict LDS.128 with K-permutation
//       alignment (zero warp shuffles, zero LDSM on B).
//     - Two specialized tile shapes sharing the same warp engine:
//       * 128x256x64 (256 threads, 3-stage 96 KiB dynamic SMEM, 1 CTA/SM): 1:1 X/W byte
//         balance (AI = 128 FLOP/B, 33% less L2/DRAM traffic) for large prefill shapes.
//       * 128x128x64 (128 threads, 2-stage 48 KiB static SMEM, 2 CTAs/SM): high CTA count
//         for smaller prefill grids (e.g. M=96..128) and low-workspace shapes.
//     - Deterministic 2-pass scheduling (zero atomics, zero spin-waits):
//       * Hybrid Data-Parallel + Stream-K for num_tiles > P (full waves write BF16 directly
//         to Y with zero partials; only the tail wave splits across P CTAs).
//       * Lockstep Phase-Aligned Stream-K for num_tiles < P (first num_tiles CTAs run K=0
//         heads in lockstep for L2 coherence; remaining CTAs split tails + parallel fixup).
// ============================================================================

template <int kBM, int kThreads>
__device__ __forceinline__ void stage_x_32_cpasync(
    const __nv_bfloat16* __restrict__ x,
    int m,
    int k,
    uint4* __restrict__ buf,
    int m0,
    int k_off) {
    constexpr int kVecs = 4; // 32 BF16 = 4 uint4
    const size_t k_sz = static_cast<size_t>(k);
    #pragma unroll
    for (int i = 0; i < kBM * kVecs; i += kThreads) {
        const int idx = i + static_cast<int>(threadIdx.x);
        const int row = idx >> 2;
        const int vec = idx & 3;
        const int gm = m0 + row;
        const size_t src_off =
            static_cast<size_t>(gm < m ? gm : 0) * k_sz +
            static_cast<size_t>(k_off + (vec << 3));
        cp_async16_z(buf + index_swz32(row, vec), x + src_off, gm < m);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Asynchronous 16-byte copy of raw FP8 W[n0..n0+kBN, ko..ko+64) into XOR-swizzled shared memory
// (4 uint4 per row = 64 bytes/row, zero bank conflicts for both cp.async and ldmatrix.m8n8.x4).
template <int kBN, int kThreads>
__device__ __forceinline__ void stage_w_fp8_64_cpasync(
    const uint8_t* __restrict__ w_fp8,
    int n,
    int k,
    uint4* __restrict__ dst_buf,
    int n0,
    int ko) {
    constexpr int kRowsPerStep = kThreads >> 2; // 4 threads/row: 32 (128 thr) or 64 (256 thr)
    constexpr int kSteps = kBN / kRowsPerStep;  // 4 steps for both 128x128/128 and 128x256/256
    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = tid >> 2;
    const int vec = tid & 3;
    const int swz_vec = vec ^ ((row0 >> 1) & 3); // kRowsPerStep is a multiple of 8
    const size_t k_sz = static_cast<size_t>(k);
    const size_t col_off = static_cast<size_t>(ko + (vec << 4));
    #pragma unroll
    for (int s = 0; s < kSteps; ++s) {
        const int row = row0 + s * kRowsPerStep;
        const int gn = n0 + row;
        const bool valid = (gn < n);
        const size_t src_off = static_cast<size_t>(valid ? gn : 0) * k_sz + col_off;
        cp_async16_z(dst_buf + (row << 2) + swz_vec, w_fp8 + src_off, valid);
    }
}

// Asynchronous 16-byte copy of BF16 X[m0..m0+128, ko..ko+64) into XOR-swizzled shared memory
// (8 uint4 per row = 128 bytes/row = 1 full cache line per row, zero bank conflicts).
template <int kThreads>
__device__ __forceinline__ void stage_x_bf16_64_cpasync(
    const __nv_bfloat16* __restrict__ x,
    int m,
    int k,
    uint4* __restrict__ dst_buf,
    int m0,
    int ko) {
    constexpr int kRowsPerStep = kThreads >> 3; // 8 threads/row: 16 (128 thr) or 32 (256 thr)
    constexpr int kSteps = 128 / kRowsPerStep;  // 8 (128 thr) or 4 (256 thr)
    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = tid >> 3;
    const int vec = tid & 7;
    const int swz_vec = vec ^ (row0 & 7); // kRowsPerStep is a multiple of 8
    const size_t k_sz = static_cast<size_t>(k);
    const size_t col_off = static_cast<size_t>(ko + (vec << 3));
    #pragma unroll
    for (int s = 0; s < kSteps; ++s) {
        const int row = row0 + s * kRowsPerStep;
        const int gm = m0 + row;
        const bool valid = (gm < m);
        const size_t src_off = static_cast<size_t>(valid ? gm : 0) * k_sz + col_off;
        cp_async16_z(dst_buf + (row << 3) + swz_vec, x + src_off, valid);
    }
}

// Shared high-throughput BK=64 warp compute loop (WM=64, WN=64, 128 HMMAs/warp/iter).
// Uses ldmatrix.m8n8.x4 for both A (zero MOV overhead, hardware 4-aligned tuples) and raw-FP8 B
// (matched to A's K-layout via 2 SHFL + 1 PRMT per N-tile), then dequantizes directly into
// MMA B-registers with 1-ahead pipelining across N-tiles and A-fragment prefetch across K-steps.
// Assumes caller has already staged bw_fp8[0] for ko_start and completed pdl_wait_primary().
template <int kBN, int kStages, int kThreads>
__device__ __forceinline__ void fp8_prefill_bk64_k_loop(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale_row,
    uint4* __restrict__ ax_base,
    uint4* __restrict__ bw_base,
    int m,
    int n,
    int k,
    int m0,
    int n0,
    int ko_start,
    int ko_end,
    int wm,
    int wn,
    int lane,
    float scale0,
    float (&c)[4][8][4]) {
    static_assert(kBN == 128 || kBN == 256);
    static_assert(kStages == 2 || kStages == 3);
    constexpr int kAStrideU4 = 128 * 8; // 1024 uint4 = 16 KiB per stage
    constexpr int kBStrideU4 = kBN * 4; // 512 (8 KiB) or 1024 (16 KiB) uint4 per stage
    constexpr uint32_t kAStrideBytes = static_cast<uint32_t>(kAStrideU4 * 16);
    constexpr uint32_t kBStrideBytes = static_cast<uint32_t>(kBStrideU4 * 16);

    const int tid = static_cast<int>(threadIdx.x);
    constexpr int kXRowsPerStep = kThreads >> 3; // 16 (128 thr) or 32 (256 thr)
    constexpr int kXSteps = 128 / kXRowsPerStep; // 8 or 4
    constexpr int kWRowsPerStep = kThreads >> 2; // 32 (128 thr) or 64 (256 thr)
    constexpr int kWSteps = kBN / kWRowsPerStep; // 4
    const int x_row0 = tid >> 3;
    const int x_vec = tid & 7;
    const int x_swz_vec = x_vec ^ (x_row0 & 7);
    const int w_row0 = tid >> 2;
    const int w_vec = tid & 3;
    const int w_swz_vec = w_vec ^ ((w_row0 >> 1) & 3);
    const size_t k_sz = static_cast<size_t>(k);

    const uint32_t cp_ax_base = static_cast<uint32_t>(
        __cvta_generic_to_shared(ax_base + (x_row0 << 3) + x_swz_vec));
    const uint32_t cp_bw_base = static_cast<uint32_t>(
        __cvta_generic_to_shared(bw_base + (w_row0 << 2) + w_swz_vec));

    // Pack valid row masks into 1 register each to keep register pressure low.
    uint32_t valid_x_mask = 0u;
    #pragma unroll
    for (int s = 0; s < kXSteps; ++s) {
        if (m0 + x_row0 + s * kXRowsPerStep < m) {
            valid_x_mask |= (1u << s);
        }
    }
    uint32_t valid_w_mask = 0u;
    #pragma unroll
    for (int s = 0; s < kWSteps; ++s) {
        if (n0 + w_row0 + s * kWRowsPerStep < n) {
            valid_w_mask |= (1u << s);
        }
    }

    const size_t x_row_base_off =
        static_cast<size_t>(m0 + x_row0) * k_sz + static_cast<size_t>(x_vec << 3);
    const size_t x_step_elems = static_cast<size_t>(kXRowsPerStep) * k_sz;
    const size_t w_row_base_off =
        static_cast<size_t>(n0 + w_row0) * k_sz + static_cast<size_t>(w_vec << 4);
    const size_t w_step_elems = static_cast<size_t>(kWRowsPerStep) * k_sz;

    auto stage_x_fast = [&](uint32_t dst_stage_off, int ko_col) {
        const __nv_bfloat16* row_ptr = x + x_row_base_off + static_cast<size_t>(ko_col);
        const __nv_bfloat16* fallback_ptr = x + static_cast<size_t>(ko_col + (x_vec << 3));
        #pragma unroll
        for (int s = 0; s < kXSteps; ++s) {
            const bool valid = ((valid_x_mask >> s) & 1u) != 0u;
            const __nv_bfloat16* src =
                valid ? (row_ptr + static_cast<size_t>(s) * x_step_elems) : fallback_ptr;
            const uint32_t dst =
                cp_ax_base + dst_stage_off + static_cast<uint32_t>(s * kXRowsPerStep * 128);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
    };

    auto stage_w_fast = [&](uint32_t dst_stage_off, int ko_col) {
        const uint8_t* row_ptr = w_fp8 + w_row_base_off + static_cast<size_t>(ko_col);
        const uint8_t* fallback_ptr = w_fp8 + static_cast<size_t>(ko_col + (w_vec << 4));
        #pragma unroll
        for (int s = 0; s < kWSteps; ++s) {
            const bool valid = ((valid_w_mask >> s) & 1u) != 0u;
            const uint8_t* src =
                valid ? (row_ptr + static_cast<size_t>(s) * w_step_elems) : fallback_ptr;
            const uint32_t dst =
                cp_bw_base + dst_stage_off + static_cast<uint32_t>(s * kWRowsPerStep * 64);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
    };

    // Finish stage 0 (X arrives after PDL wait; W stage 0 was pre-staged before PDL wait).
    stage_x_fast(0u, ko_start);
    asm volatile("cp.async.commit_group;" ::: "memory");

    if constexpr (kStages == 3) {
        if (ko_start + 64 < ko_end) {
            stage_x_fast(kAStrideBytes, ko_start + 64);
            stage_w_fast(kBStrideBytes, ko_start + 64);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();

    const int t = lane & 3;
    const int shfl_lo_src = (lane & ~3) | (t >> 1);
    const int shfl_hi_src = (lane & ~3) | (2 + (t >> 1));
    const uint32_t prmt_sel = (t & 1) ? 0x7632u : 0x5410u;

    // Loop-invariant SMEM byte addresses for ldmatrix.m8n8.x4 on A and raw-FP8 B.
    const int a_row0 = wm + (lane & 15);
    const int a_c0 = (lane >> 4);
    const uint32_t a_base0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(ax_base + index_swz64(a_row0, a_c0)));
    const uint32_t a_base1 = a_base0 ^ 32u;
    const uint32_t a_base2 = a_base0 ^ 64u;
    const uint32_t a_base3 = a_base0 ^ 96u;

    const int b_row0 = wn + (lane & 7);
    const int b_c0 = (lane >> 3);
    const uint32_t b_base = static_cast<uint32_t>(
        __cvta_generic_to_shared(bw_base + index_swz32(b_row0, b_c0)));

    auto match_and_dequant = [&](uint32_t w, uint32_t s112, uint32_t& b0, uint32_t& b1) {
        const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w, shfl_lo_src);
        const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w, shfl_hi_src);
        const uint32_t w_matched = __byte_perm(w_lo, w_hi, prmt_sel);
        cvt_e4m3x4_to_bf16x4_scaled_fast(w_matched, s112, b0, b1);
    };

    auto load_a4 = [](uint4 (&a)[4], uint32_t base_addr) {
        q4::engine::ldmatrix_x4_b16(a[0].x, a[0].y, a[0].z, a[0].w, base_addr);
        q4::engine::ldmatrix_x4_b16(a[1].x, a[1].y, a[1].z, a[1].w, base_addr + 2048u);
        q4::engine::ldmatrix_x4_b16(a[2].x, a[2].y, a[2].z, a[2].w, base_addr + 4096u);
        q4::engine::ldmatrix_x4_b16(a[3].x, a[3].y, a[3].z, a[3].w, base_addr + 6144u);
    };

    // Execute 32 HMMAs (8 N-tiles x 4 M-tiles) for one K=16 slice using hardware-aligned
    // ldmatrix A-fragments, 1-ahead B dequantization, and optional next-K-step A prefetch.
    auto run_kstep = [&](const uint4 (&a_cur)[4], uint4 (&a_nxt)[4],
                         uint32_t next_a_addr, bool load_next_a,
                         uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                         uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
                         uint32_t s112) {
        const uint32_t ww[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
        uint32_t b0, b1;
        match_and_dequant(ww[0], s112, b0, b1);

        #pragma unroll
        for (int j_i = 0; j_i < 8; ++j_i) {
            uint32_t nb0 = 0u, nb1 = 0u;
            if (j_i + 1 < 8) {
                match_and_dequant(ww[j_i + 1], s112, nb0, nb1);
            }
            if (load_next_a && j_i >= 4) {
                const int ri = j_i - 4;
                q4::engine::ldmatrix_x4_b16(
                    a_nxt[ri].x, a_nxt[ri].y, a_nxt[ri].z, a_nxt[ri].w,
                    next_a_addr + static_cast<uint32_t>(ri * 2048));
            }
            #pragma unroll
            for (int r_i = 0; r_i < 4; ++r_i) {
                q4::engine::mma_m16n8k16_bf16_f32(
                    c[r_i][j_i][0], c[r_i][j_i][1], c[r_i][j_i][2], c[r_i][j_i][3],
                    a_cur[r_i].x, a_cur[r_i].y, a_cur[r_i].z, a_cur[r_i].w, b0, b1);
            }
            b0 = nb0;
            b1 = nb1;
        }
    };

    float scale_cur = scale0;
    uint32_t a_stage_bytes = 0u;
    uint32_t b_stage_bytes = 0u;
    uint32_t a_write_bytes = (kStages == 3) ? (2u * kAStrideBytes) : kAStrideBytes;
    uint32_t b_write_bytes = (kStages == 3) ? (2u * kBStrideBytes) : kBStrideBytes;

    #pragma unroll 1
    for (int ko = ko_start; ko < ko_end; ko += 64) {
        // Issue async copies for the future stage before starting the 128 HMMAs.
        const int prefetch_ko = ko + ((kStages == 3) ? 128 : 64);
        if (prefetch_ko < ko_end) {
            stage_x_fast(a_write_bytes, prefetch_ko);
            stage_w_fast(b_write_bytes, prefetch_ko);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // Prefetch next K-step's BF16 block scale (L1/constant-cached, 1 scalar load per 128 HMMAs).
        const int next_ko = ko + 64;
        const float scale_next =
            (next_ko < ko_end) ? load_bf16_ro_f32(w_scale_row + static_cast<size_t>(next_ko >> 7))
                               : 0.0f;
        const uint32_t s112 = make_scale112_bf2(scale_cur);
        scale_cur = scale_next;

        const uint32_t b_addr = b_base + b_stage_bytes;
        uint4 a0[4], a1[4];
        load_a4(a0, a_base0 + a_stage_bytes);

        // Load all 8 raw FP8 N-tiles (4 K-steps per tile in 1 ldmatrix.x4 each).
        uint4 w_raw[8];
        #pragma unroll
        for (int j_i = 0; j_i < 8; ++j_i) {
            q4::engine::ldmatrix_x4_b16(
                w_raw[j_i].x, w_raw[j_i].y, w_raw[j_i].z, w_raw[j_i].w,
                b_addr + static_cast<uint32_t>(j_i * 512));
        }

        // 4 K-steps x 32 HMMAs = 128 HMMAs/warp/iter with double-buffered A fragments.
        run_kstep(a0, a1, a_base1 + a_stage_bytes, /*load_next_a=*/true,
                  w_raw[0].x, w_raw[1].x, w_raw[2].x, w_raw[3].x,
                  w_raw[4].x, w_raw[5].x, w_raw[6].x, w_raw[7].x, s112);
        run_kstep(a1, a0, a_base2 + a_stage_bytes, /*load_next_a=*/true,
                  w_raw[0].y, w_raw[1].y, w_raw[2].y, w_raw[3].y,
                  w_raw[4].y, w_raw[5].y, w_raw[6].y, w_raw[7].y, s112);
        run_kstep(a0, a1, a_base3 + a_stage_bytes, /*load_next_a=*/true,
                  w_raw[0].z, w_raw[1].z, w_raw[2].z, w_raw[3].z,
                  w_raw[4].z, w_raw[5].z, w_raw[6].z, w_raw[7].z, s112);
        run_kstep(a1, a0, 0u, /*load_next_a=*/false,
                  w_raw[0].w, w_raw[1].w, w_raw[2].w, w_raw[3].w,
                  w_raw[4].w, w_raw[5].w, w_raw[6].w, w_raw[7].w, s112);

        if constexpr (kStages == 3) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            a_stage_bytes = (a_stage_bytes == 2u * kAStrideBytes) ? 0u : (a_stage_bytes + kAStrideBytes);
            b_stage_bytes = (b_stage_bytes == 2u * kBStrideBytes) ? 0u : (b_stage_bytes + kBStrideBytes);
            a_write_bytes = (a_write_bytes == 2u * kAStrideBytes) ? 0u : (a_write_bytes + kAStrideBytes);
            b_write_bytes = (b_write_bytes == 2u * kBStrideBytes) ? 0u : (b_write_bytes + kBStrideBytes);
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            a_stage_bytes ^= kAStrideBytes;
            b_stage_bytes ^= kBStrideBytes;
            a_write_bytes ^= kAStrideBytes;
            b_write_bytes ^= kBStrideBytes;
        }
        __syncthreads();
    }

    if constexpr (kStages == 3) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
}

// Epilogue helper: store WM=64, WN=64 FP32 accumulators as BF16 to Y[m0..m0+128, n0..n0+kBN].
template <int kBN>
__device__ __forceinline__ void store_prefill_tile_bf16(
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int m0,
    int n0,
    int wm,
    int wn,
    int g,
    int t,
    const float (&c)[4][8][4]) {
    const bool fast_epilogue =
        (m0 + 128 <= m) && (n0 + kBN <= n) && ((n & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u);
    if (fast_epilogue) {
        const size_t n_sz = static_cast<size_t>(n);
        #pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            const size_t rm0 = static_cast<size_t>(m0 + wm + r_i * 16 + g);
            const size_t rm1 = rm0 + 8u;
            #pragma unroll
            for (int j_i = 0; j_i < 8; ++j_i) {
                const size_t cn = static_cast<size_t>(n0 + wn + j_i * 8 + t * 2);
                *reinterpret_cast<__nv_bfloat162*>(y + rm0 * n_sz + cn) =
                    __floats2bfloat162_rn(c[r_i][j_i][0], c[r_i][j_i][1]);
                *reinterpret_cast<__nv_bfloat162*>(y + rm1 * n_sz + cn) =
                    __floats2bfloat162_rn(c[r_i][j_i][2], c[r_i][j_i][3]);
            }
        }
    } else {
        #pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            const int rm = m0 + wm + r_i * 16 + g;
            #pragma unroll
            for (int j_i = 0; j_i < 8; ++j_i) {
                const int cn = n0 + wn + j_i * 8 + t * 2;
                store_bf16_pair(y, m, n, rm, cn, c[r_i][j_i][0], c[r_i][j_i][1]);
                store_bf16_pair(y, m, n, rm + 8, cn, c[r_i][j_i][2], c[r_i][j_i][3]);
            }
        }
    }
}

// Epilogue helper: store WM=64, WN=64 FP32 accumulators to a contiguous 128 x kBN FP32 tile slot.
template <int kBN>
__device__ __forceinline__ void store_prefill_tile_f32(
    float* __restrict__ dst_tile,
    int wm,
    int wn,
    int g,
    int t,
    const float (&c)[4][8][4]) {
    #pragma unroll
    for (int r_i = 0; r_i < 4; ++r_i) {
        const int lr = wm + r_i * 16 + g;
        #pragma unroll
        for (int j_i = 0; j_i < 8; ++j_i) {
            const int lc = wn + j_i * 8 + t * 2;
            *reinterpret_cast<float2*>(dst_tile + lr * kBN + lc) =
                make_float2(c[r_i][j_i][0], c[r_i][j_i][1]);
            *reinterpret_cast<float2*>(dst_tile + (lr + 8) * kBN + lc) =
                make_float2(c[r_i][j_i][2], c[r_i][j_i][3]);
        }
    }
}

// 1-pass high-TFLOPS Prefill BM=128, BN=256, BK=64 kernel (3-stage 96 KiB dynamic SMEM, 1 CTA/SM).
__global__ __launch_bounds__(256, 1)
void hy41_fp8_gemm_prefill_128x256_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k,
    int scale_cols) {
    extern __shared__ uint4 s_dyn[];
    uint4* ax_base = s_dyn;
    uint4* bw_base = s_dyn + 3 * (128 * 8);

    const int m0 = static_cast<int>(blockIdx.x) * 128;
    const int n0 = static_cast<int>(blockIdx.y) * 256;
    if (m0 >= m || n0 >= n || k <= 0) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 2) * 64; // 0 or 64
    const int wn = (warp & 3) * 64;  // 0, 64, 128, or 192

    const int sc_row = (n0 + wn < n) ? ((n0 + wn) >> 7) : ((n - 1) >> 7);
    const __nv_bfloat16* w_scale_row =
        w_scale + static_cast<size_t>(sc_row) * static_cast<size_t>(scale_cols);

    // Pre-stage immutable FP8 weights for stage 0 and load first scale before waiting on upstream.
    stage_w_fp8_64_cpasync<256, 256>(w_fp8, n, k, bw_base, n0, 0);
    const float scale0 = load_bf16_ro_f32(w_scale_row);

    q4::engine::pdl_wait_primary();

    float c[4][8][4];
    #pragma unroll
    for (int r_i = 0; r_i < 4; ++r_i) {
        #pragma unroll
        for (int j_i = 0; j_i < 8; ++j_i) {
            c[r_i][j_i][0] = 0.0f;
            c[r_i][j_i][1] = 0.0f;
            c[r_i][j_i][2] = 0.0f;
            c[r_i][j_i][3] = 0.0f;
        }
    }

    fp8_prefill_bk64_k_loop<256, 3, 256>(
        x, w_fp8, w_scale_row, ax_base, bw_base,
        m, n, k, m0, n0, 0, k, wm, wn, lane, scale0, c);

    q4::engine::pdl_trigger_launch();

    store_prefill_tile_bf16<256>(y, m, n, m0, n0, wm, wn, lane >> 2, lane & 3, c);
}

// 1-pass high-TFLOPS Prefill BM=128, BN=128, BK=64 kernel (2-stage 48 KiB static SMEM, 2 CTAs/SM).
__global__ __launch_bounds__(128, 2)
void hy41_fp8_gemm_prefill_128x128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    int k,
    int scale_cols) {
    alignas(128) __shared__ uint4 ax[2 * (128 * 8)];
    alignas(128) __shared__ uint4 bw[2 * (128 * 4)];

    const int m0 = static_cast<int>(blockIdx.x) * 128;
    const int n0 = static_cast<int>(blockIdx.y) * 128;
    if (m0 >= m || n0 >= n || k <= 0) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 64; // 0 or 64
    const int wn = (warp & 1) * 64;  // 0 or 64

    const __nv_bfloat16* w_scale_row =
        w_scale + static_cast<size_t>(n0 >> 7) * static_cast<size_t>(scale_cols);

    stage_w_fp8_64_cpasync<128, 128>(w_fp8, n, k, bw, n0, 0);
    const float scale0 = load_bf16_ro_f32(w_scale_row);

    q4::engine::pdl_wait_primary();

    float c[4][8][4];
    #pragma unroll
    for (int r_i = 0; r_i < 4; ++r_i) {
        #pragma unroll
        for (int j_i = 0; j_i < 8; ++j_i) {
            c[r_i][j_i][0] = 0.0f;
            c[r_i][j_i][1] = 0.0f;
            c[r_i][j_i][2] = 0.0f;
            c[r_i][j_i][3] = 0.0f;
        }
    }

    fp8_prefill_bk64_k_loop<128, 2, 128>(
        x, w_fp8, w_scale_row, ax, bw,
        m, n, k, m0, n0, 0, k, wm, wn, lane, scale0, c);

    q4::engine::pdl_trigger_launch();

    store_prefill_tile_bf16<128>(y, m, n, m0, n0, wm, wn, lane >> 2, lane & 3, c);
}

// Persistent Hybrid Data-Parallel + Stream-K Stage 1 kernel (used when num_tiles > P).
// Runs dp_tiles full waves with zero partials, then splits the remaining sk_tiles across P CTAs
// at 64-K granularity. Zero atomics, zero spin-waits, deterministic FP32 fixup order.
template <int kBN, int kStages, int kThreads>
__global__ __launch_bounds__(kThreads, (kBN == 256) ? 1 : 2)
void hy41_fp8_gemm_prefill_hybrid_sk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ partials,
    int m,
    int n,
    int k,
    int scale_cols,
    uint32_t k64,
    uint32_t dp_tiles,
    uint32_t num_ctas,
    uint32_t base_u,
    uint32_t rem_u,
    HostFastDivMod div_k64,
    HostFastDivMod div_gridm) {
    extern __shared__ uint4 s_dyn[];
    alignas(128) __shared__ uint4 s_stat[(kBN == 128) ? (2 * (128 * 8 + 128 * 4)) : 1];
    uint4* smem = (kBN == 256) ? s_dyn : s_stat;
    uint4* ax_base = smem;
    uint4* bw_base = smem + kStages * (128 * 8);

    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    const uint32_t u_begin = p * base_u + (p < rem_u ? p : rem_u);
    const uint32_t u_count = base_u + (p < rem_u ? 1u : 0u);
    const uint32_t u_end = u_begin + u_count;
    const bool has_dp = (p < dp_tiles);
    if (!has_dp && u_begin >= u_end) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (kBN == 256 ? (warp >> 2) : (warp >> 1)) * 64;
    const int wn = (kBN == 256 ? (warp & 3) : (warp & 1)) * 64;
    const int g = lane >> 2;
    const int t = lane & 3;

    constexpr size_t kTileElems = size_t{128} * static_cast<size_t>(kBN);
    float* part_base = (partials != nullptr) ? partials : g_fp8_splitk_partials;
    float* my_head_buf = part_base + static_cast<size_t>(p) * kTileElems;
    float* my_tail_buf =
        part_base + (static_cast<size_t>(num_ctas) + static_cast<size_t>(p)) * kTileElems;

    // Pre-stage first tile's weights before waiting on upstream kernel.
    uint32_t first_tile = 0u;
    uint32_t first_k64 = 0u;
    if (has_dp) {
        first_tile = p;
        first_k64 = 0u;
    } else {
        uint32_t sk_rel = 0u;
        div_k64.divmod(u_begin, sk_rel, first_k64);
        first_tile = dp_tiles + sk_rel;
    }
    uint32_t tn0 = 0u, tm0 = 0u;
    div_gridm.divmod(first_tile, tn0, tm0);
    const int first_n0 = static_cast<int>(tn0) * kBN;
    const int first_sc_row =
        (first_n0 + wn < n) ? ((first_n0 + wn) >> 7) : ((n - 1) >> 7);
    const __nv_bfloat16* first_sc_ptr =
        w_scale + static_cast<size_t>(first_sc_row) * static_cast<size_t>(scale_cols);
    stage_w_fp8_64_cpasync<kBN, kThreads>(
        w_fp8, n, k, bw_base, first_n0, static_cast<int>(first_k64 << 6));
    float scale0 = load_bf16_ro_f32(first_sc_ptr + static_cast<size_t>(first_k64 >> 1));

    q4::engine::pdl_wait_primary();

    bool first_iter = true;

    // Run full data-parallel waves without partial tiles or fixup.
    #pragma unroll 1
    for (uint32_t tile = p; tile < dp_tiles; tile += num_ctas) {
        uint32_t cur_tn = 0u, cur_tm = 0u;
        div_gridm.divmod(tile, cur_tn, cur_tm);
        const int m0 = static_cast<int>(cur_tm) * 128;
        const int n0 = static_cast<int>(cur_tn) * kBN;
        const int sc_row = (n0 + wn < n) ? ((n0 + wn) >> 7) : ((n - 1) >> 7);
        const __nv_bfloat16* w_scale_row =
            w_scale + static_cast<size_t>(sc_row) * static_cast<size_t>(scale_cols);
        if (!first_iter) {
            __syncthreads();
            stage_w_fp8_64_cpasync<kBN, kThreads>(w_fp8, n, k, bw_base, n0, 0);
            scale0 = load_bf16_ro_f32(w_scale_row);
        }
        first_iter = false;

        float c[4][8][4];
        #pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            #pragma unroll
            for (int j_i = 0; j_i < 8; ++j_i) {
                c[r_i][j_i][0] = 0.0f;
                c[r_i][j_i][1] = 0.0f;
                c[r_i][j_i][2] = 0.0f;
                c[r_i][j_i][3] = 0.0f;
            }
        }

        fp8_prefill_bk64_k_loop<kBN, kStages, kThreads>(
            x, w_fp8, w_scale_row, ax_base, bw_base,
            m, n, k, m0, n0, 0, k, wm, wn, lane, scale0, c);

        if (tile + num_ctas >= dp_tiles && u_begin >= u_end) {
            q4::engine::pdl_trigger_launch();
        }
        store_prefill_tile_bf16<kBN>(y, m, n, m0, n0, wm, wn, g, t, c);
    }

    // Run the Stream-K tail wave over [dp_tiles, num_tiles).
    uint32_t u = u_begin;
    uint32_t cur_sk_tile = 0u, cur_k64_start = 0u;
    if (u < u_end) {
        div_k64.divmod(u, cur_sk_tile, cur_k64_start);
    }
    #pragma unroll 1
    while (u < u_end) {
        const uint32_t tile_end_u = (cur_sk_tile + 1u) * k64;
        const uint32_t u_next = (u_end < tile_end_u) ? u_end : tile_end_u;
        const uint32_t k64_end = cur_k64_start + (u_next - u);
        const uint32_t global_tile = dp_tiles + cur_sk_tile;

        uint32_t cur_tn = 0u, cur_tm = 0u;
        div_gridm.divmod(global_tile, cur_tn, cur_tm);
        const int m0 = static_cast<int>(cur_tm) * 128;
        const int n0 = static_cast<int>(cur_tn) * kBN;
        const int sc_row = (n0 + wn < n) ? ((n0 + wn) >> 7) : ((n - 1) >> 7);
        const __nv_bfloat16* w_scale_row =
            w_scale + static_cast<size_t>(sc_row) * static_cast<size_t>(scale_cols);
        if (!first_iter) {
            __syncthreads();
            stage_w_fp8_64_cpasync<kBN, kThreads>(
                w_fp8, n, k, bw_base, n0, static_cast<int>(cur_k64_start << 6));
            scale0 = load_bf16_ro_f32(w_scale_row + static_cast<size_t>(cur_k64_start >> 1));
        }
        first_iter = false;

        float c[4][8][4];
        #pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            #pragma unroll
            for (int j_i = 0; j_i < 8; ++j_i) {
                c[r_i][j_i][0] = 0.0f;
                c[r_i][j_i][1] = 0.0f;
                c[r_i][j_i][2] = 0.0f;
                c[r_i][j_i][3] = 0.0f;
            }
        }

        fp8_prefill_bk64_k_loop<kBN, kStages, kThreads>(
            x, w_fp8, w_scale_row, ax_base, bw_base,
            m, n, k, m0, n0,
            static_cast<int>(cur_k64_start << 6),
            static_cast<int>(k64_end << 6),
            wm, wn, lane, scale0, c);

        if (u_next >= u_end) {
            q4::engine::pdl_trigger_launch();
        }

        if (cur_k64_start == 0u && k64_end == k64) {
            store_prefill_tile_bf16<kBN>(y, m, n, m0, n0, wm, wn, g, t, c);
        } else {
            float* dst_tile = (cur_k64_start == 0u) ? my_head_buf : my_tail_buf;
            store_prefill_tile_f32<kBN>(dst_tile, wm, wn, g, t, c);
        }

        u = u_next;
        cur_sk_tile += 1u;
        cur_k64_start = 0u;
    }
}

// Lockstep Phase-Aligned Stream-K Stage 1 kernel (used when 1 <= num_tiles < P).
// Group A (p < num_tiles): all num_tiles CTAs start at K=0 together in lockstep for maximum
// L2 reuse on X and W, running [0, head_k) and writing slot = p.
// Group B (pb = p - num_tiles): divides remaining tail [head_k, k64) across (P - num_tiles) CTAs,
// writing slot = num_tiles + tile (head of tail) or slot = 2 * num_tiles + pb (mid-tail).
template <int kBN, int kStages, int kThreads>
__global__ __launch_bounds__(kThreads, (kBN == 256) ? 1 : 2)
void hy41_fp8_gemm_prefill_lockstep_sk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    float* __restrict__ partials,
    int m,
    int n,
    int k,
    int scale_cols,
    uint32_t num_tiles,
    uint32_t head_k,
    uint32_t tail_k,
    uint32_t base_b,
    uint32_t rem_b,
    HostFastDivMod div_tailk,
    HostFastDivMod div_gridm) {
    extern __shared__ uint4 s_dyn[];
    alignas(128) __shared__ uint4 s_stat[(kBN == 128) ? (2 * (128 * 8 + 128 * 4)) : 1];
    uint4* smem = (kBN == 256) ? s_dyn : s_stat;
    uint4* ax_base = smem;
    uint4* bw_base = smem + kStages * (128 * 8);

    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (kBN == 256 ? (warp >> 2) : (warp >> 1)) * 64;
    const int wn = (kBN == 256 ? (warp & 3) : (warp & 1)) * 64;
    const int g = lane >> 2;
    const int t = lane & 3;

    constexpr size_t kTileElems = size_t{128} * static_cast<size_t>(kBN);
    float* part_base = (partials != nullptr) ? partials : g_fp8_splitk_partials;

    if (p < num_tiles) {
        // Group A: single lockstep K=[0, head_k * 64) segment for tile p.
        uint32_t cur_tn = 0u, cur_tm = 0u;
        div_gridm.divmod(p, cur_tn, cur_tm);
        const int m0 = static_cast<int>(cur_tm) * 128;
        const int n0 = static_cast<int>(cur_tn) * kBN;
        const int sc_row = (n0 + wn < n) ? ((n0 + wn) >> 7) : ((n - 1) >> 7);
        const __nv_bfloat16* w_scale_row =
            w_scale + static_cast<size_t>(sc_row) * static_cast<size_t>(scale_cols);

        stage_w_fp8_64_cpasync<kBN, kThreads>(w_fp8, n, k, bw_base, n0, 0);
        const float scale0 = load_bf16_ro_f32(w_scale_row);

        q4::engine::pdl_wait_primary();

        float c[4][8][4];
        #pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            #pragma unroll
            for (int j_i = 0; j_i < 8; ++j_i) {
                c[r_i][j_i][0] = 0.0f;
                c[r_i][j_i][1] = 0.0f;
                c[r_i][j_i][2] = 0.0f;
                c[r_i][j_i][3] = 0.0f;
            }
        }

        fp8_prefill_bk64_k_loop<kBN, kStages, kThreads>(
            x, w_fp8, w_scale_row, ax_base, bw_base,
            m, n, k, m0, n0, 0, static_cast<int>(head_k << 6),
            wm, wn, lane, scale0, c);

        q4::engine::pdl_trigger_launch();

        store_prefill_tile_f32<kBN>(
            part_base + static_cast<size_t>(p) * kTileElems, wm, wn, g, t, c);
        return;
    }

    // Group B: tail segments across [head_k, k64).
    const uint32_t pb = p - num_tiles;
    const uint32_t u_begin = pb * base_b + (pb < rem_b ? pb : rem_b);
    const uint32_t u_count = base_b + (pb < rem_b ? 1u : 0u);
    const uint32_t u_end = u_begin + u_count;
    if (u_begin >= u_end) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    uint32_t cur_tile = 0u, cur_rel = 0u;
    div_tailk.divmod(u_begin, cur_tile, cur_rel);
    uint32_t tn0 = 0u, tm0 = 0u;
    div_gridm.divmod(cur_tile, tn0, tm0);
    const int n0_first = static_cast<int>(tn0) * kBN;
    const int sc_row0 = (n0_first + wn < n) ? ((n0_first + wn) >> 7) : ((n - 1) >> 7);
    const __nv_bfloat16* sc_ptr0 =
        w_scale + static_cast<size_t>(sc_row0) * static_cast<size_t>(scale_cols);
    const uint32_t k64_first = head_k + cur_rel;
    stage_w_fp8_64_cpasync<kBN, kThreads>(
        w_fp8, n, k, bw_base, n0_first, static_cast<int>(k64_first << 6));
    float scale0 = load_bf16_ro_f32(sc_ptr0 + static_cast<size_t>(k64_first >> 1));

    q4::engine::pdl_wait_primary();

    bool first_iter = true;
    uint32_t u = u_begin;
    #pragma unroll 1
    while (u < u_end) {
        const uint32_t tile_end_u = (cur_tile + 1u) * tail_k;
        const uint32_t u_next = (u_end < tile_end_u) ? u_end : tile_end_u;
        const uint32_t k64_s = head_k + cur_rel;
        const uint32_t k64_e = k64_s + (u_next - u);

        uint32_t cur_tn = 0u, cur_tm = 0u;
        div_gridm.divmod(cur_tile, cur_tn, cur_tm);
        const int m0 = static_cast<int>(cur_tm) * 128;
        const int n0 = static_cast<int>(cur_tn) * kBN;
        const int sc_row = (n0 + wn < n) ? ((n0 + wn) >> 7) : ((n - 1) >> 7);
        const __nv_bfloat16* w_scale_row =
            w_scale + static_cast<size_t>(sc_row) * static_cast<size_t>(scale_cols);
        if (!first_iter) {
            __syncthreads();
            stage_w_fp8_64_cpasync<kBN, kThreads>(
                w_fp8, n, k, bw_base, n0, static_cast<int>(k64_s << 6));
            scale0 = load_bf16_ro_f32(w_scale_row + static_cast<size_t>(k64_s >> 1));
        }
        first_iter = false;

        float c[4][8][4];
        #pragma unroll
        for (int r_i = 0; r_i < 4; ++r_i) {
            #pragma unroll
            for (int j_i = 0; j_i < 8; ++j_i) {
                c[r_i][j_i][0] = 0.0f;
                c[r_i][j_i][1] = 0.0f;
                c[r_i][j_i][2] = 0.0f;
                c[r_i][j_i][3] = 0.0f;
            }
        }

        fp8_prefill_bk64_k_loop<kBN, kStages, kThreads>(
            x, w_fp8, w_scale_row, ax_base, bw_base,
            m, n, k, m0, n0,
            static_cast<int>(k64_s << 6),
            static_cast<int>(k64_e << 6),
            wm, wn, lane, scale0, c);

        if (u_next >= u_end) {
            q4::engine::pdl_trigger_launch();
        }

        const uint32_t slot = (cur_rel == 0u) ? (num_tiles + cur_tile) : (2u * num_tiles + pb);
        store_prefill_tile_f32<kBN>(
            part_base + static_cast<size_t>(slot) * kTileElems, wm, wn, g, t, c);

        u = u_next;
        cur_tile += 1u;
        cur_rel = 0u;
    }
}

// Parallel multi-CTA Stage 2 Fixup for Hybrid DP + Stream-K (grid=(sk_tiles, fixup_chunks)).
template <int kBN>
__global__ __launch_bounds__(256, 4)
void hy41_fp8_streamk_hybrid_fixup_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    uint32_t dp_tiles,
    uint32_t k64,
    uint32_t num_ctas,
    uint32_t rem_u,
    uint32_t big_end,
    HostFastDivMod div_base_plus1,
    HostFastDivMod div_base,
    HostFastDivMod div_gridm) {
    const uint32_t sk_tile = static_cast<uint32_t>(blockIdx.x);
    const uint32_t t_begin = sk_tile * k64;
    const uint32_t t_end = t_begin + k64;

    auto owner = [&](uint32_t u) -> uint32_t {
        if (u < big_end) {
            return div_base_plus1.div(u);
        }
        return rem_u + div_base.div(u - big_end);
    };

    const uint32_t p_first = owner(t_begin);
    const uint32_t p_last = owner(t_end - 1u);
    if (p_first == p_last) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    uint32_t tn = 0u, tm = 0u;
    div_gridm.divmod(dp_tiles + sk_tile, tn, tm);
    const int m0 = static_cast<int>(tm) * 128;
    const int n0 = static_cast<int>(tn) * kBN;

    constexpr size_t kTileElems = size_t{128} * static_cast<size_t>(kBN);
    constexpr int kTileVec4 = static_cast<int>(kTileElems >> 2);
    const float* part_base = (partials != nullptr) ? partials : g_fp8_splitk_partials;
    const float* head_buf = part_base + static_cast<size_t>(p_first) * kTileElems;
    const float* tail_base = part_base + static_cast<size_t>(num_ctas) * kTileElems;

    q4::engine::pdl_wait_primary();

    const int chunk = static_cast<int>(blockIdx.y);
    const int num_chunks = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = num_chunks * 256;
    const size_t n_sz = static_cast<size_t>(n);

    #pragma unroll 1
    for (int v4 = chunk * 256 + tid; v4 < kTileVec4; v4 += stride) {
        const int elem = v4 << 2;
        const int lr = (kBN == 256) ? (elem >> 8) : (elem >> 7);
        const int lc = elem & (kBN - 1);
        const int gm = m0 + lr;
        const int gn = n0 + lc;
        if (gm >= m || gn >= n) {
            continue;
        }
        float4 acc = *reinterpret_cast<const float4*>(head_buf + elem);
        #pragma unroll 1
        for (uint32_t p = p_first + 1u; p <= p_last; ++p) {
            const float4 v = *reinterpret_cast<const float4*>(
                tail_base + static_cast<size_t>(p) * kTileElems + elem);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        __nv_bfloat16* dst = y + static_cast<size_t>(gm) * n_sz + static_cast<size_t>(gn);
        if (gn + 3 < n && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            auto* out2 = reinterpret_cast<__nv_bfloat162*>(dst);
            out2[0] = __floats2bfloat162_rn(acc.x, acc.y);
            out2[1] = __floats2bfloat162_rn(acc.z, acc.w);
        } else {
            store_bf16_pair(y, m, n, gm, gn, acc.x, acc.y);
            store_bf16_pair(y, m, n, gm, gn + 2, acc.z, acc.w);
        }
    }

    q4::engine::pdl_trigger_launch();
}

// Parallel multi-CTA Stage 2 Fixup for Lockstep Stream-K (grid=(num_tiles, fixup_chunks)).
// Reduces exact K-order FP32 sum: slot[tile] + slot[num_tiles + tile] +
// sum_{pb = pb_first + 1 .. pb_last} slot[2 * num_tiles + pb].
template <int kBN>
__global__ __launch_bounds__(256, 4)
void hy41_fp8_streamk_lockstep_fixup_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ y,
    int m,
    int n,
    uint32_t num_tiles,
    uint32_t tail_k,
    uint32_t rem_b,
    uint32_t big_end_b,
    HostFastDivMod div_base_b_plus1,
    HostFastDivMod div_base_b,
    HostFastDivMod div_gridm) {
    const uint32_t tile = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tb_begin = tile * tail_k;
    const uint32_t tb_end = tb_begin + tail_k;

    auto owner_b = [&](uint32_t u) -> uint32_t {
        if (u < big_end_b) {
            return div_base_b_plus1.div(u);
        }
        return rem_b + div_base_b.div(u - big_end_b);
    };

    const uint32_t pb_first = owner_b(tb_begin);
    const uint32_t pb_last = owner_b(tb_end - 1u);

    uint32_t tn = 0u, tm = 0u;
    div_gridm.divmod(tile, tn, tm);
    const int m0 = static_cast<int>(tm) * 128;
    const int n0 = static_cast<int>(tn) * kBN;

    constexpr size_t kTileElems = size_t{128} * static_cast<size_t>(kBN);
    constexpr int kTileVec4 = static_cast<int>(kTileElems >> 2);
    const float* part_base = (partials != nullptr) ? partials : g_fp8_splitk_partials;
    const float* head_buf = part_base + static_cast<size_t>(tile) * kTileElems;
    const float* tail0_buf = part_base + static_cast<size_t>(num_tiles + tile) * kTileElems;
    const float* extra_base = part_base + static_cast<size_t>(2u * num_tiles) * kTileElems;

    q4::engine::pdl_wait_primary();

    const int chunk = static_cast<int>(blockIdx.y);
    const int num_chunks = static_cast<int>(gridDim.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = num_chunks * 256;
    const size_t n_sz = static_cast<size_t>(n);

    #pragma unroll 1
    for (int v4 = chunk * 256 + tid; v4 < kTileVec4; v4 += stride) {
        const int elem = v4 << 2;
        const int lr = (kBN == 256) ? (elem >> 8) : (elem >> 7);
        const int lc = elem & (kBN - 1);
        const int gm = m0 + lr;
        const int gn = n0 + lc;
        if (gm >= m || gn >= n) {
            continue;
        }
        float4 acc = *reinterpret_cast<const float4*>(head_buf + elem);
        const float4 t0 = *reinterpret_cast<const float4*>(tail0_buf + elem);
        acc.x += t0.x;
        acc.y += t0.y;
        acc.z += t0.z;
        acc.w += t0.w;
        #pragma unroll 1
        for (uint32_t pb = pb_first + 1u; pb <= pb_last; ++pb) {
            const float4 v = *reinterpret_cast<const float4*>(
                extra_base + static_cast<size_t>(pb) * kTileElems + elem);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        __nv_bfloat16* dst = y + static_cast<size_t>(gm) * n_sz + static_cast<size_t>(gn);
        if (gn + 3 < n && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
            auto* out2 = reinterpret_cast<__nv_bfloat162*>(dst);
            out2[0] = __floats2bfloat162_rn(acc.x, acc.y);
            out2[1] = __floats2bfloat162_rn(acc.z, acc.w);
        } else {
            store_bf16_pair(y, m, n, gm, gn, acc.x, acc.y);
            store_bf16_pair(y, m, n, gm, gn + 2, acc.z, acc.w);
        }
    }

    q4::engine::pdl_trigger_launch();
}

// Upgraded 64x64x32 tiled HMMA kernel (3-stage cp.async X + 2-stage bw = 20 KiB -> 4 CTAs/SM)
// with fast interleaved dequant and optional Split-K for M = 65..95 / K%32==0 / low-workspace shapes.
template <bool kSplitK>
__global__ __launch_bounds__(128, 4)
void hy41_fp8_gemm_tiled_64x64_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ partials,
    int m,
    int n,
    int k,
    int scale_cols,
    int base_k32,
    int rem_k32) {
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kThreads = 128;

    __shared__ uint4 ax[3][kBM * 4];
    __shared__ uint4 bw[2][kBN * 4];

    const int m0 = static_cast<int>(blockIdx.x) * kBM;
    const int n0 = static_cast<int>(blockIdx.y) * kBN;
    if (m0 >= m || n0 >= n) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int k32_begin =
        kSplitK ? (static_cast<int>(blockIdx.z) * base_k32 +
                   (static_cast<int>(blockIdx.z) < rem_k32 ? static_cast<int>(blockIdx.z) : rem_k32))
                : 0;
    const int k32_count =
        kSplitK ? (base_k32 + (static_cast<int>(blockIdx.z) < rem_k32 ? 1 : 0))
                : (k >> 5);
    const int ko_start = k32_begin << 5;
    const int ko_end = (k32_begin + k32_count) << 5;
    if (ko_start >= ko_end) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;

    const int w_row_local = tid >> 1;  // 0..63
    const int w_sub = tid & 1;         // 0 or 1
    const int w_chunk = w_sub << 1;    // 0 or 2
    const int w_byte_off = w_sub << 4; // 0 or 16
    const int swz_w0 = index_swz32(w_row_local, w_chunk);
    const int swz_w1 = index_swz32(w_row_local, w_chunk + 1);

    const int gn = n0 + w_row_local;
    const bool valid_w = (gn < n);
    const size_t k_sz = static_cast<size_t>(k);
    const uint8_t* w_row_ptr =
        valid_w ? (w_fp8 + static_cast<size_t>(gn) * k_sz + static_cast<size_t>(w_byte_off))
                : w_fp8;
    const __nv_bfloat16* w_scale_row =
        w_scale + static_cast<size_t>(n0 >> 7) * static_cast<size_t>(scale_cols);

    uint4 pack0{0, 0, 0, 0};
    if (valid_w) {
        pack0 = ld_na_128b_u4(w_row_ptr + ko_start);
    }
    const float scale0 = load_bf16_ro_f32(w_scale_row + static_cast<size_t>(ko_start >> 7));

    q4::engine::pdl_wait_primary();

    stage_x_32_cpasync<kBM, kThreads>(x, m, k, ax[0], m0, ko_start);
    const uint32_t s112_0 = make_scale112_bf2(scale0);
    bw[0][swz_w0] = cvt_e4m3x8_scaled_to_bf16_u4_fast(pack0.x, pack0.y, s112_0);
    bw[0][swz_w1] = cvt_e4m3x8_scaled_to_bf16_u4_fast(pack0.z, pack0.w, s112_0);

    uint4 pack_cur{0, 0, 0, 0};
    float scale_cur = 0.0f;
    if (ko_start + 32 < ko_end) {
        stage_x_32_cpasync<kBM, kThreads>(x, m, k, ax[1], m0, ko_start + 32);
        if (valid_w) {
            pack_cur = ld_na_128b_u4(w_row_ptr + (ko_start + 32));
        }
        scale_cur = load_bf16_ro_f32(w_scale_row + static_cast<size_t>((ko_start + 32) >> 7));
    } else {
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();

    float c[2][4][4];
    #pragma unroll
    for (int r_i = 0; r_i < 2; ++r_i) {
        #pragma unroll
        for (int j_i = 0; j_i < 4; ++j_i) {
            c[r_i][j_i][0] = 0.0f;
            c[r_i][j_i][1] = 0.0f;
            c[r_i][j_i][2] = 0.0f;
            c[r_i][j_i][3] = 0.0f;
        }
    }

    const int a_row0 = wm + (lane & 15);
    const int a_row1 = wm + 16 + (lane & 15);
    const int a_c0 = (lane >> 4);
    const int a_c1 = 2 + (lane >> 4);
    const int b_lane_r = 8 * (lane >> 4) + (lane & 7);
    const int b_c0 = (lane >> 3) & 1;
    const int b_c1 = 2 + ((lane >> 3) & 1);

    int stage = 0;
    int b = 0;
    #pragma unroll 1
    for (int ko = ko_start; ko < ko_end; ko += 32) {
        const int next1 = ko + 32;
        const int next2 = ko + 64;
        const int stage_next2 = (stage == 0) ? 2 : (stage - 1);

        uint4 pack_next{0, 0, 0, 0};
        float scale_next = 0.0f;
        if (next2 < ko_end) {
            stage_x_32_cpasync<kBM, kThreads>(x, m, k, ax[stage_next2], m0, next2);
            if (valid_w) {
                pack_next = ld_na_128b_u4(w_row_ptr + next2);
            }
            scale_next = load_bf16_ro_f32(w_scale_row + static_cast<size_t>(next2 >> 7));
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const bool has_next = (next1 < ko_end);
        const uint32_t cur_s112 = make_scale112_bf2(scale_cur);
        uint4 dq0, dq1;

        {
            uint4 a0, a1, b0, b1;
            q4::engine::ldmatrix_x4_b16(
                a0.x, a0.y, a0.z, a0.w, ax[stage] + index_swz32(a_row0, a_c0));
            q4::engine::ldmatrix_x4_b16(
                a1.x, a1.y, a1.z, a1.w, ax[stage] + index_swz32(a_row1, a_c0));
            q4::engine::ldmatrix_x4_b16(
                b0.x, b0.y, b0.z, b0.w, bw[b] + index_swz32(wn + b_lane_r, b_c0));
            q4::engine::ldmatrix_x4_b16(
                b1.x, b1.y, b1.z, b1.w, bw[b] + index_swz32(wn + 16 + b_lane_r, b_c0));

            q4::engine::mma_m16n8k16_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                              a0.x, a0.y, a0.z, a0.w, b0.x, b0.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[0][1][0], c[0][1][1], c[0][1][2], c[0][1][3],
                                              a0.x, a0.y, a0.z, a0.w, b0.z, b0.w);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][0][0], c[1][0][1], c[1][0][2], c[1][0][3],
                                              a1.x, a1.y, a1.z, a1.w, b0.x, b0.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][1][0], c[1][1][1], c[1][1][2], c[1][1][3],
                                              a1.x, a1.y, a1.z, a1.w, b0.z, b0.w);
            if (has_next) {
                dq0 = cvt_e4m3x8_scaled_to_bf16_u4_fast(pack_cur.x, pack_cur.y, cur_s112);
            }

            q4::engine::mma_m16n8k16_bf16_f32(c[0][2][0], c[0][2][1], c[0][2][2], c[0][2][3],
                                              a0.x, a0.y, a0.z, a0.w, b1.x, b1.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[0][3][0], c[0][3][1], c[0][3][2], c[0][3][3],
                                              a0.x, a0.y, a0.z, a0.w, b1.z, b1.w);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][2][0], c[1][2][1], c[1][2][2], c[1][2][3],
                                              a1.x, a1.y, a1.z, a1.w, b1.x, b1.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][3][0], c[1][3][1], c[1][3][2], c[1][3][3],
                                              a1.x, a1.y, a1.z, a1.w, b1.z, b1.w);
            if (has_next) {
                bw[b ^ 1][swz_w0] = dq0;
            }
        }

        {
            uint4 a0, a1, b0, b1;
            q4::engine::ldmatrix_x4_b16(
                a0.x, a0.y, a0.z, a0.w, ax[stage] + index_swz32(a_row0, a_c1));
            q4::engine::ldmatrix_x4_b16(
                a1.x, a1.y, a1.z, a1.w, ax[stage] + index_swz32(a_row1, a_c1));
            q4::engine::ldmatrix_x4_b16(
                b0.x, b0.y, b0.z, b0.w, bw[b] + index_swz32(wn + b_lane_r, b_c1));
            q4::engine::ldmatrix_x4_b16(
                b1.x, b1.y, b1.z, b1.w, bw[b] + index_swz32(wn + 16 + b_lane_r, b_c1));

            q4::engine::mma_m16n8k16_bf16_f32(c[0][0][0], c[0][0][1], c[0][0][2], c[0][0][3],
                                              a0.x, a0.y, a0.z, a0.w, b0.x, b0.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[0][1][0], c[0][1][1], c[0][1][2], c[0][1][3],
                                              a0.x, a0.y, a0.z, a0.w, b0.z, b0.w);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][0][0], c[1][0][1], c[1][0][2], c[1][0][3],
                                              a1.x, a1.y, a1.z, a1.w, b0.x, b0.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][1][0], c[1][1][1], c[1][1][2], c[1][1][3],
                                              a1.x, a1.y, a1.z, a1.w, b0.z, b0.w);
            if (has_next) {
                dq1 = cvt_e4m3x8_scaled_to_bf16_u4_fast(pack_cur.z, pack_cur.w, cur_s112);
            }

            q4::engine::mma_m16n8k16_bf16_f32(c[0][2][0], c[0][2][1], c[0][2][2], c[0][2][3],
                                              a0.x, a0.y, a0.z, a0.w, b1.x, b1.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[0][3][0], c[0][3][1], c[0][3][2], c[0][3][3],
                                              a0.x, a0.y, a0.z, a0.w, b1.z, b1.w);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][2][0], c[1][2][1], c[1][2][2], c[1][2][3],
                                              a1.x, a1.y, a1.z, a1.w, b1.x, b1.y);
            q4::engine::mma_m16n8k16_bf16_f32(c[1][3][0], c[1][3][1], c[1][3][2], c[1][3][3],
                                              a1.x, a1.y, a1.z, a1.w, b1.z, b1.w);
            if (has_next) {
                bw[b ^ 1][swz_w1] = dq1;
            }
        }

        pack_cur = pack_next;
        scale_cur = scale_next;

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        stage = (stage == 2) ? 0 : (stage + 1);
        b ^= 1;
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    q4::engine::pdl_trigger_launch();

    const int g = lane >> 2;
    const int t = lane & 3;
    if constexpr (kSplitK) {
        float* dst_base = (partials != nullptr) ? partials : g_fp8_splitk_partials;
        float* dst_split =
            dst_base + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(m) * static_cast<size_t>(n);
        #pragma unroll
        for (int r_i = 0; r_i < 2; ++r_i) {
            const int rm = m0 + wm + r_i * 16 + g;
            #pragma unroll
            for (int j_i = 0; j_i < 4; ++j_i) {
                const int cn = n0 + wn + j_i * 8 + t * 2;
                store_f32_pair(dst_split, m, n, rm, cn, c[r_i][j_i][0], c[r_i][j_i][1]);
                store_f32_pair(dst_split, m, n, rm + 8, cn, c[r_i][j_i][2], c[r_i][j_i][3]);
            }
        }
    } else {
        #pragma unroll
        for (int r_i = 0; r_i < 2; ++r_i) {
            const int rm = m0 + wm + r_i * 16 + g;
            #pragma unroll
            for (int j_i = 0; j_i < 4; ++j_i) {
                const int cn = n0 + wn + j_i * 8 + t * 2;
                store_bf16_pair(y, m, n, rm, cn, c[r_i][j_i][0], c[r_i][j_i][1]);
                store_bf16_pair(y, m, n, rm + 8, cn, c[r_i][j_i][2], c[r_i][j_i][3]);
            }
        }
    }
}

// ============================================================================
// 5. Fused FP8 Gate + Up + SwiGLU Kernels (M=1..4 GEMV, M=5..32 HMMA, M>32 Tiled)
// ============================================================================

// M = 1..4 fused gate + up + SwiGLU GEMV: each warp computes 1 output row for BOTH
// gate and up simultaneously, reading X once and hoisting block-128 scales.
template <int kMTile, int kWarpsN, int kWarpsK, int kMinBlocks>
__global__ __launch_bounds__(kWarpsN * kWarpsK * 32, kMinBlocks)
void hy41_fp8_gate_up_swiglu_gemv_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate_fp8,
    const __nv_bfloat16* __restrict__ w_gate_scale,
    const uint8_t* __restrict__ w_up_fp8,
    const __nv_bfloat16* __restrict__ w_up_scale,
    __nv_bfloat16* __restrict__ out,
    int n,
    int k,
    int scale_cols) {
    __shared__ float s_red[kWarpsK > 1 ? kWarpsN : 1][kWarpsK > 1 ? kWarpsK : 1][kMTile][2];

    const int cta_row0 = static_cast<int>(blockIdx.x) * kWarpsN;
    if (cta_row0 >= n) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wn = (kWarpsN > 1) ? (warp_id / kWarpsK) : 0;
    const int wk = (kWarpsN > 1) ? (warp_id % kWarpsK) : warp_id;
    const int grp = lane >> 3;
    const int l = lane & 7;

    const int row = cta_row0 + wn;
    const bool active = (row < n);
    const size_t k_sz = static_cast<size_t>(k);
    const size_t scale_row_off =
        static_cast<size_t>(row >> 7) * static_cast<size_t>(scale_cols);
    const uint8_t* wg_row = active ? (w_gate_fp8 + static_cast<size_t>(row) * k_sz) : w_gate_fp8;
    const uint8_t* wu_row = active ? (w_up_fp8 + static_cast<size_t>(row) * k_sz) : w_up_fp8;

    constexpr int kStep = kWarpsK * 512;
    const int k_aligned128 = k & ~127;
    int blk_c = (wk * 4 + grp) * 128;

    uint4 wg_p{0, 0, 0, 0}, wu_p{0, 0, 0, 0};
    float sg_p = 0.0f, su_p = 0.0f;
    const bool has_first = active && (blk_c < k_aligned128);
    if (has_first) {
        const int c = blk_c + (l << 4);
        wg_p = ld_na_128b_u4(wg_row + c);
        wu_p = ld_na_128b_u4(wu_row + c);
        const size_t sc_off = scale_row_off + static_cast<size_t>(blk_c >> 7);
        sg_p = load_bf16_ro_f32(w_gate_scale + sc_off);
        su_p = load_bf16_ro_f32(w_up_scale + sc_off);
    }

    q4::engine::pdl_wait_primary();

    float acc_g[kMTile];
    float acc_u[kMTile];
    #pragma unroll
    for (int m_i = 0; m_i < kMTile; ++m_i) {
        acc_g[m_i] = 0.0f;
        acc_u[m_i] = 0.0f;
    }

    auto process_16 = [&](uint4 wgv, uint4 wuv, float sg, float su, int c_col) {
        #pragma unroll
        for (int m_i = 0; m_i < kMTile; ++m_i) {
            uint4 x_lo, x_hi;
            q4::engine::ld_el_v8(
                x + static_cast<size_t>(m_i) * k_sz + static_cast<size_t>(c_col), x_lo, x_hi);
            float bg = 0.0f;
            float bu = 0.0f;
            dot_e4m3x4_2rows_bf16x4_f32(wgv.x, wuv.x, x_lo.x, x_lo.y, bg, bu);
            dot_e4m3x4_2rows_bf16x4_f32(wgv.y, wuv.y, x_lo.z, x_lo.w, bg, bu);
            dot_e4m3x4_2rows_bf16x4_f32(wgv.z, wuv.z, x_hi.x, x_hi.y, bg, bu);
            dot_e4m3x4_2rows_bf16x4_f32(wgv.w, wuv.w, x_hi.z, x_hi.w, bg, bu);
            acc_g[m_i] = fmaf(bg, sg, acc_g[m_i]);
            acc_u[m_i] = fmaf(bu, su, acc_u[m_i]);
        }
    };

    if (has_first) {
        process_16(wg_p, wu_p, sg_p, su_p, blk_c + (l << 4));
        blk_c += kStep;
        #pragma unroll 1
        for (; blk_c < k_aligned128; blk_c += kStep) {
            const int c = blk_c + (l << 4);
            const uint4 wgv = ld_na_128b_u4(wg_row + c);
            const uint4 wuv = ld_na_128b_u4(wu_row + c);
            const size_t sc_off = scale_row_off + static_cast<size_t>(blk_c >> 7);
            const float sg = load_bf16_ro_f32(w_gate_scale + sc_off);
            const float su = load_bf16_ro_f32(w_up_scale + sc_off);
            process_16(wgv, wuv, sg, su, c);
        }
    }

    if (active && k_aligned128 < k && blk_c == k_aligned128) {
        const int c = blk_c + (l << 4);
        if (c < k) {
            const uint4 wgv = ld_na_128b_u4(wg_row + c);
            const uint4 wuv = ld_na_128b_u4(wu_row + c);
            const size_t sc_off = scale_row_off + static_cast<size_t>(blk_c >> 7);
            const float sg = load_bf16_ro_f32(w_gate_scale + sc_off);
            const float su = load_bf16_ro_f32(w_up_scale + sc_off);
            process_16(wgv, wuv, sg, su, c);
        }
    }

    #pragma unroll
    for (int m_i = 0; m_i < kMTile; ++m_i) {
        acc_g[m_i] = q4::engine::warp_reduce_sum_f32(acc_g[m_i]);
        acc_u[m_i] = q4::engine::warp_reduce_sum_f32(acc_u[m_i]);
    }

    if constexpr (kWarpsK == 1) {
        q4::engine::pdl_trigger_launch();
        if (lane == 0 && active) {
            const size_t n_sz = static_cast<size_t>(n);
            #pragma unroll
            for (int m_i = 0; m_i < kMTile; ++m_i) {
                out[static_cast<size_t>(m_i) * n_sz + static_cast<size_t>(row)] =
                    __float2bfloat16_rn(swiglu_f32_from_accs(acc_g[m_i], acc_u[m_i]));
            }
        }
    } else {
        if (lane == 0 && active) {
            #pragma unroll
            for (int m_i = 0; m_i < kMTile; ++m_i) {
                s_red[wn][wk][m_i][0] = acc_g[m_i];
                s_red[wn][wk][m_i][1] = acc_u[m_i];
            }
        }
        q4::engine::pdl_trigger_launch();
        __syncthreads();
        if (wk == 0 && lane == 0 && active) {
            const size_t n_sz = static_cast<size_t>(n);
            #pragma unroll
            for (int m_i = 0; m_i < kMTile; ++m_i) {
                float sum_g = s_red[wn][0][m_i][0];
                float sum_u = s_red[wn][0][m_i][1];
                #pragma unroll
                for (int kw = 1; kw < kWarpsK; ++kw) {
                    sum_g += s_red[wn][kw][m_i][0];
                    sum_u += s_red[wn][kw][m_i][1];
                }
                out[static_cast<size_t>(m_i) * n_sz + static_cast<size_t>(row)] =
                    __float2bfloat16_rn(swiglu_f32_from_accs(sum_g, sum_u));
            }
        }
    }
}

// M = 5..32 single-pass SM120 HMMA fused gate + up + SwiGLU kernel.
// Reads X once across both gate and up matrices, applies hoisted block-128 scales in FP32,
// and writes SwiGLU output directly with zero intermediate buffers.
template <int kMTiles, int kWarpsN, int kWarpsK, int kMinBlocks, bool kM8Only>
__global__ __launch_bounds__(kWarpsN * kWarpsK * 32, kMinBlocks)
void hy41_fp8_gate_up_swiglu_smallm_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate_fp8,
    const __nv_bfloat16* __restrict__ w_gate_scale,
    const uint8_t* __restrict__ w_up_fp8,
    const __nv_bfloat16* __restrict__ w_up_scale,
    __nv_bfloat16* __restrict__ out,
    int m,
    int n,
    int k,
    int scale_cols) {
    static_assert(kMTiles == 1 || kMTiles == 2);
    static_assert(!kM8Only || kMTiles == 1);
    constexpr int kRows = kM8Only ? 8 : (kMTiles * 16);
    alignas(16) __shared__ float
        s_g[kWarpsK > 1 ? kWarpsN : 1][kWarpsK > 1 ? kWarpsK : 1]
           [kWarpsK > 1 ? kRows : 1][kWarpsK > 1 ? 8 : 1];
    alignas(16) __shared__ float
        s_u[kWarpsK > 1 ? kWarpsN : 1][kWarpsK > 1 ? kWarpsK : 1]
           [kWarpsK > 1 ? kRows : 1][kWarpsK > 1 ? 8 : 1];

    const int cta_n_base = static_cast<int>(blockIdx.x) * (kWarpsN * 8);
    if (cta_n_base >= n) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = (kWarpsN > 1) ? (warp_id / kWarpsK) : 0;
    const int wk = (kWarpsN > 1) ? (warp_id % kWarpsK) : warp_id;

    const int n_base = cta_n_base + wn * 8;
    const bool warp_active = (n_base < n);
    const int r = n_base + g;
    const size_t k_sz = static_cast<size_t>(k);
    const size_t r_off = static_cast<size_t>(r < n ? r : (n - 1)) * k_sz;
    const uint8_t* wg_row = w_gate_fp8 + r_off;
    const uint8_t* wu_row = w_up_fp8 + r_off;
    const size_t scale_row_off =
        static_cast<size_t>(n_base >> 7) * static_cast<size_t>(scale_cols);
    const int k_blocks = k >> 7;

    uint4 wga{0, 0, 0, 0}, wgb{0, 0, 0, 0};
    uint4 wua{0, 0, 0, 0}, wub{0, 0, 0, 0};
    float sg = 0.0f, su = 0.0f;
    const bool has_first = warp_active && (wk < k_blocks);
    if (has_first) {
        const size_t off0 = static_cast<size_t>((wk << 7) + (t << 5));
        ld_na_ef_128b_v8(wg_row + off0, wga, wgb);
        ld_na_ef_128b_v8(wu_row + off0, wua, wub);
        const size_t sc_off = scale_row_off + static_cast<size_t>(wk);
        sg = load_bf16_ro_f32(w_gate_scale + sc_off);
        su = load_bf16_ro_f32(w_up_scale + sc_off);
    }

    q4::engine::pdl_wait_primary();

    const bool valid_m0 = warp_active && (g < m);
    const __nv_bfloat16* x0_row = valid_m0 ? (x + static_cast<size_t>(g) * k_sz) : x;
    const bool valid_m1 = (!kM8Only) && warp_active && (g + 8 < m);
    const __nv_bfloat16* x1_row = valid_m1 ? (x + static_cast<size_t>(g + 8) * k_sz) : x;
    const bool valid_m2 = (kMTiles == 2) && warp_active && (g + 16 < m);
    const __nv_bfloat16* x2_row = valid_m2 ? (x + static_cast<size_t>(g + 16) * k_sz) : x;
    const bool valid_m3 = (kMTiles == 2) && warp_active && (g + 24 < m);
    const __nv_bfloat16* x3_row = valid_m3 ? (x + static_cast<size_t>(g + 24) * k_sz) : x;

    float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
    float cg4 = 0.0f, cg5 = 0.0f, cg6 = 0.0f, cg7 = 0.0f;
    float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;
    float cu4 = 0.0f, cu5 = 0.0f, cu6 = 0.0f, cu7 = 0.0f;

    auto consume_block = [&](uint4 cwga, uint4 cwgb, uint4 cwua, uint4 cwub,
                             float csg, float csu, int bk_idx) {
        const size_t x_off0 = static_cast<size_t>((bk_idx << 7) + (t << 5));
        const size_t x_off1 = x_off0 + 16u;
        float bg0 = 0.0f, bg1 = 0.0f, bg2 = 0.0f, bg3 = 0.0f;
        float bu0 = 0.0f, bu1 = 0.0f, bu2 = 0.0f, bu3 = 0.0f;
        if constexpr (kM8Only) {
            uint4 xa0{0, 0, 0, 0}, xb0{0, 0, 0, 0};
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off0, xa0, xb0);
            mma4_fp8_m8_f32(bg0, bg1, bg2, bg3, xa0, xb0, cwga);
            mma4_fp8_m8_f32(bu0, bu1, bu2, bu3, xa0, xb0, cwua);
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off1, xa0, xb0);
            mma4_fp8_m8_f32(bg0, bg1, bg2, bg3, xa0, xb0, cwgb);
            mma4_fp8_m8_f32(bu0, bu1, bu2, bu3, xa0, xb0, cwub);
            cg0 = fmaf(bg0, csg, cg0); cg1 = fmaf(bg1, csg, cg1);
            cu0 = fmaf(bu0, csu, cu0); cu1 = fmaf(bu1, csu, cu1);
        } else if constexpr (kMTiles == 1) {
            uint4 xa0{0, 0, 0, 0}, xb0{0, 0, 0, 0};
            uint4 xa1{0, 0, 0, 0}, xb1{0, 0, 0, 0};
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off0, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off0, xa1, xb1);
            mma4_fp8_m16_f32(bg0, bg1, bg2, bg3, xa0, xb0, xa1, xb1, cwga);
            mma4_fp8_m16_f32(bu0, bu1, bu2, bu3, xa0, xb0, xa1, xb1, cwua);
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off1, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off1, xa1, xb1);
            mma4_fp8_m16_f32(bg0, bg1, bg2, bg3, xa0, xb0, xa1, xb1, cwgb);
            mma4_fp8_m16_f32(bu0, bu1, bu2, bu3, xa0, xb0, xa1, xb1, cwub);
            cg0 = fmaf(bg0, csg, cg0); cg1 = fmaf(bg1, csg, cg1);
            cg2 = fmaf(bg2, csg, cg2); cg3 = fmaf(bg3, csg, cg3);
            cu0 = fmaf(bu0, csu, cu0); cu1 = fmaf(bu1, csu, cu1);
            cu2 = fmaf(bu2, csu, cu2); cu3 = fmaf(bu3, csu, cu3);
        } else {
            float bg4 = 0.0f, bg5 = 0.0f, bg6 = 0.0f, bg7 = 0.0f;
            float bu4 = 0.0f, bu5 = 0.0f, bu6 = 0.0f, bu7 = 0.0f;
            uint4 xa0{0, 0, 0, 0}, xb0{0, 0, 0, 0};
            uint4 xa1{0, 0, 0, 0}, xb1{0, 0, 0, 0};
            uint4 xa2{0, 0, 0, 0}, xb2{0, 0, 0, 0};
            uint4 xa3{0, 0, 0, 0}, xb3{0, 0, 0, 0};
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off0, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off0, xa1, xb1);
            if (valid_m2) q4::engine::ld_el_v8(x2_row + x_off0, xa2, xb2);
            if (valid_m3) q4::engine::ld_el_v8(x3_row + x_off0, xa3, xb3);
            mma4_fp8_m32_f32(bg0, bg1, bg2, bg3, bg4, bg5, bg6, bg7,
                             xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3, cwga);
            mma4_fp8_m32_f32(bu0, bu1, bu2, bu3, bu4, bu5, bu6, bu7,
                             xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3, cwua);
            if (valid_m0) q4::engine::ld_el_v8(x0_row + x_off1, xa0, xb0);
            if (valid_m1) q4::engine::ld_el_v8(x1_row + x_off1, xa1, xb1);
            if (valid_m2) q4::engine::ld_el_v8(x2_row + x_off1, xa2, xb2);
            if (valid_m3) q4::engine::ld_el_v8(x3_row + x_off1, xa3, xb3);
            mma4_fp8_m32_f32(bg0, bg1, bg2, bg3, bg4, bg5, bg6, bg7,
                             xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3, cwgb);
            mma4_fp8_m32_f32(bu0, bu1, bu2, bu3, bu4, bu5, bu6, bu7,
                             xa0, xb0, xa1, xb1, xa2, xb2, xa3, xb3, cwub);
            cg0 = fmaf(bg0, csg, cg0); cg1 = fmaf(bg1, csg, cg1);
            cg2 = fmaf(bg2, csg, cg2); cg3 = fmaf(bg3, csg, cg3);
            cg4 = fmaf(bg4, csg, cg4); cg5 = fmaf(bg5, csg, cg5);
            cg6 = fmaf(bg6, csg, cg6); cg7 = fmaf(bg7, csg, cg7);
            cu0 = fmaf(bu0, csu, cu0); cu1 = fmaf(bu1, csu, cu1);
            cu2 = fmaf(bu2, csu, cu2); cu3 = fmaf(bu3, csu, cu3);
            cu4 = fmaf(bu4, csu, cu4); cu5 = fmaf(bu5, csu, cu5);
            cu6 = fmaf(bu6, csu, cu6); cu7 = fmaf(bu7, csu, cu7);
        }
    };

    if (has_first) {
        consume_block(wga, wgb, wua, wub, sg, su, wk);
        #pragma unroll 1
        for (int bk = wk + kWarpsK; bk < k_blocks; bk += kWarpsK) {
            const size_t off = static_cast<size_t>((bk << 7) + (t << 5));
            ld_na_ef_128b_v8(wg_row + off, wga, wgb);
            ld_na_ef_128b_v8(wu_row + off, wua, wub);
            const size_t sc_off = scale_row_off + static_cast<size_t>(bk);
            sg = load_bf16_ro_f32(w_gate_scale + sc_off);
            su = load_bf16_ro_f32(w_up_scale + sc_off);
            consume_block(wga, wgb, wua, wub, sg, su, bk);
        }
    }

    if constexpr (kWarpsK == 1) {
        q4::engine::pdl_trigger_launch();
        if (!warp_active) {
            return;
        }
        const int col = n_base + 2 * t;
        store_bf16_pair(out, m, n, g, col,
                        swiglu_f32_from_accs(cg0, cu0), swiglu_f32_from_accs(cg1, cu1));
        if constexpr (!kM8Only) {
            store_bf16_pair(out, m, n, g + 8, col,
                            swiglu_f32_from_accs(cg2, cu2), swiglu_f32_from_accs(cg3, cu3));
        }
        if constexpr (kMTiles == 2) {
            store_bf16_pair(out, m, n, g + 16, col,
                            swiglu_f32_from_accs(cg4, cu4), swiglu_f32_from_accs(cg5, cu5));
            store_bf16_pair(out, m, n, g + 24, col,
                            swiglu_f32_from_accs(cg6, cu6), swiglu_f32_from_accs(cg7, cu7));
        }
    } else {
        if (warp_active) {
            s_g[wn][wk][g][2 * t] = cg0;
            s_g[wn][wk][g][2 * t + 1] = cg1;
            s_u[wn][wk][g][2 * t] = cu0;
            s_u[wn][wk][g][2 * t + 1] = cu1;
            if constexpr (!kM8Only) {
                s_g[wn][wk][g + 8][2 * t] = cg2;
                s_g[wn][wk][g + 8][2 * t + 1] = cg3;
                s_u[wn][wk][g + 8][2 * t] = cu2;
                s_u[wn][wk][g + 8][2 * t + 1] = cu3;
            }
            if constexpr (kMTiles == 2) {
                s_g[wn][wk][g + 16][2 * t] = cg4;
                s_g[wn][wk][g + 16][2 * t + 1] = cg5;
                s_g[wn][wk][g + 24][2 * t] = cg6;
                s_g[wn][wk][g + 24][2 * t + 1] = cg7;
                s_u[wn][wk][g + 16][2 * t] = cu4;
                s_u[wn][wk][g + 16][2 * t + 1] = cu5;
                s_u[wn][wk][g + 24][2 * t] = cu6;
                s_u[wn][wk][g + 24][2 * t + 1] = cu7;
            }
        }
        q4::engine::pdl_trigger_launch();
        __syncthreads();
        if (warp_active) {
            const int group_tid = wk * 32 + lane;
            constexpr int group_threads = kWarpsK * 32;
            constexpr int total_pairs = (kRows * 8) / 2;
            for (int pidx = group_tid; pidx < total_pairs; pidx += group_threads) {
                const int rm = pidx >> 2;
                const int rn = (pidx & 3) << 1;
                if (rm < m && n_base + rn < n) {
                    float2 sum_g = *reinterpret_cast<const float2*>(&s_g[wn][0][rm][rn]);
                    float2 sum_u = *reinterpret_cast<const float2*>(&s_u[wn][0][rm][rn]);
                    #pragma unroll
                    for (int kw = 1; kw < kWarpsK; ++kw) {
                        const float2 vg = *reinterpret_cast<const float2*>(&s_g[wn][kw][rm][rn]);
                        const float2 vu = *reinterpret_cast<const float2*>(&s_u[wn][kw][rm][rn]);
                        sum_g.x += vg.x; sum_g.y += vg.y;
                        sum_u.x += vu.x; sum_u.y += vu.y;
                    }
                    store_bf16_pair(
                        out, m, n, rm, n_base + rn,
                        swiglu_f32_from_accs(sum_g.x, sum_u.x),
                        swiglu_f32_from_accs(sum_g.y, sum_u.y));
                }
            }
        }
    }
}

// M > 32 tiled shared-memory fused gate + up + SwiGLU HMMA kernel.
// Tile: BM=64, BN=(kWarpsN*16) [32 or 64], BK=32 with 3-stage cp.async X and 2-stage
// swizzled gate/up SMEM (20 KiB for BN=32 -> 4 CTAs/SM; 28 KiB for BN=64 -> 3 CTAs/SM).
// Single __syncthreads() per BK=32 step, interleaved fast FP8->BF16 scaled dequantization,
// and optional Split-K (strict FP32 gate/up reduction + SwiGLU in Stage 2).
template <int kWarpsN, bool kSplitK>
__global__ __launch_bounds__(2 * kWarpsN * 32, (kWarpsN == 2) ? 4 : 3)
void hy41_fp8_gate_up_swiglu_tiled_tc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate_fp8,
    const __nv_bfloat16* __restrict__ w_gate_scale,
    const uint8_t* __restrict__ w_up_fp8,
    const __nv_bfloat16* __restrict__ w_up_scale,
    __nv_bfloat16* __restrict__ out,
    int m,
    int n,
    int k,
    int scale_cols,
    int base_k32,
    int rem_k32) {
    static_assert(kWarpsN == 2 || kWarpsN == 4);
    constexpr int kBM = 64;
    constexpr int kBN = kWarpsN * 16; // 32 or 64
    constexpr int kThreads = 2 * kWarpsN * 32; // 128 or 256
    constexpr int kWM = 32;
    constexpr int kWN = 16;

    __shared__ uint4 ax[3][kBM * 4];
    __shared__ uint4 bw_g[2][kBN * 4];
    __shared__ uint4 bw_u[2][kBN * 4];

    const int m0 = static_cast<int>(blockIdx.x) * kBM;
    const int n0 = static_cast<int>(blockIdx.y) * kBN;
    if (m0 >= m || n0 >= n) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int k32_begin =
        kSplitK ? (static_cast<int>(blockIdx.z) * base_k32 +
                   (static_cast<int>(blockIdx.z) < rem_k32 ? static_cast<int>(blockIdx.z) : rem_k32))
                : 0;
    const int k32_count =
        kSplitK ? (base_k32 + (static_cast<int>(blockIdx.z) < rem_k32 ? 1 : 0))
                : (k >> 5);
    const int ko_start = k32_begin << 5;
    const int ko_end = (k32_begin + k32_count) << 5;
    if (ko_start >= ko_end) {
        q4::engine::pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = (kWarpsN == 2 ? (warp >> 1) : (warp >> 2)) * kWM;
    const int wn = (kWarpsN == 2 ? (warp & 1) : (warp & 3)) * kWN;

    // All kBN (32 or 64) rows in [n0, n0 + kBN) belong to one 128-row scale block (n0 >> 7).
    const size_t scale_row_off =
        static_cast<size_t>(n0 >> 7) * static_cast<size_t>(scale_cols);
    const size_t k_sz = static_cast<size_t>(k);

    // 4 threads per row x 8 FP8 bytes/thread = 32 bytes/row (1 exact 32B sector per row).
    const int w_row_local = tid >> 2;  // 0..31 (kWarpsN=2) or 0..63 (kWarpsN=4)
    const int w_chunk = tid & 3;       // 0..3
    const int w_byte_off = w_chunk << 3;
    const int swz_w = index_swz32(w_row_local, w_chunk);

    const int gn = n0 + w_row_local;
    const bool valid_w = (gn < n);
    const size_t w_base_off =
        valid_w ? (static_cast<size_t>(gn) * k_sz + static_cast<size_t>(w_byte_off)) : 0u;
    const uint8_t* wg_ptr = w_gate_fp8 + w_base_off;
    const uint8_t* wu_ptr = w_up_fp8 + w_base_off;
    const __nv_bfloat16* wg_sc_row = w_gate_scale + scale_row_off;
    const __nv_bfloat16* wu_sc_row = w_up_scale + scale_row_off;

    uint2 pack_g0{0, 0};
    uint2 pack_u0{0, 0};
    if (valid_w) {
        pack_g0 = ld_na_64b_u2(wg_ptr + ko_start);
        pack_u0 = ld_na_64b_u2(wu_ptr + ko_start);
    }
    const float sg0 = load_bf16_ro_f32(wg_sc_row + static_cast<size_t>(ko_start >> 7));
    const float su0 = load_bf16_ro_f32(wu_sc_row + static_cast<size_t>(ko_start >> 7));

    q4::engine::pdl_wait_primary();

    stage_x_32_cpasync<kBM, kThreads>(x, m, k, ax[0], m0, ko_start);
    bw_g[0][swz_w] = cvt_e4m3x8_scaled_to_bf16_u4_fast(pack_g0.x, pack_g0.y, make_scale112_bf2(sg0));
    bw_u[0][swz_w] = cvt_e4m3x8_scaled_to_bf16_u4_fast(pack_u0.x, pack_u0.y, make_scale112_bf2(su0));

    uint2 pack_g_cur{0, 0};
    uint2 pack_u_cur{0, 0};
    float sg_cur = 0.0f;
    float su_cur = 0.0f;
    if (ko_start + 32 < ko_end) {
        stage_x_32_cpasync<kBM, kThreads>(x, m, k, ax[1], m0, ko_start + 32);
        if (valid_w) {
            pack_g_cur = ld_na_64b_u2(wg_ptr + (ko_start + 32));
            pack_u_cur = ld_na_64b_u2(wu_ptr + (ko_start + 32));
        }
        const size_t sc_next = static_cast<size_t>((ko_start + 32) >> 7);
        sg_cur = load_bf16_ro_f32(wg_sc_row + sc_next);
        su_cur = load_bf16_ro_f32(wu_sc_row + sc_next);
    } else {
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();

    float cg[2][2][4];
    float cu[2][2][4];
    #pragma unroll
    for (int r_i = 0; r_i < 2; ++r_i) {
        #pragma unroll
        for (int j_i = 0; j_i < 2; ++j_i) {
            cg[r_i][j_i][0] = 0.0f; cg[r_i][j_i][1] = 0.0f;
            cg[r_i][j_i][2] = 0.0f; cg[r_i][j_i][3] = 0.0f;
            cu[r_i][j_i][0] = 0.0f; cu[r_i][j_i][1] = 0.0f;
            cu[r_i][j_i][2] = 0.0f; cu[r_i][j_i][3] = 0.0f;
        }
    }

    const int a_row0 = wm + (lane & 15);
    const int a_row1 = wm + 16 + (lane & 15);
    const int a_c0 = (lane >> 4);
    const int a_c1 = 2 + (lane >> 4);
    const int b_row = wn + 8 * (lane >> 4) + (lane & 7);
    const int b_c0 = (lane >> 3) & 1;
    const int b_c1 = 2 + ((lane >> 3) & 1);

    int stage = 0;
    int b = 0;
    #pragma unroll 1
    for (int ko = ko_start; ko < ko_end; ko += 32) {
        const int next1 = ko + 32;
        const int next2 = ko + 64;
        const int stage_next2 = (stage == 0) ? 2 : (stage - 1);

        uint2 pack_g_next{0, 0};
        uint2 pack_u_next{0, 0};
        float sg_next = 0.0f;
        float su_next = 0.0f;
        if (next2 < ko_end) {
            stage_x_32_cpasync<kBM, kThreads>(x, m, k, ax[stage_next2], m0, next2);
            if (valid_w) {
                pack_g_next = ld_na_64b_u2(wg_ptr + next2);
                pack_u_next = ld_na_64b_u2(wu_ptr + next2);
            }
            const size_t sc_next2 = static_cast<size_t>(next2 >> 7);
            sg_next = load_bf16_ro_f32(wg_sc_row + sc_next2);
            su_next = load_bf16_ro_f32(wu_sc_row + sc_next2);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        const bool has_next = (next1 < ko_end);
        const uint32_t sg112 = make_scale112_bf2(sg_cur);
        const uint32_t su112 = make_scale112_bf2(su_cur);

        // k_sub = 0 (u = 0)
        {
            uint4 a0, a1, vg, vu;
            q4::engine::ldmatrix_x4_b16(
                a0.x, a0.y, a0.z, a0.w, ax[stage] + index_swz32(a_row0, a_c0));
            q4::engine::ldmatrix_x4_b16(
                a1.x, a1.y, a1.z, a1.w, ax[stage] + index_swz32(a_row1, a_c0));
            const int b_swz0 = index_swz32(b_row, b_c0);
            q4::engine::ldmatrix_x4_b16(vg.x, vg.y, vg.z, vg.w, bw_g[b] + b_swz0);
            q4::engine::ldmatrix_x4_b16(vu.x, vu.y, vu.z, vu.w, bw_u[b] + b_swz0);

            q4::engine::mma_m16n8k16_bf16_f32(cg[0][0][0], cg[0][0][1], cg[0][0][2], cg[0][0][3],
                                              a0.x, a0.y, a0.z, a0.w, vg.x, vg.y);
            q4::engine::mma_m16n8k16_bf16_f32(cg[0][1][0], cg[0][1][1], cg[0][1][2], cg[0][1][3],
                                              a0.x, a0.y, a0.z, a0.w, vg.z, vg.w);
            q4::engine::mma_m16n8k16_bf16_f32(cg[1][0][0], cg[1][0][1], cg[1][0][2], cg[1][0][3],
                                              a1.x, a1.y, a1.z, a1.w, vg.x, vg.y);
            q4::engine::mma_m16n8k16_bf16_f32(cg[1][1][0], cg[1][1][1], cg[1][1][2], cg[1][1][3],
                                              a1.x, a1.y, a1.z, a1.w, vg.z, vg.w);
            if (has_next) {
                bw_g[b ^ 1][swz_w] =
                    cvt_e4m3x8_scaled_to_bf16_u4_fast(pack_g_cur.x, pack_g_cur.y, sg112);
            }
            q4::engine::mma_m16n8k16_bf16_f32(cu[0][0][0], cu[0][0][1], cu[0][0][2], cu[0][0][3],
                                              a0.x, a0.y, a0.z, a0.w, vu.x, vu.y);
            q4::engine::mma_m16n8k16_bf16_f32(cu[0][1][0], cu[0][1][1], cu[0][1][2], cu[0][1][3],
                                              a0.x, a0.y, a0.z, a0.w, vu.z, vu.w);
            q4::engine::mma_m16n8k16_bf16_f32(cu[1][0][0], cu[1][0][1], cu[1][0][2], cu[1][0][3],
                                              a1.x, a1.y, a1.z, a1.w, vu.x, vu.y);
            q4::engine::mma_m16n8k16_bf16_f32(cu[1][1][0], cu[1][1][1], cu[1][1][2], cu[1][1][3],
                                              a1.x, a1.y, a1.z, a1.w, vu.z, vu.w);
        }

        // k_sub = 1 (u = 2)
        {
            uint4 a0, a1, vg, vu;
            q4::engine::ldmatrix_x4_b16(
                a0.x, a0.y, a0.z, a0.w, ax[stage] + index_swz32(a_row0, a_c1));
            q4::engine::ldmatrix_x4_b16(
                a1.x, a1.y, a1.z, a1.w, ax[stage] + index_swz32(a_row1, a_c1));
            const int b_swz1 = index_swz32(b_row, b_c1);
            q4::engine::ldmatrix_x4_b16(vg.x, vg.y, vg.z, vg.w, bw_g[b] + b_swz1);
            q4::engine::ldmatrix_x4_b16(vu.x, vu.y, vu.z, vu.w, bw_u[b] + b_swz1);

            q4::engine::mma_m16n8k16_bf16_f32(cg[0][0][0], cg[0][0][1], cg[0][0][2], cg[0][0][3],
                                              a0.x, a0.y, a0.z, a0.w, vg.x, vg.y);
            q4::engine::mma_m16n8k16_bf16_f32(cg[0][1][0], cg[0][1][1], cg[0][1][2], cg[0][1][3],
                                              a0.x, a0.y, a0.z, a0.w, vg.z, vg.w);
            q4::engine::mma_m16n8k16_bf16_f32(cg[1][0][0], cg[1][0][1], cg[1][0][2], cg[1][0][3],
                                              a1.x, a1.y, a1.z, a1.w, vg.x, vg.y);
            q4::engine::mma_m16n8k16_bf16_f32(cg[1][1][0], cg[1][1][1], cg[1][1][2], cg[1][1][3],
                                              a1.x, a1.y, a1.z, a1.w, vg.z, vg.w);
            if (has_next) {
                bw_u[b ^ 1][swz_w] =
                    cvt_e4m3x8_scaled_to_bf16_u4_fast(pack_u_cur.x, pack_u_cur.y, su112);
            }
            q4::engine::mma_m16n8k16_bf16_f32(cu[0][0][0], cu[0][0][1], cu[0][0][2], cu[0][0][3],
                                              a0.x, a0.y, a0.z, a0.w, vu.x, vu.y);
            q4::engine::mma_m16n8k16_bf16_f32(cu[0][1][0], cu[0][1][1], cu[0][1][2], cu[0][1][3],
                                              a0.x, a0.y, a0.z, a0.w, vu.z, vu.w);
            q4::engine::mma_m16n8k16_bf16_f32(cu[1][0][0], cu[1][0][1], cu[1][0][2], cu[1][0][3],
                                              a1.x, a1.y, a1.z, a1.w, vu.x, vu.y);
            q4::engine::mma_m16n8k16_bf16_f32(cu[1][1][0], cu[1][1][1], cu[1][1][2], cu[1][1][3],
                                              a1.x, a1.y, a1.z, a1.w, vu.z, vu.w);
        }

        pack_g_cur = pack_g_next;
        pack_u_cur = pack_u_next;
        sg_cur = sg_next;
        su_cur = su_next;

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        stage = (stage == 2) ? 0 : (stage + 1);
        b ^= 1;
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");
    q4::engine::pdl_trigger_launch();

    const int g = lane >> 2;
    const int t = lane & 3;
    if constexpr (kSplitK) {
        // Interleaved float2(gate, up) per (s, row, col) inside static g_fp8_splitk_partials.
        float2* dst_split = reinterpret_cast<float2*>(g_fp8_splitk_partials) +
                            static_cast<size_t>(blockIdx.z) * static_cast<size_t>(m) *
                                static_cast<size_t>(n);
        const size_t n_sz = static_cast<size_t>(n);
        #pragma unroll
        for (int r_i = 0; r_i < 2; ++r_i) {
            const int rm0 = m0 + wm + r_i * 16 + g;
            const int rm1 = rm0 + 8;
            #pragma unroll
            for (int j_i = 0; j_i < 2; ++j_i) {
                const int cn = n0 + wn + j_i * 8 + t * 2;
                if (rm0 < m) {
                    if (cn < n) {
                        dst_split[static_cast<size_t>(rm0) * n_sz + static_cast<size_t>(cn)] =
                            make_float2(cg[r_i][j_i][0], cu[r_i][j_i][0]);
                    }
                    if (cn + 1 < n) {
                        dst_split[static_cast<size_t>(rm0) * n_sz + static_cast<size_t>(cn + 1)] =
                            make_float2(cg[r_i][j_i][1], cu[r_i][j_i][1]);
                    }
                }
                if (rm1 < m) {
                    if (cn < n) {
                        dst_split[static_cast<size_t>(rm1) * n_sz + static_cast<size_t>(cn)] =
                            make_float2(cg[r_i][j_i][2], cu[r_i][j_i][2]);
                    }
                    if (cn + 1 < n) {
                        dst_split[static_cast<size_t>(rm1) * n_sz + static_cast<size_t>(cn + 1)] =
                            make_float2(cg[r_i][j_i][3], cu[r_i][j_i][3]);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int r_i = 0; r_i < 2; ++r_i) {
            const int rm = m0 + wm + r_i * 16 + g;
            #pragma unroll
            for (int j_i = 0; j_i < 2; ++j_i) {
                const int cn = n0 + wn + j_i * 8 + t * 2;
                store_bf16_pair(
                    out, m, n, rm, cn,
                    swiglu_f32_from_accs(cg[r_i][j_i][0], cu[r_i][j_i][0]),
                    swiglu_f32_from_accs(cg[r_i][j_i][1], cu[r_i][j_i][1]));
                store_bf16_pair(
                    out, m, n, rm + 8, cn,
                    swiglu_f32_from_accs(cg[r_i][j_i][2], cu[r_i][j_i][2]),
                    swiglu_f32_from_accs(cg[r_i][j_i][3], cu[r_i][j_i][3]));
            }
        }
    }
}

// Fused Split-K FP32 gate/up reduction + SwiGLU activation kernel (Stage 2) with PDL.
__global__ __launch_bounds__(256, 4)
void hy41_fp8_gate_up_swiglu_splitk_reduce_kernel(
    __nv_bfloat16* __restrict__ out,
    uint32_t total,
    int splits) {
    q4::engine::pdl_wait_primary();

    const float2* src = reinterpret_cast<const float2*>(g_fp8_splitk_partials);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const size_t total_sz = static_cast<size_t>(total);

    const bool vec2_ok = ((total & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);
    if (vec2_ok) {
        const uint32_t total_v2 = total >> 1;
        #pragma unroll 1
        for (uint32_t idx = tid; idx < total_v2; idx += stride) {
            const size_t elem = static_cast<size_t>(idx) << 1;
            const float4 init = *reinterpret_cast<const float4*>(src + elem);
            float g0 = init.x, u0 = init.y, g1 = init.z, u1 = init.w;
            #pragma unroll 1
            for (int s = 1; s < splits; ++s) {
                const float4 v = *reinterpret_cast<const float4*>(
                    src + static_cast<size_t>(s) * total_sz + elem);
                g0 += v.x;
                u0 += v.y;
                g1 += v.z;
                u1 += v.w;
            }
            *reinterpret_cast<__nv_bfloat162*>(out + elem) = __floats2bfloat162_rn(
                swiglu_f32_from_accs(g0, u0), swiglu_f32_from_accs(g1, u1));
        }
    } else {
        #pragma unroll 1
        for (uint32_t elem = tid; elem < total; elem += stride) {
            float2 sum = src[elem];
            #pragma unroll 1
            for (int s = 1; s < splits; ++s) {
                const float2 v = src[static_cast<size_t>(s) * total_sz + static_cast<size_t>(elem)];
                sum.x += v.x;
                sum.y += v.y;
            }
            out[elem] = __float2bfloat16_rn(swiglu_f32_from_accs(sum.x, sum.y));
        }
    }

    q4::engine::pdl_trigger_launch();
}

// General fallback fused gate + up + SwiGLU kernel for arbitrary shapes and alignment.
__global__ __launch_bounds__(128, 4) void hy41_fp8_gate_up_swiglu_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate_fp8,
    const __nv_bfloat16* __restrict__ w_gate_scale,
    const uint8_t* __restrict__ w_up_fp8,
    const __nv_bfloat16* __restrict__ w_up_scale,
    __nv_bfloat16* __restrict__ out,
    int m,
    int n,
    int k,
    int scale_cols) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int row_m = static_cast<int>(blockIdx.y);
    if (row >= n || row_m >= m) {
        return;
    }

    const size_t k_sz = static_cast<size_t>(k);
    const __nv_bfloat16* xm = x + static_cast<size_t>(row_m) * k_sz;
    const uint8_t* wg_row = w_gate_fp8 + static_cast<size_t>(row) * k_sz;
    const uint8_t* wu_row = w_up_fp8 + static_cast<size_t>(row) * k_sz;
    const size_t scale_row_off =
        static_cast<size_t>(row >> 7) * static_cast<size_t>(scale_cols);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk_c = 0; blk_c < k; blk_c += 128) {
        const size_t sc_off = scale_row_off + static_cast<size_t>(blk_c >> 7);
        const float sg = load_bf16_ro_f32(w_gate_scale + sc_off);
        const float su = load_bf16_ro_f32(w_up_scale + sc_off);
        const int blk_len = (k - blk_c < 128) ? (k - blk_c) : 128;
        float bg = 0.0f;
        float bu = 0.0f;
        for (int off = lane; off < blk_len; off += 32) {
            const int c = blk_c + off;
            const float xv = __bfloat162float(xm[c]);
            bg = fmaf(xv, q4::engine::cvt_e4m3_to_f32_dev(__ldg(wg_row + c)), bg);
            bu = fmaf(xv, q4::engine::cvt_e4m3_to_f32_dev(__ldg(wu_row + c)), bu);
        }
        acc_g = fmaf(bg, sg, acc_g);
        acc_u = fmaf(bu, su, acc_u);
    }

    acc_g = q4::engine::warp_reduce_sum_f32(acc_g);
    acc_u = q4::engine::warp_reduce_sum_f32(acc_u);
    if (lane == 0) {
        out[static_cast<size_t>(row_m) * static_cast<size_t>(n) + static_cast<size_t>(row)] =
            __float2bfloat16_rn(swiglu_f32_from_accs(acc_g, acc_u));
    }
}

// ============================================================================
// Host dispatch helpers
// ============================================================================

template <int kMTile>
void dispatch_gemv_m1_4_u4(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int n,
    int k,
    int scale_cols,
    int eff_sms,
    cudaStream_t stream) {
    const int n_pairs = (n + 1) / 2;
    const int k_blocks = (k + 127) / 128;
    constexpr int kMinBlk = (kMTile <= 2) ? 4 : 2;

    if (n_pairs >= 16 * eff_sms) {
        const unsigned int grid_x = static_cast<unsigned int>((n_pairs + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemv_m1_4_u4_kernel<kMTile, 4, 1, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, n, k, scale_cols);
    } else if (k_blocks >= 16) {
        // Wide-K / small-N (e.g. o_proj [3072, 16384]): 4 cooperative K-warps per row-pair.
        const unsigned int grid_x = static_cast<unsigned int>(n_pairs);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemv_m1_4_u4_kernel<kMTile, 1, 4, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, n, k, scale_cols);
    } else if (k_blocks >= 8) {
        const unsigned int grid_x = static_cast<unsigned int>((n_pairs + 1) / 2);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemv_m1_4_u4_kernel<kMTile, 2, 2, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, n, k, scale_cols);
    } else {
        const unsigned int grid_x = static_cast<unsigned int>((n_pairs + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemv_m1_4_u4_kernel<kMTile, 4, 1, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, n, k, scale_cols);
    }
}

template <int kMTiles, bool kM8Only>
void dispatch_smallm_tc(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    int scale_cols,
    int eff_sms,
    cudaStream_t stream) {
    const int n_tiles = (n + 7) / 8;
    const int k_blocks = k >> 7;
    constexpr int kMinBlk128 = (kMTiles == 1) ? 3 : 2;
    constexpr int kMinBlk256 = 2;

    if (n_tiles >= 16 * eff_sms) {
        const unsigned int grid_x = static_cast<unsigned int>((n_tiles + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_smallm_tc_kernel<kMTiles, 4, 1, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, m, n, k, scale_cols);
    } else if (n_tiles <= 512 && k_blocks >= 32) {
        // Wide-K / small-N (e.g. o_proj [3072, 8192/16384], mlp_down [3072, 9216]).
        const unsigned int grid_x = static_cast<unsigned int>(n_tiles);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_smallm_tc_kernel<kMTiles, 1, 8, kMinBlk256, kM8Only>,
            dim3(grid_x), dim3(256), stream,
            x, w_fp8, w_scale, y, m, n, k, scale_cols);
    } else if (n_tiles <= 1536 && k_blocks >= 8) {
        const unsigned int grid_x = static_cast<unsigned int>(n_tiles);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_smallm_tc_kernel<kMTiles, 1, 4, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, m, n, k, scale_cols);
    } else if (k_blocks >= 4) {
        const unsigned int grid_x = static_cast<unsigned int>((n_tiles + 1) / 2);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_smallm_tc_kernel<kMTiles, 2, 2, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, m, n, k, scale_cols);
    } else {
        const unsigned int grid_x = static_cast<unsigned int>((n_tiles + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_smallm_tc_kernel<kMTiles, 4, 1, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_fp8, w_scale, y, m, n, k, scale_cols);
    }
}

template <int kMTile>
void dispatch_gate_up_swiglu_gemv_u4(
    const __nv_bfloat16* x,
    const uint8_t* w_gate_fp8,
    const __nv_bfloat16* w_gate_scale,
    const uint8_t* w_up_fp8,
    const __nv_bfloat16* w_up_scale,
    __nv_bfloat16* out,
    int n,
    int k,
    int scale_cols,
    int eff_sms,
    cudaStream_t stream) {
    const int k_blocks = (k + 127) / 128;
    constexpr int kMinBlk = (kMTile <= 2) ? 4 : 2;
    if (n >= 16 * eff_sms) {
        const unsigned int grid_x = static_cast<unsigned int>((n + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_gemv_u4_kernel<kMTile, 4, 1, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, n, k, scale_cols);
    } else if (k_blocks >= 16) {
        const unsigned int grid_x = static_cast<unsigned int>(n);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_gemv_u4_kernel<kMTile, 1, 4, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, n, k, scale_cols);
    } else if (k_blocks >= 8) {
        const unsigned int grid_x = static_cast<unsigned int>((n + 1) / 2);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_gemv_u4_kernel<kMTile, 2, 2, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, n, k, scale_cols);
    } else {
        const unsigned int grid_x = static_cast<unsigned int>((n + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_gemv_u4_kernel<kMTile, 4, 1, kMinBlk>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, n, k, scale_cols);
    }
}

template <int kMTiles, bool kM8Only>
void dispatch_gate_up_swiglu_smallm_tc(
    const __nv_bfloat16* x,
    const uint8_t* w_gate_fp8,
    const __nv_bfloat16* w_gate_scale,
    const uint8_t* w_up_fp8,
    const __nv_bfloat16* w_up_scale,
    __nv_bfloat16* out,
    int m,
    int n,
    int k,
    int scale_cols,
    int eff_sms,
    cudaStream_t stream) {
    const int n_tiles = (n + 7) / 8;
    const int k_blocks = k >> 7;
    constexpr int kMinBlk128 = (kMTiles == 1) ? 2 : 1;

    if (n_tiles >= 16 * eff_sms) {
        const unsigned int grid_x = static_cast<unsigned int>((n_tiles + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_smallm_tc_kernel<kMTiles, 4, 1, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, m, n, k, scale_cols);
    } else if (n_tiles <= 1536 && k_blocks >= 8) {
        const unsigned int grid_x = static_cast<unsigned int>(n_tiles);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_smallm_tc_kernel<kMTiles, 1, 4, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, m, n, k, scale_cols);
    } else if (k_blocks >= 4) {
        const unsigned int grid_x = static_cast<unsigned int>((n_tiles + 1) / 2);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_smallm_tc_kernel<kMTiles, 2, 2, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, m, n, k, scale_cols);
    } else {
        const unsigned int grid_x = static_cast<unsigned int>((n_tiles + 3) / 4);
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gate_up_swiglu_smallm_tc_kernel<kMTiles, 4, 1, kMinBlk128, kM8Only>,
            dim3(grid_x), dim3(128), stream,
            x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, m, n, k, scale_cols);
    }
}

void launch_hy41_fp8_general_chunked(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    int scale_cols,
    cudaStream_t stream) {
    const unsigned int n_blocks = static_cast<unsigned int>((n + 3) / 4);
    const unsigned int m_blocks = static_cast<unsigned int>((m + 3) / 4);
    hy41_fp8_gemv_general_kernel<<<dim3(n_blocks, m_blocks), dim3(128), 0, stream>>>(
        x, w_fp8, w_scale, y, m, n, k, scale_cols);
    Q4_CHECK_CUDA_LAUNCH();
}

// Compute SM wave efficiency for a given CTA count on eff_sms SMs.
inline double fp8_wave_efficiency(int ctas, int eff_sms) noexcept {
    if (ctas <= 0 || eff_sms <= 0) {
        return 0.0;
    }
    if (ctas < eff_sms) {
        return static_cast<double>(ctas) / static_cast<double>(eff_sms);
    }
    const int waves = (ctas + eff_sms - 1) / eff_sms;
    return static_cast<double>(ctas) / static_cast<double>(waves * eff_sms);
}

// Pick Split-K factor maximizing SM occupancy and avoiding small tail waves.
inline int choose_wave_aware_split_k(
    int base_ctas,
    int k_units,
    int min_units_per_split,
    int eff_sms,
    int max_sk_by_buf,
    int max_sk_cap = 8) noexcept {
    const int max_by_k = (min_units_per_split > 0) ? (k_units / min_units_per_split) : k_units;
    const int max_sk = std::min({max_sk_cap, max_by_k, max_sk_by_buf});
    if (max_sk <= 1) {
        return 1;
    }
    const double base_eff = fp8_wave_efficiency(base_ctas, eff_sms);
    if (base_ctas >= 2 * eff_sms && base_eff >= 0.85) {
        return 1;
    }

    int best_sk = 1;
    double best_score = base_eff;
    for (int sk = 2; sk <= max_sk; ++sk) {
        const int ctas = base_ctas * sk;
        double score = fp8_wave_efficiency(ctas, eff_sms);
        if (base_ctas < eff_sms && ctas >= 2 * eff_sms) {
            score += 0.12;
        }
        score -= (0.015 + 0.008 * static_cast<double>(sk - 2));
        if (score > best_score + 1e-6) {
            best_score = score;
            best_sk = sk;
        }
    }
    return best_sk;
}

inline void launch_fp8_splitk_reduce(
    const float* partials,
    __nv_bfloat16* y,
    int m,
    int n,
    int splits,
    cudaStream_t stream) {
    const uint32_t total = static_cast<uint32_t>(static_cast<int64_t>(m) * static_cast<int64_t>(n));
    const bool vec4_ok = ((total & 3u) == 0u) && is_aligned(y, 8);
    const uint32_t work_items = vec4_ok ? (total >> 2) : total;
    const unsigned int blocks = static_cast<unsigned int>(
        std::max<uint32_t>(1u, std::min<uint32_t>(65535u, (work_items + 255u) / 256u)));
    q4::engine::launch_pdl_kernel_ex(
        hy41_fp8_splitk_reduce_kernel,
        dim3(blocks), dim3(256), stream,
        partials, y, total, splits);
}

inline void launch_fp8_gate_up_swiglu_splitk_reduce(
    __nv_bfloat16* out,
    int m,
    int n,
    int splits,
    cudaStream_t stream) {
    const uint32_t total = static_cast<uint32_t>(static_cast<int64_t>(m) * static_cast<int64_t>(n));
    const bool vec2_ok = ((total & 1u) == 0u) && is_aligned(out, 4);
    const uint32_t work_items = vec2_ok ? (total >> 1) : total;
    const unsigned int blocks = static_cast<unsigned int>(
        std::max<uint32_t>(1u, std::min<uint32_t>(65535u, (work_items + 255u) / 256u)));
    q4::engine::launch_pdl_kernel_ex(
        hy41_fp8_gate_up_swiglu_splitk_reduce_kernel,
        dim3(blocks), dim3(256), stream,
        out, total, splits);
}

inline void resolve_aligned_workspace(
    void* workspace,
    size_t workspace_bytes,
    void*& aligned_ws,
    size_t& avail_ws_bytes) noexcept {
    aligned_ws = nullptr;
    avail_ws_bytes = 0;
    if (workspace != nullptr && workspace_bytes > 0) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(workspace);
        const uintptr_t aligned =
            (base + kHy41Fp8WorkspaceAlign - 1) &
            ~(static_cast<uintptr_t>(kHy41Fp8WorkspaceAlign) - 1);
        const size_t pad = static_cast<size_t>(aligned - base);
        if (workspace_bytes > pad) {
            aligned_ws = reinterpret_cast<void*>(aligned);
            avail_ws_bytes = workspace_bytes - pad;
        }
    }
}

template <int kBM>
void dispatch_medm_regb(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    int scale_cols,
    int eff_sms,
    void* aligned_ws,
    size_t avail_ws_bytes,
    cudaStream_t stream) {
    const int grid_n = (n + 31) / 32;
    const int k_blocks = k >> 7;
    const size_t mn = static_cast<size_t>(m) * static_cast<size_t>(n);
    const size_t ws_floats = avail_ws_bytes / sizeof(float);
    const bool use_ws = (aligned_ws != nullptr && ws_floats > kHy41Fp8StaticSplitKFloats);
    const size_t cap_floats = use_ws ? ws_floats : kHy41Fp8StaticSplitKFloats;
    const int max_sk_by_buf = (mn > 0) ? static_cast<int>(cap_floats / mn) : 1;

    const int split_k = choose_wave_aware_split_k(
        grid_n, k_blocks, /*min_units_per_split=*/4, eff_sms, max_sk_by_buf, /*max_sk_cap=*/8);

    if (split_k > 1) {
        const size_t req_floats = static_cast<size_t>(split_k) * mn;
        float* partials = (req_floats <= kHy41Fp8StaticSplitKFloats)
                              ? nullptr
                              : static_cast<float*>(aligned_ws);
        const int base_kb = k_blocks / split_k;
        const int rem_kb = k_blocks % split_k;
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_medm_regb_kernel<kBM, true>,
            dim3(static_cast<unsigned int>(grid_n), 1u, static_cast<unsigned int>(split_k)),
            dim3(128), stream,
            x, w_fp8, w_scale, y, partials, m, n, k, scale_cols, base_kb, rem_kb);
        launch_fp8_splitk_reduce(partials, y, m, n, split_k, stream);
    } else {
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_medm_regb_kernel<kBM, false>,
            dim3(static_cast<unsigned int>(grid_n)),
            dim3(128), stream,
            x, w_fp8, w_scale, y, static_cast<float*>(nullptr),
            m, n, k, scale_cols, k_blocks, 0);
    }
}

void dispatch_tiled_64x64(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    int scale_cols,
    int eff_sms,
    void* aligned_ws,
    size_t avail_ws_bytes,
    cudaStream_t stream) {
    const int grid_m = (m + 63) / 64;
    const int grid_n = (n + 63) / 64;
    const int base_ctas = grid_m * grid_n;
    const int k32_units = k >> 5;
    const size_t mn = static_cast<size_t>(m) * static_cast<size_t>(n);
    const size_t ws_floats = avail_ws_bytes / sizeof(float);
    const bool use_ws = (aligned_ws != nullptr && ws_floats > kHy41Fp8StaticSplitKFloats);
    const size_t cap_floats = use_ws ? ws_floats : kHy41Fp8StaticSplitKFloats;
    const int max_sk_by_buf = (mn > 0) ? static_cast<int>(cap_floats / mn) : 1;

    const int split_k = choose_wave_aware_split_k(
        base_ctas, k32_units, /*min_units_per_split=*/4, eff_sms, max_sk_by_buf, /*max_sk_cap=*/8);

    if (split_k > 1) {
        const size_t req_floats = static_cast<size_t>(split_k) * mn;
        float* partials = (req_floats <= kHy41Fp8StaticSplitKFloats)
                              ? nullptr
                              : static_cast<float*>(aligned_ws);
        const int base_k32 = k32_units / split_k;
        const int rem_k32 = k32_units % split_k;
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_tiled_64x64_kernel<true>,
            dim3(static_cast<unsigned int>(grid_m),
                 static_cast<unsigned int>(grid_n),
                 static_cast<unsigned int>(split_k)),
            dim3(128), stream,
            x, w_fp8, w_scale, y, partials, m, n, k, scale_cols, base_k32, rem_k32);
        launch_fp8_splitk_reduce(partials, y, m, n, split_k, stream);
    } else {
        q4::engine::launch_pdl_kernel_ex(
            hy41_fp8_gemm_tiled_64x64_kernel<false>,
            dim3(static_cast<unsigned int>(grid_m), static_cast<unsigned int>(grid_n)),
            dim3(128), stream,
            x, w_fp8, w_scale, y, static_cast<float*>(nullptr),
            m, n, k, scale_cols, k32_units, 0);
    }
}

template <typename KernelFn, typename... Args>
inline void launch_fp8_pdl_smem_ex(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    Args... args) {
    if (dynamic_smem_bytes > 49152u) {
        static std::atomic<size_t> configured{0};
        if (configured.load(std::memory_order_acquire) < dynamic_smem_bytes) {
            Q4_CHECK(cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(dynamic_smem_bytes)));
            configured.store(dynamic_smem_bytes, std::memory_order_release);
        }
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dynamic_smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    Q4_CHECK(cudaLaunchKernelEx(&cfg, fn, args...));
}

template <int kBN, int kStages, int kThreads>
bool try_dispatch_prefill_bk64_streamk(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    int scale_cols,
    int eff_sms,
    void* aligned_ws,
    size_t avail_ws_bytes,
    cudaStream_t stream) {
    if ((k & 63) != 0) {
        return false;
    }
    const uint32_t k64 = static_cast<uint32_t>(k >> 6);
    if (k64 < 2u) {
        return false;
    }
    const uint32_t grid_m = static_cast<uint32_t>((m + 127) / 128);
    const uint32_t grid_n = static_cast<uint32_t>((n + kBN - 1) / kBN);
    const uint64_t num_tiles_u64 = static_cast<uint64_t>(grid_m) * static_cast<uint64_t>(grid_n);
    const uint64_t total_units_u64 = num_tiles_u64 * static_cast<uint64_t>(k64);
    if (num_tiles_u64 == 0u || total_units_u64 > 0x7FFFFFFFull) {
        return false;
    }
    const uint32_t num_tiles = static_cast<uint32_t>(num_tiles_u64);
    const uint32_t total_units = static_cast<uint32_t>(total_units_u64);

    // 1 CTA/SM for 128x256 (96 KiB SMEM, 256 thr); 2 CTAs/SM for 128x128 (48 KiB SMEM, 128 thr).
    const uint32_t target_p = static_cast<uint32_t>(
        std::max(1, ((kBN == 256) ? 1 : 2) * eff_sms));
    const uint32_t num_ctas = std::min(target_p, total_units);
    if (num_ctas <= 1u) {
        return false;
    }

    constexpr size_t kTileElems = size_t{128} * static_cast<size_t>(kBN);
    constexpr size_t kDynSmem =
        (kBN == 256) ? (size_t{kStages} * (size_t{128} * 8u + size_t{kBN} * 4u) * 16u) : size_t{0};
    const size_t ws_floats = avail_ws_bytes / sizeof(float);

    auto resolve_partials = [&](size_t req_floats, float*& out_partials) -> bool {
        if (req_floats <= kHy41Fp8StaticSplitKFloats) {
            out_partials = nullptr;
            return true;
        }
        if (aligned_ws != nullptr && ws_floats >= req_floats) {
            out_partials = static_cast<float*>(aligned_ws);
            return true;
        }
        return false;
    };

    const HostFastDivMod div_gridm = HostFastDivMod::make(grid_m);

    // Mode A: Lockstep Phase-Aligned Stream-K when num_tiles < num_ctas.
    if (num_tiles < num_ctas) {
        const uint32_t head_k = total_units / num_ctas;
        if (head_k >= 1u && head_k < k64) {
            const size_t req_floats =
                static_cast<size_t>(num_tiles + num_ctas) * kTileElems;
            float* partials = nullptr;
            if (!resolve_partials(req_floats, partials)) {
                return false;
            }
            const uint32_t tail_k = k64 - head_k;
            const uint32_t p_b = num_ctas - num_tiles;
            const uint32_t total_tail = num_tiles * tail_k;
            const uint32_t base_b = total_tail / p_b;
            const uint32_t rem_b = total_tail % p_b;
            const uint32_t big_end_b = rem_b * (base_b + 1u);

            const HostFastDivMod div_tailk = HostFastDivMod::make(tail_k);
            const HostFastDivMod div_base_b_plus1 = HostFastDivMod::make(base_b + 1u);
            const HostFastDivMod div_base_b = HostFastDivMod::make(base_b);

            launch_fp8_pdl_smem_ex(
                hy41_fp8_gemm_prefill_lockstep_sk_kernel<kBN, kStages, kThreads>,
                dim3(num_ctas), dim3(kThreads), kDynSmem, stream,
                x, w_fp8, w_scale, partials,
                m, n, k, scale_cols,
                num_tiles, head_k, tail_k, base_b, rem_b, div_tailk, div_gridm);

            const uint32_t fixup_chunks = std::min<uint32_t>(
                8u, std::max<uint32_t>(1u, (static_cast<uint32_t>(eff_sms) + num_tiles - 1u) / num_tiles));
            q4::engine::launch_pdl_kernel_ex(
                hy41_fp8_streamk_lockstep_fixup_kernel<kBN>,
                dim3(num_tiles, fixup_chunks), dim3(256), stream,
                partials, y, m, n,
                num_tiles, tail_k, rem_b, big_end_b,
                div_base_b_plus1, div_base_b, div_gridm);
            return true;
        }
    }

    // Mode B: Hybrid Data-Parallel + Stream-K when num_tiles >= num_ctas.
    const size_t req_floats = static_cast<size_t>(2u) * static_cast<size_t>(num_ctas) * kTileElems;
    float* partials = nullptr;
    if (!resolve_partials(req_floats, partials)) {
        return false;
    }

    const uint32_t dp_waves = (num_tiles > 2u * num_ctas) ? (num_tiles / num_ctas - 1u) : 0u;
    const uint32_t dp_tiles = dp_waves * num_ctas;
    const uint32_t sk_tiles = num_tiles - dp_tiles;
    const uint32_t sk_units = sk_tiles * k64;
    const uint32_t base_u = sk_units / num_ctas;
    const uint32_t rem_u = sk_units % num_ctas;
    const uint32_t big_end = rem_u * (base_u + 1u);

    const HostFastDivMod div_k64 = HostFastDivMod::make(k64);
    const HostFastDivMod div_base_plus1 = HostFastDivMod::make(base_u + 1u);
    const HostFastDivMod div_base = HostFastDivMod::make(base_u);

    launch_fp8_pdl_smem_ex(
        hy41_fp8_gemm_prefill_hybrid_sk_kernel<kBN, kStages, kThreads>,
        dim3(num_ctas), dim3(kThreads), kDynSmem, stream,
        x, w_fp8, w_scale, y, partials,
        m, n, k, scale_cols,
        k64, dp_tiles, num_ctas, base_u, rem_u, div_k64, div_gridm);

    const uint32_t fixup_chunks = std::min<uint32_t>(
        8u, std::max<uint32_t>(1u, (static_cast<uint32_t>(eff_sms) + sk_tiles - 1u) / sk_tiles));
    q4::engine::launch_pdl_kernel_ex(
        hy41_fp8_streamk_hybrid_fixup_kernel<kBN>,
        dim3(sk_tiles, fixup_chunks), dim3(256), stream,
        partials, y, m, n,
        dp_tiles, k64, num_ctas, rem_u, big_end,
        div_base_plus1, div_base, div_gridm);
    return true;
}

} // namespace

// ============================================================================
// Public CUDA launch entrypoints
// ============================================================================

void launch_hy41_fp8_dequantize_block128(
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* w_bf16_out,
    int n_rows,
    int k,
    int row_offset,
    int scale_cols,
    cudaStream_t stream) {
    if (n_rows < 0 || k < 0 || row_offset < 0) {
        throw std::invalid_argument(
            "launch_hy41_fp8_dequantize_block128: negative dimension or row_offset");
    }
    if (n_rows == 0 || k == 0) {
        return;
    }
    if (scale_cols < hy41_fp8_scale_cols(k)) {
        throw std::invalid_argument(
            "launch_hy41_fp8_dequantize_block128: scale_cols smaller than ceil(k / 128)");
    }
    if (w_fp8 == nullptr || w_scale == nullptr || w_bf16_out == nullptr) {
        throw std::invalid_argument(
            "launch_hy41_fp8_dequantize_block128: null device pointer");
    }

    constexpr int kThreads = 256;
    constexpr int kMaxGridY = 65535;
    const bool vec16_ok =
        ((k & 15) == 0) && is_aligned(w_fp8, 16) && is_aligned(w_bf16_out, 16);
    const bool vec8_ok =
        ((k & 7) == 0) && is_aligned(w_fp8, 8) && is_aligned(w_bf16_out, 16);

    if (vec16_ok) {
        const int k_vecs = k >> 4;
        const int blocks_y =
            std::max(1, std::min((k_vecs + kThreads - 1) / kThreads, kMaxGridY));
        const dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(blocks_y));
        hy41_fp8_dequantize_vec16_kernel<<<grid, dim3(kThreads), 0, stream>>>(
            w_fp8, w_scale, w_bf16_out, k, row_offset, scale_cols);
        Q4_CHECK_CUDA_LAUNCH();
    } else if (vec8_ok) {
        const int k_vecs = k >> 3;
        const int blocks_y =
            std::max(1, std::min((k_vecs + kThreads - 1) / kThreads, kMaxGridY));
        const dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(blocks_y));
        hy41_fp8_dequantize_vec8_kernel<<<grid, dim3(kThreads), 0, stream>>>(
            w_fp8, w_scale, w_bf16_out, k, row_offset, scale_cols);
        Q4_CHECK_CUDA_LAUNCH();
    } else {
        const int blocks_y =
            std::max(1, std::min((k + kThreads - 1) / kThreads, kMaxGridY));
        const dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(blocks_y));
        hy41_fp8_dequantize_general_kernel<<<grid, dim3(kThreads), 0, stream>>>(
            w_fp8, w_scale, w_bf16_out, k, row_offset, scale_cols);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_hy41_fp8_linear(
    cublasHandle_t blas,
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const __nv_bfloat16* w_scale,
    __nv_bfloat16* y,
    int m,
    int n,
    int k,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms) {
    if (m < 0 || n < 0 || k < 0) {
        throw std::invalid_argument("launch_hy41_fp8_linear: negative matrix dimension");
    }
    if (m == 0 || n == 0) {
        return;
    }
    if (y == nullptr) {
        throw std::invalid_argument("launch_hy41_fp8_linear: null output pointer");
    }
    if (k == 0) {
        const size_t out_bytes =
            static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(__nv_bfloat16);
        Q4_CHECK(cudaMemsetAsync(y, 0, out_bytes, stream));
        return;
    }
    if (x == nullptr || w_fp8 == nullptr || w_scale == nullptr) {
        throw std::invalid_argument("launch_hy41_fp8_linear: null input or weight pointer");
    }

    const int scale_cols = hy41_fp8_scale_cols(k);
    const int eff_sms = (num_sms > 0) ? num_sms : q4::engine::kSm120DefaultSms;

    // 1. M = 1..4 Decode GEMV (128-bit streaming W, 256-bit X, hoisted scale, Split-K, overlapped launch).
    if (m <= 4) {
        const bool u4_ok = ((k & 15) == 0) && is_aligned(w_fp8, 16) && is_aligned(x, 32);
        if (u4_ok) {
            switch (m) {
                case 1:
                    dispatch_gemv_m1_4_u4<1>(x, w_fp8, w_scale, y, n, k, scale_cols, eff_sms, stream);
                    return;
                case 2:
                    dispatch_gemv_m1_4_u4<2>(x, w_fp8, w_scale, y, n, k, scale_cols, eff_sms, stream);
                    return;
                case 3:
                    dispatch_gemv_m1_4_u4<3>(x, w_fp8, w_scale, y, n, k, scale_cols, eff_sms, stream);
                    return;
                default:
                    dispatch_gemv_m1_4_u4<4>(x, w_fp8, w_scale, y, n, k, scale_cols, eff_sms, stream);
                    return;
            }
        }
        launch_hy41_fp8_general_chunked(x, w_fp8, w_scale, y, m, n, k, scale_cols, stream);
        return;
    }

    // 2. M = 5..32 Single-Pass SM120 HMMA Tensor Core GEMM (zero workspace, hoisted scale, overlapped launch).
    if (m <= 32) {
        const bool tc_smallm_ok =
            ((k & 127) == 0) && is_aligned(w_fp8, 32) && is_aligned(x, 32);
        if (tc_smallm_ok) {
            if (m <= 8) {
                dispatch_smallm_tc<1, true>(
                    x, w_fp8, w_scale, y, m, n, k, scale_cols, eff_sms, stream);
            } else if (m <= 16) {
                dispatch_smallm_tc<1, false>(
                    x, w_fp8, w_scale, y, m, n, k, scale_cols, eff_sms, stream);
            } else {
                dispatch_smallm_tc<2, false>(
                    x, w_fp8, w_scale, y, m, n, k, scale_cols, eff_sms, stream);
            }
            return;
        }
        // Fallback for non-128-aligned K when M <= 16 or blas == nullptr.
        if (m <= kHy41Fp8DirectMaxM || blas == nullptr) {
            launch_hy41_fp8_general_chunked(x, w_fp8, w_scale, y, m, n, k, scale_cols, stream);
            return;
        }
    }

    void* aligned_ws = nullptr;
    size_t avail_ws_bytes = 0;
    resolve_aligned_workspace(workspace, workspace_bytes, aligned_ws, avail_ws_bytes);

    // 3. M = 33..64 High-Occupancy Register-B + Split-K SM120 HMMA GEMM (256-bit W, zero SMEM-B).
    if (m > 32 && m <= 64) {
        const bool medm_regb_ok =
            ((k & 127) == 0) && is_aligned(w_fp8, 32) && is_aligned(x, 16);
        if (medm_regb_ok) {
            if (m <= 48) {
                dispatch_medm_regb<48>(
                    x, w_fp8, w_scale, y, m, n, k, scale_cols,
                    eff_sms, aligned_ws, avail_ws_bytes, stream);
            } else {
                dispatch_medm_regb<64>(
                    x, w_fp8, w_scale, y, m, n, k, scale_cols,
                    eff_sms, aligned_ws, avail_ws_bytes, stream);
            }
            return;
        }
    }

    // 4. M > 32 Prefill High-TFLOPS SM120 HMMA GEMM (BK=64 raw-FP8 SMEM + direct register-B).
    const bool bk64_ok = ((k & 63) == 0) && is_aligned(w_fp8, 16) && is_aligned(x, 16);
    if (m >= 96 && bk64_ok) {
        const int grid_m_128 = (m + 127) / 128;
        const int grid_n_256 = (n + 255) / 256;
        const int num_tiles_256 = grid_m_128 * grid_n_256;
        const double eff_256 = fp8_wave_efficiency(num_tiles_256, eff_sms);
        constexpr size_t kDynSmem256 = size_t{3} * (size_t{128} * 8u + size_t{256} * 4u) * 16u;

        // Primary path for large prefill (e.g. M>=128, N>=256 with >= eff_sms/2 tiles):
        // 128x256x64 3-stage (96 KiB SMEM, 1 CTA/SM, 128 FLOP/B arithmetic intensity).
        if (m >= 128 && n >= 256 && num_tiles_256 >= std::max(1, eff_sms / 2)) {
            if (num_tiles_256 >= eff_sms && eff_256 >= 0.92) {
                launch_fp8_pdl_smem_ex(
                    hy41_fp8_gemm_prefill_128x256_kernel,
                    dim3(static_cast<unsigned int>(grid_m_128),
                         static_cast<unsigned int>(grid_n_256)),
                    dim3(256), kDynSmem256, stream,
                    x, w_fp8, w_scale, y, m, n, k, scale_cols);
                return;
            }
            if (try_dispatch_prefill_bk64_streamk<256, 3, 256>(
                    x, w_fp8, w_scale, y, m, n, k, scale_cols,
                    eff_sms, aligned_ws, avail_ws_bytes, stream)) {
                return;
            }
            if (num_tiles_256 >= eff_sms) {
                launch_fp8_pdl_smem_ex(
                    hy41_fp8_gemm_prefill_128x256_kernel,
                    dim3(static_cast<unsigned int>(grid_m_128),
                         static_cast<unsigned int>(grid_n_256)),
                    dim3(256), kDynSmem256, stream,
                    x, w_fp8, w_scale, y, m, n, k, scale_cols);
                return;
            }
        }

        // Secondary path for smaller prefill grids / M=96..127 / low-workspace shapes:
        // 128x128x64 2-stage (48 KiB static SMEM, 2 CTAs/SM, 128 threads).
        const int grid_n_128 = (n + 127) / 128;
        const int num_tiles_128 = grid_m_128 * grid_n_128;
        const double eff_128 = fp8_wave_efficiency(num_tiles_128, 2 * eff_sms);
        if (m >= 128 && num_tiles_128 >= 2 * eff_sms && eff_128 >= 0.90) {
            q4::engine::launch_pdl_kernel_ex(
                hy41_fp8_gemm_prefill_128x128_kernel,
                dim3(static_cast<unsigned int>(grid_m_128),
                     static_cast<unsigned int>(grid_n_128)),
                dim3(128), stream,
                x, w_fp8, w_scale, y, m, n, k, scale_cols);
            return;
        }
        if (try_dispatch_prefill_bk64_streamk<128, 2, 128>(
                x, w_fp8, w_scale, y, m, n, k, scale_cols,
                eff_sms, aligned_ws, avail_ws_bytes, stream)) {
            return;
        }
        if (m >= 128 && num_tiles_128 >= eff_sms) {
            q4::engine::launch_pdl_kernel_ex(
                hy41_fp8_gemm_prefill_128x128_kernel,
                dim3(static_cast<unsigned int>(grid_m_128),
                     static_cast<unsigned int>(grid_n_128)),
                dim3(128), stream,
                x, w_fp8, w_scale, y, m, n, k, scale_cols);
            return;
        }
    }

    const bool tiled_tc_ok = ((k & 31) == 0) && is_aligned(w_fp8, 16) && is_aligned(x, 16);
    if (m > 32 && tiled_tc_ok) {
        // Fallback for M=33..95, non-64-aligned K (K%32==0), or small-N low-workspace shapes.
        dispatch_tiled_64x64(
            x, w_fp8, w_scale, y, m, n, k, scale_cols,
            eff_sms, aligned_ws, avail_ws_bytes, stream);
        return;
    }

    // 5. Fallback for M > 16 with unaligned pointers or K not divisible by 32.
    if (blas == nullptr) {
        launch_hy41_fp8_general_chunked(x, w_fp8, w_scale, y, m, n, k, scale_cols, stream);
        return;
    }

    const size_t row_bytes = static_cast<size_t>(k) * sizeof(__nv_bfloat16);
    const size_t full_w_raw_bytes = static_cast<size_t>(n) * row_bytes;
    const size_t full_w_bytes =
        q4::engine::align_up_bytes(full_w_raw_bytes, kHy41Fp8WorkspaceAlign);

    if (aligned_ws != nullptr && avail_ws_bytes >= full_w_raw_bytes) {
        auto* w_bf16 = static_cast<__nv_bfloat16*>(aligned_ws);
        launch_hy41_fp8_dequantize_block128(
            w_fp8, w_scale, w_bf16, n, k, /*row_offset=*/0, scale_cols, stream);

        void* gemm_ws = nullptr;
        size_t gemm_ws_bytes = 0;
        if (avail_ws_bytes > full_w_bytes) {
            gemm_ws = static_cast<std::byte*>(aligned_ws) + full_w_bytes;
            gemm_ws_bytes = avail_ws_bytes - full_w_bytes;
        }
        q4::engine::gemm_bf16(
            blas, x, w_bf16, y, m, n, k, gemm_ws, gemm_ws_bytes, stream, num_sms);
        return;
    }

    const int min_tile_rows = std::min(n, kHy41Fp8BlockSize);
    const size_t min_tile_bytes = static_cast<size_t>(min_tile_rows) * row_bytes;
    if (aligned_ws == nullptr || avail_ws_bytes < min_tile_bytes) {
        const size_t req_aligned =
            q4::engine::align_up_bytes(min_tile_bytes, kHy41Fp8WorkspaceAlign);
        throw std::invalid_argument(
            "launch_hy41_fp8_linear: workspace too small for M > 16 tiled dequantization "
            "(need at least " + std::to_string(req_aligned) + " bytes, got " +
            std::to_string(avail_ws_bytes) + " aligned bytes)");
    }

    const size_t max_rows_fit = avail_ws_bytes / row_bytes;
    const size_t aligned_tile_rows =
        (max_rows_fit / static_cast<size_t>(kHy41Fp8BlockSize)) *
        static_cast<size_t>(kHy41Fp8BlockSize);
    const int n_tile = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(n), aligned_tile_rows));
    if (n_tile < kHy41Fp8BlockSize) {
        throw std::invalid_argument(
            "launch_hy41_fp8_linear: workspace cannot hold a 128-row dequantization tile");
    }

    Q4_CHECK(cublasSetStream(blas, stream));
    Q4_CHECK(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    auto* w_bf16_tile = static_cast<__nv_bfloat16*>(aligned_ws);

    for (int n_start = 0; n_start < n; n_start += n_tile) {
        const int cur_n = std::min(n_tile, n - n_start);
        launch_hy41_fp8_dequantize_block128(
            w_fp8, w_scale, w_bf16_tile, cur_n, k, n_start, scale_cols, stream);
        Q4_CHECK(cublasGemmEx(
            blas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            cur_n,
            m,
            k,
            &alpha,
            w_bf16_tile,
            CUDA_R_16BF,
            k,
            x,
            CUDA_R_16BF,
            k,
            &beta,
            y + n_start,
            CUDA_R_16BF,
            n,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT));
    }
}

void launch_hy41_fp8_gate_up_swiglu(
    const __nv_bfloat16* x,
    const uint8_t* w_gate_fp8,
    const __nv_bfloat16* w_gate_scale,
    const uint8_t* w_up_fp8,
    const __nv_bfloat16* w_up_scale,
    __nv_bfloat16* out,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms) {
    if (m < 0 || n < 0 || k < 0) {
        throw std::invalid_argument(
            "launch_hy41_fp8_gate_up_swiglu: negative matrix dimension");
    }
    if (m == 0 || n == 0) {
        return;
    }
    if (out == nullptr) {
        throw std::invalid_argument(
            "launch_hy41_fp8_gate_up_swiglu: null output pointer");
    }
    if (k == 0) {
        const size_t out_bytes =
            static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(__nv_bfloat16);
        Q4_CHECK(cudaMemsetAsync(out, 0, out_bytes, stream));
        return;
    }
    if (x == nullptr || w_gate_fp8 == nullptr || w_gate_scale == nullptr ||
        w_up_fp8 == nullptr || w_up_scale == nullptr) {
        throw std::invalid_argument(
            "launch_hy41_fp8_gate_up_swiglu: null input or weight pointer");
    }

    const int scale_cols = hy41_fp8_scale_cols(k);
    const int eff_sms = (num_sms > 0) ? num_sms : q4::engine::kSm120DefaultSms;

    if (m <= 4) {
        const bool u4_ok =
            ((k & 15) == 0) && is_aligned(w_gate_fp8, 16) &&
            is_aligned(w_up_fp8, 16) && is_aligned(x, 32);
        if (u4_ok) {
            switch (m) {
                case 1:
                    dispatch_gate_up_swiglu_gemv_u4<1>(
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, n, k, scale_cols, eff_sms, stream);
                    return;
                case 2:
                    dispatch_gate_up_swiglu_gemv_u4<2>(
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, n, k, scale_cols, eff_sms, stream);
                    return;
                case 3:
                    dispatch_gate_up_swiglu_gemv_u4<3>(
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, n, k, scale_cols, eff_sms, stream);
                    return;
                default:
                    dispatch_gate_up_swiglu_gemv_u4<4>(
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, n, k, scale_cols, eff_sms, stream);
                    return;
            }
        }
    } else if (m <= 32) {
        const bool tc_smallm_ok =
            ((k & 127) == 0) && is_aligned(w_gate_fp8, 32) &&
            is_aligned(w_up_fp8, 32) && is_aligned(x, 32);
        if (tc_smallm_ok) {
            if (m <= 8) {
                dispatch_gate_up_swiglu_smallm_tc<1, true>(
                    x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                    out, m, n, k, scale_cols, eff_sms, stream);
            } else if (m <= 16) {
                dispatch_gate_up_swiglu_smallm_tc<1, false>(
                    x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                    out, m, n, k, scale_cols, eff_sms, stream);
            } else {
                dispatch_gate_up_swiglu_smallm_tc<2, false>(
                    x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                    out, m, n, k, scale_cols, eff_sms, stream);
            }
            return;
        }
    } else {
        const bool tiled_tc_ok =
            ((k & 31) == 0) && is_aligned(w_gate_fp8, 8) &&
            is_aligned(w_up_fp8, 8) && is_aligned(x, 16);
        if (tiled_tc_ok) {
            const int grid_m = (m + 63) / 64;
            const int grid_n64 = (n + 63) / 64;
            const int grid_n32 = (n + 31) / 32;
            const int k32_units = k >> 5;
            const size_t mn2 = static_cast<size_t>(m) * static_cast<size_t>(n) * 2u;
            const int max_sk_by_buf =
                (mn2 > 0) ? static_cast<int>(kHy41Fp8StaticSplitKFloats / mn2) : 1;

            // Use BN=32 (4 CTAs/SM, 2x CTA count) for M <= 128 or under-occupied BN=64 grids.
            const bool use_bn32 = (m <= 128) || (grid_m * grid_n64 < eff_sms);
            if (use_bn32) {
                const int base_ctas = grid_m * grid_n32;
                const int split_k = choose_wave_aware_split_k(
                    base_ctas, k32_units, /*min_units_per_split=*/4,
                    eff_sms, max_sk_by_buf, /*max_sk_cap=*/6);
                if (split_k > 1) {
                    const int base_k32 = k32_units / split_k;
                    const int rem_k32 = k32_units % split_k;
                    q4::engine::launch_pdl_kernel_ex(
                        hy41_fp8_gate_up_swiglu_tiled_tc_kernel<2, true>,
                        dim3(static_cast<unsigned int>(grid_m),
                             static_cast<unsigned int>(grid_n32),
                             static_cast<unsigned int>(split_k)),
                        dim3(128), stream,
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, m, n, k, scale_cols, base_k32, rem_k32);
                    launch_fp8_gate_up_swiglu_splitk_reduce(out, m, n, split_k, stream);
                } else {
                    q4::engine::launch_pdl_kernel_ex(
                        hy41_fp8_gate_up_swiglu_tiled_tc_kernel<2, false>,
                        dim3(static_cast<unsigned int>(grid_m),
                             static_cast<unsigned int>(grid_n32)),
                        dim3(128), stream,
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, m, n, k, scale_cols, k32_units, 0);
                }
            } else {
                const int base_ctas = grid_m * grid_n64;
                const int split_k = choose_wave_aware_split_k(
                    base_ctas, k32_units, /*min_units_per_split=*/4,
                    eff_sms, max_sk_by_buf, /*max_sk_cap=*/4);
                if (split_k > 1) {
                    const int base_k32 = k32_units / split_k;
                    const int rem_k32 = k32_units % split_k;
                    q4::engine::launch_pdl_kernel_ex(
                        hy41_fp8_gate_up_swiglu_tiled_tc_kernel<4, true>,
                        dim3(static_cast<unsigned int>(grid_m),
                             static_cast<unsigned int>(grid_n64),
                             static_cast<unsigned int>(split_k)),
                        dim3(256), stream,
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, m, n, k, scale_cols, base_k32, rem_k32);
                    launch_fp8_gate_up_swiglu_splitk_reduce(out, m, n, split_k, stream);
                } else {
                    q4::engine::launch_pdl_kernel_ex(
                        hy41_fp8_gate_up_swiglu_tiled_tc_kernel<4, false>,
                        dim3(static_cast<unsigned int>(grid_m),
                             static_cast<unsigned int>(grid_n64)),
                        dim3(256), stream,
                        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale,
                        out, m, n, k, scale_cols, k32_units, 0);
                }
            }
            return;
        }
    }

    const unsigned int n_blocks = static_cast<unsigned int>((n + 3) / 4);
    hy41_fp8_gate_up_swiglu_general_kernel<<<
        dim3(n_blocks, static_cast<unsigned int>(m)), dim3(128), 0, stream>>>(
        x, w_gate_fp8, w_gate_scale, w_up_fp8, w_up_scale, out, m, n, k, scale_cols);
    Q4_CHECK_CUDA_LAUNCH();
}

} // namespace q4::engine::hy41

#endif // defined(__CUDACC__)
