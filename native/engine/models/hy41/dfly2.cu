#include "engine/models/hy41/dfly2.hpp"

#if defined(__CUDACC__)
#include "engine/ops/sm120_primitives.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace q4::engine::hy41 {

#if defined(__CUDACC__)

namespace {

// ============================================================================
// Fast SM120 Inline PTX Math, Tensor Core, & Coherent Load Helpers
// Zero libdevice CALL.REL.NOINC, zero stack/local memory, strict FP32 accum.
// ============================================================================

inline constexpr float kDfly2Log2E = 1.4426950408889634074f;
inline constexpr float kDfly2Ln2 = 0.6931471805599453094f;

// Host-computed exact non-negative 32-bit FastDivMod (0 CALL.REL.NOINC on device).
struct Dfly2FastDivMod {
    int32_t divisor = 1;
    uint32_t mul = 0u;
    int32_t shift = 0;
    int32_t pow2_mask = 0; // >= 0 when divisor is a power of 2

    static Dfly2FastDivMod make(int32_t d) noexcept {
        Dfly2FastDivMod dm{};
        dm.divisor = (d > 0) ? d : 1;
        if ((dm.divisor & (dm.divisor - 1)) == 0) {
            dm.pow2_mask = dm.divisor - 1;
            int sh = 0;
            int v = dm.divisor;
            while (v > 1) {
                v >>= 1;
                ++sh;
            }
            dm.shift = sh;
            dm.mul = 0u;
        } else {
            dm.pow2_mask = -1;
            const uint32_t ud = static_cast<uint32_t>(dm.divisor);
            int l = 0;
            uint32_t tmp = ud - 1u;
            while (tmp > 0u) {
                tmp >>= 1;
                ++l;
            }
            const uint64_t one = 1ULL;
            const uint64_t m = ((one << (32 + l)) - one) / ud + one;
            dm.mul = static_cast<uint32_t>(m - (one << 32));
            dm.shift = l - 1;
        }
        return dm;
    }

    __device__ __forceinline__ void divmod(int32_t x, int32_t& q, int32_t& r) const {
        if (pow2_mask >= 0) {
            q = x >> shift;
            r = x & pow2_mask;
        } else {
            const uint32_t ux = static_cast<uint32_t>(x);
            const uint32_t t = __umulhi(ux, mul);
            q = static_cast<int32_t>((t + ((ux - t) >> 1)) >> shift);
            r = x - q * divisor;
        }
    }
};

__device__ __forceinline__ float dfly2_exp2_approx(float x) {
    float res;
    asm("ex2.approx.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ float dfly2_ex2_ftz(float x) {
    float res;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ float dfly2_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    // One Newton-Raphson refinement reaches full FP32 precision without division calls.
    r = r * fmaf(-x, r, 2.0f);
    return r;
}

__device__ __forceinline__ float dfly2_exp_nonpos(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    return dfly2_exp2_approx(x * kDfly2Log2E);
}

__device__ __forceinline__ float dfly2_log_pos(float x) {
    float lg2;
    asm("lg2.approx.f32 %0, %1;" : "=f"(lg2) : "f"(x));
    return lg2 * kDfly2Ln2;
}

__device__ __forceinline__ float dfly2_sigmoid_dev(float x) {
    constexpr float kNegLog2E = -1.4426950408889634f;
    const float ax = fabsf(x);
    const float e = (ax > 88.0f) ? 0.0f : dfly2_exp2_approx(ax * kNegLog2E);
    const float r = dfly2_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float dfly2_silu_dev(float x) {
    return x * dfly2_sigmoid_dev(x);
}

__device__ __forceinline__ float dfly2_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float dfly2_row4_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t dfly2_pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

// Coherent global loads for mutable buffers (never use __ldg on mutable workspace/metadata).
__device__ __forceinline__ uint32_t dfly2_ld_ca_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u8 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t dfly2_ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t dfly2_ld_ca_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float dfly2_ld_ca_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.ca.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t* dfly2_ld_ca_ptr_s32(int32_t* const* ptr_addr) {
    uintptr_t v;
    asm volatile("ld.global.ca.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr_addr));
    return reinterpret_cast<int32_t*>(v);
}

__device__ __forceinline__ void dfly2_st_release_sys_s32(int32_t* ptr, int32_t val) {
    asm volatile("st.release.sys.global.s32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint4 dfly2_ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Streaming 128-bit load for large read-only INT4 weights (bypass L1 cache).
__device__ __forceinline__ uint4 dfly2_ld_stream_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

// Streaming L1-bypass + L2-retain 128-bit load (coherent across kernels via L2, ideal for KV).
__device__ __forceinline__ uint4 dfly2_ld_na_en_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::128B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Streaming 256-bit load for large BF16 projection weights (eh_proj).
__device__ __forceinline__ void dfly2_ld_stream_v8(const void* ptr, uint4& a, uint4& b) {
    asm("ld.global.L1::no_allocate.L2::evict_first.v8.u32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

__device__ __forceinline__ void dfly2_ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void dfly2_ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ int dfly2_swz128(int row, int col) {
    return ((col >> 3) ^ (row & 7)) << 3;
}

__device__ __forceinline__ int dfly2_swz64(int row, int col) {
    return ((col >> 3) ^ (row & 7)) << 3;
}

// Convert 16 FP8 E4M3FN bytes (packed in uint4) with one FP32 group scale into 16 BF16 (2x uint4).
__device__ __forceinline__ void dfly2_dequant_fp8x16_to_bf16x16(
    uint4 raw, float sc, uint4& out0, uint4& out1) {
    auto cvt4 = [sc](uint32_t w, uint32_t& b_lo, uint32_t& b_hi) {
        uint32_t h0, h1;
        const uint16_t p0 = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t p1 = static_cast<uint16_t>(w >> 16);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(p0));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(p1));
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        b_lo = dfly2_pack_bf16x2(f0.x * sc, f0.y * sc);
        b_hi = dfly2_pack_bf16x2(f1.x * sc, f1.y * sc);
    };
    cvt4(raw.x, out0.x, out0.y);
    cvt4(raw.y, out0.z, out0.w);
    cvt4(raw.z, out1.x, out1.y);
    cvt4(raw.w, out1.z, out1.w);
}

// Effective per-sequence draft limit: 0 in want_drafts[] means use max_draft_slots.
__device__ __forceinline__ int dfly2_effective_want_drafts(
    const Dfly2BatchedMetaSlab* batched_meta,
    const Dfly2DraftMetaSlab* single_meta,
    int b,
    int max_draft_slots) {
    if (batched_meta != nullptr) {
        const uint32_t wd = dfly2_ld_ca_u8(&batched_meta->want_drafts[b]);
        if (wd > 0u) {
            return min(max_draft_slots, static_cast<int>(wd));
        }
    } else if (single_meta != nullptr && b == 0) {
        const int32_t dl = dfly2_ld_ca_s32(&single_meta->draft_len);
        if (dl > 0) {
            return min(max_draft_slots, dl);
        }
    }
    return max_draft_slots;
}

__device__ __forceinline__ uint32_t dfly2_sortable_f32_key(float v) {
    if (v == 0.0f) {
        v = 0.0f;
    }
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float dfly2_unsortable_f32_key(uint32_t key) {
    const uint32_t bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dfly2_clamp_u01_f32(double u) {
    if (!(u >= 0.0)) return 0.0f;
    if (u >= 1.0) return 0.99999994f;
    return static_cast<float>(u);
}

__device__ __forceinline__ uint32_t dfly2_lop3_and_or(
    uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ uint32_t dfly2_sub_bf16x2(uint32_t a, uint32_t b) noexcept {
    uint32_t out;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

// Accumulate strict FP32 dot product of 8 BF16 elements (packed in uint4) with 8 symmetric
// INT4 nibbles (LSB-first in uint32_t, q = nibble - 8) using branchless lop3 + sub.rn.bf16x2.
__device__ __forceinline__ float dfly2_dot8_bf16_int4(uint4 xv, uint32_t w) {
    constexpr uint32_t kMask = 0x000F000Fu;
    constexpr uint32_t kBase = 0x43004300u; // bf16x2(128.0, 128.0)
    constexpr uint32_t kBias = 0x43084308u; // bf16x2(136.0, 136.0)
    const uint32_t q04 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w, kMask, kBase), kBias);
    const uint32_t q15 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w >> 4, kMask, kBase), kBias);
    const uint32_t q26 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w >> 8, kMask, kBase), kBias);
    const uint32_t q37 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w >> 12, kMask, kBase), kBias);

    float acc = __uint_as_float(xv.x << 16) * __uint_as_float(q04 << 16);
    acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(q15 << 16), acc);
    acc = fmaf(__uint_as_float(xv.y << 16), __uint_as_float(q26 << 16), acc);
    acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(q37 << 16), acc);
    acc = fmaf(__uint_as_float(xv.z << 16), __uint_as_float(q04 & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(q15 & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(xv.w << 16), __uint_as_float(q26 & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(q37 & 0xFFFF0000u), acc);
    return acc;
}

// 32-element strict FP32 dot product: 4 uint4 BF16 vectors (in SMEM) x 1 uint4 packed INT4 (32 nibbles).
__device__ __forceinline__ float dfly2_dot32_bf16_int4_u4(const uint4* x_u4, uint4 w_u4) {
    float acc = dfly2_dot8_bf16_int4(x_u4[0], w_u4.x);
    acc += dfly2_dot8_bf16_int4(x_u4[1], w_u4.y);
    acc += dfly2_dot8_bf16_int4(x_u4[2], w_u4.z);
    acc += dfly2_dot8_bf16_int4(x_u4[3], w_u4.w);
    return acc;
}

__device__ __forceinline__ float dfly2_dot8_f32_int4(const float* __restrict__ r_ptr, uint32_t w) {
    constexpr uint32_t kMask = 0x000F000Fu;
    constexpr uint32_t kBase = 0x43004300u;
    constexpr uint32_t kBias = 0x43084308u;
    const uint32_t q04 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w, kMask, kBase), kBias);
    const uint32_t q15 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w >> 4, kMask, kBase), kBias);
    const uint32_t q26 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w >> 8, kMask, kBase), kBias);
    const uint32_t q37 = dfly2_sub_bf16x2(dfly2_lop3_and_or(w >> 12, kMask, kBase), kBias);

    const float4 xa = *reinterpret_cast<const float4*>(r_ptr);
    const float4 xb = *reinterpret_cast<const float4*>(r_ptr + 4);
    float acc = xa.x * __uint_as_float(q04 << 16);
    acc = fmaf(xa.y, __uint_as_float(q15 << 16), acc);
    acc = fmaf(xa.z, __uint_as_float(q26 << 16), acc);
    acc = fmaf(xa.w, __uint_as_float(q37 << 16), acc);
    acc = fmaf(xb.x, __uint_as_float(q04 & 0xFFFF0000u), acc);
    acc = fmaf(xb.y, __uint_as_float(q15 & 0xFFFF0000u), acc);
    acc = fmaf(xb.z, __uint_as_float(q26 & 0xFFFF0000u), acc);
    acc = fmaf(xb.w, __uint_as_float(q37 & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dfly2_dot8_bf16_bf16(uint4 a, uint4 b) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.w));

    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.w));

    float acc = a0.x * b0.x;
    acc = fmaf(a0.y, b0.y, acc);
    acc = fmaf(a1.x, b1.x, acc);
    acc = fmaf(a1.y, b1.y, acc);
    acc = fmaf(a2.x, b2.x, acc);
    acc = fmaf(a2.y, b2.y, acc);
    acc = fmaf(a3.x, b3.x, acc);
    acc = fmaf(a3.y, b3.y, acc);
    return acc;
}

__device__ __forceinline__ float dfly2_sum_sq_u4(uint4 v) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    float sq = f0.x * f0.x;
    sq = fmaf(f0.y, f0.y, sq);
    sq = fmaf(f1.x, f1.x, sq);
    sq = fmaf(f1.y, f1.y, sq);
    sq = fmaf(f2.x, f2.x, sq);
    sq = fmaf(f2.y, f2.y, sq);
    sq = fmaf(f3.x, f3.x, sq);
    sq = fmaf(f3.y, f3.y, sq);
    return sq;
}

// Apply exact T5 RMSNorm scaling to 8 BF16 elements: bf16(bf16(x * rstd) * w).
__device__ __forceinline__ uint4 dfly2_t5_norm_u4(uint4 x, uint4 w, float rstd) {
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));

    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));

    auto norm2 = [rstd](float2 xv, float2 wv) -> uint32_t {
        const float n0 = __bfloat162float(__float2bfloat16(xv.x * rstd));
        const float n1 = __bfloat162float(__float2bfloat16(xv.y * rstd));
        const __nv_bfloat162 out = __floats2bfloat162_rn(n0 * wv.x, n1 * wv.y);
        return *reinterpret_cast<const uint32_t*>(&out);
    };

    uint4 out;
    out.x = norm2(x0, w0);
    out.y = norm2(x1, w1);
    out.z = norm2(x2, w2);
    out.w = norm2(x3, w3);
    return out;
}

// Add two packed uint4 BF16 vectors: bf16(f32(a) + f32(b)), returning packed uint4 and sum of squares.
__device__ __forceinline__ uint4 dfly2_add_u4_and_sq(uint4 a, uint4 b, float& sum_sq_out) {
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.y));
    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.z));
    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.w));

    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.z));
    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.w));

    auto add2 = [&](float2 av, float2 bv) -> uint32_t {
        const __nv_bfloat162 s = __floats2bfloat162_rn(av.x + bv.x, av.y + bv.y);
        const float2 sf = __bfloat1622float2(s);
        sum_sq_out = fmaf(sf.x, sf.x, sum_sq_out);
        sum_sq_out = fmaf(sf.y, sf.y, sum_sq_out);
        return *reinterpret_cast<const uint32_t*>(&s);
    };

    uint4 out;
    out.x = add2(a0, b0);
    out.y = add2(a1, b1);
    out.z = add2(a2, b2);
    out.w = add2(a3, b3);
    return out;
}

// Host launcher for SM90+/SM120 Programmatic Dependent Launch (PDL) with optional dynamic SMEM.
template <typename KernelFn, typename... Args>
inline void launch_dfly2_pdl_kernel(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    Args... args) {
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

// ============================================================================
// 1. Slot Embedding Gather & Fused mtp_fusion (fuse012) — Single & Batched
// ============================================================================

__global__ void dfly2_embed_slots_kernel(
    const __nv_bfloat16* __restrict__ embed_tokens,
    __nv_bfloat16* __restrict__ out_slots,
    int32_t anchor_token_id,
    int32_t mask_token_id,
    int num_slots,
    int hidden_size,
    int vocab_size) {
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= num_slots) return;

    int32_t tok_id = (slot == 0) ? anchor_token_id : mask_token_id;
    if (tok_id < 0 || tok_id >= vocab_size) {
        tok_id = 0;
    }

    const __nv_bfloat16* src = embed_tokens + static_cast<size_t>(tok_id) * hidden_size;
    __nv_bfloat16* dst = out_slots + static_cast<size_t>(slot) * hidden_size;

    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if ((hidden_size & 7) == 0) {
        const int vec_len = hidden_size >> 3;
        if (idx < vec_len) {
            reinterpret_cast<uint4*>(dst)[idx] = reinterpret_cast<const uint4*>(src)[idx];
        }
    } else {
        if (idx < hidden_size) {
            dst[idx] = src[idx];
        }
    }
}

// Standalone fuse012 norm+concat (vectorized uint4, zero FP32 division).
__global__ void dfly2_fuse012_norm_concat_kernel(
    const __nv_bfloat16* __restrict__ x0,
    const __nv_bfloat16* __restrict__ h_prev,
    const __nv_bfloat16* __restrict__ enorm,
    const __nv_bfloat16* __restrict__ hnorm,
    __nv_bfloat16* __restrict__ concat_out,
    int hidden_size,
    float inv_hidden_size,
    float eps) {
    __shared__ float warp_sums[8];

    pdl_wait_primary();

    const int which = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* src = (which == 0) ? x0 : h_prev;
    const __nv_bfloat16* w = (which == 0) ? enorm : hnorm;
    __nv_bfloat16* dst = concat_out + static_cast<size_t>(which) * hidden_size;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float sq = 0.0f;
    if ((hidden_size & 7) == 0) {
        const int vec_len = hidden_size >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < vec_len; i += static_cast<int>(blockDim.x)) {
            sq += dfly2_sum_sq_u4(sv[i]);
        }
    } else {
        for (int i = tid; i < hidden_size; i += static_cast<int>(blockDim.x)) {
            const float v = __bfloat162float(src[i]);
            sq = fmaf(v, v, sq);
        }
    }
    sq = warp_reduce_sum_f32(sq);
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float total_sq = (lane < 8) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum_f32(total_sq);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total_sq * inv_hidden_size + eps);
        }
    }
    __syncthreads();

    const float rstd = warp_sums[0];
    if ((hidden_size & 7) == 0) {
        const int vec_len = hidden_size >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < vec_len; i += static_cast<int>(blockDim.x)) {
            dv[i] = dfly2_t5_norm_u4(sv[i], wv[i], rstd);
        }
    } else {
        for (int i = tid; i < hidden_size; i += static_cast<int>(blockDim.x)) {
            const float normed = __bfloat162float(__float2bfloat16(__bfloat162float(src[i]) * rstd));
            dst[i] = __float2bfloat16(normed * __bfloat162float(w[i]));
        }
    }
    pdl_trigger_launch();
}

// Standalone fuse012 eh_proj + gated residual add (B=1, vectorized 256-bit v8 + PDL).
__global__ void dfly2_fuse012_proj_add_kernel(
    __nv_bfloat16* __restrict__ slots_x,
    const __nv_bfloat16* __restrict__ concat_in,
    const __nv_bfloat16* __restrict__ eh_proj,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ gate2,
    int num_slots,
    int hidden_size) {
    const int tid = static_cast<int>(threadIdx.x);
    const int k = hidden_size * 2;
    const bool use_v8 = ((k & 15) == 0);

    pdl_wait_primary();

    if (use_v8) {
        // Half-warp (16 lanes/row), 8 rows/CTA, 256-bit streaming weight loads.
        const int half_warp = tid >> 4;
        const int half_lane = tid & 15;
        const int row = static_cast<int>(blockIdx.x) * 8 + half_warp;
        if (row >= hidden_size) return;

        const int v8_k = k >> 4;
        const __nv_bfloat16* w_row = eh_proj + static_cast<size_t>(row) * k;
        float acc = 0.0f;
        for (int j = half_lane; j < v8_k; j += 16) {
            uint4 x0, x1, w0, w1;
            ld_el_v8(concat_in + (j << 4), x0, x1);
            dfly2_ld_stream_v8(w_row + (j << 4), w0, w1);
            acc += dfly2_dot8_bf16_bf16(x0, w0) + dfly2_dot8_bf16_bf16(x1, w1);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off, 16);
        }
        if (half_lane == 0) {
            const float f_val = __bfloat162float(__float2bfloat16(acc));
            const float x0 = __bfloat162float(slots_x[row]);
            slots_x[row] = __float2bfloat16(fmaf(__bfloat162float(gate[row]), f_val, x0));
            if (num_slots > 1) {
                const float x1 = __bfloat162float(slots_x[hidden_size + row]);
                slots_x[hidden_size + row] =
                    __float2bfloat16(fmaf(__bfloat162float(gate1[row]), f_val, x1));
            }
            if (num_slots > 2) {
                const float x2 = __bfloat162float(slots_x[2 * hidden_size + row]);
                slots_x[2 * hidden_size + row] =
                    __float2bfloat16(fmaf(__bfloat162float(gate2[row]), f_val, x2));
            }
        }
        pdl_trigger_launch();
        return;
    }

    const int warp_in_block = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    if (row >= hidden_size) return;

    const __nv_bfloat16* w_row = eh_proj + static_cast<size_t>(row) * k;
    float acc = 0.0f;
    if ((k & 7) == 0) {
        const int vec_k = k >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(concat_in);
        const uint4* wv = reinterpret_cast<const uint4*>(w_row);
        for (int j = lane; j < vec_k; j += 32) {
            acc += dfly2_dot8_bf16_bf16(dfly2_ld_ca_u4(xv + j), dfly2_ld_stream_u4(wv + j));
        }
    } else {
        for (int j = lane; j < k; j += 32) {
            acc = fmaf(__bfloat162float(concat_in[j]), __bfloat162float(w_row[j]), acc);
        }
    }

    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        const float f_val = __bfloat162float(__float2bfloat16(acc));
        const float x0 = __bfloat162float(slots_x[row]);
        slots_x[row] = __float2bfloat16(fmaf(__bfloat162float(gate[row]), f_val, x0));
        if (num_slots > 1) {
            const float x1 = __bfloat162float(slots_x[hidden_size + row]);
            slots_x[hidden_size + row] =
                __float2bfloat16(fmaf(__bfloat162float(gate1[row]), f_val, x1));
        }
        if (num_slots > 2) {
            const float x2 = __bfloat162float(slots_x[2 * hidden_size + row]);
            slots_x[2 * hidden_size + row] =
                __float2bfloat16(fmaf(__bfloat162float(gate2[row]), f_val, x2));
        }
    }
    pdl_trigger_launch();
}

// Fused embed_slots + fuse012_norm_concat for B = 1..8 (reads device anchor_token_ids[B] or host scalar).
// Grid: (num_slots + 1, batch_size), Block: 256.
//   blockIdx.x == 0: gather anchor embedding -> x_slots[b, 0] AND RMSNorm(enorm) -> concat[b, 0..H-1]
//   blockIdx.x in 1..num_slots-1: gather MASK embedding -> x_slots[b, slot]
//   blockIdx.x == num_slots: RMSNorm(h_prev[b], hnorm) -> concat[b, H..2H-1]
__global__ void dfly2_embed_and_fuse012_norm_batched_kernel(
    const __nv_bfloat16* __restrict__ embed_tokens,
    const __nv_bfloat16* __restrict__ h_prev_batch,
    size_t h_prev_row_stride,
    const __nv_bfloat16* __restrict__ enorm,
    const __nv_bfloat16* __restrict__ hnorm,
    const int32_t* __restrict__ dev_anchor_token_ids,
    int32_t host_anchor_token_id,
    int32_t mask_token_id,
    __nv_bfloat16* __restrict__ out_slots,
    __nv_bfloat16* __restrict__ out_concat,
    int batch_size,
    int num_slots,
    int hidden_size,
    int vocab_size,
    float inv_hidden_size,
    float eps) {
    __shared__ float warp_sums[8];

    pdl_wait_primary();

    const int b = static_cast<int>(blockIdx.y);
    const int task = static_cast<int>(blockIdx.x);
    if (b >= batch_size || task > num_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vec_len = hidden_size >> 3; // H = 3072 -> 384 uint4s

    if (task >= 1 && task < num_slots) {
        int32_t tok_id = mask_token_id;
        if (tok_id < 0 || tok_id >= vocab_size) tok_id = 0;
        const uint4* src = reinterpret_cast<const uint4*>(
            embed_tokens + static_cast<size_t>(tok_id) * hidden_size);
        uint4* dst = reinterpret_cast<uint4*>(
            out_slots + (static_cast<size_t>(b) * num_slots + static_cast<size_t>(task)) * hidden_size);
        for (int i = tid; i < vec_len; i += static_cast<int>(blockDim.x)) {
            dst[i] = src[i];
        }
        return;
    }

    const __nv_bfloat16* src_bf = nullptr;
    const __nv_bfloat16* norm_w = nullptr;
    __nv_bfloat16* dst_concat = nullptr;
    __nv_bfloat16* dst_slot0 = nullptr;

    if (task == 0) {
        int32_t tok_id = (dev_anchor_token_ids != nullptr)
                             ? dfly2_ld_ca_s32(dev_anchor_token_ids + b)
                             : host_anchor_token_id;
        if (tok_id < 0 || tok_id >= vocab_size) tok_id = 0;
        src_bf = embed_tokens + static_cast<size_t>(tok_id) * hidden_size;
        norm_w = enorm;
        dst_slot0 = out_slots + (static_cast<size_t>(b) * num_slots) * hidden_size;
        dst_concat = out_concat + static_cast<size_t>(b) * (2u * hidden_size);
    } else {
        src_bf = h_prev_batch + static_cast<size_t>(b) * h_prev_row_stride;
        norm_w = hnorm;
        dst_concat = out_concat + static_cast<size_t>(b) * (2u * hidden_size) + hidden_size;
    }

    const uint4* sv = reinterpret_cast<const uint4*>(src_bf);
    const uint4* wv = reinterpret_cast<const uint4*>(norm_w);
    uint4* dv_concat = reinterpret_cast<uint4*>(dst_concat);
    uint4* dv_slot0 = reinterpret_cast<uint4*>(dst_slot0);

    float sq = 0.0f;
    for (int i = tid; i < vec_len; i += static_cast<int>(blockDim.x)) {
        const uint4 v = sv[i];
        if (task == 0) {
            dv_slot0[i] = v;
        }
        sq += dfly2_sum_sq_u4(v);
    }
    sq = warp_reduce_sum_f32(sq);
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float total_sq = (lane < 8) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum_f32(total_sq);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total_sq * inv_hidden_size + eps);
        }
    }
    __syncthreads();

    const float rstd = warp_sums[0];
    for (int i = tid; i < vec_len; i += static_cast<int>(blockDim.x)) {
        dv_concat[i] = dfly2_t5_norm_u4(sv[i], wv[i], rstd);
    }
    pdl_trigger_launch();
}

// Batched fuse012 eh_proj + gated residual add for B = 1..2:
// Half-warp (16 lanes/row), 8 rows/CTA, 256-bit streaming weight loads (v8) + L1 evict_last input.
template <int kMaxB>
__global__ __launch_bounds__(128, 4) void dfly2_fuse012_proj_add_batched_v8_kernel(
    __nv_bfloat16* __restrict__ slots_x,
    const __nv_bfloat16* __restrict__ concat_in,
    const __nv_bfloat16* __restrict__ eh_proj,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ gate2,
    int batch_size,
    int num_slots,
    int hidden_size) {
    const int tid = static_cast<int>(threadIdx.x);
    const int half_warp = tid >> 4;
    const int half_lane = tid & 15;
    const int row = static_cast<int>(blockIdx.x) * 8 + half_warp;
    if (row >= hidden_size) return;

    pdl_wait_primary();

    const int k = hidden_size * 2;
    const int v8_k = k >> 4;
    const __nv_bfloat16* w_row = eh_proj + static_cast<size_t>(row) * k;

    float acc[kMaxB];
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        acc[b] = 0.0f;
    }

    for (int j = half_lane; j < v8_k; j += 16) {
        uint4 w0, w1;
        dfly2_ld_stream_v8(w_row + (j << 4), w0, w1);
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (b < batch_size) {
                uint4 x0, x1;
                ld_el_v8(concat_in + static_cast<size_t>(b) * k + (j << 4), x0, x1);
                acc[b] += dfly2_dot8_bf16_bf16(x0, w0) + dfly2_dot8_bf16_bf16(x1, w1);
            }
        }
    }

    const float g0 = __bfloat162float(gate[row]);
    const float g1 = __bfloat162float(gate1[row]);
    const float g2 = __bfloat162float(gate2[row]);

    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        if (b < batch_size) {
            float sum = acc[b];
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off, 16);
            }
            if (half_lane == 0) {
                const float f_val = __bfloat162float(__float2bfloat16(sum));
                __nv_bfloat16* x_seq =
                    slots_x + (static_cast<size_t>(b) * num_slots) * hidden_size;
                const float x0 = __bfloat162float(x_seq[row]);
                x_seq[row] = __float2bfloat16(fmaf(g0, f_val, x0));
                if (num_slots > 1) {
                    const float x1 = __bfloat162float(x_seq[hidden_size + row]);
                    x_seq[hidden_size + row] = __float2bfloat16(fmaf(g1, f_val, x1));
                }
                if (num_slots > 2) {
                    const float x2 = __bfloat162float(x_seq[2 * hidden_size + row]);
                    x_seq[2 * hidden_size + row] = __float2bfloat16(fmaf(g2, f_val, x2));
                }
            }
        }
    }
    pdl_trigger_launch();
}

// SM120 BF16 Tensor Core (mma.sync.m16n8k16, strict FP32 accum, ZERO TF32) fuse012 eh_proj +
// gated residual add for B = 3..8.
// Grid: (ceil(H/16)) = 192 CTAs (1 wave on 188-SM RTX PRO 6000), Block: 128 (4 K-warps).
// Zero __syncthreads() inside the K loop!
__global__ __launch_bounds__(128, 4) void dfly2_fuse012_proj_add_tc_kernel(
    __nv_bfloat16* __restrict__ slots_x,
    const __nv_bfloat16* __restrict__ concat_in,
    const __nv_bfloat16* __restrict__ eh_proj,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ gate1,
    const __nv_bfloat16* __restrict__ gate2,
    int batch_size,
    int num_slots,
    int hidden_size) {
    const int row_base = static_cast<int>(blockIdx.x) * 16;
    if (row_base >= hidden_size) return;

    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;
    const int k = hidden_size * 2;

    __shared__ alignas(16) __nv_bfloat16 s_w[4][16][64]; // 8 KiB warp-private swizzled
    __shared__ alignas(16) __nv_bfloat16 s_x[4][8][64];  // 4 KiB warp-private swizzled
    __shared__ alignas(16) float s_red[4][16][8];        // 2 KiB K-warp reduction

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    const int w_r_base = (lane >> 2);       // 0..7
    const int w_c_v8 = (lane & 3) << 4;     // 0, 16, 32, 48
    const int x_r = lane >> 2;              // 0..7
    const int x_c_v8 = (lane & 3) << 4;     // 0, 16, 32, 48

    const int a_r = lane & 15;
    const int a_c_off = (lane & 16) >> 1;
    const int b_r = lane & 7;
    const int b_c_off = lane & 8;

    for (int kb = warp * 64; kb < k; kb += 256) {
        // Load W[16, 64] (2x v8 loads per lane -> 32 lanes * 32 BF16 = 1024 BF16 = 16x64).
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = w_r_base + half * 8;
            const int gr = row_base + r;
            uint4 v0 = zero4, v1 = zero4;
            if (gr < hidden_size) {
                dfly2_ld_stream_v8(eh_proj + static_cast<size_t>(gr) * k + kb + w_c_v8, v0, v1);
            }
            *reinterpret_cast<uint4*>(&s_w[warp][r][dfly2_swz64(r, w_c_v8)]) = v0;
            *reinterpret_cast<uint4*>(&s_w[warp][r][dfly2_swz64(r, w_c_v8 + 8)]) = v1;
        }

        // Load X[8, 64] (1x v8 load per lane -> 32 lanes * 16 BF16 = 512 BF16 = 8x64).
        uint4 x0 = zero4, x1 = zero4;
        if (x_r < batch_size) {
            ld_el_v8(concat_in + static_cast<size_t>(x_r) * k + kb + x_c_v8, x0, x1);
        }
        *reinterpret_cast<uint4*>(&s_x[warp][x_r][dfly2_swz64(x_r, x_c_v8)]) = x0;
        *reinterpret_cast<uint4*>(&s_x[warp][x_r][dfly2_swz64(x_r, x_c_v8 + 8)]) = x1;
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint4 af;
            ldmatrix_x4_b16(af.x, af.y, af.z, af.w,
                            &s_w[warp][a_r][dfly2_swz64(a_r, ks * 16 + a_c_off)]);
            uint32_t b0, b1;
            dfly2_ldmatrix_x2_b16(b0, b1,
                                  &s_x[warp][b_r][dfly2_swz64(b_r, ks * 16 + b_c_off)]);
            mma_m16n8k16_bf16_f32(
                acc.x, acc.y, acc.z, acc.w, af.x, af.y, af.z, af.w, b0, b1);
        }
        __syncwarp();
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) << 1;
    s_red[warp][r0][c0] = acc.x;
    s_red[warp][r0][c0 + 1] = acc.y;
    s_red[warp][r1][c0] = acc.z;
    s_red[warp][r1][c0 + 1] = acc.w;
    __syncthreads();

    // 128 threads map 1-to-1 to (r in 0..15, b in 0..7).
    const int r = tid >> 3;
    const int b = tid & 7;
    const int row = row_base + r;
    if (row < hidden_size && b < batch_size) {
        const float sum =
            (s_red[0][r][b] + s_red[1][r][b]) + (s_red[2][r][b] + s_red[3][r][b]);
        const float f_val = __bfloat162float(__float2bfloat16(sum));
        __nv_bfloat16* x_seq =
            slots_x + (static_cast<size_t>(b) * num_slots) * hidden_size;
        const float x0 = __bfloat162float(x_seq[row]);
        x_seq[row] = __float2bfloat16(fmaf(__bfloat162float(gate[row]), f_val, x0));
        if (num_slots > 1) {
            const float x1 = __bfloat162float(x_seq[hidden_size + row]);
            x_seq[hidden_size + row] =
                __float2bfloat16(fmaf(__bfloat162float(gate1[row]), f_val, x1));
        }
        if (num_slots > 2) {
            const float x2 = __bfloat162float(x_seq[2 * hidden_size + row]);
            x_seq[2 * hidden_size + row] =
                __float2bfloat16(fmaf(__bfloat162float(gate2[row]), f_val, x2));
        }
    }
    pdl_trigger_launch();
}

// ============================================================================
// 2. Fused 5-Layer Draft Boilerplate Kernels + Elementwise Helpers (PDL)
// ============================================================================

// Fuses post_proj_norm(proj_out) + residual_add(x_slots) + post_attention_layernorm(x_slots -> h_norm)
// for H = 3072 in ONE register-resident kernel (192 threads = 6 warps, 2 uint4s/thread = 16 BF16s).
// Exact T5 RMSNorm rounding order, zero second DRAM read of proj_out or x_slots.
__global__ __launch_bounds__(192, 4) void dfly2_post_norm_res_add_norm_3072_kernel(
    __nv_bfloat16* __restrict__ x_slots,
    const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ post_proj_norm_w,
    const __nv_bfloat16* __restrict__ post_attn_norm_w,
    __nv_bfloat16* __restrict__ h_norm_out,
    float eps) {
    constexpr int kHidden = 3072;
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
    __shared__ float s_warp[6];

    pdl_wait_primary();

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x); // 0..191
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..5

    const uint4* pv = reinterpret_cast<const uint4*>(proj_out + static_cast<size_t>(row) * kHidden);
    uint4* xv = reinterpret_cast<uint4*>(x_slots + static_cast<size_t>(row) * kHidden);
    uint4* hv = reinterpret_cast<uint4*>(h_norm_out + static_cast<size_t>(row) * kHidden);
    const uint4* w1v = reinterpret_cast<const uint4*>(post_proj_norm_w);
    const uint4* w2v = reinterpret_cast<const uint4*>(post_attn_norm_w);

    const uint4 p0 = dfly2_ld_ca_u4(pv + tid);
    const uint4 p1 = dfly2_ld_ca_u4(pv + tid + 192);

    float sq_p = dfly2_sum_sq_u4(p0) + dfly2_sum_sq_u4(p1);
    sq_p = warp_reduce_sum_f32(sq_p);
    if (lane == 0) s_warp[warp] = sq_p;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 6) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            s_warp[0] = rsqrtf(tot * kInvHidden + eps);
        }
    }
    __syncthreads();

    const float rstd_p = s_warp[0];
    const uint4 pn0 = dfly2_t5_norm_u4(p0, w1v[tid], rstd_p);
    const uint4 pn1 = dfly2_t5_norm_u4(p1, w1v[tid + 192], rstd_p);

    const uint4 x_old0 = dfly2_ld_ca_u4(xv + tid);
    const uint4 x_old1 = dfly2_ld_ca_u4(xv + tid + 192);

    float sq_x = 0.0f;
    const uint4 x_new0 = dfly2_add_u4_and_sq(x_old0, pn0, sq_x);
    const uint4 x_new1 = dfly2_add_u4_and_sq(x_old1, pn1, sq_x);

    xv[tid] = x_new0;
    xv[tid + 192] = x_new1;

    sq_x = warp_reduce_sum_f32(sq_x);
    if (lane == 0) s_warp[warp] = sq_x;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 6) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            s_warp[0] = rsqrtf(tot * kInvHidden + eps);
        }
    }
    __syncthreads();

    const float rstd_x = s_warp[0];
    hv[tid] = dfly2_t5_norm_u4(x_new0, w2v[tid], rstd_x);
    hv[tid + 192] = dfly2_t5_norm_u4(x_new1, w2v[tid + 192], rstd_x);
    pdl_trigger_launch();
}

// Fuses residual_add(x_slots += delta) + RMSNorm(x_slots -> h_norm_out) for H = 3072.
// Used at the end of every MLP block to feed either next layer's input_layernorm or final_norm.
__global__ __launch_bounds__(192, 4) void dfly2_res_add_norm_3072_kernel(
    __nv_bfloat16* __restrict__ x_slots,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ h_norm_out,
    float eps) {
    constexpr int kHidden = 3072;
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
    __shared__ float s_warp[6];

    pdl_wait_primary();

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    uint4* xv = reinterpret_cast<uint4*>(x_slots + static_cast<size_t>(row) * kHidden);
    const uint4* dv = reinterpret_cast<const uint4*>(delta + static_cast<size_t>(row) * kHidden);
    const uint4* wv = reinterpret_cast<const uint4*>(norm_w);
    uint4* hv = reinterpret_cast<uint4*>(h_norm_out + static_cast<size_t>(row) * kHidden);

    float sq_x = 0.0f;
    const uint4 x_new0 = dfly2_add_u4_and_sq(dfly2_ld_ca_u4(xv + tid), dfly2_ld_ca_u4(dv + tid), sq_x);
    const uint4 x_new1 =
        dfly2_add_u4_and_sq(dfly2_ld_ca_u4(xv + tid + 192), dfly2_ld_ca_u4(dv + tid + 192), sq_x);

    xv[tid] = x_new0;
    xv[tid + 192] = x_new1;

    sq_x = warp_reduce_sum_f32(sq_x);
    if (lane == 0) s_warp[warp] = sq_x;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 6) ? s_warp[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            s_warp[0] = rsqrtf(tot * kInvHidden + eps);
        }
    }
    __syncthreads();

    const float rstd_x = s_warp[0];
    hv[tid] = dfly2_t5_norm_u4(x_new0, wv[tid], rstd_x);
    hv[tid + 192] = dfly2_t5_norm_u4(x_new1, wv[tid + 192], rstd_x);
    pdl_trigger_launch();
}

__global__ void dfly2_residual_add_kernel(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ delta,
    int count) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if ((count & 7) == 0) {
        const int vec_len = count >> 3;
        if (idx < vec_len) {
            uint4* yv = reinterpret_cast<uint4*>(y);
            const uint4* dv = reinterpret_cast<const uint4*>(delta);
            float dummy_sq = 0.0f;
            yv[idx] = dfly2_add_u4_and_sq(yv[idx], dv[idx], dummy_sq);
        }
    } else if (idx < count) {
        y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(delta[idx]));
    }
}

__global__ void dfly2_swiglu_plain_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int count) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx < count) {
        const float g = __bfloat162float(gate[idx]);
        const float u = __bfloat162float(up[idx]);
        out[idx] = __float2bfloat16(dfly2_silu_dev(g) * u);
    }
}

__global__ void dfly2_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    int count) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx < count) {
        out[idx] = __bfloat162float(in[idx]);
    }
}

// Derive default 1D text positions [b, s] = dev_hist_lens[b] + s when dev_pos_t is not provided.
__global__ void dfly2_fill_default_pos_kernel(
    const int32_t* __restrict__ dev_hist_lens,
    const int32_t* __restrict__ dev_rope_deltas,
    int32_t* __restrict__ out_pos_t,
    int batch_size,
    int num_slots) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx >= batch_size * num_slots) return;
    const int b = idx / num_slots;
    const int s = idx - b * num_slots;
    const int32_t base = dfly2_ld_ca_s32(dev_hist_lens + b);
    const int32_t delta = (dev_rope_deltas != nullptr) ? dfly2_ld_ca_s32(dev_rope_deltas + b) : 0;
    out_pos_t[idx] = base + s + delta;
}

// ============================================================================
// 3. SM120 Tensor Core Absorbed MLA Kernel (mma.sync.m16n8k16, strict FP32 accum)
//    16 Q heads x Bc=16 KV tile sharing compressed KV across all 16 heads (and
//    across all draft slots in L2), power-of-2 page shift, 128-bit streaming loads,
//    zero-barrier empty-tile skip and direct output without a merge for split_k == 1.
// ============================================================================

__device__ __forceinline__ int dfly2_kv_physical_slot(
    const int32_t* page_table, const Dfly2FastDivMod& page_dm, int page_size, int logical_pos) {
    if (page_table == nullptr || page_size <= 0) {
        return logical_pos;
    }
    int page_idx = 0;
    int page_off = 0;
    page_dm.divmod(logical_pos, page_idx, page_off);
    return dfly2_ld_ca_s32(page_table + page_idx) * page_size + page_off;
}

template <bool kIsFp8Kv, bool kSplitK>
__global__ __launch_bounds__(128, 2) void dfly2_mla_tc16_stage1_kernel(
    const __nv_bfloat16* __restrict__ q_absorbed, // [B * num_slots, nH, 512]
    const __nv_bfloat16* __restrict__ q_full,     // [B * num_slots, nH, 256]
    const __nv_bfloat16* __restrict__ kv_bf16,
    const uint8_t* __restrict__ latent_fp8,
    const float* __restrict__ latent_scales,
    const __nv_bfloat16* __restrict__ k_rope_bf16,
    const int32_t* __restrict__ page_tables,      // [B, max_pages_per_seq] or [max_pages]
    int max_pages_per_seq,
    Dfly2FastDivMod page_dm,
    int page_size,
    const int32_t* __restrict__ dev_hist_lens,    // [B] nullable (falls back to host_hist_len)
    int host_hist_len,
    const int32_t* __restrict__ sparse_indices,   // [B, sparse_stride] nullable
    int sparse_stride,
    int num_sparse_indices,
    const __nv_bfloat16* __restrict__ extra_kv,   // [B * num_slots, 576]
    const __nv_bfloat16* __restrict__ sinks_bf16, // [nH] used directly when !kSplitK
    float* __restrict__ o_latent,                 // [B * num_slots, nH, 512] used when !kSplitK
    float* __restrict__ split_o,                  // [B * num_slots, nH, split_k, 512]
    float* __restrict__ split_m,                  // [B * num_slots, nH, split_k]
    float* __restrict__ split_l,                  // [B * num_slots, nH, split_k]
    int batch_size,
    int num_slots,
    int num_heads,
    Dfly2FastDivMod hg_dm,
    Dfly2FastDivMod split_dm,
    int split_k,
    float softmax_scale) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank);      // 512
    constexpr int kRope = static_cast<int>(Hy41Config::kQkRopeHeadDim);   // 64
    constexpr int kQkD = static_cast<int>(Hy41Config::kQkHeadDim);        // 256
    constexpr int kQkN = static_cast<int>(Hy41Config::kQkNopeHeadDim);    // 192
    constexpr int kComp = static_cast<int>(Hy41Config::kKvCompressedDim); // 576

    int s = 0;
    int hg = 0;
    hg_dm.divmod(static_cast<int>(blockIdx.x), s, hg);
    const int split_idx = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int head_base = hg << 4;

    if (s >= num_slots || head_base >= num_heads || split_idx >= split_k || b >= batch_size) {
        if constexpr (kSplitK) pdl_trigger_launch();
        return;
    }

    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp = tid >> 5;                     // 0..3
    const int lane = tid & 31;
    const size_t q_row_base = static_cast<size_t>(b) * num_slots + static_cast<size_t>(s);

    const int hist_len =
        (dev_hist_lens != nullptr) ? dfly2_ld_ca_s32(dev_hist_lens + b) : host_hist_len;
    const bool use_sparse = (sparse_indices != nullptr && num_sparse_indices > 0);
    const int hist_items =
        use_sparse ? ((hist_len > 0) ? num_sparse_indices : 0) : max(0, hist_len);
    const int self_items = (extra_kv != nullptr) ? (s + 1) : 0;
    const int total_items = hist_items + self_items;

    int slice_start = 0;
    int slice_end = total_items;
    if constexpr (kSplitK) {
        const int total_tiles = (total_items + 15) >> 4;
        int tiles_per_split = 0;
        int rem_tiles = 0;
        split_dm.divmod(total_tiles, tiles_per_split, rem_tiles);
        const int t0 = split_idx * tiles_per_split + min(split_idx, rem_tiles);
        const int t_cnt = tiles_per_split + ((split_idx < rem_tiles) ? 1 : 0);
        slice_start = t0 << 4;
        slice_end = min(total_items, slice_start + (t_cnt << 4));
        if (slice_start >= slice_end) {
            pdl_trigger_launch();
            if (tid < 16 && head_base + tid < num_heads) {
                const size_t q_idx = q_row_base * num_heads + static_cast<size_t>(head_base + tid);
                const size_t sk_idx = q_idx * static_cast<size_t>(split_k) + static_cast<size_t>(split_idx);
                split_m[sk_idx] = -INFINITY;
                split_l[sk_idx] = 0.0f;
            }
            return;
        }
    } else if (slice_start >= slice_end) {
        for (int h_off = warp; h_off < 16; h_off += 4) {
            const int head = head_base + h_off;
            if (head < num_heads) {
                float* out_ptr = o_latent + (q_row_base * num_heads + static_cast<size_t>(head)) * kLora;
                for (int d = lane * 4; d < kLora; d += 128) {
                    *reinterpret_cast<float4*>(out_ptr + d) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        pdl_trigger_launch();
        return;
    }

    // 27 KiB SMEM: warp-private s_c[4][16][128] (16 KiB) + s_r[4][16][24] (3 KiB) + s_scores[2] (8 KiB).
    __shared__ alignas(16) __nv_bfloat16 s_c[4][16][128];
    __shared__ alignas(16) __nv_bfloat16 s_r[4][16][24];
    __shared__ alignas(16) float4 s_scores[2][4][32][2];

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // Stage Q_absorbed[16, 128] and Q_rope[16, 16] for this warp's dim slice into SMEM -> registers.
    {
        const int col8 = (lane & 15) * 8;
        const int r_par = lane >> 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = (j << 1) + r_par;
            const int head = head_base + r;
            const uint4 qv =
                (head < num_heads)
                    ? dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(
                          q_absorbed + (q_row_base * num_heads + static_cast<size_t>(head)) * kLora +
                          warp * 128 + col8))
                    : zero4;
            *reinterpret_cast<uint4*>(&s_c[warp][r][dfly2_swz128(r, col8)]) = qv;
        }
        const int qr_row = lane >> 1;      // 0..15
        const int qr_col = (lane & 1) * 8; // 0 or 8
        const int head_r = head_base + qr_row;
        const uint4 qrv =
            (head_r < num_heads)
                ? dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(
                      q_full + (q_row_base * num_heads + static_cast<size_t>(head_r)) * kQkD +
                      kQkN + warp * 16 + qr_col))
                : zero4;
        *reinterpret_cast<uint4*>(&s_r[warp][qr_row][qr_col]) = qrv;
    }
    __syncwarp();

    uint4 q_c[8];
    const int q_r_idx = lane & 15;
    const int q_c_off = (lane & 16) >> 1;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_x4_b16(
            q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w,
            &s_c[warp][q_r_idx][dfly2_swz128(q_r_idx, ks * 16 + q_c_off)]);
    }
    uint4 q_r;
    ldmatrix_x4_b16(q_r.x, q_r.y, q_r.z, q_r.w, &s_r[warp][q_r_idx][q_c_off]);
    __syncwarp();

    const int32_t* pt = (page_tables != nullptr)
                            ? (page_tables + static_cast<size_t>(b) * max_pages_per_seq)
                            : nullptr;
    const int32_t* sp_row =
        use_sparse ? (sparse_indices + static_cast<size_t>(b) * sparse_stride) : nullptr;
    const __nv_bfloat16* seq_extra_kv =
        (extra_kv != nullptr)
            ? (extra_kv + static_cast<size_t>(b) * num_slots * kComp)
            : nullptr;

    float4 o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;
    const float scale_log2 = softmax_scale * kDfly2Log2E;
    const int pair = lane & 3;
    int score_buf = 0;

    // Main KV loop: 16 KV tokens per iteration, double-buffered score merge (1 barrier / 16 tokens).
    for (int base = slice_start; base < slice_end; base += 16) {
        // Resolve physical slot codes in lanes 0..15 (0 SMEM!).
        // Encoding: >= 0 => physical history slot; <= -2 => self extra_kv index (-code - 2); -1 => invalid.
        int my_code = -1;
        if (lane < 16) {
            const int item = base + lane;
            if (item < slice_end) {
                if (item < hist_items) {
                    const int32_t kpos = use_sparse ? dfly2_ld_ca_s32(sp_row + item) : item;
                    if (kpos >= 0 && kpos < hist_len) {
                        my_code = dfly2_kv_physical_slot(pt, page_dm, page_size, kpos);
                    }
                } else {
                    const int e = item - hist_items;
                    if (e >= 0 && e <= s) {
                        my_code = -(e + 2);
                    }
                }
            }
        }
        const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, (lane < 16) && (my_code != -1)) & 0xFFFFu;
        if (valid_mask == 0u) {
            continue;
        }

        // Load warp's 128 latent dims + 16 RoPE dims for all 16 KV rows into warp-private SMEM.
        if constexpr (!kIsFp8Kv) {
            const int col8 = (lane & 15) * 8;
            const int r_par = lane >> 4;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = (j << 1) + r_par;
                const int code = __shfl_sync(0xFFFFFFFFu, my_code, r);
                uint4 cv = zero4;
                if (code >= 0) {
                    cv = dfly2_ld_na_en_u4(kv_bf16 + static_cast<size_t>(code) * kComp +
                                           warp * 128 + col8);
                } else if (code <= -2) {
                    const int e = -code - 2;
                    cv = dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(
                        seq_extra_kv + static_cast<size_t>(e) * kComp + warp * 128 + col8));
                }
                *reinterpret_cast<uint4*>(&s_c[warp][r][dfly2_swz128(r, col8)]) = cv;
            }
            const int rr = lane >> 1;
            const int rc = (lane & 1) * 8;
            const int code_r = __shfl_sync(0xFFFFFFFFu, my_code, rr);
            uint4 rv = zero4;
            if (code_r >= 0) {
                rv = dfly2_ld_na_en_u4(kv_bf16 + static_cast<size_t>(code_r) * kComp +
                                       kLora + warp * 16 + rc);
            } else if (code_r <= -2) {
                const int e = -code_r - 2;
                rv = dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(
                    seq_extra_kv + static_cast<size_t>(e) * kComp + kLora + warp * 16 + rc));
            }
            *reinterpret_cast<uint4*>(&s_r[warp][rr][rc]) = rv;
        } else {
            const int col16 = (lane & 7) * 16;
            const int r_grp = lane >> 3; // 0..3
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = (j << 2) + r_grp;
                const int code = __shfl_sync(0xFFFFFFFFu, my_code, r);
                uint4 b0 = zero4, b1 = zero4;
                if (code >= 0) {
                    const uint4 raw_fp8 = dfly2_ld_na_en_u4(
                        latent_fp8 + static_cast<size_t>(code) * kLora + warp * 128 + col16);
                    const float sc = dfly2_ld_ca_f32(
                        latent_scales + static_cast<size_t>(code) * kMlaKvFp8ScaleGroups + warp);
                    dfly2_dequant_fp8x16_to_bf16x16(raw_fp8, sc, b0, b1);
                } else if (code <= -2) {
                    const int e = -code - 2;
                    const __nv_bfloat16* ep =
                        seq_extra_kv + static_cast<size_t>(e) * kComp + warp * 128 + col16;
                    b0 = dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(ep));
                    b1 = dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(ep + 8));
                }
                *reinterpret_cast<uint4*>(&s_c[warp][r][dfly2_swz128(r, col16)]) = b0;
                *reinterpret_cast<uint4*>(&s_c[warp][r][dfly2_swz128(r, col16 + 8)]) = b1;
            }
            const int rr = lane >> 1;
            const int rc = (lane & 1) * 8;
            const int code_r = __shfl_sync(0xFFFFFFFFu, my_code, rr);
            uint4 rv = zero4;
            if (code_r >= 0) {
                rv = dfly2_ld_na_en_u4(k_rope_bf16 + static_cast<size_t>(code_r) * kRope +
                                       warp * 16 + rc);
            } else if (code_r <= -2) {
                const int e = -code_r - 2;
                rv = dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(
                    seq_extra_kv + static_cast<size_t>(e) * kComp + kLora + warp * 16 + rc));
            }
            *reinterpret_cast<uint4*>(&s_r[warp][rr][rc]) = rv;
        }
        __syncwarp();

        // Compute warp's partial S_w[16, 16] = Q_c_w @ K_c_w^T + Q_r_w @ K_r_w^T.
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int kr = (lane & 7) + ((lane & 16) >> 1);
        const int kc = lane & 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint4 kf;
            ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w,
                            &s_c[warp][kr][dfly2_swz128(kr, ks * 16 + kc)]);
            mma_m16n8k16_bf16_f32(
                s0.x, s0.y, s0.z, s0.w, q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w, kf.x, kf.y);
            mma_m16n8k16_bf16_f32(
                s1.x, s1.y, s1.z, s1.w, q_c[ks].x, q_c[ks].y, q_c[ks].z, q_c[ks].w, kf.z, kf.w);
        }
        {
            uint4 kf;
            ldmatrix_x4_b16(kf.x, kf.y, kf.z, kf.w, &s_r[warp][kr][kc]);
            mma_m16n8k16_bf16_f32(
                s0.x, s0.y, s0.z, s0.w, q_r.x, q_r.y, q_r.z, q_r.w, kf.x, kf.y);
            mma_m16n8k16_bf16_f32(
                s1.x, s1.y, s1.z, s1.w, q_r.x, q_r.y, q_r.z, q_r.w, kf.z, kf.w);
        }

        // 4-warp partial score reduction (double-buffered -> strictly 1 barrier per 16 KV tokens).
        s_scores[score_buf][warp][lane][0] = s0;
        s_scores[score_buf][warp][lane][1] = s1;
        __syncthreads();

        s0 = s_scores[score_buf][0][lane][0];
        s1 = s_scores[score_buf][0][lane][1];
        #pragma unroll
        for (int sw = 1; sw < 4; ++sw) {
            const float4 wa = s_scores[score_buf][sw][lane][0];
            const float4 wb = s_scores[score_buf][sw][lane][1];
            s0.x += wa.x; s0.y += wa.y; s0.z += wa.z; s0.w += wa.w;
            s1.x += wb.x; s1.y += wb.y; s1.z += wb.z; s1.w += wb.w;
        }
        score_buf ^= 1;

        s0.x *= scale_log2; s0.y *= scale_log2; s0.z *= scale_log2; s0.w *= scale_log2;
        s1.x *= scale_log2; s1.y *= scale_log2; s1.z *= scale_log2; s1.w *= scale_log2;

        if (valid_mask != 0xFFFFu) {
            const int c0 = pair << 1;
            const int c1 = c0 + 1;
            const int c4 = c0 + 8;
            const int c5 = c4 + 1;
            if (!(valid_mask & (1u << c0))) { s0.x = -INFINITY; s0.z = -INFINITY; }
            if (!(valid_mask & (1u << c1))) { s0.y = -INFINITY; s0.w = -INFINITY; }
            if (!(valid_mask & (1u << c4))) { s1.x = -INFINITY; s1.z = -INFINITY; }
            if (!(valid_mask & (1u << c5))) { s1.y = -INFINITY; s1.w = -INFINITY; }
        }

        // Exact online FP32 softmax (base-2).
        const float n0 = dfly2_row4_max(fmaxf(fmaxf(s0.x, s0.y), fmaxf(s1.x, s1.y)));
        const float n1 = dfly2_row4_max(fmaxf(fmaxf(s0.z, s0.w), fmaxf(s1.z, s1.w)));
        const float m_new0 = fmaxf(m0, n0);
        const float m_new1 = fmaxf(m1, n1);
        const float alpha0 =
            (m0 == -INFINITY) ? 0.0f : ((m_new0 == m0) ? 1.0f : dfly2_ex2_ftz(m0 - m_new0));
        const float alpha1 =
            (m1 == -INFINITY) ? 0.0f : ((m_new1 == m1) ? 1.0f : dfly2_ex2_ftz(m1 - m_new1));

        const float p0 = (s0.x == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s0.x - m_new0);
        const float p1 = (s0.y == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s0.y - m_new0);
        const float p2 = (s0.z == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s0.z - m_new1);
        const float p3 = (s0.w == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s0.w - m_new1);
        const float p4 = (s1.x == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s1.x - m_new0);
        const float p5 = (s1.y == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s1.y - m_new0);
        const float p6 = (s1.z == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s1.z - m_new1);
        const float p7 = (s1.w == -INFINITY) ? 0.0f : dfly2_ex2_ftz(s1.w - m_new1);

        l0 = fmaf(l0, alpha0, (p0 + p1) + (p4 + p5));
        l1 = fmaf(l1, alpha1, (p2 + p3) + (p6 + p7));
        m0 = m_new0;
        m1 = m_new1;

        const uint4 pf = make_uint4(
            dfly2_pack_bf16x2(p0, p1),
            dfly2_pack_bf16x2(p2, p3),
            dfly2_pack_bf16x2(p4, p5),
            dfly2_pack_bf16x2(p6, p7));

        // O_w[16, 128] = O_w * alpha + P[16, 16] @ s_c[warp][16, 128] (0 extra HBM loads!).
        const int vr = lane & 15;
        const int vc_off = (lane & 16) >> 1;
        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            uint4 vf;
            dfly2_ldmatrix_x4_trans_b16(
                vf.x, vf.y, vf.z, vf.w, &s_c[warp][vr][dfly2_swz128(vr, ds * 16 + vc_off)]);
            float4& oa = o[2 * ds];
            oa.x *= alpha0; oa.y *= alpha0; oa.z *= alpha1; oa.w *= alpha1;
            mma_m16n8k16_bf16_f32(oa.x, oa.y, oa.z, oa.w, pf.x, pf.y, pf.z, pf.w, vf.x, vf.y);
            float4& ob = o[2 * ds + 1];
            ob.x *= alpha0; ob.y *= alpha0; ob.z *= alpha1; ob.w *= alpha1;
            mma_m16n8k16_bf16_f32(ob.x, ob.y, ob.z, ob.w, pf.x, pf.y, pf.z, pf.w, vf.z, vf.w);
        }
        __syncwarp();
    }

    // Epilogue: ZERO cross-warp merge! Each warp writes its own 128 output dims directly.
    l0 = dfly2_row4_sum(l0);
    l1 = dfly2_row4_sum(l1);
    const int row0 = lane >> 2;

    pdl_trigger_launch();

    #pragma unroll
    for (int h_half = 0; h_half < 2; ++h_half) {
        const int head = head_base + row0 + h_half * 8;
        if (head >= num_heads) continue;
        const float m_val = h_half ? m1 : m0;
        const float l_val = h_half ? l1 : l0;
        const size_t q_idx = q_row_base * num_heads + static_cast<size_t>(head);
        if constexpr (kSplitK) {
            const size_t sk_idx = q_idx * static_cast<size_t>(split_k) + static_cast<size_t>(split_idx);
            if (warp == 0 && pair == 0) {
                split_m[sk_idx] = m_val;
                split_l[sk_idx] = l_val;
            }
            float* dst = split_o + sk_idx * kLora + warp * 128;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float x = h_half ? o[j].z : o[j].x;
                const float y = h_half ? o[j].w : o[j].y;
                *reinterpret_cast<float2*>(dst + j * 8 + (pair << 1)) = make_float2(x, y);
            }
        } else {
            float scale_out = (l_val > 0.0f) ? dfly2_rcp_f32(l_val) : 0.0f;
            if (l_val > 0.0f && sinks_bf16 != nullptr) {
                const float s_h = __bfloat162float(__ldg(sinks_bf16 + head));
                const float lse = fmaf(m_val, kDfly2Ln2, dfly2_log_pos(l_val));
                scale_out *= dfly2_sigmoid_dev(lse - s_h);
            }
            float* dst = o_latent + q_idx * kLora + warp * 128;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float x = (h_half ? o[j].z : o[j].x) * scale_out;
                const float y = (h_half ? o[j].w : o[j].y) * scale_out;
                *reinterpret_cast<float2*>(dst + j * 8 + (pair << 1)) = make_float2(x, y);
            }
        }
    }
}

// Merge Split-K absorbed MLA partials with exact online log-sum-exp (base-2) & learnable BF16 sink.
// Vectorized 128-bit float4 loads/stores (128 threads = 4 floats/thread = 512 dims).
__global__ __launch_bounds__(128, 4) void dfly2_mla_splitk_merge_kernel(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const __nv_bfloat16* __restrict__ sinks_bf16,
    float* __restrict__ o_latent,
    int batch_size,
    int num_slots,
    int num_heads,
    int split_k) {
    constexpr int kLora = static_cast<int>(Hy41Config::kKvLoraRank); // 512

    pdl_wait_primary();

    const int h = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (h >= num_heads || s >= num_slots || b >= batch_size) return;

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const size_t q_idx =
        (static_cast<size_t>(b) * num_slots + static_cast<size_t>(s)) * num_heads +
        static_cast<size_t>(h);
    const size_t sk_base = q_idx * static_cast<size_t>(split_k);

    __shared__ float s_w[kDfly2MlaMaxSplitK];
    __shared__ float s_final_scale;

    if (tid == 0) {
        float m_global = -INFINITY;
        for (int k = 0; k < split_k; ++k) {
            const float lk = dfly2_ld_ca_f32(split_l + sk_base + k);
            if (lk > 0.0f) {
                m_global = fmaxf(m_global, dfly2_ld_ca_f32(split_m + sk_base + k));
            }
        }
        float l_global = 0.0f;
        for (int k = 0; k < split_k; ++k) {
            const float lk = dfly2_ld_ca_f32(split_l + sk_base + k);
            float w = 0.0f;
            if (lk > 0.0f && m_global != -INFINITY) {
                w = dfly2_ex2_ftz(dfly2_ld_ca_f32(split_m + sk_base + k) - m_global);
                l_global = fmaf(lk, w, l_global);
            }
            s_w[k] = w;
        }
        float scale_out = (l_global > 0.0f) ? dfly2_rcp_f32(l_global) : 0.0f;
        if (l_global > 0.0f && sinks_bf16 != nullptr) {
            const float s_h = __bfloat162float(__ldg(sinks_bf16 + h));
            const float lse = fmaf(m_global, kDfly2Ln2, dfly2_log_pos(l_global));
            scale_out *= dfly2_sigmoid_dev(lse - s_h);
        }
        s_final_scale = scale_out;
    }
    __syncthreads();

    const float final_scale = s_final_scale;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (final_scale != 0.0f) {
        for (int k = 0; k < split_k; ++k) {
            const float w = s_w[k];
            if (w != 0.0f) {
                const float* src_o = split_o + (sk_base + static_cast<size_t>(k)) * kLora;
                const uint4 raw = dfly2_ld_ca_u4(reinterpret_cast<const uint4*>(src_o) + tid);
                const float4 v = *reinterpret_cast<const float4*>(&raw);
                acc.x = fmaf(v.x, w, acc.x);
                acc.y = fmaf(v.y, w, acc.y);
                acc.z = fmaf(v.z, w, acc.z);
                acc.w = fmaf(v.w, w, acc.w);
            }
        }
    }

    float4* dst = reinterpret_cast<float4*>(o_latent + q_idx * kLora);
    dst[tid] = make_float4(acc.x * final_scale, acc.y * final_scale,
                           acc.z * final_scale, acc.w * final_scale);
    pdl_trigger_launch();
}

// ============================================================================
// 4. Algebraic H_k Precompute + Fused INT4 Logit Correction & Confidence Head
// ============================================================================

// Precomputes RMSNorm(H_k, hidden_norm) AND the H_k half of confidence_head (+ bias)
// in ONE vectorized pass over all M = B * num_slots rows.
__global__ __launch_bounds__(256, 4) void dfly2_lc_precompute_h_norm_and_conf_kernel(
    const __nv_bfloat16* __restrict__ h_final,     // [M, H]
    const __nv_bfloat16* __restrict__ hidden_norm, // [H]
    const __nv_bfloat16* __restrict__ conf_weight, // [H + lc_rank] nullable
    const __nv_bfloat16* __restrict__ conf_bias,   // [1] nullable
    __nv_bfloat16* __restrict__ out_h_norm_all,    // [M, H]
    float* __restrict__ out_conf_h,                // [M] nullable
    int total_rows,
    int hidden_size,
    float inv_hidden_size,
    float eps) {
    __shared__ float warp_sq[8];
    __shared__ float warp_conf[8];

    pdl_wait_primary();

    const int m = static_cast<int>(blockIdx.x);
    if (m >= total_rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vec_len = hidden_size >> 3;

    const uint4* hv = reinterpret_cast<const uint4*>(h_final + static_cast<size_t>(m) * hidden_size);
    const uint4* wnv = reinterpret_cast<const uint4*>(hidden_norm);
    const uint4* cwv = (conf_weight != nullptr) ? reinterpret_cast<const uint4*>(conf_weight) : nullptr;
    uint4* ov = reinterpret_cast<uint4*>(out_h_norm_all + static_cast<size_t>(m) * hidden_size);

    float sq = 0.0f;
    float conf_acc = 0.0f;
    for (int i = tid; i < vec_len; i += static_cast<int>(blockDim.x)) {
        const uint4 x = dfly2_ld_ca_u4(hv + i);
        sq += dfly2_sum_sq_u4(x);
        if (cwv != nullptr) {
            conf_acc += dfly2_dot8_bf16_bf16(x, cwv[i]);
        }
    }

    sq = warp_reduce_sum_f32(sq);
    if (cwv != nullptr) {
        conf_acc = warp_reduce_sum_f32(conf_acc);
    }
    if (lane == 0) {
        warp_sq[warp] = sq;
        warp_conf[warp] = conf_acc;
    }
    __syncthreads();

    if (warp == 0) {
        float tot_sq = (lane < 8) ? warp_sq[lane] : 0.0f;
        tot_sq = warp_reduce_sum_f32(tot_sq);
        float tot_conf = (lane < 8) ? warp_conf[lane] : 0.0f;
        tot_conf = warp_reduce_sum_f32(tot_conf);
        if (lane == 0) {
            warp_sq[0] = rsqrtf(tot_sq * inv_hidden_size + eps);
            if (out_conf_h != nullptr) {
                const float bias = (conf_bias != nullptr) ? __bfloat162float(conf_bias[0]) : 0.0f;
                out_conf_h[m] = tot_conf + bias;
            }
        }
    }
    __syncthreads();

    const float rstd = warp_sq[0];
    for (int i = tid; i < vec_len; i += static_cast<int>(blockDim.x)) {
        ov[i] = dfly2_t5_norm_u4(dfly2_ld_ca_u4(hv + i), wnv[i], rstd);
    }
    pdl_trigger_launch();
}

// Precomputes the H_k halves of gate_proj and up_proj ONCE across up to kTileM rows
// using 128-bit streaming uint4 INT4 weight loads (4 groups/iter) + branchless lop3/sub.rn.bf16x2.
// In each 32-lane warp: lanes 0..15 process gate_proj, lanes 16..31 process up_proj (4 lanes/group x 4 groups).
template <int kTileM>
__global__ __launch_bounds__(128, 4) void dfly2_lc_precompute_gate_up_h_kernel(
    const __nv_bfloat16* __restrict__ h_norm_all, // [M, H]
    const int32_t* __restrict__ gate_packed,      // [lc_inter, (2*H)/8]
    const __nv_bfloat16* __restrict__ gate_scale, // [lc_inter, (2*H)/group_size]
    const int32_t* __restrict__ up_packed,        // [lc_inter, (2*H)/8]
    const __nv_bfloat16* __restrict__ up_scale,   // [lc_inter, (2*H)/group_size]
    float* __restrict__ out_gate_h,               // [M, lc_inter]
    float* __restrict__ out_up_h,                 // [M, lc_inter]
    int total_rows,
    int lc_inter,
    int hidden_size) {
    // 4-group K tile: kTileM * 64 uint4s (<= 8 * 64 * 16 = 8 KiB SMEM).
    __shared__ uint4 s_x[kTileM][64];

    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_in_block = tid >> 5;            // 0..3
    const int lane = tid & 31;                     // 0..31
    const int half_lane = lane & 15;               // 0..15
    const int is_up = lane >> 4;                   // 0 = gate, 1 = up
    const int g_in_tile = half_lane >> 2;          // 0..3 (4 groups concurrently)
    const int u4_in_grp = half_lane & 3;           // 0..3 (4 uint4s per 128-elem group)

    const int row = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    const int m0 = static_cast<int>(blockIdx.y) * kTileM;
    const int m_cnt = min(kTileM, total_rows - m0);
    if (m_cnt <= 0) return;

    const int full_k_packed = (hidden_size * 2) >> 3;
    const int full_num_groups = (hidden_size * 2) >> 7; // group_size = 128
    const int half_num_groups = hidden_size >> 7;       // 24 for H = 3072

    const uint4* w_row_u4 = nullptr;
    const __nv_bfloat16* s_row = nullptr;
    if (row < lc_inter) {
        w_row_u4 = reinterpret_cast<const uint4*>(
            (is_up ? up_packed : gate_packed) + static_cast<size_t>(row) * full_k_packed);
        s_row = (is_up ? up_scale : gate_scale) + static_cast<size_t>(row) * full_num_groups;
    }

    float acc[kTileM];
    #pragma unroll
    for (int m = 0; m < kTileM; ++m) {
        acc[m] = 0.0f;
    }

    for (int g_base = 0; g_base < half_num_groups; g_base += 4) {
        const int tile_groups = min(4, half_num_groups - g_base);
        const int tile_u4s = tile_groups << 4;
        const int g_word_base = g_base << 4;
        for (int idx = tid; idx < m_cnt * 64; idx += 128) {
            const int lm = idx >> 6;
            const int lw = idx & 63;
            if (lw < tile_u4s) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    h_norm_all + static_cast<size_t>(m0 + lm) * hidden_size);
                s_x[lm][lw] = dfly2_ld_ca_u4(src + g_word_base + lw);
            }
        }
        __syncthreads();

        const int g = g_base + g_in_tile;
        if (row < lc_inter && g < half_num_groups) {
            const uint4 w_u4 = dfly2_ld_stream_u4(w_row_u4 + (g << 2) + u4_in_grp);
            const float sc = __bfloat162float(__ldg(s_row + g));
            const int smem_base = (g_in_tile << 4) + (u4_in_grp << 2);
            #pragma unroll
            for (int m = 0; m < kTileM; ++m) {
                if (m < m_cnt) {
                    acc[m] = fmaf(dfly2_dot32_bf16_int4_u4(&s_x[m][smem_base], w_u4), sc, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row < lc_inter) {
        #pragma unroll
        for (int m = 0; m < kTileM; ++m) {
            if (m < m_cnt) {
                float v = acc[m];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 16);
                }
                if (half_lane == 0) {
                    float* dst = is_up ? out_up_h : out_gate_h;
                    dst[static_cast<size_t>(m0 + m) * lc_inter + static_cast<size_t>(row)] = v;
                }
            }
        }
    }
    pdl_trigger_launch();
}

// B=1 fused prep_embed + embed-half INT4 gate/up (128-bit uint4 streaming loads + lop3) + SwiGLU!
__global__ __launch_bounds__(128, 4) void dfly2_lc_int4_gate_up_embed_swiglu_b1_fused_kernel(
    const __nv_bfloat16* __restrict__ embed_tokens,
    const __nv_bfloat16* __restrict__ embed_norm,
    const int32_t* __restrict__ dev_anchor_token_id,
    int32_t host_anchor_token_id,
    const int32_t* __restrict__ dev_draft_tokens,
    const int32_t* __restrict__ dev_early_stop,
    const int32_t* __restrict__ gate_packed,      // [lc_inter, (2*H)/8]
    const __nv_bfloat16* __restrict__ gate_scale, // [lc_inter, (2*H)/128]
    const int32_t* __restrict__ up_packed,
    const __nv_bfloat16* __restrict__ up_scale,
    const float* __restrict__ gate_h_slot,        // [lc_inter] precomputed H_k half
    const float* __restrict__ up_h_slot,          // [lc_inter] precomputed H_k half
    __nv_bfloat16* __restrict__ lc_mid_out,       // [lc_inter]
    int slot_idx,
    int lc_inter,
    int hidden_size,
    int vocab_size,
    float inv_hidden_size,
    float eps) {
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop) != 0) {
        pdl_trigger_launch();
        return;
    }

    extern __shared__ __nv_bfloat16 smem_emb[]; // [hidden_size] BF16 (6 KiB for H = 3072)
    __shared__ float s_warp_sq[4];

    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int warp_in_block = tid >> 5;            // 0..3
    const int lane = tid & 31;                     // 0..31

    int32_t prev_tok = 0;
    if (slot_idx == 0) {
        prev_tok = (dev_anchor_token_id != nullptr)
                       ? dfly2_ld_ca_s32(dev_anchor_token_id)
                       : host_anchor_token_id;
    } else {
        prev_tok = dfly2_ld_ca_s32(dev_draft_tokens + (slot_idx - 1));
    }
    if (prev_tok < 0 || prev_tok >= vocab_size) prev_tok = 0;

    const int vec_h = hidden_size >> 3; // 384 uint4s for H = 3072
    const uint4* emb_v = reinterpret_cast<const uint4*>(
        embed_tokens + static_cast<size_t>(prev_tok) * hidden_size);
    const uint4* nw_v = reinterpret_cast<const uint4*>(embed_norm);
    uint4* smem_v = reinterpret_cast<uint4*>(smem_emb);

    float sq = 0.0f;
    for (int i = tid; i < vec_h; i += 128) {
        const uint4 x = emb_v[i];
        smem_v[i] = x;
        sq += dfly2_sum_sq_u4(x);
    }
    sq = warp_reduce_sum_f32(sq);
    if (lane == 0) s_warp_sq[warp_in_block] = sq;
    __syncthreads();

    if (warp_in_block == 0) {
        float tot = (lane < 4) ? s_warp_sq[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            s_warp_sq[0] = rsqrtf(tot * inv_hidden_size + eps);
        }
    }
    __syncthreads();

    const float rstd = s_warp_sq[0];
    for (int i = tid; i < vec_h; i += 128) {
        smem_v[i] = dfly2_t5_norm_u4(smem_v[i], nw_v[i], rstd);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    if (row >= lc_inter) {
        pdl_trigger_launch();
        return;
    }

    const int half_lane = lane & 15;
    const int is_up = lane >> 4;
    const int g_in_tile = half_lane >> 2;         // 0..3
    const int u4_in_grp = half_lane & 3;          // 0..3
    const int half_k_packed = hidden_size >> 3;   // 384
    const int full_k_packed = half_k_packed << 1; // 768
    const int half_num_groups = hidden_size >> 7; // 24
    const int full_num_groups = half_num_groups << 1;

    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
        (is_up ? up_packed : gate_packed) + static_cast<size_t>(row) * full_k_packed + half_k_packed);
    const __nv_bfloat16* s_row =
        (is_up ? up_scale : gate_scale) + static_cast<size_t>(row) * full_num_groups + half_num_groups;

    float acc = 0.0f;
    for (int g_base = 0; g_base < half_num_groups; g_base += 4) {
        const int g = g_base + g_in_tile;
        if (g < half_num_groups) {
            const uint4 w_u4 = dfly2_ld_stream_u4(w_row_u4 + (g << 2) + u4_in_grp);
            const float sc = __bfloat162float(__ldg(s_row + g));
            const int smem_base = (g << 4) + (u4_in_grp << 2);
            acc = fmaf(dfly2_dot32_bf16_int4_u4(&smem_v[smem_base], w_u4), sc, acc);
        }
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off, 16);
    }

    const float up_part = __shfl_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) {
        const float g_tot = acc + dfly2_ld_ca_f32(gate_h_slot + row);
        const float u_tot = up_part + dfly2_ld_ca_f32(up_h_slot + row);
        lc_mid_out[row] = __float2bfloat16(dfly2_silu_dev(g_tot) * u_tot);
    }
    pdl_trigger_launch();
}

// Batched embed RMSNorm prep for B = 1..8 (slot k).
__global__ __launch_bounds__(256, 4) void dfly2_lc_prep_embed_batched_kernel(
    const __nv_bfloat16* __restrict__ embed_tokens,
    const __nv_bfloat16* __restrict__ embed_norm,
    const int32_t* __restrict__ dev_anchor_token_ids,
    const int32_t* __restrict__ dev_draft_tokens, // [B, num_slots]
    const int32_t* __restrict__ dev_early_stop,   // [B]
    __nv_bfloat16* __restrict__ lc_embed_norm_out,// [B, H]
    int batch_size,
    int num_slots,
    int slot_idx,
    int hidden_size,
    int vocab_size,
    float inv_hidden_size,
    float eps) {
    __shared__ float warp_sums[8];

    pdl_wait_primary();

    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) return;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) {
        pdl_trigger_launch();
        return;
    }

    int32_t prev_tok =
        (slot_idx == 0)
            ? dfly2_ld_ca_s32(dev_anchor_token_ids + b)
            : dfly2_ld_ca_s32(dev_draft_tokens + static_cast<size_t>(b) * num_slots + (slot_idx - 1));
    if (prev_tok < 0 || prev_tok >= vocab_size) prev_tok = 0;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vec_len = hidden_size >> 3;

    const uint4* sv = reinterpret_cast<const uint4*>(
        embed_tokens + static_cast<size_t>(prev_tok) * hidden_size);
    const uint4* wv = reinterpret_cast<const uint4*>(embed_norm);
    uint4* dv = reinterpret_cast<uint4*>(lc_embed_norm_out + static_cast<size_t>(b) * hidden_size);

    float sq = 0.0f;
    for (int i = tid; i < vec_len; i += 256) {
        sq += dfly2_sum_sq_u4(sv[i]);
    }
    sq = warp_reduce_sum_f32(sq);
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? warp_sums[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(tot * inv_hidden_size + eps);
        }
    }
    __syncthreads();

    const float rstd = warp_sums[0];
    for (int i = tid; i < vec_len; i += 256) {
        dv[i] = dfly2_t5_norm_u4(sv[i], wv[i], rstd);
    }
    pdl_trigger_launch();
}

// Batched embed-half INT4 gate/up (128-bit uint4 streaming loads + lop3) + precomputed H_k + SwiGLU.
template <int kMaxB>
__global__ __launch_bounds__(128, 4) void dfly2_lc_int4_gate_up_embed_swiglu_batched_kernel(
    const __nv_bfloat16* __restrict__ lc_embed_norm, // [B, H]
    const int32_t* __restrict__ dev_early_stop,      // [B]
    const int32_t* __restrict__ gate_packed,         // [lc_inter, (2*H)/8]
    const __nv_bfloat16* __restrict__ gate_scale,    // [lc_inter, (2*H)/128]
    const int32_t* __restrict__ up_packed,
    const __nv_bfloat16* __restrict__ up_scale,
    const float* __restrict__ gate_h_all,            // [B * num_slots, lc_inter]
    const float* __restrict__ up_h_all,              // [B * num_slots, lc_inter]
    __nv_bfloat16* __restrict__ lc_mid_out,          // [B, lc_inter]
    int batch_size,
    int num_slots,
    int slot_idx,
    int lc_inter,
    int hidden_size) {
    __shared__ uint4 s_x[kMaxB][64]; // 4 groups = 64 uint4s per seq (<= 8 KiB at kMaxB=8)

    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_in_block = tid >> 5;
    const int lane = tid & 31;
    const int half_lane = lane & 15;
    const int is_up = lane >> 4;
    const int g_in_tile = half_lane >> 2;
    const int u4_in_grp = half_lane & 3;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_in_block;

    const int half_k_packed = hidden_size >> 3;
    const int full_k_packed = half_k_packed << 1;
    const int half_num_groups = hidden_size >> 7;
    const int full_num_groups = half_num_groups << 1;

    const uint4* w_row_u4 = nullptr;
    const __nv_bfloat16* s_row = nullptr;
    if (row < lc_inter) {
        w_row_u4 = reinterpret_cast<const uint4*>(
            (is_up ? up_packed : gate_packed) + static_cast<size_t>(row) * full_k_packed +
            half_k_packed);
        s_row = (is_up ? up_scale : gate_scale) + static_cast<size_t>(row) * full_num_groups +
                half_num_groups;
    }

    float acc[kMaxB];
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        acc[b] = 0.0f;
    }

    for (int g_base = 0; g_base < half_num_groups; g_base += 4) {
        const int tile_groups = min(4, half_num_groups - g_base);
        const int tile_u4s = tile_groups << 4;
        const int g_word_base = g_base << 4;
        for (int idx = tid; idx < batch_size * 64; idx += 128) {
            const int lb = idx >> 6;
            const int lw = idx & 63;
            if (lw < tile_u4s) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    lc_embed_norm + static_cast<size_t>(lb) * hidden_size);
                s_x[lb][lw] = dfly2_ld_ca_u4(src + g_word_base + lw);
            }
        }
        __syncthreads();

        const int g = g_base + g_in_tile;
        if (row < lc_inter && g < half_num_groups) {
            const uint4 w_u4 = dfly2_ld_stream_u4(w_row_u4 + (g << 2) + u4_in_grp);
            const float sc = __bfloat162float(__ldg(s_row + g));
            const int smem_base = (g_in_tile << 4) + (u4_in_grp << 2);
            #pragma unroll
            for (int b = 0; b < kMaxB; ++b) {
                if (b < batch_size) {
                    acc[b] = fmaf(dfly2_dot32_bf16_int4_u4(&s_x[b][smem_base], w_u4), sc, acc[b]);
                }
            }
        }
        __syncthreads();
    }

    if (row < lc_inter) {
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (b < batch_size) {
                float v = acc[b];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 16);
                }
                const float up_part = __shfl_sync(0xFFFFFFFFu, v, 16);
                if (lane == 0) {
                    if (dev_early_stop == nullptr || dfly2_ld_ca_s32(dev_early_stop + b) == 0) {
                        const size_t slot_row =
                            static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx);
                        const float g_tot =
                            v + dfly2_ld_ca_f32(gate_h_all + slot_row * lc_inter + row);
                        const float u_tot =
                            up_part + dfly2_ld_ca_f32(up_h_all + slot_row * lc_inter + row);
                        lc_mid_out[static_cast<size_t>(b) * lc_inter + row] =
                            __float2bfloat16(dfly2_silu_dev(g_tot) * u_tot);
                    }
                }
            }
        }
    }
    pdl_trigger_launch();
}

// Parallel N-tiled INT4 down_proj (fixes the 1-CTA bottleneck in prof-r2 #84!):
//   B=1: kRowsPerCta=2 -> 64 CTAs x 64 threads (2 warps/CTA, 2 KiB SMEM)
//   B=2..8: kRowsPerCta=4 -> 32 CTAs x 128 threads (4 warps/CTA, reads down_proj ONCE across B!)
// Each warp computes 1 row of lc_rank=128 using 128-bit streaming uint4 loads (3 iters of 8 groups)
// and branchless lop3 + sub.rn.bf16x2 unpack.
template <int kMaxB, int kRowsPerCta>
__global__ __launch_bounds__(kRowsPerCta * 32, 4) void dfly2_lc_int4_down_proj_fast_kernel(
    const __nv_bfloat16* __restrict__ lc_mid,     // [B, lc_inter]
    const int32_t* __restrict__ down_packed,      // [lc_rank, lc_inter/8]
    const __nv_bfloat16* __restrict__ down_scale, // [lc_rank, lc_inter/128]
    const __nv_bfloat16* __restrict__ slot_scale, // [num_slots]
    const int32_t* __restrict__ dev_early_stop,   // [B] nullable
    __nv_bfloat16* __restrict__ r_out,            // [B, lc_rank]
    int batch_size,
    int slot_idx,
    int lc_rank,
    int lc_inter) {
    // 8-group K tile: 8 * 16 = 128 uint4s = 2 KiB per seq (<= 16 KiB at kMaxB=8).
    __shared__ uint4 s_mid[kMaxB][128];

    pdl_wait_primary();

    bool act[kMaxB];
    bool any_active = false;
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        act[b] = (b < batch_size) &&
                 (dev_early_stop == nullptr || dfly2_ld_ca_s32(dev_early_stop + b) == 0);
        if (act[b]) any_active = true;
    }
    if (!any_active) {
        pdl_trigger_launch();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_in_tile = lane >> 2;  // 0..7
    const int u4_in_grp = lane & 3;   // 0..3
    const int row = static_cast<int>(blockIdx.x) * kRowsPerCta + warp;

    const int k_packed = lc_inter >> 3;
    const int num_groups = lc_inter >> 7; // 24 for lc_inter = 3072

    const uint4* d_row_u4 = nullptr;
    const __nv_bfloat16* ds_row = nullptr;
    if (row < lc_rank) {
        d_row_u4 = reinterpret_cast<const uint4*>(down_packed + static_cast<size_t>(row) * k_packed);
        ds_row = down_scale + static_cast<size_t>(row) * num_groups;
    }

    float acc[kMaxB];
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        acc[b] = 0.0f;
    }

    for (int g_base = 0; g_base < num_groups; g_base += 8) {
        const int tile_groups = min(8, num_groups - g_base);
        const int tile_u4s = tile_groups << 4;
        const int g_word_base = g_base << 4;
        for (int idx = tid; idx < batch_size * 128; idx += kRowsPerCta * 32) {
            const int lb = idx >> 7;
            const int lw = idx & 127;
            if (lw < tile_u4s) {
                const uint4* mid_in = reinterpret_cast<const uint4*>(
                    lc_mid + static_cast<size_t>(lb) * lc_inter);
                s_mid[lb][lw] = dfly2_ld_ca_u4(mid_in + g_word_base + lw);
            }
        }
        __syncthreads();

        const int g = g_base + g_in_tile;
        if (row < lc_rank && g < num_groups) {
            const uint4 w_u4 = dfly2_ld_stream_u4(d_row_u4 + (g << 2) + u4_in_grp);
            const float ds = __bfloat162float(__ldg(ds_row + g));
            const int smem_base = (g_in_tile << 4) + (u4_in_grp << 2);
            #pragma unroll
            for (int b = 0; b < kMaxB; ++b) {
                if (act[b]) {
                    acc[b] = fmaf(dfly2_dot32_bf16_int4_u4(&s_mid[b][smem_base], w_u4), ds, acc[b]);
                }
            }
        }
        __syncthreads();
    }

    if (row < lc_rank) {
        const float sc_slot = __bfloat162float(__ldg(slot_scale + slot_idx));
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (act[b]) {
                const float sum = warp_reduce_sum_f32(acc[b]);
                if (lane == 0) {
                    r_out[static_cast<size_t>(b) * lc_rank + static_cast<size_t>(row)] =
                        __float2bfloat16(sum * sc_slot);
                }
            }
        }
    }
    pdl_trigger_launch();
}

// Tiny deterministic 1-warp/seq PDL-chained confidence head finish (reads r_out[b, 0..127] from L2).
__global__ __launch_bounds__(32, 8) void dfly2_lc_conf_finish_kernel(
    const __nv_bfloat16* __restrict__ r_out,      // [B, lc_rank]
    const __nv_bfloat16* __restrict__ conf_weight,// [H + lc_rank] nullable
    const float* __restrict__ lc_conf_h,          // [B * num_slots] nullable
    float* __restrict__ dev_confidences,          // [B, num_slots] nullable
    int32_t* __restrict__ dev_early_stop,         // [B] nullable
    int batch_size,
    int num_slots,
    int slot_idx,
    int hidden_size,
    int lc_rank,
    float confidence_threshold,
    int min_draft_tokens) {
    pdl_wait_primary();

    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size) return;
    const int lane = static_cast<int>(threadIdx.x);
    const size_t slot_off = static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx);

    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) {
        if (lane == 0 && dev_confidences != nullptr) {
            dev_confidences[slot_off] = 0.0f;
        }
        pdl_trigger_launch();
        return;
    }

    if (conf_weight != nullptr && lc_conf_h != nullptr) {
        const uint4* rv = reinterpret_cast<const uint4*>(r_out + static_cast<size_t>(b) * lc_rank);
        const uint4* wv = reinterpret_cast<const uint4*>(conf_weight + hidden_size);
        const int vec_r = lc_rank >> 3; // 16 uint4s for lc_rank=128
        float acc = 0.0f;
        for (int i = lane; i < vec_r; i += 32) {
            acc += dfly2_dot8_bf16_bf16(dfly2_ld_ca_u4(rv + i), wv[i]);
        }
        acc = warp_reduce_sum_f32(acc);
        if (lane == 0) {
            const float logit = dfly2_ld_ca_f32(lc_conf_h + slot_off) + acc;
            const float conf = dfly2_sigmoid_dev(logit);
            if (dev_confidences != nullptr) {
                dev_confidences[slot_off] = conf;
            }
            if (dev_early_stop != nullptr &&
                confidence_threshold > 0.0f &&
                conf < confidence_threshold &&
                slot_idx >= min_draft_tokens) {
                dev_early_stop[b] = 1;
            }
        }
    } else if (lane == 0 && dev_confidences != nullptr) {
        dev_confidences[slot_off] = 1.0f;
    }
    pdl_trigger_launch();
}

// Fast SM120 coalesced quarter-warp (4 threads/row, uint4 128-bit weight load, 64 rows/CTA)
// INT4 out_proj (lc_rank=128, group_size=128) + L_base addition + warp-shuffle argmax stage 1.
// Reads out_packed ONCE across all kMaxB sequences (up to 8x bandwidth savings at B=8!).
// Grid: min(188, ceil(vocab/64)) -> eliminates the 68-CTA tail wave on 188-SM RTX PRO 6000!
template <int kMaxB>
__global__ __launch_bounds__(256, 2) void dfly2_lc_int4_out_proj_argmax_stage1_fast128_kernel(
    const __nv_bfloat16* __restrict__ l_base,     // [B * num_slots, vocab]
    const __nv_bfloat16* __restrict__ r_batch,    // [B, 128]
    const int32_t* __restrict__ out_packed,       // [vocab, 16] (4 uint4s per row)
    const __nv_bfloat16* __restrict__ out_scale,  // [vocab] (1 BF16 scale per row)
    const int32_t* __restrict__ dev_early_stop,   // [B] nullable
    float* __restrict__ partial_vals,             // [B, gridDim.x]
    int32_t* __restrict__ partial_ids,            // [B, gridDim.x]
    int batch_size,
    int num_slots,
    int slot_idx,
    int vocab_size) {
    __shared__ alignas(16) float smem_r[kMaxB][128];
    __shared__ float s_warp_val[kMaxB][8];
    __shared__ int32_t s_warp_id[kMaxB][8];

    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_in_block = tid >> 2; // 0..63
    const int q_lane = tid & 3;        // 0..3 (4 threads/row -> each loads 1 uint4 = 32 INT4s)

    bool any_active = false;
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        if (b < batch_size) {
            const bool act =
                (dev_early_stop == nullptr || dfly2_ld_ca_s32(dev_early_stop + b) == 0);
            if (act) any_active = true;
            if (tid < 128) {
                smem_r[b][tid] =
                    act ? __bfloat162float(r_batch[static_cast<size_t>(b) * 128u + tid]) : 0.0f;
            }
        }
    }
    if (!any_active) {
        pdl_trigger_launch();
        return;
    }
    __syncthreads();

    float best_val[kMaxB];
    int32_t best_id[kMaxB];
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        best_val[b] = -3.402823466e+38f;
        best_id[b] = vocab_size;
    }

    const int r_base = q_lane << 5; // q_lane * 32
    const int grid_stride = static_cast<int>(gridDim.x) * 64;
    const uint4* out_packed_u4 = reinterpret_cast<const uint4*>(out_packed);

    for (int v_base = static_cast<int>(blockIdx.x) * 64; v_base < vocab_size; v_base += grid_stride) {
        const int v = v_base + row_in_block;
        float acc[kMaxB];
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;

        if (v < vocab_size) {
            const uint4 pw = dfly2_ld_stream_u4(out_packed_u4 + static_cast<size_t>(v) * 4u + q_lane);
            const float sc = __bfloat162float(__ldg(out_scale + v));
            #pragma unroll
            for (int b = 0; b < kMaxB; ++b) {
                if (b < batch_size) {
                    float d = dfly2_dot8_f32_int4(&smem_r[b][r_base + 0], pw.x);
                    d += dfly2_dot8_f32_int4(&smem_r[b][r_base + 8], pw.y);
                    d += dfly2_dot8_f32_int4(&smem_r[b][r_base + 16], pw.z);
                    d += dfly2_dot8_f32_int4(&smem_r[b][r_base + 24], pw.w);
                    acc[b] = d * sc;
                }
            }
        }

        // 4-lane reduction within each quarter-warp.
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (b < batch_size) {
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 2, 4);
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 1, 4);
                if (q_lane == 0 && v < vocab_size) {
                    const size_t lb_row =
                        static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx);
                    const float logit =
                        __bfloat162float(l_base[lb_row * vocab_size + v]) + acc[b];
                    if (best_id[b] >= vocab_size || logit > best_val[b] ||
                        (logit == best_val[b] && v < best_id[b])) {
                        best_val[b] = logit;
                        best_id[b] = v;
                    }
                }
            }
        }
    }

    // Warp-shuffle reduction across all 32 lanes (all 8 quarter-warps in each warp).
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        if (b < batch_size) {
            float bv = best_val[b];
            int32_t bid = best_id[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
                if (oid < vocab_size && (bid >= vocab_size || ov > bv || (ov == bv && oid < bid))) {
                    bv = ov;
                    bid = oid;
                }
            }
            if (lane == 0) {
                s_warp_val[b][warp] = bv;
                s_warp_id[b][warp] = bid;
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (b < batch_size) {
                float bv = (lane < 8) ? s_warp_val[b][lane] : -3.402823466e+38f;
                int32_t bid = (lane < 8) ? s_warp_id[b][lane] : vocab_size;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
                    if (oid < vocab_size &&
                        (bid >= vocab_size || ov > bv || (ov == bv && oid < bid))) {
                        bv = ov;
                        bid = oid;
                    }
                }
                if (lane == 0) {
                    const size_t out_idx =
                        static_cast<size_t>(b) * static_cast<size_t>(gridDim.x) +
                        static_cast<size_t>(blockIdx.x);
                    partial_vals[out_idx] = bv;
                    partial_ids[out_idx] = bid;
                }
            }
        }
    }
    pdl_trigger_launch();
}

// Single-CTA batched stage 2 reduction for out_proj_argmax (grid = 1, block = batch_size * 32).
// Each warp b in [0..batch_size-1] reduces partial_vals[b, 0..num_blocks-1] with zero SMEM,
// enforces per-request want_drafts[b] early-stop, writes drafted tokens (or -1 if stopped) to
// optional host-mapped mapped_draft_tokens, executes __threadfence_system(), and publishes
// (slot_idx + 1) to *mapped_draft_ready_slot once ALL sequences in the batch have written!
__global__ __launch_bounds__(256, 4) void dfly2_lc_int4_out_proj_argmax_stage2_batched_kernel(
    const float* __restrict__ partial_vals,     // [B, num_blocks]
    const int32_t* __restrict__ partial_ids,    // [B, num_blocks]
    int32_t* __restrict__ dev_early_stop,       // [B] nullable
    const Dfly2BatchedMetaSlab* __restrict__ batched_meta, // nullable
    const Dfly2DraftMetaSlab* __restrict__ single_meta,    // nullable
    int32_t* __restrict__ dev_draft_tokens,     // [B, num_slots]
    int32_t* __restrict__ dev_draft_counts,     // [B] nullable
    int batch_size,
    int num_slots,
    int num_blocks,
    int slot_idx,
    int vocab_size) {
    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x);
    const int b = tid >> 5;   // 1 warp per sequence (B <= 8 -> <= 256 threads)
    const int lane = tid & 31;

    int32_t* mapped_toks = nullptr;
    int32_t* mapped_ready = nullptr;
    if (batched_meta != nullptr) {
        mapped_toks = dfly2_ld_ca_ptr_s32(&batched_meta->mapped_draft_tokens);
        mapped_ready = dfly2_ld_ca_ptr_s32(&batched_meta->mapped_draft_ready_slot);
    } else if (single_meta != nullptr) {
        mapped_toks = dfly2_ld_ca_ptr_s32(&single_meta->mapped_draft_tokens);
        mapped_ready = dfly2_ld_ca_ptr_s32(&single_meta->mapped_draft_ready_slot);
    }

    if (b < batch_size) {
        const bool stopped =
            (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0);
        if (stopped) {
            if (lane == 0 && mapped_toks != nullptr) {
                *reinterpret_cast<volatile int32_t*>(
                    mapped_toks + static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx)) = -1;
            }
        } else {
            const float* pv = partial_vals + static_cast<size_t>(b) * num_blocks;
            const int32_t* pi = partial_ids + static_cast<size_t>(b) * num_blocks;

            float v = -3.402823466e+38f;
            int32_t id = vocab_size;
            for (int i = lane; i < num_blocks; i += 32) {
                const float cv = dfly2_ld_ca_f32(pv + i);
                const int32_t cid = dfly2_ld_ca_s32(pi + i);
                if (cid < vocab_size && (id >= vocab_size || cv > v || (cv == v && cid < id))) {
                    v = cv;
                    id = cid;
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
                if (oid < vocab_size && (id >= vocab_size || ov > v || (ov == v && oid < id))) {
                    v = ov;
                    id = oid;
                }
            }

            if (lane == 0) {
                const int32_t chosen = (id < vocab_size) ? id : 0;
                const size_t tok_off =
                    static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx);
                dev_draft_tokens[tok_off] = chosen;
                if (dev_draft_counts != nullptr) {
                    dev_draft_counts[b] = slot_idx + 1;
                }
                if (mapped_toks != nullptr) {
                    *reinterpret_cast<volatile int32_t*>(mapped_toks + tok_off) = chosen;
                }
                const int want_b =
                    dfly2_effective_want_drafts(batched_meta, single_meta, b, num_slots);
                if (dev_early_stop != nullptr && (slot_idx + 1) >= want_b) {
                    dev_early_stop[b] = 1;
                }
            }
        }
    }

    if (mapped_toks != nullptr || mapped_ready != nullptr) {
        __syncthreads();
        if (tid == 0 && mapped_ready != nullptr) {
            __threadfence_system();
            dfly2_st_release_sys_s32(mapped_ready, slot_idx + 1);
        }
    }
    pdl_trigger_launch();
}

// Single-warp publisher for stochastic / LC-disabled draft paths:
// enforces want_drafts[b] early-stop, writes slot k drafted token (or -1 if stopped) to
// host-mapped mapped_draft_tokens, executes __threadfence_system(), and publishes slot_idx + 1
// to *mapped_draft_ready_slot!
__global__ __launch_bounds__(32, 8) void dfly2_publish_mapped_draft_slot_kernel(
    const int32_t* __restrict__ dev_draft_tokens,
    const int32_t* __restrict__ dev_draft_counts,
    int32_t* __restrict__ dev_early_stop,
    const Dfly2BatchedMetaSlab* __restrict__ batched_meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    int batch_size,
    int num_slots,
    int slot_idx) {
    const int lane = static_cast<int>(threadIdx.x);
    int32_t* mapped_toks = nullptr;
    int32_t* mapped_ready = nullptr;
    if (batched_meta != nullptr) {
        mapped_toks = dfly2_ld_ca_ptr_s32(&batched_meta->mapped_draft_tokens);
        mapped_ready = dfly2_ld_ca_ptr_s32(&batched_meta->mapped_draft_ready_slot);
    } else if (single_meta != nullptr) {
        mapped_toks = dfly2_ld_ca_ptr_s32(&single_meta->mapped_draft_tokens);
        mapped_ready = dfly2_ld_ca_ptr_s32(&single_meta->mapped_draft_ready_slot);
    }

    if (lane < batch_size) {
        const int b = lane;
        const int cnt = (dev_draft_counts != nullptr) ? dfly2_ld_ca_s32(dev_draft_counts + b) : (slot_idx + 1);
        const size_t tok_off = static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx);
        if (mapped_toks != nullptr) {
            const int32_t val = (cnt > slot_idx) ? dfly2_ld_ca_s32(dev_draft_tokens + tok_off) : -1;
            *reinterpret_cast<volatile int32_t*>(mapped_toks + tok_off) = val;
        }
        const int want_b = dfly2_effective_want_drafts(batched_meta, single_meta, b, num_slots);
        if (dev_early_stop != nullptr && (slot_idx + 1) >= want_b) {
            dev_early_stop[b] = 1;
        }
    }

    if (mapped_toks != nullptr || mapped_ready != nullptr) {
        __syncwarp();
        if (lane == 0 && mapped_ready != nullptr) {
            __threadfence_system();
            dfly2_st_release_sys_s32(mapped_ready, slot_idx + 1);
        }
    }
}

// Fast SM120 coalesced quarter-warp INT4 out_proj + L_base writing full BF16 logits [B, vocab].
template <int kMaxB>
__global__ __launch_bounds__(256, 2) void dfly2_lc_int4_out_proj_logits_fast128_kernel(
    const __nv_bfloat16* __restrict__ l_base,     // [B * num_slots, vocab]
    const __nv_bfloat16* __restrict__ r_batch,    // [B, 128]
    const int32_t* __restrict__ out_packed,       // [vocab, 16]
    const __nv_bfloat16* __restrict__ out_scale,  // [vocab]
    const int32_t* __restrict__ dev_early_stop,   // [B] nullable
    __nv_bfloat16* __restrict__ out_logits_bf16,  // [B, vocab]
    int batch_size,
    int num_slots,
    int slot_idx,
    int vocab_size) {
    __shared__ alignas(16) float smem_r[kMaxB][128];

    pdl_wait_primary();

    const int tid = static_cast<int>(threadIdx.x);
    const int row_in_block = tid >> 2;
    const int q_lane = tid & 3;

    bool any_active = false;
    #pragma unroll
    for (int b = 0; b < kMaxB; ++b) {
        if (b < batch_size) {
            const bool act =
                (dev_early_stop == nullptr || dfly2_ld_ca_s32(dev_early_stop + b) == 0);
            if (act) any_active = true;
            if (tid < 128) {
                smem_r[b][tid] =
                    act ? __bfloat162float(r_batch[static_cast<size_t>(b) * 128u + tid]) : 0.0f;
            }
        }
    }
    if (!any_active) {
        pdl_trigger_launch();
        return;
    }
    __syncthreads();

    const int r_base = q_lane << 5;
    const int grid_stride = static_cast<int>(gridDim.x) * 64;
    const uint4* out_packed_u4 = reinterpret_cast<const uint4*>(out_packed);

    for (int v_base = static_cast<int>(blockIdx.x) * 64; v_base < vocab_size; v_base += grid_stride) {
        const int v = v_base + row_in_block;
        float acc[kMaxB];
        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;

        if (v < vocab_size) {
            const uint4 pw = dfly2_ld_stream_u4(out_packed_u4 + static_cast<size_t>(v) * 4u + q_lane);
            const float sc = __bfloat162float(__ldg(out_scale + v));
            #pragma unroll
            for (int b = 0; b < kMaxB; ++b) {
                if (b < batch_size) {
                    float d = dfly2_dot8_f32_int4(&smem_r[b][r_base + 0], pw.x);
                    d += dfly2_dot8_f32_int4(&smem_r[b][r_base + 8], pw.y);
                    d += dfly2_dot8_f32_int4(&smem_r[b][r_base + 16], pw.z);
                    d += dfly2_dot8_f32_int4(&smem_r[b][r_base + 24], pw.w);
                    acc[b] = d * sc;
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (b < batch_size) {
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 2, 4);
                acc[b] += __shfl_xor_sync(0xFFFFFFFFu, acc[b], 1, 4);
                if (q_lane == 0 && v < vocab_size) {
                    if (dev_early_stop == nullptr || dfly2_ld_ca_s32(dev_early_stop + b) == 0) {
                        const size_t lb_row =
                            static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx);
                        out_logits_bf16[static_cast<size_t>(b) * vocab_size + v] =
                            __float2bfloat16(__bfloat162float(l_base[lb_row * vocab_size + v]) + acc[b]);
                    }
                }
            }
        }
    }
    pdl_trigger_launch();
}

// ============================================================================
// Standalone Single-Slot LC Kernels (Preserving Full General-Shape Compatibility)
// ============================================================================

__global__ void dfly2_lc_prep_input_kernel(
    const __nv_bfloat16* __restrict__ h_final,
    const __nv_bfloat16* __restrict__ embed_tokens,
    const __nv_bfloat16* __restrict__ hidden_norm,
    const __nv_bfloat16* __restrict__ embed_norm,
    const int32_t* __restrict__ dev_draft_tokens,
    const int32_t* __restrict__ dev_early_stop,
    __nv_bfloat16* __restrict__ lc_in_out,
    int32_t anchor_token_id,
    int slot_idx,
    int hidden_size,
    int vocab_size,
    float inv_hidden_size,
    float eps) {
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop) != 0) return;

    __shared__ float warp_sums[8];

    const int which = static_cast<int>(blockIdx.x);
    const __nv_bfloat16* src = nullptr;
    const __nv_bfloat16* w = nullptr;
    if (which == 0) {
        src = h_final + static_cast<size_t>(slot_idx) * hidden_size;
        w = hidden_norm;
    } else {
        int32_t prev_tok =
            (slot_idx == 0) ? anchor_token_id : dfly2_ld_ca_s32(dev_draft_tokens + (slot_idx - 1));
        if (prev_tok < 0 || prev_tok >= vocab_size) prev_tok = 0;
        src = embed_tokens + static_cast<size_t>(prev_tok) * hidden_size;
        w = embed_norm;
    }
    __nv_bfloat16* dst = lc_in_out + static_cast<size_t>(which) * hidden_size;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float sq = 0.0f;
    if ((hidden_size & 7) == 0) {
        const int vec_len = hidden_size >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (int i = tid; i < vec_len; i += 256) {
            sq += dfly2_sum_sq_u4(sv[i]);
        }
    } else {
        for (int i = tid; i < hidden_size; i += 256) {
            const float v = __bfloat162float(src[i]);
            sq = fmaf(v, v, sq);
        }
    }
    sq = warp_reduce_sum_f32(sq);
    if (lane == 0) warp_sums[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float total_sq = (lane < 8) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum_f32(total_sq);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total_sq * inv_hidden_size + eps);
        }
    }
    __syncthreads();

    const float rstd = warp_sums[0];
    if ((hidden_size & 7) == 0) {
        const int vec_len = hidden_size >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < vec_len; i += 256) {
            dv[i] = dfly2_t5_norm_u4(sv[i], wv[i], rstd);
        }
    } else {
        for (int i = tid; i < hidden_size; i += 256) {
            const float normed = __bfloat162float(__float2bfloat16(__bfloat162float(src[i]) * rstd));
            dst[i] = __float2bfloat16(normed * __bfloat162float(w[i]));
        }
    }
}

// General-shape INT4 gate_proj + up_proj + SwiGLU (hoisted group scale, zero integer div).
__global__ void dfly2_lc_int4_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ lc_in,
    const int32_t* __restrict__ gate_packed,
    const __nv_bfloat16* __restrict__ gate_scale,
    const int32_t* __restrict__ up_packed,
    const __nv_bfloat16* __restrict__ up_scale,
    const int32_t* __restrict__ dev_early_stop,
    __nv_bfloat16* __restrict__ lc_mid_out,
    int lc_inter,
    int k_dim,
    int group_size) {
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop) != 0) return;

    extern __shared__ __nv_bfloat16 smem_x[];
    const int tid = static_cast<int>(threadIdx.x);
    const int k_packed = k_dim >> 3;
    const uint4* x_vec_in = reinterpret_cast<const uint4*>(lc_in);
    uint4* smem_x_vec = reinterpret_cast<uint4*>(smem_x);
    for (int i = tid; i < k_packed; i += static_cast<int>(blockDim.x)) {
        smem_x_vec[i] = dfly2_ld_ca_u4(x_vec_in + i);
    }
    __syncthreads();

    const int warp_in_block = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    if (row >= lc_inter) return;

    const int words_per_group = group_size >> 3;
    const int num_groups = k_dim / group_size;

    const int32_t* g_row = gate_packed + static_cast<size_t>(row) * k_packed;
    const __nv_bfloat16* gs_row = gate_scale + static_cast<size_t>(row) * num_groups;
    const int32_t* u_row = up_packed + static_cast<size_t>(row) * k_packed;
    const __nv_bfloat16* us_row = up_scale + static_cast<size_t>(row) * num_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int grp = 0; grp < num_groups; ++grp) {
        const int base_w = grp * words_per_group;
        const float gs = __bfloat162float(__ldg(gs_row + grp));
        const float us = __bfloat162float(__ldg(us_row + grp));
        float gd = 0.0f;
        float ud = 0.0f;
        for (int lw = lane; lw < words_per_group; lw += 32) {
            const int w = base_w + lw;
            const uint4 xv = smem_x_vec[w];
            const uint32_t gw = static_cast<uint32_t>(__ldg(g_row + w));
            const uint32_t uw = static_cast<uint32_t>(__ldg(u_row + w));
            gd += dfly2_dot8_bf16_int4(xv, gw);
            ud += dfly2_dot8_bf16_int4(xv, uw);
        }
        g_acc = fmaf(gd, gs, g_acc);
        u_acc = fmaf(ud, us, u_acc);
    }

    g_acc = warp_reduce_sum_f32(g_acc);
    u_acc = warp_reduce_sum_f32(u_acc);
    if (lane == 0) {
        lc_mid_out[row] = __float2bfloat16(dfly2_silu_dev(g_acc) * u_acc);
    }
}

__global__ void dfly2_lc_int4_down_proj_kernel(
    const __nv_bfloat16* __restrict__ lc_mid,
    const int32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale,
    const __nv_bfloat16* __restrict__ slot_scale,
    const int32_t* __restrict__ dev_early_stop,
    __nv_bfloat16* __restrict__ r_out,
    int slot_idx,
    int lc_rank,
    int lc_inter,
    int group_size) {
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop) != 0) return;

    extern __shared__ __nv_bfloat16 smem_mid[];
    const int tid = static_cast<int>(threadIdx.x);
    const int k_packed = lc_inter >> 3;
    const uint4* mid_vec_in = reinterpret_cast<const uint4*>(lc_mid);
    uint4* smem_mid_vec = reinterpret_cast<uint4*>(smem_mid);
    for (int i = tid; i < k_packed; i += static_cast<int>(blockDim.x)) {
        smem_mid_vec[i] = dfly2_ld_ca_u4(mid_vec_in + i);
    }
    __syncthreads();

    const int warp_in_block = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_in_block;
    if (row >= lc_rank) return;

    const int words_per_group = group_size >> 3;
    const int num_groups = lc_inter / group_size;

    const int32_t* d_row = down_packed + static_cast<size_t>(row) * k_packed;
    const __nv_bfloat16* ds_row = down_scale + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (int grp = 0; grp < num_groups; ++grp) {
        const int base_w = grp * words_per_group;
        const float ds = __bfloat162float(__ldg(ds_row + grp));
        float d = 0.0f;
        for (int lw = lane; lw < words_per_group; lw += 32) {
            const int w = base_w + lw;
            d += dfly2_dot8_bf16_int4(smem_mid_vec[w], static_cast<uint32_t>(__ldg(d_row + w)));
        }
        acc = fmaf(d, ds, acc);
    }

    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) {
        const float sc = __bfloat162float(slot_scale[slot_idx]);
        r_out[row] = __float2bfloat16(acc * sc);
    }
}

__global__ void dfly2_confidence_head_kernel(
    const __nv_bfloat16* __restrict__ h_k,
    const __nv_bfloat16* __restrict__ r_k,
    const __nv_bfloat16* __restrict__ proj_weight,
    const __nv_bfloat16* __restrict__ proj_bias,
    int hidden_size,
    int lc_rank,
    int slot_idx,
    float confidence_threshold,
    int min_draft_tokens,
    float* __restrict__ dev_confidences,
    int32_t* __restrict__ dev_early_stop) {
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop) != 0) {
        if (threadIdx.x == 0 && dev_confidences != nullptr) {
            dev_confidences[slot_idx] = 0.0f;
        }
        return;
    }

    __shared__ float warp_sums[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc = 0.0f;
    if ((hidden_size & 7) == 0 && (lc_rank & 7) == 0) {
        const int vec_h = hidden_size >> 3;
        const int vec_r = lc_rank >> 3;
        const uint4* hv = reinterpret_cast<const uint4*>(h_k);
        const uint4* rv = reinterpret_cast<const uint4*>(r_k);
        const uint4* wv = reinterpret_cast<const uint4*>(proj_weight);
        for (int i = tid; i < vec_h; i += 256) {
            acc += dfly2_dot8_bf16_bf16(hv[i], wv[i]);
        }
        for (int i = tid; i < vec_r; i += 256) {
            acc += dfly2_dot8_bf16_bf16(rv[i], wv[vec_h + i]);
        }
    } else {
        const int total = hidden_size + lc_rank;
        for (int i = tid; i < total; i += 256) {
            const float feat = (i < hidden_size)
                                   ? __bfloat162float(h_k[i])
                                   : __bfloat162float(r_k[i - hidden_size]);
            acc = fmaf(feat, __bfloat162float(proj_weight[i]), acc);
        }
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float sum = (lane < 8) ? warp_sums[lane] : 0.0f;
        sum = warp_reduce_sum_f32(sum);
        if (lane == 0) {
            const float logit = sum + __bfloat162float(proj_bias[0]);
            const float conf = dfly2_sigmoid_dev(logit);
            if (dev_confidences != nullptr) {
                dev_confidences[slot_idx] = conf;
            }
            if (dev_early_stop != nullptr &&
                confidence_threshold > 0.0f &&
                conf < confidence_threshold &&
                slot_idx >= min_draft_tokens) {
                *dev_early_stop = 1;
            }
        }
    }
}

// General-shape out_proj + argmax stage 1 (warp-shuffle block reduction, hoisted group scale).
__global__ void dfly2_lc_int4_out_proj_argmax_stage1_generic_kernel(
    const __nv_bfloat16* __restrict__ l_base_k,
    const __nv_bfloat16* __restrict__ r_k,
    const int32_t* __restrict__ out_packed,
    const __nv_bfloat16* __restrict__ out_scale,
    const int32_t* __restrict__ dev_early_stop,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int vocab_size,
    int lc_rank,
    int group_size) {
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop) != 0) return;

    extern __shared__ float smem_r[];
    __shared__ float s_warp_val[8];
    __shared__ int32_t s_warp_id[8];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < lc_rank; i += 256) {
        smem_r[i] = __bfloat162float(r_k[i]);
    }
    __syncthreads();

    const int k_packed = lc_rank >> 3;
    const int words_per_group = group_size >> 3;
    const int num_groups = lc_rank / group_size;

    const int half_warp_id = tid >> 4;
    const int half_lane = tid & 15;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_val = -3.402823466e+38f;
    int32_t best_id = vocab_size;

    const int grid_stride = static_cast<int>(gridDim.x) * 16;
    for (int v_base = static_cast<int>(blockIdx.x) * 16; v_base < vocab_size; v_base += grid_stride) {
        const int v = v_base + half_warp_id;
        float acc = 0.0f;
        if (v < vocab_size) {
            const int32_t* row_p = out_packed + static_cast<size_t>(v) * k_packed;
            const __nv_bfloat16* row_s = out_scale + static_cast<size_t>(v) * num_groups;
            for (int grp = 0; grp < num_groups; ++grp) {
                const int base_w = grp * words_per_group;
                const float scale = __bfloat162float(__ldg(row_s + grp));
                float gd = 0.0f;
                for (int lw = half_lane; lw < words_per_group; lw += 16) {
                    const int w = base_w + lw;
                    gd += dfly2_dot8_f32_int4(&smem_r[w << 3], static_cast<uint32_t>(__ldg(row_p + w)));
                }
                acc = fmaf(gd, scale, acc);
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off, 16);
        }
        if (half_lane == 0 && v < vocab_size) {
            const float logit = __bfloat162float(l_base_k[v]) + acc;
            if (best_id >= vocab_size || logit > best_val || (logit == best_val && v < best_id)) {
                best_val = logit;
                best_id = v;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_val, off);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (oid < vocab_size &&
            (best_id >= vocab_size || ov > best_val || (ov == best_val && oid < best_id))) {
            best_val = ov;
            best_id = oid;
        }
    }
    if (lane == 0) {
        s_warp_val[warp] = best_val;
        s_warp_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_warp_val[lane] : -3.402823466e+38f;
        int32_t bid = (lane < 8) ? s_warp_id[lane] : vocab_size;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (oid < vocab_size && (bid >= vocab_size || ov > bv || (ov == bv && oid < bid))) {
                bv = ov;
                bid = oid;
            }
        }
        if (lane == 0) {
            partial_vals[blockIdx.x] = bv;
            partial_ids[blockIdx.x] = bid;
        }
    }
}

__global__ void dfly2_lc_int4_out_proj_logits_generic_kernel(
    const __nv_bfloat16* __restrict__ l_base_k,
    const __nv_bfloat16* __restrict__ r_k,
    const int32_t* __restrict__ out_packed,
    const __nv_bfloat16* __restrict__ out_scale,
    const int32_t* __restrict__ dev_early_stop,
    __nv_bfloat16* __restrict__ out_logits_bf16,
    int vocab_size,
    int lc_rank,
    int group_size) {
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop) != 0) return;

    extern __shared__ float smem_r[];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < lc_rank; i += 256) {
        smem_r[i] = __bfloat162float(r_k[i]);
    }
    __syncthreads();

    const int k_packed = lc_rank >> 3;
    const int words_per_group = group_size >> 3;
    const int num_groups = lc_rank / group_size;

    const int half_warp_id = tid >> 4;
    const int half_lane = tid & 15;
    const int grid_stride = static_cast<int>(gridDim.x) * 16;

    for (int v_base = static_cast<int>(blockIdx.x) * 16; v_base < vocab_size; v_base += grid_stride) {
        const int v = v_base + half_warp_id;
        float acc = 0.0f;
        if (v < vocab_size) {
            const int32_t* row_p = out_packed + static_cast<size_t>(v) * k_packed;
            const __nv_bfloat16* row_s = out_scale + static_cast<size_t>(v) * num_groups;
            for (int grp = 0; grp < num_groups; ++grp) {
                const int base_w = grp * words_per_group;
                const float scale = __bfloat162float(__ldg(row_s + grp));
                float gd = 0.0f;
                for (int lw = half_lane; lw < words_per_group; lw += 16) {
                    const int w = base_w + lw;
                    gd += dfly2_dot8_f32_int4(&smem_r[w << 3], static_cast<uint32_t>(__ldg(row_p + w)));
                }
                acc = fmaf(gd, scale, acc);
            }
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off, 16);
        }
        if (half_lane == 0 && v < vocab_size) {
            out_logits_bf16[v] = __float2bfloat16(__bfloat162float(l_base_k[v]) + acc);
        }
    }
}

// ============================================================================
// 5. Zero-Host-Sync GPU Prepare-Verify, Greedy Verify, State Shift
// ============================================================================

__global__ void dfly2_prepare_verify_kernel(
    const int32_t* __restrict__ dev_anchor_token_id,
    const int32_t* __restrict__ dev_draft_tokens,
    const int32_t* __restrict__ dev_draft_count,
    const int32_t* __restrict__ dev_start_pos,
    const int32_t* __restrict__ dev_rope_delta,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    int32_t* __restrict__ out_verify_tokens,
    int32_t* __restrict__ out_verify_pos_t,
    int32_t* __restrict__ out_verify_pos_h,
    int32_t* __restrict__ out_verify_pos_w) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int block_sz = max_draft_slots + 1;
    if (b >= batch_size || t >= block_sz) return;

    const int32_t anchor = dfly2_ld_ca_s32(dev_anchor_token_id + b);
    const int want_b = dfly2_effective_want_drafts(meta, nullptr, b, max_draft_slots);
    const int32_t raw_k = (dev_draft_count != nullptr)
                              ? max(0, dfly2_ld_ca_s32(dev_draft_count + b))
                              : max_draft_slots;
    const int32_t k = min(want_b, raw_k);
    int32_t tok = anchor;
    if (t > 0) {
        if (t <= k) {
            tok = dfly2_ld_ca_s32(dev_draft_tokens + static_cast<size_t>(b) * draft_stride + (t - 1));
        } else {
            tok = anchor;
        }
    }
    const size_t out_idx = static_cast<size_t>(b) * block_sz + static_cast<size_t>(t);
    out_verify_tokens[out_idx] = tok;

    const int32_t sp = dfly2_ld_ca_s32(dev_start_pos + b);
    const int32_t rd = (dev_rope_delta != nullptr) ? dfly2_ld_ca_s32(dev_rope_delta + b) : 0;
    const int32_t pos = sp + t + rd;
    out_verify_pos_t[out_idx] = pos;
    if (out_verify_pos_h != nullptr) out_verify_pos_h[out_idx] = pos;
    if (out_verify_pos_w != nullptr) out_verify_pos_w[out_idx] = pos;
}

__global__ void dfly2_verify_greedy_batched_kernel(
    const int32_t* __restrict__ target_argmax_ids,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ dev_draft_counts,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    Dfly2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_next_anchor_ids,
    int32_t* __restrict__ out_accepted_counts) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size || threadIdx.x != 0) return;

    const int block_sz = max_draft_slots + 1;
    const int32_t* t_row = target_argmax_ids + static_cast<size_t>(b) * block_sz;
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_stride;
    const int want_b = dfly2_effective_want_drafts(meta, nullptr, b, max_draft_slots);
    const int raw_cnt = (dev_draft_counts != nullptr)
                            ? max(0, dfly2_ld_ca_s32(dev_draft_counts + b))
                            : max_draft_slots;
    const int draft_len = min(want_b, raw_cnt);

    Dfly2VerifyDeviceOutput res{};
    int accepted = 0;
    int32_t next_tok = 0;
    bool rejected = false;
    for (int i = 0; i < draft_len; ++i) {
        const int32_t t = dfly2_ld_ca_s32(t_row + i);
        const int32_t d = dfly2_ld_ca_s32(d_row + i);
        if (t == d) {
            res.emitted_tokens[i] = t;
            accepted = i + 1;
        } else {
            res.emitted_tokens[i] = t;
            next_tok = t;
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        next_tok = dfly2_ld_ca_s32(t_row + draft_len);
        res.emitted_tokens[draft_len] = next_tok;
    }
    res.accepted_drafts = accepted;
    res.emitted_count = accepted + 1;
    res.next_token = next_tok;
    res.reserved = 0;
    out_results[b] = res;
    if (out_next_anchor_ids != nullptr) out_next_anchor_ids[b] = next_tok;
    if (out_accepted_counts != nullptr) out_accepted_counts[b] = accepted;
}

// Shift all six state buffers in a single kernel.
// Grid: (1 + num_dfly_layers, batch_size), Block: 256.
//   blockIdx.x == 0: copies hidden row `acc` -> row 0 for slot `swa_slot`
//   blockIdx.x in 1..num_dfly_layers: copies sparse index row `acc` -> row 0 for layer `blockIdx.x - 1`
__global__ __launch_bounds__(256, 4) void dfly2_shift_state_kernel(
    __nv_bfloat16* __restrict__ slot_hidden_base,
    int32_t* __restrict__ slot_dfly_indices_base,
    const Dfly2VerifyDeviceOutput* __restrict__ verify_out,
    const int32_t* __restrict__ dev_swa_slots,
    int batch_size,
    int block_size,
    int hidden_size,
    int num_dfly_layers,
    int index_topk) {
    const int b = static_cast<int>(blockIdx.y);
    const int task = static_cast<int>(blockIdx.x);
    if (b >= batch_size || task > num_dfly_layers) return;

    const int acc = dfly2_ld_ca_s32(&verify_out[b].accepted_drafts);
    if (acc <= 0 || acc >= block_size) return;

    const int slot = (dev_swa_slots != nullptr) ? dfly2_ld_ca_s32(dev_swa_slots + b) : b;
    if (slot < 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (task == 0) {
        if (slot_hidden_base == nullptr || hidden_size <= 0) return;
        const size_t slot_base = static_cast<size_t>(slot) * block_size * hidden_size;
        __nv_bfloat16* dst = slot_hidden_base + slot_base;
        const __nv_bfloat16* src = slot_hidden_base + slot_base + static_cast<size_t>(acc) * hidden_size;
        if ((hidden_size & 7) == 0) {
            const int vec_len = hidden_size >> 3;
            uint4* dv = reinterpret_cast<uint4*>(dst);
            const uint4* sv = reinterpret_cast<const uint4*>(src);
            for (int i = tid; i < vec_len; i += 256) {
                dv[i] = dfly2_ld_ca_u4(sv + i);
            }
        } else {
            for (int i = tid; i < hidden_size; i += 256) {
                dst[i] = src[i];
            }
        }
    } else {
        if (slot_dfly_indices_base == nullptr || index_topk <= 0) return;
        const int layer_i = task - 1;
        const size_t base =
            (static_cast<size_t>(slot) * num_dfly_layers + static_cast<size_t>(layer_i)) *
            static_cast<size_t>(block_size) * static_cast<size_t>(index_topk);
        int32_t* dst = slot_dfly_indices_base + base;
        const int32_t* src = slot_dfly_indices_base + base + static_cast<size_t>(acc) * index_topk;
        if ((index_topk & 3) == 0) {
            const int vec_len = index_topk >> 2;
            uint4* dv = reinterpret_cast<uint4*>(dst);
            const uint4* sv = reinterpret_cast<const uint4*>(src);
            for (int i = tid; i < vec_len; i += 256) {
                dv[i] = dfly2_ld_ca_u4(sv + i);
            }
        } else {
            for (int i = tid; i < index_topk; i += 256) {
                dst[i] = dfly2_ld_ca_s32(src + i);
            }
        }
    }
}

__global__ void dfly2_update_draft_count_if_active_kernel(
    const int32_t* __restrict__ dev_early_stop,
    int32_t* __restrict__ dev_draft_counts,
    int batch_size,
    int next_count) {
    const int b = static_cast<int>(threadIdx.x);
    if (b >= batch_size || blockIdx.x != 0) return;
    if (dev_early_stop == nullptr || dfly2_ld_ca_s32(dev_early_stop + b) == 0) {
        dev_draft_counts[b] = next_count;
    }
}

// ============================================================================
// 6. Zero-Host-Sync GPU Lossless Stochastic Rejection Verification & Sampling
//    Strict FP32 log-sum-exp / softmax, exact min_p / top_k / top_p filtering
//    (via 4-pass 8-bit radix), exact rejection + exact residual resampling on GPU.
// Supports B = 1..8 and CUDA Graphs without copying logits to the host.
// ============================================================================

__device__ __forceinline__ void dfly2_block_vocab_range(
    int vocab_size, int blk, int blocks_per_row, int& begin, int& end) {
    const int chunk = (vocab_size + blocks_per_row - 1) / blocks_per_row;
    begin = blk * chunk;
    end = min(vocab_size, begin + chunk);
}

__device__ __forceinline__ float dfly2_row_temp_params(
    int b,
    const Dfly2BatchedMetaSlab* meta,
    const Dfly2DraftMetaSlab* single_meta,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int& out_top_k,
    float& out_top_p,
    float& out_min_p) {
    float temp = scalar_temp;
    out_top_k = scalar_top_k;
    out_top_p = scalar_top_p;
    out_min_p = scalar_min_p;
    if (meta != nullptr) {
        temp = dfly2_ld_ca_f32(&meta->temperatures[b]);
        out_top_k = dfly2_ld_ca_s32(&meta->top_ks[b]);
        out_top_p = dfly2_ld_ca_f32(&meta->top_ps[b]);
        out_min_p = dfly2_ld_ca_f32(&meta->min_ps[b]);
    } else if (single_meta != nullptr) {
        temp = dfly2_ld_ca_f32(&single_meta->temperature);
        out_top_k = dfly2_ld_ca_s32(&single_meta->top_k);
        out_top_p = dfly2_ld_ca_f32(&single_meta->top_p);
        out_min_p = dfly2_ld_ca_f32(&single_meta->min_p);
    }
    if (temp > 0.0f && temp < 0.01f) temp = 0.01f;
    if (temp <= 0.0f) {
        temp = 0.0f;
        out_top_k = 0;
        out_top_p = 1.0f;
        out_min_p = 0.0f;
    }
    if (out_top_k < 0) out_top_k = 0;
    return temp;
}

// Pass 1: Per-block max & greedy argmax over scaled logits [total_rows, vocab_size].
// Grid: (blocks_per_row, total_rows), Block: 256.
__global__ __launch_bounds__(256, 4) void dfly2_stoch_pass1_max_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const int32_t* __restrict__ dev_early_stop, // nullable (used during stochastic drafting)
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int vocab_size,
    int blocks_per_row,
    float* __restrict__ block_max,
    int32_t* __restrict__ block_argmax) {
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];

    pdl_wait_primary();

    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int b = row / rows_per_seq;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) return;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
    const float inv_temp = (temp > 0.0f) ? dfly2_rcp_f32(temp) : 1.0f;

    int begin = 0, end = 0;
    dfly2_block_vocab_range(vocab_size, blk, blocks_per_row, begin, end);

    const __nv_bfloat16* row_ptr = logits_bf16 + static_cast<size_t>(row) * vocab_size;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_v = -3.402823466e+38f;
    int32_t best_id = vocab_size;

    for (int v = begin + tid; v < end; v += 256) {
        const float raw = __bfloat162float(row_ptr[v]);
        if (!isnan(raw)) {
            const float sc = raw * inv_temp;
            if (best_id >= vocab_size || sc > best_v || (sc == best_v && v < best_id)) {
                best_v = sc;
                best_id = v;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
        if (oid < vocab_size && (best_id >= vocab_size || ov > best_v || (ov == best_v && oid < best_id))) {
            best_v = ov;
            best_id = oid;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : -3.402823466e+38f;
        int32_t bid = (lane < 8) ? s_id[lane] : vocab_size;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (oid < vocab_size && (bid >= vocab_size || ov > bv || (ov == bv && oid < bid))) {
                bv = ov;
                bid = oid;
            }
        }
        if (lane == 0) {
            const size_t out_idx = static_cast<size_t>(row) * blocks_per_row + static_cast<size_t>(blk);
            block_max[out_idx] = bv;
            block_argmax[out_idx] = bid;
        }
    }
    pdl_trigger_launch();
}

// Pass 1b: Finalize per-row max, argmax, min_p threshold, and initialize radix state.
// Grid: (total_rows), Block: 32.
__global__ void dfly2_stoch_init_row_state_kernel(
    const float* __restrict__ block_max,
    const int32_t* __restrict__ block_argmax,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const int32_t* __restrict__ dev_early_stop,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int vocab_size,
    int blocks_per_row,
    Dfly2StochRowState* __restrict__ row_state) {
    pdl_wait_primary();

    const int row = static_cast<int>(blockIdx.x);
    const int b = row / rows_per_seq;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) return;

    const int lane = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * blocks_per_row;

    float bv = (lane < blocks_per_row) ? dfly2_ld_ca_f32(block_max + base + lane) : -3.402823466e+38f;
    int32_t bid = (lane < blocks_per_row) ? dfly2_ld_ca_s32(block_argmax + base + lane) : vocab_size;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (oid < vocab_size && (bid >= vocab_size || ov > bv || (ov == bv && oid < bid))) {
            bv = ov;
            bid = oid;
        }
    }
    if (lane == 0) {
        int tk = 0;
        float tp = 1.0f, mp = 0.0f;
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
        Dfly2StochRowState st{};
        st.row_max = bv;
        st.argmax_id = (bid < vocab_size) ? bid : 0;
        st.min_p_thresh = (mp > 0.0f) ? (bv + dfly2_log_pos(mp)) : -3.402823466e+38f;
        st.thresh_key = (mp > 0.0f) ? dfly2_sortable_f32_key(st.min_p_thresh) : 0u;
        st.eq_keep = 0x7FFFFFFFu;
        st.prefix_key = 0u;
        st.remaining_k = (tk > 0 && tk < vocab_size) ? static_cast<uint32_t>(tk) : 0u;
        st.remaining_mass = 0.0f;
        st.total_filtered_mass = 0.0f;
        st.row_sum = 0.0f;
        st.draft_w = 0.0f;
        st.draft_eq_rank = 0;
        row_state[row] = st;
    }
    pdl_trigger_launch();
}

// Radix Histogram Pass (for exact top_k or exact top_p):
// mode 0 = count radix for top_k; mode 1 = mass radix for top_p (respects prior thresh_key & eq_keep).
// Grid: (blocks_per_row, total_rows), Block: 256.
template <int kMode>
__global__ __launch_bounds__(256, 2) void dfly2_stoch_radix_hist_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    const Dfly2StochRowState* __restrict__ row_state,
    const uint32_t* __restrict__ block_eq_cnt_in, // only used for kMode==1 when top_k was active
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const int32_t* __restrict__ dev_early_stop,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int vocab_size,
    int blocks_per_row,
    int shift,
    uint32_t* __restrict__ hist_cnt,  // [total_rows, 256]
    float* __restrict__ hist_mass) {  // [total_rows, 256]
    __shared__ uint32_t s_cnt[256];
    __shared__ float s_mass[256];
    __shared__ uint32_t s_warp_eq[8];

    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int b = row / rows_per_seq;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) return;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
    if (temp <= 0.0f) return;
    if constexpr (kMode == 0) {
        if (tk <= 0 || tk >= vocab_size) return;
    } else {
        if (tp >= 1.0f) return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    s_cnt[tid] = 0u;
    if constexpr (kMode == 1) s_mass[tid] = 0.0f;
    __syncthreads();

    const Dfly2StochRowState st = row_state[row];
    if constexpr (kMode == 0) {
        if (st.remaining_k == 0u) return;
    }
    const float inv_temp = dfly2_rcp_f32(temp);
    const uint32_t prefix_mask = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
    const uint32_t prefix_key = st.prefix_key;

    uint32_t eq_before_blk = 0u;
    if constexpr (kMode == 1) {
        if (st.eq_keep < 0x7FFFFFFFu && block_eq_cnt_in != nullptr) {
            const size_t rbase = static_cast<size_t>(row) * blocks_per_row;
            for (int j = 0; j < blk; ++j) {
                eq_before_blk += dfly2_ld_ca_u32(block_eq_cnt_in + rbase + j);
            }
        }
    }

    int begin = 0, end = 0;
    dfly2_block_vocab_range(vocab_size, blk, blocks_per_row, begin, end);
    const __nv_bfloat16* row_ptr = logits_bf16 + static_cast<size_t>(row) * vocab_size;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t running_eq = eq_before_blk;

    for (int base = begin; base < end; base += 256) {
        const int v = base + tid;
        bool active = false;
        uint32_t key = 0u;
        float sc = -3.402823466e+38f;
        bool is_eq = false;
        if (v < end) {
            const float raw = __bfloat162float(row_ptr[v]);
            if (isfinite(raw)) {
                sc = raw * inv_temp;
                key = dfly2_sortable_f32_key(sc);
                if constexpr (kMode == 0) {
                    active = (sc >= st.min_p_thresh);
                } else {
                    if (key > st.thresh_key) {
                        active = true;
                    } else if (key == st.thresh_key && st.eq_keep > 0u) {
                        is_eq = true;
                    }
                }
            }
        }

        if constexpr (kMode == 1) {
            if (st.eq_keep < 0x7FFFFFFFu) {
                const unsigned eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
                const uint32_t warp_total = static_cast<uint32_t>(__popc(eq_mask));
                const uint32_t lane_before =
                    static_cast<uint32_t>(__popc(eq_mask & ((1u << lane) - 1u)));
                if (lane == 0) s_warp_eq[warp] = warp_total;
                __syncthreads();
                uint32_t warp_before = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) warp_before += s_warp_eq[w];
                }
                const uint32_t block_eq = warp_before + (warp == 7 ? warp_total : 0u);
                if (is_eq && (running_eq + warp_before + lane_before) < st.eq_keep) {
                    active = true;
                }
                uint32_t tot_chunk_eq = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot_chunk_eq += s_warp_eq[w];
                running_eq += tot_chunk_eq;
                __syncthreads();
                (void)block_eq;
            } else if (is_eq) {
                active = true;
            }
        }

        if (active && ((key & prefix_mask) == prefix_key)) {
            const uint32_t bin = (key >> shift) & 0xFFu;
            atomicAdd(&s_cnt[bin], 1u);
            if constexpr (kMode == 1) {
                const float w = dfly2_exp_nonpos(sc - st.row_max);
                atomicAdd(&s_mass[bin], w);
            }
        }
    }
    __syncthreads();

    const size_t h_off = static_cast<size_t>(row) * 256u + static_cast<size_t>(tid);
    if (s_cnt[tid] != 0u) {
        atomicAdd(hist_cnt + h_off, s_cnt[tid]);
    }
    if constexpr (kMode == 1) {
        if (s_mass[tid] != 0.0f) {
            atomicAdd(hist_mass + h_off, s_mass[tid]);
        }
    }
}

// Radix Select Pass (descending bin 255 -> 0) and zero histogram for next pass.
// Grid: (total_rows), Block: 256.
template <int kMode>
__global__ __launch_bounds__(256, 4) void dfly2_stoch_radix_select_kernel(
    uint32_t* __restrict__ hist_cnt,
    float* __restrict__ hist_mass,
    Dfly2StochRowState* __restrict__ row_state,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const int32_t* __restrict__ dev_early_stop,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int vocab_size,
    int shift) {
    const int row = static_cast<int>(blockIdx.x);
    const int b = row / rows_per_seq;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const size_t h_base = static_cast<size_t>(row) * 256u;

    __shared__ uint32_t s_cnt[256];
    __shared__ float s_mass[256];
    s_cnt[tid] = dfly2_ld_ca_u32(hist_cnt + h_base + tid);
    hist_cnt[h_base + tid] = 0u;
    if constexpr (kMode == 1) {
        s_mass[tid] = dfly2_ld_ca_f32(hist_mass + h_base + tid);
        hist_mass[h_base + tid] = 0.0f;
    }
    __syncthreads();

    if (tid != 0) return;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
    if (temp <= 0.0f) return;

    Dfly2StochRowState st = row_state[row];
    if constexpr (kMode == 0) {
        if (tk <= 0 || tk >= vocab_size || st.remaining_k == 0u) return;
        uint32_t rem = st.remaining_k;
        uint32_t chosen = 0u;
        bool found = false;
        for (int bin = 255; bin >= 0; --bin) {
            const uint32_t c = s_cnt[bin];
            if (c >= rem) {
                chosen = static_cast<uint32_t>(bin);
                found = true;
                break;
            }
            rem -= c;
        }
        if (!found) {
            // Fewer than top_k finite tokens survived min_p: keep min_p threshold unchanged.
            st.remaining_k = 0u;
            st.prefix_key = 0u;
        } else {
            st.prefix_key |= (chosen << shift);
            st.remaining_k = rem;
            if (shift == 0) {
                st.thresh_key = st.prefix_key;
                st.eq_keep = rem;
                st.prefix_key = 0u;
                st.remaining_k = 0u;
            }
        }
    } else {
        if (tp >= 1.0f) return;
        float rem = st.remaining_mass;
        uint32_t chosen = 0u;
        uint32_t chosen_cnt = 0u;
        bool found = false;
        for (int bin = 255; bin >= 0; --bin) {
            const uint32_t c = s_cnt[bin];
            if (c == 0u) continue;
            const float m = s_mass[bin];
            chosen = static_cast<uint32_t>(bin);
            chosen_cnt = c;
            if (m >= rem) {
                found = true;
                break;
            }
            rem -= m;
        }
        st.prefix_key |= (chosen << shift);
        st.remaining_mass = found ? rem : 1.0e30f;
        if (shift == 0) {
            const uint32_t prev_thresh = st.thresh_key;
            const uint32_t prev_eq = st.eq_keep;
            uint32_t eq_need = chosen_cnt > 0u ? chosen_cnt : 1u;
            if (found) {
                const float sc_eq = dfly2_unsortable_f32_key(st.prefix_key);
                const float w_eq = dfly2_exp_nonpos(sc_eq - st.row_max);
                eq_need = 1u;
                if (w_eq > 0.0f && rem > 0.0f) {
                    const float ratio = rem * dfly2_rcp_f32(w_eq);
                    const int ceil_r = static_cast<int>(ceilf(ratio - 1.0e-6f));
                    eq_need = static_cast<uint32_t>(max(1, ceil_r));
                }
                if (chosen_cnt > 0u && eq_need > chosen_cnt) {
                    eq_need = chosen_cnt;
                }
            }
            if (st.prefix_key == prev_thresh && eq_need > prev_eq) {
                eq_need = prev_eq;
            }
            st.thresh_key = st.prefix_key;
            st.eq_keep = eq_need;
            st.prefix_key = 0u;
        }
    }
    row_state[row] = st;
}

// Count per-block occurrences of `key == st.thresh_key` so Pass 2 / Draw can enforce exact
// ascending-ID `eq_keep` without materializing a [vocab] mask buffer.
// Also sums total kept mass when `for_top_p_init == 1` to initialize `st.remaining_mass`.
__global__ __launch_bounds__(256, 4) void dfly2_stoch_block_eq_and_mass_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    const Dfly2StochRowState* __restrict__ row_state,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const int32_t* __restrict__ dev_early_stop,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int vocab_size,
    int blocks_per_row,
    uint32_t* __restrict__ block_eq_cnt,
    float* __restrict__ block_sum_tmp) {
    __shared__ uint32_t s_eq[8];
    __shared__ float s_sum[8];

    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int b = row / rows_per_seq;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) return;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
    if (temp <= 0.0f) return;

    const Dfly2StochRowState st = row_state[row];
    const float inv_temp = dfly2_rcp_f32(temp);
    int begin = 0, end = 0;
    dfly2_block_vocab_range(vocab_size, blk, blocks_per_row, begin, end);
    const __nv_bfloat16* row_ptr = logits_bf16 + static_cast<size_t>(row) * vocab_size;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    uint32_t eq_c = 0u;
    float sum_gt = 0.0f;
    for (int v = begin + tid; v < end; v += 256) {
        const float raw = __bfloat162float(row_ptr[v]);
        if (isfinite(raw)) {
            const float sc = raw * inv_temp;
            const uint32_t key = dfly2_sortable_f32_key(sc);
            if (key == st.thresh_key) {
                ++eq_c;
            } else if (key > st.thresh_key) {
                sum_gt += dfly2_exp_nonpos(sc - st.row_max);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        eq_c += __shfl_xor_sync(0xFFFFFFFFu, eq_c, off);
    }
    sum_gt = warp_reduce_sum_f32(sum_gt);
    if (lane == 0) {
        s_eq[warp] = eq_c;
        s_sum[warp] = sum_gt;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t teq = (lane < 8) ? s_eq[lane] : 0u;
        float tsum = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            teq += __shfl_xor_sync(0xFFFFFFFFu, teq, off);
        }
        tsum = warp_reduce_sum_f32(tsum);
        if (lane == 0) {
            const size_t idx = static_cast<size_t>(row) * blocks_per_row + static_cast<size_t>(blk);
            block_eq_cnt[idx] = teq;
            if (block_sum_tmp != nullptr) {
                block_sum_tmp[idx] = tsum;
            }
        }
    }
}

__global__ void dfly2_stoch_init_topp_mass_kernel(
    const uint32_t* __restrict__ block_eq_cnt,
    const float* __restrict__ block_sum_tmp,
    Dfly2StochRowState* __restrict__ row_state,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const int32_t* __restrict__ dev_early_stop,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int blocks_per_row) {
    const int row = static_cast<int>(blockIdx.x);
    const int b = row / rows_per_seq;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) return;

    const int lane = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(row) * blocks_per_row;
    float s_gt = (lane < blocks_per_row) ? dfly2_ld_ca_f32(block_sum_tmp + base + lane) : 0.0f;
    uint32_t s_eq = (lane < blocks_per_row) ? dfly2_ld_ca_u32(block_eq_cnt + base + lane) : 0u;
    s_gt = warp_reduce_sum_f32(s_gt);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s_eq += __shfl_xor_sync(0xFFFFFFFFu, s_eq, off);
    }
    if (lane == 0) {
        int tk = 0;
        float tp = 1.0f, mp = 0.0f;
        const float temp =
            dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
        if (temp > 0.0f && tp < 1.0f) {
            Dfly2StochRowState st = row_state[row];
            const uint32_t kept_eq = min(s_eq, st.eq_keep);
            const float sc_eq = dfly2_unsortable_f32_key(st.thresh_key);
            const float w_eq = (kept_eq > 0u) ? dfly2_exp_nonpos(sc_eq - st.row_max) : 0.0f;
            const float tot = s_gt + static_cast<float>(kept_eq) * w_eq;
            st.total_filtered_mass = tot;
            st.remaining_mass = tp * tot;
            st.prefix_key = 0u;
            row_state[row] = st;
        }
    }
}

// Pass 2: Compute exact per-block normalized-unscaled probability sums (respecting thresh_key + eq_keep)
// AND exact draft token weight `draft_w[row]` directly on GPU.
// Grid: (blocks_per_row, total_rows), Block: 256.
__global__ __launch_bounds__(256, 4) void dfly2_stoch_pass2_sum_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    const int32_t* __restrict__ draft_tokens,      // [B, draft_stride] nullable (null for drafting)
    const uint32_t* __restrict__ block_eq_cnt,     // [total_rows, blocks_per_row] nullable
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const int32_t* __restrict__ dev_early_stop,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int draft_stride,
    int vocab_size,
    int blocks_per_row,
    Dfly2StochRowState* __restrict__ row_state,
    float* __restrict__ block_sum) {
    __shared__ float s_warp_sum[8];
    __shared__ uint32_t s_warp_eq[8];

    pdl_wait_primary();

    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int b = row / rows_per_seq;
    const int r = row - b * rows_per_seq;
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) return;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
    if (temp <= 0.0f) return;

    const Dfly2StochRowState st = row_state[row];
    const float inv_temp = dfly2_rcp_f32(temp);
    const bool use_eq_cap = (st.eq_keep < 0x7FFFFFFFu && block_eq_cnt != nullptr);

    uint32_t eq_before_blk = 0u;
    if (use_eq_cap) {
        const size_t rbase = static_cast<size_t>(row) * blocks_per_row;
        for (int j = 0; j < blk; ++j) {
            eq_before_blk += dfly2_ld_ca_u32(block_eq_cnt + rbase + j);
        }
    }

    int32_t d_tok = -1;
    if (draft_tokens != nullptr && r < (rows_per_seq - 1)) {
        d_tok = dfly2_ld_ca_s32(draft_tokens + static_cast<size_t>(b) * draft_stride + r);
    }

    int begin = 0, end = 0;
    dfly2_block_vocab_range(vocab_size, blk, blocks_per_row, begin, end);
    const __nv_bfloat16* row_ptr = logits_bf16 + static_cast<size_t>(row) * vocab_size;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float bsum = 0.0f;
    uint32_t running_eq = eq_before_blk;

    for (int base = begin; base < end; base += 256) {
        const int v = base + tid;
        float w = 0.0f;
        bool is_eq = false;
        float sc = 0.0f;
        if (v < end) {
            const float raw = __bfloat162float(row_ptr[v]);
            if (isfinite(raw)) {
                sc = raw * inv_temp;
                const uint32_t key = dfly2_sortable_f32_key(sc);
                if (key > st.thresh_key) {
                    w = dfly2_exp_nonpos(sc - st.row_max);
                } else if (key == st.thresh_key) {
                    if (use_eq_cap) {
                        is_eq = true;
                    } else if (sc >= st.min_p_thresh) {
                        w = dfly2_exp_nonpos(sc - st.row_max);
                    }
                }
            }
        }

        if (use_eq_cap) {
            const unsigned eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            const uint32_t warp_total = static_cast<uint32_t>(__popc(eq_mask));
            const uint32_t lane_before =
                static_cast<uint32_t>(__popc(eq_mask & ((1u << lane) - 1u)));
            if (lane == 0) s_warp_eq[warp] = warp_total;
            __syncthreads();
            uint32_t warp_before = 0u;
            uint32_t tot_chunk_eq = 0u;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                if (wi < warp) warp_before += s_warp_eq[wi];
                tot_chunk_eq += s_warp_eq[wi];
            }
            if (is_eq && (running_eq + warp_before + lane_before) < st.eq_keep) {
                w = dfly2_exp_nonpos(sc - st.row_max);
            }
            running_eq += tot_chunk_eq;
            __syncthreads();
        }

        if (v < end && v == d_tok) {
            row_state[row].draft_w = w;
        }
        bsum += w;
    }

    bsum = warp_reduce_sum_f32(bsum);
    if (lane == 0) s_warp_sum[warp] = bsum;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 8) ? s_warp_sum[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            block_sum[static_cast<size_t>(row) * blocks_per_row + static_cast<size_t>(blk)] = tot;
        }
    }
    pdl_trigger_launch();
}

// Pass 3: Decide acceptance prefix & select single winning block for exact draw (grid=(B), block=32).
__global__ void dfly2_stoch_verify_decide_kernel(
    const float* __restrict__ block_sum,
    const uint32_t* __restrict__ block_eq_cnt,
    Dfly2StochRowState* __restrict__ row_state,
    const int32_t* __restrict__ draft_tokens,      // [B, draft_stride]
    const int32_t* __restrict__ dev_draft_counts,  // [B] nullable
    const float* __restrict__ dev_draft_probs,     // optional [max_draft_slots, vocab] for B=1
    const Dfly2BatchedMetaSlab* __restrict__ meta, // nullable (uses scalar uniforms when null)
    const double* __restrict__ u_accept_single,    // [max_draft_slots] when meta == nullptr
    const double* __restrict__ u_sample_single,    // [max_draft_slots + 1] when meta == nullptr
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    int vocab_size,
    int blocks_per_row,
    Dfly2StochDrawPlan* __restrict__ draw_plan,
    Dfly2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_next_anchor_ids,
    int32_t* __restrict__ out_accepted_counts) {
    pdl_wait_primary();

    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size || threadIdx.x != 0) return;

    const int rows_per_seq = max_draft_slots + 1;
    const int want_b = dfly2_effective_want_drafts(meta, nullptr, b, max_draft_slots);
    const int raw_cnt = (dev_draft_counts != nullptr)
                            ? max(0, dfly2_ld_ca_s32(dev_draft_counts + b))
                            : max_draft_slots;
    const int draft_len = min(want_b, raw_cnt);
    const int32_t* d_row = draft_tokens + static_cast<size_t>(b) * draft_stride;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, nullptr, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);

    Dfly2VerifyDeviceOutput res{};
    Dfly2StochDrawPlan plan{};

    if (temp <= 0.0f) {
        // Pure greedy lane inside a heterogeneous batch!
        int accepted = 0;
        int32_t next_tok = 0;
        bool rejected = false;
        for (int r = 0; r < draft_len; ++r) {
            const int32_t t = row_state[b * rows_per_seq + r].argmax_id;
            const int32_t d = dfly2_ld_ca_s32(d_row + r);
            if (t == d) {
                res.emitted_tokens[r] = t;
                accepted = r + 1;
            } else {
                res.emitted_tokens[r] = t;
                next_tok = t;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            next_tok = row_state[b * rows_per_seq + draft_len].argmax_id;
            res.emitted_tokens[draft_len] = next_tok;
        }
        res.accepted_drafts = accepted;
        res.emitted_count = accepted + 1;
        res.next_token = next_tok;
        out_results[b] = res;
        if (out_next_anchor_ids != nullptr) out_next_anchor_ids[b] = next_tok;
        if (out_accepted_counts != nullptr) out_accepted_counts[b] = accepted;
        plan.needs_draw = 0;
        draw_plan[b] = plan;
        return;
    }

    // Compute exact row sums & run lossless rejection check.
    int accepted = 0;
    for (int r = 0; r <= draft_len; ++r) {
        const int row_idx = b * rows_per_seq + r;
        float rsum = 0.0f;
        const size_t sbase = static_cast<size_t>(row_idx) * blocks_per_row;
        for (int blk = 0; blk < blocks_per_row; ++blk) {
            rsum += dfly2_ld_ca_f32(block_sum + sbase + blk);
        }
        row_state[row_idx].row_sum = rsum;
    }

    for (int r = 0; r < draft_len; ++r) {
        const int row_idx = b * rows_per_seq + r;
        const int32_t d_i = dfly2_ld_ca_s32(d_row + r);
        const float rsum = row_state[row_idx].row_sum;
        const float dw = row_state[row_idx].draft_w;
        const float p_d = (rsum > 0.0f) ? (dw * dfly2_rcp_f32(rsum)) : 0.0f;

        float accept_p = p_d;
        if (dev_draft_probs != nullptr && b == 0 && d_i >= 0 && d_i < vocab_size) {
            const float q_d = dfly2_ld_ca_f32(dev_draft_probs + static_cast<size_t>(r) * vocab_size + d_i);
            accept_p = (q_d > 0.0f) ? fminf(1.0f, p_d * dfly2_rcp_f32(q_d)) : 0.0f;
        }

        const double ua_raw =
            (meta != nullptr)
                ? meta->verify_u_accept[static_cast<size_t>(b) * kDfly2MaxDraftSlots + r]
                : u_accept_single[r];
        const float ua = dfly2_clamp_u01_f32(ua_raw);
        if (ua < accept_p) {
            res.emitted_tokens[r] = d_i;
            accepted = r + 1;
        } else {
            break;
        }
    }

    res.accepted_drafts = accepted;
    res.emitted_count = accepted + 1;

    const int sel_row = b * rows_per_seq + accepted;
    const bool is_residual = (accepted < draft_len);
    const int32_t excl_tok = is_residual ? dfly2_ld_ca_s32(d_row + accepted) : -1;
    const float rsum = row_state[sel_row].row_sum;
    const float dw = row_state[sel_row].draft_w;

    const double us_raw =
        (meta != nullptr)
            ? meta->verify_u_sample[static_cast<size_t>(b) * kDfly2BlockSize + accepted]
            : u_sample_single[accepted];
    const float us = dfly2_clamp_u01_f32(us_raw);

    plan.selected_row = sel_row;
    plan.is_residual = is_residual ? 1 : 0;
    plan.excluded_token = excl_tok;
    plan.inv_row_sum = (rsum > 0.0f) ? dfly2_rcp_f32(rsum) : 0.0f;

    if (dev_draft_probs != nullptr && is_residual && b == 0) {
        // Full draft distribution residual: handled in dedicated full-residual pass.
        plan.needs_full_residual = 1;
        plan.needs_draw = 1;
        plan.target_cdf_in_block = us;
        out_results[b] = res;
        draw_plan[b] = plan;
        return;
    }

    // Delta drafter residual (or bonus draw when accepted == draft_len):
    const float total_mass = is_residual ? fmaxf(0.0f, rsum - dw) : rsum;
    if (!(total_mass > 0.0f)) {
        const int32_t fallback = is_residual ? excl_tok : row_state[sel_row].argmax_id;
        res.emitted_tokens[accepted] = fallback;
        res.next_token = fallback;
        out_results[b] = res;
        if (out_next_anchor_ids != nullptr) out_next_anchor_ids[b] = fallback;
        if (out_accepted_counts != nullptr) out_accepted_counts[b] = accepted;
        plan.needs_draw = 0;
        draw_plan[b] = plan;
        return;
    }

    const float target_cdf = us * total_mass;
    const int chunk = (vocab_size + blocks_per_row - 1) / blocks_per_row;
    const int excl_blk = (is_residual && excl_tok >= 0 && excl_tok < vocab_size) ? (excl_tok / chunk) : -1;

    float prefix = 0.0f;
    uint32_t eq_prefix = 0u;
    int win_blk = blocks_per_row - 1;
    const size_t sbase = static_cast<size_t>(sel_row) * blocks_per_row;
    for (int blk = 0; blk < blocks_per_row; ++blk) {
        float bm = dfly2_ld_ca_f32(block_sum + sbase + blk);
        if (blk == excl_blk) {
            bm = fmaxf(0.0f, bm - dw);
        }
        if (prefix + bm > target_cdf || blk == blocks_per_row - 1) {
            win_blk = blk;
            break;
        }
        prefix += bm;
        if (block_eq_cnt != nullptr) {
            eq_prefix += dfly2_ld_ca_u32(block_eq_cnt + sbase + blk);
        }
    }

    plan.winning_block = win_blk;
    plan.target_cdf_in_block = fmaxf(0.0f, target_cdf - prefix);
    plan.eq_before_winning_block = eq_prefix;
    plan.needs_draw = 1;
    plan.needs_full_residual = 0;

    out_results[b] = res;
    draw_plan[b] = plan;
    pdl_trigger_launch();
}

// Pass 4: Exact ascending-ID CDF draw over ONLY the single winning block (<= 7,552 tokens).
// Grid: (batch_size), Block: 256.
__global__ __launch_bounds__(256, 4) void dfly2_stoch_verify_draw_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    const Dfly2StochRowState* __restrict__ row_state,
    const Dfly2StochDrawPlan* __restrict__ draw_plan,
    const float* __restrict__ dev_draft_probs, // nullable
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int rows_per_seq,
    int vocab_size,
    int blocks_per_row,
    Dfly2VerifyDeviceOutput* __restrict__ out_results,
    int32_t* __restrict__ out_next_anchor_ids,
    int32_t* __restrict__ out_accepted_counts) {
    __shared__ float s_warp_tot[8];
    __shared__ uint32_t s_warp_eq[8];
    __shared__ int32_t s_warp_hit[8];
    __shared__ int32_t s_warp_last_nz[8];

    pdl_wait_primary();

    const int b = static_cast<int>(blockIdx.x);
    const Dfly2StochDrawPlan plan = draw_plan[b];
    if (plan.needs_draw == 0) return;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, nullptr, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
    const float inv_temp = (temp > 0.0f) ? dfly2_rcp_f32(temp) : 1.0f;

    const int sel_row = plan.selected_row;
    const Dfly2StochRowState st = row_state[sel_row];
    const __nv_bfloat16* row_ptr = logits_bf16 + static_cast<size_t>(sel_row) * vocab_size;
    const bool use_eq_cap = (st.eq_keep < 0x7FFFFFFFu);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int begin = 0, end = 0;
    float target_cdf = plan.target_cdf_in_block;
    uint32_t running_eq = plan.eq_before_winning_block;

    const bool full_res = (plan.needs_full_residual != 0 && dev_draft_probs != nullptr);
    const float* q_row = nullptr;
    if (full_res) {
        begin = 0;
        end = vocab_size;
        running_eq = 0u;
        const int r_local = sel_row - b * rows_per_seq;
        q_row = dev_draft_probs + static_cast<size_t>(r_local) * vocab_size;

        // First compute exact residual total mass Z = sum_v max(0, p(v) - q(v)).
        float z_acc = 0.0f;
        uint32_t eq_z = 0u;
        for (int base = 0; base < vocab_size; base += 256) {
            const int v = base + tid;
            float w = 0.0f;
            bool is_eq = false;
            float sc = 0.0f;
            if (v < vocab_size) {
                const float raw = __bfloat162float(row_ptr[v]);
                if (isfinite(raw)) {
                    sc = raw * inv_temp;
                    const uint32_t key = dfly2_sortable_f32_key(sc);
                    if (key > st.thresh_key) {
                        w = dfly2_exp_nonpos(sc - st.row_max);
                    } else if (key == st.thresh_key) {
                        if (use_eq_cap) {
                            is_eq = true;
                        } else if (sc >= st.min_p_thresh) {
                            w = dfly2_exp_nonpos(sc - st.row_max);
                        }
                    }
                }
            }
            if (use_eq_cap) {
                const unsigned eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
                const uint32_t warp_total = static_cast<uint32_t>(__popc(eq_mask));
                const uint32_t lane_before =
                    static_cast<uint32_t>(__popc(eq_mask & ((1u << lane) - 1u)));
                if (lane == 0) s_warp_eq[warp] = warp_total;
                __syncthreads();
                uint32_t wb = 0u, tot_eq = 0u;
                #pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    if (wi < warp) wb += s_warp_eq[wi];
                    tot_eq += s_warp_eq[wi];
                }
                if (is_eq && (eq_z + wb + lane_before) < st.eq_keep) {
                    w = dfly2_exp_nonpos(sc - st.row_max);
                }
                eq_z += tot_eq;
                __syncthreads();
            }
            if (v < vocab_size) {
                const float pv = w * plan.inv_row_sum;
                const float qv = dfly2_ld_ca_f32(q_row + v);
                z_acc += fmaxf(0.0f, pv - qv);
            }
        }
        z_acc = warp_reduce_sum_f32(z_acc);
        if (lane == 0) s_warp_tot[warp] = z_acc;
        __syncthreads();
        if (warp == 0) {
            float z_tot = (lane < 8) ? s_warp_tot[lane] : 0.0f;
            z_tot = warp_reduce_sum_f32(z_tot);
            if (lane == 0) s_warp_tot[0] = z_tot;
        }
        __syncthreads();
        const float z_tot = s_warp_tot[0];
        if (z_tot > 0.0f) {
            target_cdf = plan.target_cdf_in_block * z_tot;
        } else {
            // Fallback to pure target p if Z == 0.
            target_cdf = plan.target_cdf_in_block * st.row_sum;
        }
    } else {
        dfly2_block_vocab_range(vocab_size, plan.winning_block, blocks_per_row, begin, end);
    }

    const bool use_full_res_weights = (full_res && s_warp_tot[0] > 0.0f);
    float running_cdf = 0.0f;
    int32_t picked = -1;
    int32_t last_nz = st.argmax_id;

    for (int base = begin; base < end; base += 256) {
        const int v = base + tid;
        float w = 0.0f;
        bool is_eq = false;
        float sc = 0.0f;
        if (v < end) {
            const float raw = __bfloat162float(row_ptr[v]);
            if (isfinite(raw)) {
                sc = raw * inv_temp;
                const uint32_t key = dfly2_sortable_f32_key(sc);
                if (key > st.thresh_key) {
                    w = dfly2_exp_nonpos(sc - st.row_max);
                } else if (key == st.thresh_key) {
                    if (use_eq_cap) {
                        is_eq = true;
                    } else if (sc >= st.min_p_thresh) {
                        w = dfly2_exp_nonpos(sc - st.row_max);
                    }
                }
            }
        }

        if (use_eq_cap) {
            const unsigned eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            const uint32_t warp_total = static_cast<uint32_t>(__popc(eq_mask));
            const uint32_t lane_before =
                static_cast<uint32_t>(__popc(eq_mask & ((1u << lane) - 1u)));
            if (lane == 0) s_warp_eq[warp] = warp_total;
            __syncthreads();
            uint32_t wb = 0u, tot_eq = 0u;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                if (wi < warp) wb += s_warp_eq[wi];
                tot_eq += s_warp_eq[wi];
            }
            if (is_eq && (running_eq + wb + lane_before) < st.eq_keep) {
                w = dfly2_exp_nonpos(sc - st.row_max);
            }
            running_eq += tot_eq;
            __syncthreads();
        }

        if (v < end) {
            if (use_full_res_weights) {
                const float pv = w * plan.inv_row_sum;
                const float qv = dfly2_ld_ca_f32(q_row + v);
                w = fmaxf(0.0f, pv - qv);
            } else if (!full_res && plan.is_residual != 0 && v == plan.excluded_token) {
                w = 0.0f;
            }
        }

        // Exact inclusive warp prefix sum in ascending token ID order.
        float wp = w;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, wp, off);
            if (lane >= off) wp += up;
        }
        const unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, w > 0.0f);
        if (lane == 31) {
            s_warp_tot[warp] = wp;
            s_warp_last_nz[warp] = (nz_mask != 0u) ? (base + warp * 32 + (31 - __clz(nz_mask))) : -1;
        }
        __syncthreads();

        float warp_before = 0.0f;
        float chunk_tot = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            if (wi < warp) warp_before += s_warp_tot[wi];
            chunk_tot += s_warp_tot[wi];
            if (s_warp_last_nz[wi] >= 0) last_nz = s_warp_last_nz[wi];
        }

        const float thread_cdf = running_cdf + warp_before + wp;
        const bool hit = (w > 0.0f) && (thread_cdf > target_cdf);
        const unsigned hit_mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) {
            s_warp_hit[warp] = (hit_mask != 0u) ? (base + warp * 32 + (__ffs(hit_mask) - 1)) : -1;
        }
        __syncthreads();

        int32_t first_hit = -1;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            if (first_hit < 0 && s_warp_hit[wi] >= 0) {
                first_hit = s_warp_hit[wi];
            }
        }
        __syncthreads();

        if (first_hit >= 0) {
            picked = first_hit;
            break;
        }
        running_cdf += chunk_tot;
    }

    if (tid == 0) {
        const int32_t chosen = (picked >= 0) ? picked : last_nz;
        const int acc = out_results[b].accepted_drafts;
        out_results[b].emitted_tokens[acc] = chosen;
        out_results[b].next_token = chosen;
        if (out_next_anchor_ids != nullptr) out_next_anchor_ids[b] = chosen;
        if (out_accepted_counts != nullptr) out_accepted_counts[b] = acc;
    }
}

// Early-stop-aware GPU stochastic token sampler for drafting (uses the exact same Pass 1/2/Radix
// state and writes directly to dev_draft_tokens[b, slot_idx] & dev_draft_counts[b]).
// Eliminates the stochastic early-stop waste bug and works natively for B = 1..8 CUDA Graphs!
__global__ void dfly2_stoch_draft_decide_kernel(
    const float* __restrict__ block_sum,
    const uint32_t* __restrict__ block_eq_cnt,
    Dfly2StochRowState* __restrict__ row_state,
    const int32_t* __restrict__ dev_early_stop,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    const double* __restrict__ dev_uniforms_single,
    double host_uniform,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int batch_size,
    int num_slots,
    int slot_idx,
    int blocks_per_row,
    Dfly2StochDrawPlan* __restrict__ draw_plan,
    int32_t* __restrict__ dev_draft_tokens,
    int32_t* __restrict__ dev_draft_counts) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch_size || threadIdx.x != 0) return;

    Dfly2StochDrawPlan plan{};
    if (dev_early_stop != nullptr && dfly2_ld_ca_s32(dev_early_stop + b) != 0) {
        plan.needs_draw = 0;
        draw_plan[b] = plan;
        return;
    }

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);

    if (temp <= 0.0f) {
        dev_draft_tokens[static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx)] =
            row_state[b].argmax_id;
        if (dev_draft_counts != nullptr) dev_draft_counts[b] = slot_idx + 1;
        plan.needs_draw = 0;
        draw_plan[b] = plan;
        return;
    }

    float rsum = 0.0f;
    const size_t sbase = static_cast<size_t>(b) * blocks_per_row;
    for (int blk = 0; blk < blocks_per_row; ++blk) {
        rsum += dfly2_ld_ca_f32(block_sum + sbase + blk);
    }
    row_state[b].row_sum = rsum;

    if (!(rsum > 0.0f)) {
        dev_draft_tokens[static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx)] =
            row_state[b].argmax_id;
        if (dev_draft_counts != nullptr) dev_draft_counts[b] = slot_idx + 1;
        plan.needs_draw = 0;
        draw_plan[b] = plan;
        return;
    }

    double u_raw = host_uniform;
    if (meta != nullptr) {
        u_raw = meta->draft_uniforms[static_cast<size_t>(b) * kDfly2MaxDraftSlots + slot_idx];
    } else if (dev_uniforms_single != nullptr) {
        u_raw = dev_uniforms_single[slot_idx];
    }
    const float target_cdf = dfly2_clamp_u01_f32(u_raw) * rsum;

    float prefix = 0.0f;
    uint32_t eq_prefix = 0u;
    int win_blk = blocks_per_row - 1;
    for (int blk = 0; blk < blocks_per_row; ++blk) {
        const float bm = dfly2_ld_ca_f32(block_sum + sbase + blk);
        if (prefix + bm > target_cdf || blk == blocks_per_row - 1) {
            win_blk = blk;
            break;
        }
        prefix += bm;
        if (block_eq_cnt != nullptr) {
            eq_prefix += dfly2_ld_ca_u32(block_eq_cnt + sbase + blk);
        }
    }

    plan.selected_row = b;
    plan.winning_block = win_blk;
    plan.target_cdf_in_block = fmaxf(0.0f, target_cdf - prefix);
    plan.eq_before_winning_block = eq_prefix;
    plan.needs_draw = 1;
    plan.is_residual = 0;
    plan.excluded_token = -1;
    plan.needs_full_residual = 0;
    draw_plan[b] = plan;
}

__global__ __launch_bounds__(256, 4) void dfly2_stoch_draft_draw_kernel(
    const __nv_bfloat16* __restrict__ logits_bf16,
    const Dfly2StochRowState* __restrict__ row_state,
    const Dfly2StochDrawPlan* __restrict__ draw_plan,
    const Dfly2BatchedMetaSlab* __restrict__ meta,
    const Dfly2DraftMetaSlab* __restrict__ single_meta,
    float scalar_temp,
    int scalar_top_k,
    float scalar_top_p,
    float scalar_min_p,
    int num_slots,
    int slot_idx,
    int vocab_size,
    int blocks_per_row,
    int32_t* __restrict__ dev_draft_tokens,
    int32_t* __restrict__ dev_draft_counts) {
    __shared__ float s_warp_tot[8];
    __shared__ uint32_t s_warp_eq[8];
    __shared__ int32_t s_warp_hit[8];
    __shared__ int32_t s_warp_last_nz[8];

    const int b = static_cast<int>(blockIdx.x);
    const Dfly2StochDrawPlan plan = draw_plan[b];
    if (plan.needs_draw == 0) return;

    int tk = 0;
    float tp = 1.0f, mp = 0.0f;
    const float temp =
        dfly2_row_temp_params(b, meta, single_meta, scalar_temp, scalar_top_k, scalar_top_p, scalar_min_p, tk, tp, mp);
    const float inv_temp = (temp > 0.0f) ? dfly2_rcp_f32(temp) : 1.0f;

    const Dfly2StochRowState st = row_state[b];
    const __nv_bfloat16* row_ptr = logits_bf16 + static_cast<size_t>(b) * vocab_size;
    const bool use_eq_cap = (st.eq_keep < 0x7FFFFFFFu);

    int begin = 0, end = 0;
    dfly2_block_vocab_range(vocab_size, plan.winning_block, blocks_per_row, begin, end);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float running_cdf = 0.0f;
    uint32_t running_eq = plan.eq_before_winning_block;
    int32_t picked = -1;
    int32_t last_nz = st.argmax_id;

    for (int base = begin; base < end; base += 256) {
        const int v = base + tid;
        float w = 0.0f;
        bool is_eq = false;
        float sc = 0.0f;
        if (v < end) {
            const float raw = __bfloat162float(row_ptr[v]);
            if (isfinite(raw)) {
                sc = raw * inv_temp;
                const uint32_t key = dfly2_sortable_f32_key(sc);
                if (key > st.thresh_key) {
                    w = dfly2_exp_nonpos(sc - st.row_max);
                } else if (key == st.thresh_key) {
                    if (use_eq_cap) {
                        is_eq = true;
                    } else if (sc >= st.min_p_thresh) {
                        w = dfly2_exp_nonpos(sc - st.row_max);
                    }
                }
            }
        }
        if (use_eq_cap) {
            const unsigned eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
            const uint32_t warp_total = static_cast<uint32_t>(__popc(eq_mask));
            const uint32_t lane_before =
                static_cast<uint32_t>(__popc(eq_mask & ((1u << lane) - 1u)));
            if (lane == 0) s_warp_eq[warp] = warp_total;
            __syncthreads();
            uint32_t wb = 0u, tot_eq = 0u;
            #pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                if (wi < warp) wb += s_warp_eq[wi];
                tot_eq += s_warp_eq[wi];
            }
            if (is_eq && (running_eq + wb + lane_before) < st.eq_keep) {
                w = dfly2_exp_nonpos(sc - st.row_max);
            }
            running_eq += tot_eq;
            __syncthreads();
        }

        float wp = w;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xFFFFFFFFu, wp, off);
            if (lane >= off) wp += up;
        }
        const unsigned nz_mask = __ballot_sync(0xFFFFFFFFu, w > 0.0f);
        if (lane == 31) {
            s_warp_tot[warp] = wp;
            s_warp_last_nz[warp] = (nz_mask != 0u) ? (base + warp * 32 + (31 - __clz(nz_mask))) : -1;
        }
        __syncthreads();

        float warp_before = 0.0f, chunk_tot = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            if (wi < warp) warp_before += s_warp_tot[wi];
            chunk_tot += s_warp_tot[wi];
            if (s_warp_last_nz[wi] >= 0) last_nz = s_warp_last_nz[wi];
        }
        const float thread_cdf = running_cdf + warp_before + wp;
        const unsigned hit_mask = __ballot_sync(0xFFFFFFFFu, (w > 0.0f) && (thread_cdf > plan.target_cdf_in_block));
        if (lane == 0) {
            s_warp_hit[warp] = (hit_mask != 0u) ? (base + warp * 32 + (__ffs(hit_mask) - 1)) : -1;
        }
        __syncthreads();

        int32_t first_hit = -1;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            if (first_hit < 0 && s_warp_hit[wi] >= 0) first_hit = s_warp_hit[wi];
        }
        __syncthreads();

        if (first_hit >= 0) {
            picked = first_hit;
            break;
        }
        running_cdf += chunk_tot;
    }

    if (tid == 0) {
        dev_draft_tokens[static_cast<size_t>(b) * num_slots + static_cast<size_t>(slot_idx)] =
            (picked >= 0) ? picked : last_nz;
        if (dev_draft_counts != nullptr) {
            dev_draft_counts[b] = slot_idx + 1;
        }
    }
}

// ============================================================================
// Internal Pipeline Dispatch Helpers (Shared by B=1, Graph-Safe, and Batched)
// ============================================================================

struct Dfly2StochScratchPtrs {
    float* block_max = nullptr;
    int32_t* block_argmax = nullptr;
    float* block_sum = nullptr;
    uint32_t* block_eq_cnt = nullptr;
    uint32_t* hist_cnt = nullptr;
    float* hist_mass = nullptr;
    Dfly2StochRowState* row_state = nullptr;
    Dfly2StochDrawPlan* draw_plan = nullptr;
};

void launch_dfly2_stoch_prepare_rows_impl(
    const __nv_bfloat16* logits_bf16,
    const int32_t* draft_tokens,
    const Dfly2BatchedMetaSlab* meta,
    const Dfly2DraftMetaSlab* single_meta,
    const int32_t* dev_early_stop,
    const SamplingConfig& scfg,
    bool need_topk_radix,
    bool need_topp_radix,
    int batch_size,
    int rows_per_seq,
    int draft_stride,
    int vocab_size,
    const Dfly2StochScratchPtrs& sp,
    cudaStream_t stream) {
    const int total_rows = batch_size * rows_per_seq;
    const int blocks_per_row = kDfly2VerifyStochBlocksPerRow;
    const dim3 grid_rb(static_cast<unsigned int>(blocks_per_row),
                       static_cast<unsigned int>(total_rows));

    // Pass 1: per-block max & argmax.
    launch_dfly2_pdl_kernel(
        dfly2_stoch_pass1_max_kernel, grid_rb, dim3(256), 0u, stream,
        logits_bf16, meta, single_meta, dev_early_stop,
        scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
        rows_per_seq, vocab_size, blocks_per_row,
        sp.block_max, sp.block_argmax);

    launch_dfly2_pdl_kernel(
        dfly2_stoch_init_row_state_kernel, dim3(static_cast<unsigned int>(total_rows)), dim3(32), 0u, stream,
        sp.block_max, sp.block_argmax, meta, single_meta, dev_early_stop,
        scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
        rows_per_seq, vocab_size, blocks_per_row,
        sp.row_state);

    const bool any_radix = need_topk_radix || need_topp_radix;
    if (any_radix) {
        Q4_CHECK(cudaMemsetAsync(
            sp.hist_cnt, 0, static_cast<size_t>(total_rows) * 256u * sizeof(uint32_t), stream));
        if (need_topp_radix) {
            Q4_CHECK(cudaMemsetAsync(
                sp.hist_mass, 0, static_cast<size_t>(total_rows) * 256u * sizeof(float), stream));
        }
    }

    if (need_topk_radix) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            dfly2_stoch_radix_hist_kernel<0><<<grid_rb, 256, 0, stream>>>(
                logits_bf16, sp.row_state, nullptr, meta, single_meta, dev_early_stop,
                scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                rows_per_seq, vocab_size, blocks_per_row, shift,
                sp.hist_cnt, sp.hist_mass);
            Q4_CHECK_CUDA_LAUNCH();
            dfly2_stoch_radix_select_kernel<0><<<total_rows, 256, 0, stream>>>(
                sp.hist_cnt, sp.hist_mass, sp.row_state, meta, single_meta, dev_early_stop,
                scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                rows_per_seq, vocab_size, shift);
            Q4_CHECK_CUDA_LAUNCH();
        }
    }

    if (need_topp_radix) {
        dfly2_stoch_block_eq_and_mass_kernel<<<grid_rb, 256, 0, stream>>>(
            logits_bf16, sp.row_state, meta, single_meta, dev_early_stop,
            scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
            rows_per_seq, vocab_size, blocks_per_row,
            sp.block_eq_cnt, sp.block_sum);
        Q4_CHECK_CUDA_LAUNCH();

        dfly2_stoch_init_topp_mass_kernel<<<total_rows, 32, 0, stream>>>(
            sp.block_eq_cnt, sp.block_sum, sp.row_state, meta, single_meta, dev_early_stop,
            scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
            rows_per_seq, blocks_per_row);
        Q4_CHECK_CUDA_LAUNCH();

        for (int shift = 24; shift >= 0; shift -= 8) {
            dfly2_stoch_radix_hist_kernel<1><<<grid_rb, 256, 0, stream>>>(
                logits_bf16, sp.row_state, sp.block_eq_cnt, meta, single_meta, dev_early_stop,
                scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                rows_per_seq, vocab_size, blocks_per_row, shift,
                sp.hist_cnt, sp.hist_mass);
            Q4_CHECK_CUDA_LAUNCH();
            dfly2_stoch_radix_select_kernel<1><<<total_rows, 256, 0, stream>>>(
                sp.hist_cnt, sp.hist_mass, sp.row_state, meta, single_meta, dev_early_stop,
                scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                rows_per_seq, vocab_size, shift);
            Q4_CHECK_CUDA_LAUNCH();
        }
    }

    if (any_radix) {
        dfly2_stoch_block_eq_and_mass_kernel<<<grid_rb, 256, 0, stream>>>(
            logits_bf16, sp.row_state, meta, single_meta, dev_early_stop,
            scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
            rows_per_seq, vocab_size, blocks_per_row,
            sp.block_eq_cnt, nullptr);
        Q4_CHECK_CUDA_LAUNCH();
    }

    // Pass 2: exact per-block sums & draft token weights.
    launch_dfly2_pdl_kernel(
        dfly2_stoch_pass2_sum_kernel, grid_rb, dim3(256), 0u, stream,
        logits_bf16, draft_tokens, any_radix ? sp.block_eq_cnt : nullptr,
        meta, single_meta, dev_early_stop,
        scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
        rows_per_seq, draft_stride, vocab_size, blocks_per_row,
        sp.row_state, sp.block_sum);
}

// Helper to dispatch vectorized v8 (B=1..2) or SM120 TC (B=3..8) fuse012 eh_proj + gated add.
void dispatch_fuse012_proj_add_batched(
    __nv_bfloat16* slots_x,
    const __nv_bfloat16* concat_in,
    const __nv_bfloat16* eh_proj,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* gate1,
    const __nv_bfloat16* gate2,
    int batch_size,
    int num_slots,
    int hidden_size,
    cudaStream_t stream) {
    if (batch_size == 1) {
        const int blocks = (hidden_size + 7) / 8;
        launch_dfly2_pdl_kernel(
            dfly2_fuse012_proj_add_batched_v8_kernel<1>,
            dim3(static_cast<unsigned int>(blocks)), dim3(128), 0u, stream,
            slots_x, concat_in, eh_proj, gate, gate1, gate2,
            1, num_slots, hidden_size);
    } else if (batch_size == 2) {
        const int blocks = (hidden_size + 7) / 8;
        launch_dfly2_pdl_kernel(
            dfly2_fuse012_proj_add_batched_v8_kernel<2>,
            dim3(static_cast<unsigned int>(blocks)), dim3(128), 0u, stream,
            slots_x, concat_in, eh_proj, gate, gate1, gate2,
            2, num_slots, hidden_size);
    } else {
        const int blocks = (hidden_size + 15) / 16;
        launch_dfly2_pdl_kernel(
            dfly2_fuse012_proj_add_tc_kernel,
            dim3(static_cast<unsigned int>(blocks)), dim3(128), 0u, stream,
            slots_x, concat_in, eh_proj, gate, gate1, gate2,
            batch_size, num_slots, hidden_size);
    }
}

template <int kMaxB>
void dispatch_lc_gate_up_embed_batched(
    const __nv_bfloat16* lc_embed_norm,
    const int32_t* dev_early_stop,
    const int32_t* gate_packed,
    const __nv_bfloat16* gate_scale,
    const int32_t* up_packed,
    const __nv_bfloat16* up_scale,
    const float* gate_h_all,
    const float* up_h_all,
    __nv_bfloat16* lc_mid_out,
    int batch_size,
    int num_slots,
    int slot_idx,
    int lc_inter,
    int hidden_size,
    cudaStream_t stream) {
    const int blocks = (lc_inter + 3) / 4;
    launch_dfly2_pdl_kernel(
        dfly2_lc_int4_gate_up_embed_swiglu_batched_kernel<kMaxB>,
        dim3(static_cast<unsigned int>(blocks)), dim3(128), 0u, stream,
        lc_embed_norm, dev_early_stop, gate_packed, gate_scale, up_packed, up_scale,
        gate_h_all, up_h_all, lc_mid_out,
        batch_size, num_slots, slot_idx, lc_inter, hidden_size);
}

template <int kMaxB, int kRowsPerCta>
void dispatch_lc_down_proj_fast(
    const __nv_bfloat16* lc_mid,
    const int32_t* down_packed,
    const __nv_bfloat16* down_scale,
    const __nv_bfloat16* slot_scale,
    const int32_t* dev_early_stop,
    __nv_bfloat16* r_out,
    int batch_size,
    int slot_idx,
    int lc_rank,
    int lc_inter,
    cudaStream_t stream) {
    const int blocks = (lc_rank + kRowsPerCta - 1) / kRowsPerCta;
    launch_dfly2_pdl_kernel(
        dfly2_lc_int4_down_proj_fast_kernel<kMaxB, kRowsPerCta>,
        dim3(static_cast<unsigned int>(blocks)),
        dim3(static_cast<unsigned int>(kRowsPerCta * 32)),
        0u, stream,
        lc_mid, down_packed, down_scale, slot_scale, dev_early_stop, r_out,
        batch_size, slot_idx, lc_rank, lc_inter);
}

template <int kMaxB>
void dispatch_lc_out_proj_argmax_batched(
    const __nv_bfloat16* l_base,
    const __nv_bfloat16* r_batch,
    const int32_t* out_packed,
    const __nv_bfloat16* out_scale,
    int32_t* dev_early_stop,
    const Dfly2BatchedMetaSlab* batched_meta,
    const Dfly2DraftMetaSlab* single_meta,
    float* partial_vals,
    int32_t* partial_ids,
    int32_t* dev_draft_tokens,
    int32_t* dev_draft_counts,
    int batch_size,
    int num_slots,
    int slot_idx,
    int vocab_size,
    cudaStream_t stream) {
    const int blocks = std::min(kDfly2Sm120ArgmaxBlocks, std::max(1, (vocab_size + 63) / 64));
    launch_dfly2_pdl_kernel(
        dfly2_lc_int4_out_proj_argmax_stage1_fast128_kernel<kMaxB>,
        dim3(static_cast<unsigned int>(blocks)), dim3(256), 0u, stream,
        l_base, r_batch, out_packed, out_scale,
        static_cast<const int32_t*>(dev_early_stop),
        partial_vals, partial_ids, batch_size, num_slots, slot_idx, vocab_size);
    launch_dfly2_pdl_kernel(
        dfly2_lc_int4_out_proj_argmax_stage2_batched_kernel,
        dim3(1), dim3(static_cast<unsigned int>(batch_size * 32)), 0u, stream,
        partial_vals, partial_ids, dev_early_stop,
        batched_meta, single_meta,
        dev_draft_tokens, dev_draft_counts,
        batch_size, num_slots, blocks, slot_idx, vocab_size);
}

template <int kMaxB>
void dispatch_lc_out_proj_logits_batched(
    const __nv_bfloat16* l_base,
    const __nv_bfloat16* r_batch,
    const int32_t* out_packed,
    const __nv_bfloat16* out_scale,
    const int32_t* dev_early_stop,
    __nv_bfloat16* out_logits_bf16,
    int batch_size,
    int num_slots,
    int slot_idx,
    int vocab_size,
    cudaStream_t stream) {
    const int blocks = std::min(kDfly2Sm120ArgmaxBlocks * 2, std::max(1, (vocab_size + 63) / 64));
    launch_dfly2_pdl_kernel(
        dfly2_lc_int4_out_proj_logits_fast128_kernel<kMaxB>,
        dim3(static_cast<unsigned int>(blocks)), dim3(256), 0u, stream,
        l_base, r_batch, out_packed, out_scale, dev_early_stop,
        out_logits_bf16, batch_size, num_slots, slot_idx, vocab_size);
}

// Unified core 5-layer DFly2.1 draft pipeline serving B=1 host, B=1 device/graph, and B=1..8 batched.
struct Dfly2CorePtrs {
    __nv_bfloat16* x_slots = nullptr;
    __nv_bfloat16* h_norm = nullptr;
    __nv_bfloat16* fusion_concat = nullptr;
    __nv_bfloat16* q_a = nullptr;
    __nv_bfloat16* q_full = nullptr;
    __nv_bfloat16* gate_full = nullptr;
    __nv_bfloat16* kv_a_raw = nullptr;
    __nv_bfloat16* extra_kv = nullptr;
    __nv_bfloat16* q_absorbed = nullptr;
    float* o_latent = nullptr;
    __nv_bfloat16* attn_out = nullptr;
    __nv_bfloat16* proj_out = nullptr;
    __nv_bfloat16* mlp_gate = nullptr;
    __nv_bfloat16* mlp_up = nullptr;
    __nv_bfloat16* mlp_act = nullptr;
    __nv_bfloat16* h_final = nullptr;
    __nv_bfloat16* l_base = nullptr;
    __nv_bfloat16* lc_h_norm_all = nullptr;
    float* lc_gate_h = nullptr;
    float* lc_up_h = nullptr;
    float* lc_conf_h = nullptr;
    __nv_bfloat16* lc_embed_norm = nullptr;
    __nv_bfloat16* lc_mid = nullptr;
    __nv_bfloat16* lc_r = nullptr;
    __nv_bfloat16* lc_logits = nullptr;
    float* argmax_vals = nullptr;
    int32_t* argmax_ids = nullptr;
    int32_t* dev_early_stop = nullptr;
    int32_t* default_pos_t = nullptr;
    float* mla_split_o = nullptr;
    float* mla_split_m = nullptr;
    float* mla_split_l = nullptr;
    void* gemm_ws = nullptr;
    size_t gemm_ws_bytes = 0;
    void* fp8_ws = nullptr;
    size_t fp8_ws_bytes = 0;
    Dfly2StochScratchPtrs stoch{};
};

void launch_dfly2_draft_core_impl(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,
    const Dfly2SharedLayerKvBatchedDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    const int32_t* dev_anchor_token_ids,
    int32_t host_anchor_token_id,
    const int32_t* dev_hist_lens,
    const int (&host_hist_lens)[Hy41Config::kDflyNumLayers],
    const __nv_bfloat16* h_prev_batch,
    size_t h_prev_row_stride,
    const int32_t* dev_pos_t,
    const int32_t* dev_pos_h,
    const int32_t* dev_pos_w,
    const Dfly2BatchedMetaSlab* dev_batched_meta,
    const Dfly2DraftMetaSlab* dev_single_meta,
    const double* dev_uniforms_single,
    std::span<const double> host_uniforms_single,
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& raw_sampling_cfg,
    int batch_size,
    const Dfly2CorePtrs& p,
    int32_t* out_dev_draft_tokens,
    float* out_dev_confidences,
    int32_t* out_dev_draft_counts,
    cudaStream_t stream) {
    constexpr int H = static_cast<int>(Hy41Config::kHiddenSize);                        // 3072
    constexpr int I = static_cast<int>(Hy41Config::kDflyIntermediateSize);              // 9216
    constexpr int nH = static_cast<int>(Hy41Config::kSparseNumHeads);                   // 32
    constexpr int qL = static_cast<int>(Hy41Config::kQLoraRank);                        // 1024
    constexpr int qkN = static_cast<int>(Hy41Config::kQkNopeHeadDim);                   // 192
    constexpr int qkR = static_cast<int>(Hy41Config::kQkRopeHeadDim);                   // 64
    constexpr int qkD = static_cast<int>(Hy41Config::kQkHeadDim);                       // 256
    constexpr int vD = static_cast<int>(Hy41Config::kVHeadDim);                         // 256
    constexpr int kvC = static_cast<int>(Hy41Config::kKvCompressedDim);                 // 576
    constexpr int V = static_cast<int>(Hy41Config::kVocabSize);                         // 120832
    constexpr int lcI = static_cast<int>(Hy41Config::kDflyLogitCorrectionIntermediate); // 3072
    constexpr int lcR = static_cast<int>(Hy41Config::kDflyLogitCorrectionRank);         // 128
    constexpr float eps = Hy41Config::kRmsNormEps;
    constexpr float inv_H = 1.0f / static_cast<float>(H);
    constexpr float theta = Hy41Config::kRopeThetaSparse;

    const int num_slots = static_cast<int>(
        std::clamp<size_t>(runtime_cfg.num_draft_slots, 1u, Hy41Config::kDflyNumDraftSlots));
    const int min_drafts = static_cast<int>(
        std::min<size_t>(runtime_cfg.min_draft_tokens, static_cast<size_t>(num_slots)));
    const int total_m = batch_size * num_slots;

    const SamplingConfig scfg = normalize_sampling_config(raw_sampling_cfg);
    const bool is_scalar_greedy = (scfg.temperature == 0.0f &&
                                   scfg.repetition_penalty == 1.0f &&
                                   scfg.frequency_penalty == 0.0f &&
                                   scfg.presence_penalty == 0.0f);
    const bool pure_greedy =
        runtime_cfg.force_greedy_fast_path ||
        ((dev_batched_meta == nullptr) && is_scalar_greedy);

    Q4_CHECK(cudaMemsetAsync(p.dev_early_stop, 0, static_cast<size_t>(batch_size) * sizeof(int32_t), stream));
    Q4_CHECK(cudaMemsetAsync(out_dev_draft_counts, 0, static_cast<size_t>(batch_size) * sizeof(int32_t), stream));

    // Resolve position pointers (fallback to hist_lens + rope_deltas + slot if caller omitted dev_pos_t).
    const int32_t* pos_t = dev_pos_t;
    if (pos_t == nullptr) {
        if (dev_batched_meta != nullptr) {
            pos_t = dev_batched_meta->pos_t;
        } else if (dev_single_meta != nullptr) {
            pos_t = dev_single_meta->pos_t;
        } else if (dev_hist_lens != nullptr) {
            dfly2_fill_default_pos_kernel<<<(total_m + 63) / 64, 64, 0, stream>>>(
                dev_hist_lens, nullptr, p.default_pos_t, batch_size, num_slots);
            Q4_CHECK_CUDA_LAUNCH();
            pos_t = p.default_pos_t;
        } else {
            throw std::invalid_argument("launch_dfly2_draft_core_impl: dev_pos_t or dev_hist_lens required");
        }
    }
    const int32_t* pos_h = (dev_pos_h != nullptr)
                               ? dev_pos_h
                               : ((dev_batched_meta != nullptr && dev_pos_t == nullptr)
                                      ? dev_batched_meta->pos_h
                                      : ((dev_single_meta != nullptr && dev_pos_t == nullptr)
                                             ? dev_single_meta->pos_h
                                             : nullptr));
    const int32_t* pos_w = (dev_pos_w != nullptr)
                               ? dev_pos_w
                               : ((dev_batched_meta != nullptr && dev_pos_t == nullptr)
                                      ? dev_batched_meta->pos_w
                                      : ((dev_single_meta != nullptr && dev_pos_t == nullptr)
                                             ? dev_single_meta->pos_w
                                             : nullptr));

    // Step 1: Fused Embed [anchor, MASK x (S-1)] + fuse012 norm/concat, then v8/TC eh_proj + gated add.
    const dim3 embed_grid(static_cast<unsigned int>(num_slots + 1),
                          static_cast<unsigned int>(batch_size));
    launch_dfly2_pdl_kernel(
        dfly2_embed_and_fuse012_norm_batched_kernel, embed_grid, dim3(256), 0u, stream,
        embed_tokens, h_prev_batch, h_prev_row_stride,
        weights.mtp_fusion.enorm, weights.mtp_fusion.hnorm,
        dev_anchor_token_ids, host_anchor_token_id, Hy41Config::kDflyMaskTokenId,
        p.x_slots, p.fusion_concat,
        batch_size, num_slots, H, V, inv_H, eps);

    dispatch_fuse012_proj_add_batched(
        p.x_slots, p.fusion_concat, weights.mtp_fusion.eh_proj,
        weights.mtp_fusion.gate, weights.mtp_fusion.gate1, weights.mtp_fusion.gate2,
        batch_size, num_slots, H, stream);

    // Layer 0 pre-attention RMSNorm (layers 1..4 & final_norm are fused into previous layer's residual add!).
    launch_hy41_rmsnorm(p.x_slots, weights.layers[0].input_layernorm, p.h_norm, total_m, H, eps, stream);

    const int head_groups = (nH + 15) / 16; // 2 for nH=32
    const Dfly2FastDivMod hg_dm = Dfly2FastDivMod::make(head_groups);
    const int base_mla_ctas = batch_size * num_slots * head_groups;

    // Step 2: 5 standard single-stream residual Transformer layers (KV-Share + Index-Share + fused norms).
    for (size_t l = 0u; l < Hy41Config::kDflyNumLayers; ++l) {
        const Hy41Dfly2LayerWeights& lw = weights.layers[l];
        const Dfly2SharedLayerKvBatchedDeviceView& skv = shared_kv[l];

        // 2b. Gated MLA projections (uses fp8_ws when total_m > 16).
        launch_hy41_fp8_linear(
            blas, p.h_norm, lw.linear_gate.weight, lw.linear_gate.scale,
            p.gate_full, total_m, nH * vD, H, p.fp8_ws, p.fp8_ws_bytes, stream);

        q4::engine::gemm_bf16(
            blas, p.h_norm, lw.q_a_proj, p.q_a, total_m, qL, H,
            p.gemm_ws, p.gemm_ws_bytes, stream);
        launch_hy41_rmsnorm(p.q_a, lw.q_a_layernorm, p.q_a, total_m, qL, eps, stream);
        launch_hy41_fp8_linear(
            blas, p.q_a, lw.q_b_proj.weight, lw.q_b_proj.scale,
            p.q_full, total_m, nH * qkD, qL, p.fp8_ws, p.fp8_ws_bytes, stream);

        launch_hy41_mrope(
            p.q_full, p.q_full, pos_t, pos_h, pos_w,
            total_m, nH, qkD, qkN, qkR, theta, stream);

        q4::engine::gemm_bf16(
            blas, p.h_norm, lw.kv_a_proj_with_mqa, p.kv_a_raw, total_m, kvC, H,
            p.gemm_ws, p.gemm_ws_bytes, stream);
        launch_hy41_kv_prep_and_append(
            p.kv_a_raw, lw.kv_a_layernorm, pos_t, pos_h, pos_w,
            p.extra_kv, nullptr, 0, total_m, eps, theta, stream);

        // 2c. SM120 Tensor Core Absorbed MLA (KV-Share + Index-Share + dev_hist_lens).
        if (total_m > 16 && blas != nullptr) {
            launch_hy41_mla_absorb_q_gemm(blas, p.q_full, lw.kv_b_proj, p.q_absorbed, total_m, nH, stream);
        } else {
            launch_hy41_mla_absorb_q(p.q_full, lw.kv_b_proj, p.q_absorbed, total_m, nH, stream);
        }

        const bool layer_sparse = (skv.sparse_indices != nullptr && skv.num_sparse_indices > 0);
        const int max_hist_est =
            layer_sparse
                ? skv.num_sparse_indices
                : ((skv.max_kv_len_bound > 0)
                       ? skv.max_kv_len_bound
                       : ((host_hist_lens[l] > 0) ? host_hist_lens[l] : 2048));
        const int max_vis_tiles = (max_hist_est + num_slots + 15) / 16;
        int mla_split_k = 1;
        if (max_vis_tiles > 4 && base_mla_ctas < 96) {
            mla_split_k = std::min({
                kDfly2MlaMaxSplitK,
                std::max(1, max_vis_tiles / 2),
                std::max(1, kSm120DefaultSms / base_mla_ctas)
            });
        }
        const Dfly2FastDivMod page_dm =
            Dfly2FastDivMod::make(skv.page_size > 0 ? skv.page_size : 1);
        const Dfly2FastDivMod split_dm = Dfly2FastDivMod::make(mla_split_k);
        const dim3 mla_grid(static_cast<unsigned int>(num_slots * head_groups),
                            static_cast<unsigned int>(mla_split_k),
                            static_cast<unsigned int>(batch_size));

        if (mla_split_k > 1) {
            if (skv.dtype == Hy41KvDtype::Fp8) {
                launch_dfly2_pdl_kernel(
                    dfly2_mla_tc16_stage1_kernel<true, true>, mla_grid, dim3(128), 0u, stream,
                    p.q_absorbed, p.q_full,
                    skv.kv_bf16, skv.latent_fp8, skv.latent_scales, skv.k_rope_bf16,
                    skv.page_tables, skv.max_pages_per_seq, page_dm, skv.page_size,
                    dev_hist_lens, host_hist_lens[l],
                    skv.sparse_indices, skv.sparse_indices_stride, skv.num_sparse_indices,
                    p.extra_kv, lw.learnable_sink_param, p.o_latent,
                    p.mla_split_o, p.mla_split_m, p.mla_split_l,
                    batch_size, num_slots, nH, hg_dm, split_dm, mla_split_k, kMlaSoftmaxScale);
            } else {
                launch_dfly2_pdl_kernel(
                    dfly2_mla_tc16_stage1_kernel<false, true>, mla_grid, dim3(128), 0u, stream,
                    p.q_absorbed, p.q_full,
                    skv.kv_bf16, skv.latent_fp8, skv.latent_scales, skv.k_rope_bf16,
                    skv.page_tables, skv.max_pages_per_seq, page_dm, skv.page_size,
                    dev_hist_lens, host_hist_lens[l],
                    skv.sparse_indices, skv.sparse_indices_stride, skv.num_sparse_indices,
                    p.extra_kv, lw.learnable_sink_param, p.o_latent,
                    p.mla_split_o, p.mla_split_m, p.mla_split_l,
                    batch_size, num_slots, nH, hg_dm, split_dm, mla_split_k, kMlaSoftmaxScale);
            }
            const dim3 merge_grid(static_cast<unsigned int>(nH),
                                  static_cast<unsigned int>(num_slots),
                                  static_cast<unsigned int>(batch_size));
            launch_dfly2_pdl_kernel(
                dfly2_mla_splitk_merge_kernel, merge_grid, dim3(128), 0u, stream,
                p.mla_split_o, p.mla_split_m, p.mla_split_l,
                lw.learnable_sink_param, p.o_latent,
                batch_size, num_slots, nH, mla_split_k);
        } else {
            // For split_k == 1 write o_latent and the learnable sink directly.
            if (skv.dtype == Hy41KvDtype::Fp8) {
                launch_dfly2_pdl_kernel(
                    dfly2_mla_tc16_stage1_kernel<true, false>, mla_grid, dim3(128), 0u, stream,
                    p.q_absorbed, p.q_full,
                    skv.kv_bf16, skv.latent_fp8, skv.latent_scales, skv.k_rope_bf16,
                    skv.page_tables, skv.max_pages_per_seq, page_dm, skv.page_size,
                    dev_hist_lens, host_hist_lens[l],
                    skv.sparse_indices, skv.sparse_indices_stride, skv.num_sparse_indices,
                    p.extra_kv, lw.learnable_sink_param, p.o_latent,
                    p.mla_split_o, p.mla_split_m, p.mla_split_l,
                    batch_size, num_slots, nH, hg_dm, split_dm, 1, kMlaSoftmaxScale);
            } else {
                launch_dfly2_pdl_kernel(
                    dfly2_mla_tc16_stage1_kernel<false, false>, mla_grid, dim3(128), 0u, stream,
                    p.q_absorbed, p.q_full,
                    skv.kv_bf16, skv.latent_fp8, skv.latent_scales, skv.k_rope_bf16,
                    skv.page_tables, skv.max_pages_per_seq, page_dm, skv.page_size,
                    dev_hist_lens, host_hist_lens[l],
                    skv.sparse_indices, skv.sparse_indices_stride, skv.num_sparse_indices,
                    p.extra_kv, lw.learnable_sink_param, p.o_latent,
                    p.mla_split_o, p.mla_split_m, p.mla_split_l,
                    batch_size, num_slots, nH, hg_dm, split_dm, 1, kMlaSoftmaxScale);
            }
        }

        if (total_m > 16 && blas != nullptr) {
            const size_t ol_bf16_bytes =
                static_cast<size_t>(total_m) * static_cast<size_t>(nH) *
                Hy41Config::kKvLoraRank * sizeof(__nv_bfloat16);
            // Reuse dead p.q_absorbed buffer as zero-VRAM BF16 scratch for unabsorb_v_gated_gemm.
            launch_hy41_mla_unabsorb_v_gated_gemm(
                blas, p.o_latent, lw.kv_b_proj, p.gate_full, p.attn_out,
                p.q_absorbed, ol_bf16_bytes, total_m, nH, stream);
        } else {
            launch_hy41_mla_unabsorb_v_gated(
                p.o_latent, lw.kv_b_proj, p.gate_full, p.attn_out, total_m, nH, stream);
        }

        // 2d. o_proj -> FUSED (post_proj_norm + residual_add + post_attention_layernorm)!
        launch_hy41_fp8_linear(
            blas, p.attn_out, lw.o_proj.weight, lw.o_proj.scale,
            p.proj_out, total_m, H, nH * vD, p.fp8_ws, p.fp8_ws_bytes, stream);

        launch_dfly2_pdl_kernel(
            dfly2_post_norm_res_add_norm_3072_kernel,
            dim3(static_cast<unsigned int>(total_m)), dim3(192), 0u, stream,
            p.x_slots, p.proj_out, lw.post_proj_norm, lw.post_attention_layernorm, p.h_norm, eps);

        // 2e. Fused FP8 Dense SwiGLU MLP (9216, no swiglu_limit) -> FUSED (residual_add + next norm)!
        launch_hy41_fp8_gate_up_swiglu(
            p.h_norm,
            lw.mlp_gate_proj.weight, lw.mlp_gate_proj.scale,
            lw.mlp_up_proj.weight, lw.mlp_up_proj.scale,
            p.mlp_act, total_m, I, H, stream);
        launch_hy41_fp8_linear(
            blas, p.mlp_act, lw.mlp_down_proj.weight, lw.mlp_down_proj.scale,
            p.proj_out, total_m, H, I, p.fp8_ws, p.fp8_ws_bytes, stream);

        const __nv_bfloat16* next_norm_w =
            (l + 1u < Hy41Config::kDflyNumLayers)
                ? weights.layers[l + 1u].input_layernorm
                : weights.final_norm;
        __nv_bfloat16* next_norm_out =
            (l + 1u < Hy41Config::kDflyNumLayers) ? p.h_norm : p.h_final;

        launch_dfly2_pdl_kernel(
            dfly2_res_add_norm_3072_kernel,
            dim3(static_cast<unsigned int>(total_m)), dim3(192), 0u, stream,
            p.x_slots, p.proj_out, next_norm_w, next_norm_out, eps);
    }

    // Step 3: Private FP8 128x128 lm_head -> L_base [B * num_slots, 120832]
    // (final_norm was already fused at the end of layer 4!).
    launch_hy41_fp8_linear(
        blas, p.h_final, weights.lm_head.weight, weights.lm_head.scale,
        p.l_base, total_m, V, H, p.fp8_ws, p.fp8_ws_bytes, stream);

    // Step 4: Algebraic H_k Precompute + Autoregressive INT4 Logit Correction & Confidence Head.
    const __nv_bfloat16* conf_w =
        runtime_cfg.enable_confidence_head ? weights.confidence_head.proj_weight : nullptr;
    const __nv_bfloat16* conf_b =
        runtime_cfg.enable_confidence_head ? weights.confidence_head.proj_bias : nullptr;
    const float conf_thresh =
        runtime_cfg.enable_confidence_head ? runtime_cfg.confidence_threshold : 0.0f;
    const bool has_meta_slab = (dev_batched_meta != nullptr) || (dev_single_meta != nullptr);

    if (runtime_cfg.enable_logit_correction) {
        // 4a. Precompute RMSNorm(H_k, hidden_norm) AND H_k part of confidence_head ONCE for all M rows.
        launch_dfly2_pdl_kernel(
            dfly2_lc_precompute_h_norm_and_conf_kernel,
            dim3(static_cast<unsigned int>(total_m)), dim3(256), 0u, stream,
            p.h_final, weights.logit_correction.hidden_norm,
            conf_w, conf_b, p.lc_h_norm_all, (conf_w != nullptr) ? p.lc_conf_h : nullptr,
            total_m, H, inv_H, eps);

        // 4b. Precompute H_k halves of INT4 gate_proj & up_proj ONCE (saves 56.6 MB DRAM/draft!).
        if (total_m <= 7) {
            const dim3 pre_grid(static_cast<unsigned int>((lcI + 3) / 4), 1u);
            launch_dfly2_pdl_kernel(
                dfly2_lc_precompute_gate_up_h_kernel<7>, pre_grid, dim3(128), 0u, stream,
                p.lc_h_norm_all,
                weights.logit_correction.gate_proj.packed,
                weights.logit_correction.gate_proj.scale,
                weights.logit_correction.up_proj.packed,
                weights.logit_correction.up_proj.scale,
                p.lc_gate_h, p.lc_up_h, total_m, lcI, H);
        } else {
            const dim3 pre_grid(static_cast<unsigned int>((lcI + 3) / 4),
                                static_cast<unsigned int>((total_m + 7) / 8));
            launch_dfly2_pdl_kernel(
                dfly2_lc_precompute_gate_up_h_kernel<8>, pre_grid, dim3(128), 0u, stream,
                p.lc_h_norm_all,
                weights.logit_correction.gate_proj.packed,
                weights.logit_correction.gate_proj.scale,
                weights.logit_correction.up_proj.packed,
                weights.logit_correction.up_proj.scale,
                p.lc_gate_h, p.lc_up_h, total_m, lcI, H);
        }

        // Fixed radix topology whenever a device metadata slab drives stochastic params (Graph-safe!).
        const bool need_topk_radix = has_meta_slab || (scfg.top_k > 0 && scfg.top_k < V);
        const bool need_topp_radix = has_meta_slab || (scfg.top_p < 1.0f);

        for (int k = 0; k < num_slots; ++k) {
            // 4c. Embed-half gate/up + precomputed H_k + SwiGLU.
            if (batch_size == 1) {
                const size_t emb_smem = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
                launch_dfly2_pdl_kernel(
                    dfly2_lc_int4_gate_up_embed_swiglu_b1_fused_kernel,
                    dim3(static_cast<unsigned int>((lcI + 3) / 4)), dim3(128), emb_smem, stream,
                    embed_tokens, weights.logit_correction.embed_norm,
                    dev_anchor_token_ids, host_anchor_token_id,
                    out_dev_draft_tokens, p.dev_early_stop,
                    weights.logit_correction.gate_proj.packed,
                    weights.logit_correction.gate_proj.scale,
                    weights.logit_correction.up_proj.packed,
                    weights.logit_correction.up_proj.scale,
                    p.lc_gate_h + static_cast<size_t>(k) * lcI,
                    p.lc_up_h + static_cast<size_t>(k) * lcI,
                    p.lc_mid, k, lcI, H, V, inv_H, eps);
            } else {
                launch_dfly2_pdl_kernel(
                    dfly2_lc_prep_embed_batched_kernel,
                    dim3(static_cast<unsigned int>(batch_size)), dim3(256), 0u, stream,
                    embed_tokens, weights.logit_correction.embed_norm,
                    dev_anchor_token_ids, out_dev_draft_tokens, p.dev_early_stop,
                    p.lc_embed_norm, batch_size, num_slots, k, H, V, inv_H, eps);

                if (batch_size <= 2) {
                    dispatch_lc_gate_up_embed_batched<2>(
                        p.lc_embed_norm, p.dev_early_stop,
                        weights.logit_correction.gate_proj.packed,
                        weights.logit_correction.gate_proj.scale,
                        weights.logit_correction.up_proj.packed,
                        weights.logit_correction.up_proj.scale,
                        p.lc_gate_h, p.lc_up_h, p.lc_mid,
                        batch_size, num_slots, k, lcI, H, stream);
                } else if (batch_size <= 4) {
                    dispatch_lc_gate_up_embed_batched<4>(
                        p.lc_embed_norm, p.dev_early_stop,
                        weights.logit_correction.gate_proj.packed,
                        weights.logit_correction.gate_proj.scale,
                        weights.logit_correction.up_proj.packed,
                        weights.logit_correction.up_proj.scale,
                        p.lc_gate_h, p.lc_up_h, p.lc_mid,
                        batch_size, num_slots, k, lcI, H, stream);
                } else {
                    dispatch_lc_gate_up_embed_batched<8>(
                        p.lc_embed_norm, p.dev_early_stop,
                        weights.logit_correction.gate_proj.packed,
                        weights.logit_correction.gate_proj.scale,
                        weights.logit_correction.up_proj.packed,
                        weights.logit_correction.up_proj.scale,
                        p.lc_gate_h, p.lc_up_h, p.lc_mid,
                        batch_size, num_slots, k, lcI, H, stream);
                }
            }

            // 4d. Parallel N-tiled INT4 down_proj (64 CTAs at B=1, 32 CTAs at B=2..8) + PDL conf_finish!
            if (batch_size == 1) {
                dispatch_lc_down_proj_fast<1, 2>(
                    p.lc_mid,
                    weights.logit_correction.down_proj.packed,
                    weights.logit_correction.down_proj.scale,
                    weights.logit_correction.slot_scale,
                    p.dev_early_stop, p.lc_r, 1, k, lcR, lcI, stream);
            } else if (batch_size <= 2) {
                dispatch_lc_down_proj_fast<2, 4>(
                    p.lc_mid,
                    weights.logit_correction.down_proj.packed,
                    weights.logit_correction.down_proj.scale,
                    weights.logit_correction.slot_scale,
                    p.dev_early_stop, p.lc_r, batch_size, k, lcR, lcI, stream);
            } else if (batch_size <= 4) {
                dispatch_lc_down_proj_fast<4, 4>(
                    p.lc_mid,
                    weights.logit_correction.down_proj.packed,
                    weights.logit_correction.down_proj.scale,
                    weights.logit_correction.slot_scale,
                    p.dev_early_stop, p.lc_r, batch_size, k, lcR, lcI, stream);
            } else {
                dispatch_lc_down_proj_fast<8, 4>(
                    p.lc_mid,
                    weights.logit_correction.down_proj.packed,
                    weights.logit_correction.down_proj.scale,
                    weights.logit_correction.slot_scale,
                    p.dev_early_stop, p.lc_r, batch_size, k, lcR, lcI, stream);
            }

            launch_dfly2_pdl_kernel(
                dfly2_lc_conf_finish_kernel,
                dim3(static_cast<unsigned int>(batch_size)), dim3(32), 0u, stream,
                p.lc_r, conf_w, (conf_w != nullptr) ? p.lc_conf_h : nullptr,
                out_dev_confidences, p.dev_early_stop,
                batch_size, num_slots, k, H, lcR, conf_thresh, min_drafts);

            // 4e. Coalesced quarter-warp INT4 out_proj + L_base + argmax (or early-stop-safe stochastic draw).
            if (pure_greedy) {
                if (batch_size == 1) {
                    dispatch_lc_out_proj_argmax_batched<1>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, dev_batched_meta, dev_single_meta,
                        p.argmax_vals, p.argmax_ids,
                        out_dev_draft_tokens, out_dev_draft_counts,
                        1, num_slots, k, V, stream);
                } else if (batch_size <= 2) {
                    dispatch_lc_out_proj_argmax_batched<2>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, dev_batched_meta, dev_single_meta,
                        p.argmax_vals, p.argmax_ids,
                        out_dev_draft_tokens, out_dev_draft_counts,
                        batch_size, num_slots, k, V, stream);
                } else if (batch_size <= 4) {
                    dispatch_lc_out_proj_argmax_batched<4>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, dev_batched_meta, dev_single_meta,
                        p.argmax_vals, p.argmax_ids,
                        out_dev_draft_tokens, out_dev_draft_counts,
                        batch_size, num_slots, k, V, stream);
                } else {
                    dispatch_lc_out_proj_argmax_batched<8>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, dev_batched_meta, dev_single_meta,
                        p.argmax_vals, p.argmax_ids,
                        out_dev_draft_tokens, out_dev_draft_counts,
                        batch_size, num_slots, k, V, stream);
                }
            } else {
                if (batch_size == 1) {
                    dispatch_lc_out_proj_logits_batched<1>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, p.lc_logits, 1, num_slots, k, V, stream);
                } else if (batch_size <= 2) {
                    dispatch_lc_out_proj_logits_batched<2>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, p.lc_logits, batch_size, num_slots, k, V, stream);
                } else if (batch_size <= 4) {
                    dispatch_lc_out_proj_logits_batched<4>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, p.lc_logits, batch_size, num_slots, k, V, stream);
                } else {
                    dispatch_lc_out_proj_logits_batched<8>(
                        p.l_base, p.lc_r,
                        weights.logit_correction.out_proj.packed,
                        weights.logit_correction.out_proj.scale,
                        p.dev_early_stop, p.lc_logits, batch_size, num_slots, k, V, stream);
                }

                // Early-stop-aware GPU stochastic draw (zero wasted compute on stopped lanes!).
                launch_dfly2_stoch_prepare_rows_impl(
                    p.lc_logits, nullptr, dev_batched_meta, dev_single_meta, p.dev_early_stop,
                    scfg, need_topk_radix, need_topp_radix,
                    batch_size, 1, num_slots, V, p.stoch, stream);

                const double host_u =
                    (!host_uniforms_single.empty() && static_cast<size_t>(k) < host_uniforms_single.size())
                        ? host_uniforms_single[static_cast<size_t>(k)]
                        : 0.0;
                const bool any_radix = need_topk_radix || need_topp_radix;
                dfly2_stoch_draft_decide_kernel<<<batch_size, 32, 0, stream>>>(
                    p.stoch.block_sum, any_radix ? p.stoch.block_eq_cnt : nullptr,
                    p.stoch.row_state, p.dev_early_stop,
                    dev_batched_meta, dev_single_meta, dev_uniforms_single, host_u,
                    scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                    batch_size, num_slots, k, kDfly2VerifyStochBlocksPerRow,
                    p.stoch.draw_plan, out_dev_draft_tokens, out_dev_draft_counts);
                Q4_CHECK_CUDA_LAUNCH();

                dfly2_stoch_draft_draw_kernel<<<batch_size, 256, 0, stream>>>(
                    p.lc_logits, p.stoch.row_state, p.stoch.draw_plan,
                    dev_batched_meta, dev_single_meta,
                    scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                    num_slots, k, V, kDfly2VerifyStochBlocksPerRow,
                    out_dev_draft_tokens, out_dev_draft_counts);
                Q4_CHECK_CUDA_LAUNCH();

                if (has_meta_slab) {
                    dfly2_publish_mapped_draft_slot_kernel<<<1, 32, 0, stream>>>(
                        out_dev_draft_tokens, out_dev_draft_counts, p.dev_early_stop,
                        dev_batched_meta, dev_single_meta, batch_size, num_slots, k);
                    Q4_CHECK_CUDA_LAUNCH();
                }
            }
        }
    } else {
        // Logit correction disabled: optional confidence head with r_k = 0 + direct l_base argmax/sample.
        if (conf_w != nullptr) {
            Q4_CHECK(cudaMemsetAsync(
                p.lc_r, 0, static_cast<size_t>(batch_size) * lcR * sizeof(__nv_bfloat16), stream));
        }
        const bool need_topk_radix = has_meta_slab || (scfg.top_k > 0 && scfg.top_k < V);
        const bool need_topp_radix = has_meta_slab || (scfg.top_p < 1.0f);
        for (int k = 0; k < num_slots; ++k) {
            if (conf_w != nullptr && conf_b != nullptr) {
                for (int b = 0; b < batch_size; ++b) {
                    launch_dfly2_confidence_head(
                        p.h_final + (static_cast<size_t>(b) * num_slots + k) * H,
                        p.lc_r + static_cast<size_t>(b) * lcR,
                        conf_w, conf_b, H, lcR, k, conf_thresh, min_drafts,
                        out_dev_confidences + static_cast<size_t>(b) * num_slots,
                        p.dev_early_stop + b, stream);
                }
            }
            if (pure_greedy) {
                const int blocks = std::min(kSamplerBlocksPerRow, std::max(1, (V + 255) / 256));
                for (int b = 0; b < batch_size; ++b) {
                    const __nv_bfloat16* lb_k =
                        p.l_base + (static_cast<size_t>(b) * num_slots + k) * V;
                    launch_greedy_argmax_bf16(
                        lb_k, out_dev_draft_tokens + static_cast<size_t>(b) * num_slots + k,
                        p.argmax_vals, p.argmax_ids, 1, V, blocks, stream);
                }
                dfly2_update_draft_count_if_active_kernel<<<1, batch_size, 0, stream>>>(
                    p.dev_early_stop, out_dev_draft_counts, batch_size, k + 1);
                Q4_CHECK_CUDA_LAUNCH();
            } else {
                // Copy slot k row for each batch into contiguous lc_logits [B, V] then draw.
                for (int b = 0; b < batch_size; ++b) {
                    Q4_CHECK(cudaMemcpyAsync(
                        p.lc_logits + static_cast<size_t>(b) * V,
                        p.l_base + (static_cast<size_t>(b) * num_slots + k) * V,
                        static_cast<size_t>(V) * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream));
                }
                launch_dfly2_stoch_prepare_rows_impl(
                    p.lc_logits, nullptr, dev_batched_meta, dev_single_meta, p.dev_early_stop,
                    scfg, need_topk_radix, need_topp_radix,
                    batch_size, 1, num_slots, V, p.stoch, stream);
                const double host_u =
                    (!host_uniforms_single.empty() && static_cast<size_t>(k) < host_uniforms_single.size())
                        ? host_uniforms_single[static_cast<size_t>(k)]
                        : 0.0;
                const bool any_radix = need_topk_radix || need_topp_radix;
                dfly2_stoch_draft_decide_kernel<<<batch_size, 32, 0, stream>>>(
                    p.stoch.block_sum, any_radix ? p.stoch.block_eq_cnt : nullptr,
                    p.stoch.row_state, p.dev_early_stop,
                    dev_batched_meta, dev_single_meta, dev_uniforms_single, host_u,
                    scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                    batch_size, num_slots, k, kDfly2VerifyStochBlocksPerRow,
                    p.stoch.draw_plan, out_dev_draft_tokens, out_dev_draft_counts);
                Q4_CHECK_CUDA_LAUNCH();
                dfly2_stoch_draft_draw_kernel<<<batch_size, 256, 0, stream>>>(
                    p.lc_logits, p.stoch.row_state, p.stoch.draw_plan,
                    dev_batched_meta, dev_single_meta,
                    scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
                    num_slots, k, V, kDfly2VerifyStochBlocksPerRow,
                    out_dev_draft_tokens, out_dev_draft_counts);
                Q4_CHECK_CUDA_LAUNCH();
            }
            if (has_meta_slab) {
                dfly2_publish_mapped_draft_slot_kernel<<<1, 32, 0, stream>>>(
                    out_dev_draft_tokens, out_dev_draft_counts, p.dev_early_stop,
                    dev_batched_meta, dev_single_meta, batch_size, num_slots, k);
                Q4_CHECK_CUDA_LAUNCH();
            }
        }
    }
}

Dfly2CorePtrs bind_single_workspace_ptrs(void* workspace, const Dfly2WorkspaceLayout& l) noexcept {
    auto* base = static_cast<std::byte*>(workspace);
    auto at = [base]<typename T>(size_t off) noexcept -> T* {
        return reinterpret_cast<T*>(base + off);
    };
    Dfly2CorePtrs p{};
    p.x_slots = at.operator()<__nv_bfloat16>(l.x_slots_offset);
    p.h_norm = at.operator()<__nv_bfloat16>(l.h_norm_offset);
    p.fusion_concat = at.operator()<__nv_bfloat16>(l.fusion_concat_offset);
    p.q_a = at.operator()<__nv_bfloat16>(l.q_a_offset);
    p.q_full = at.operator()<__nv_bfloat16>(l.q_full_offset);
    p.gate_full = at.operator()<__nv_bfloat16>(l.gate_full_offset);
    p.kv_a_raw = at.operator()<__nv_bfloat16>(l.kv_a_raw_offset);
    p.extra_kv = at.operator()<__nv_bfloat16>(l.extra_kv_offset);
    p.q_absorbed = at.operator()<__nv_bfloat16>(l.q_absorbed_offset);
    p.o_latent = at.operator()<float>(l.o_latent_offset);
    p.attn_out = at.operator()<__nv_bfloat16>(l.attn_out_offset);
    p.proj_out = at.operator()<__nv_bfloat16>(l.proj_out_offset);
    p.mlp_gate = at.operator()<__nv_bfloat16>(l.mlp_gate_offset);
    p.mlp_up = at.operator()<__nv_bfloat16>(l.mlp_up_offset);
    p.mlp_act = at.operator()<__nv_bfloat16>(l.mlp_act_offset);
    p.h_final = at.operator()<__nv_bfloat16>(l.h_final_offset);
    p.l_base = at.operator()<__nv_bfloat16>(l.l_base_offset);
    p.lc_h_norm_all = at.operator()<__nv_bfloat16>(l.lc_h_norm_all_offset);
    p.lc_gate_h = at.operator()<float>(l.lc_gate_h_offset);
    p.lc_up_h = at.operator()<float>(l.lc_up_h_offset);
    p.lc_conf_h = at.operator()<float>(l.lc_conf_h_offset);
    p.lc_embed_norm = at.operator()<__nv_bfloat16>(l.lc_embed_norm_offset);
    p.lc_mid = at.operator()<__nv_bfloat16>(l.lc_mid_offset);
    p.lc_r = at.operator()<__nv_bfloat16>(l.lc_r_offset);
    p.lc_logits = at.operator()<__nv_bfloat16>(l.lc_logits_offset);
    p.argmax_vals = at.operator()<float>(l.argmax_partial_vals_offset);
    p.argmax_ids = at.operator()<int32_t>(l.argmax_partial_ids_offset);
    p.dev_early_stop = at.operator()<int32_t>(l.dev_early_stop_offset);
    p.default_pos_t = at.operator()<int32_t>(l.dev_pos_t_offset);
    p.mla_split_o = at.operator()<float>(l.mla_split_o_offset);
    p.mla_split_m = at.operator()<float>(l.mla_split_m_offset);
    p.mla_split_l = at.operator()<float>(l.mla_split_l_offset);
    p.gemm_ws = static_cast<void*>(base + l.gemm_scratch_offset);
    p.gemm_ws_bytes = l.gemm_scratch_bytes;
    p.fp8_ws = nullptr;
    p.fp8_ws_bytes = 0u;
    p.stoch.block_max = at.operator()<float>(l.stoch_block_max_offset);
    p.stoch.block_argmax = at.operator()<int32_t>(l.stoch_block_argmax_offset);
    p.stoch.block_sum = at.operator()<float>(l.stoch_block_sum_offset);
    p.stoch.block_eq_cnt = at.operator()<uint32_t>(l.stoch_block_eq_cnt_offset);
    p.stoch.hist_cnt = at.operator()<uint32_t>(l.stoch_hist_cnt_offset);
    p.stoch.hist_mass = at.operator()<float>(l.stoch_hist_mass_offset);
    p.stoch.row_state = at.operator()<Dfly2StochRowState>(l.stoch_row_state_offset);
    p.stoch.draw_plan = at.operator()<Dfly2StochDrawPlan>(l.stoch_draw_plan_offset);
    return p;
}

Dfly2CorePtrs bind_batched_workspace_ptrs(void* workspace, const Dfly2BatchedWorkspaceLayout& l) noexcept {
    auto* base = static_cast<std::byte*>(workspace);
    auto at = [base]<typename T>(size_t off) noexcept -> T* {
        return reinterpret_cast<T*>(base + off);
    };
    Dfly2CorePtrs p{};
    p.x_slots = at.operator()<__nv_bfloat16>(l.x_slots_offset);
    p.h_norm = at.operator()<__nv_bfloat16>(l.h_norm_offset);
    p.fusion_concat = at.operator()<__nv_bfloat16>(l.fusion_concat_offset);
    p.q_a = at.operator()<__nv_bfloat16>(l.q_a_offset);
    p.q_full = at.operator()<__nv_bfloat16>(l.q_full_offset);
    p.gate_full = at.operator()<__nv_bfloat16>(l.gate_full_offset);
    p.kv_a_raw = at.operator()<__nv_bfloat16>(l.kv_a_raw_offset);
    p.extra_kv = at.operator()<__nv_bfloat16>(l.extra_kv_offset);
    p.q_absorbed = at.operator()<__nv_bfloat16>(l.q_absorbed_offset);
    p.o_latent = at.operator()<float>(l.o_latent_offset);
    p.attn_out = at.operator()<__nv_bfloat16>(l.attn_out_offset);
    p.proj_out = at.operator()<__nv_bfloat16>(l.proj_out_offset);
    p.mlp_gate = at.operator()<__nv_bfloat16>(l.mlp_gate_offset);
    p.mlp_up = at.operator()<__nv_bfloat16>(l.mlp_up_offset);
    p.mlp_act = at.operator()<__nv_bfloat16>(l.mlp_act_offset);
    p.h_final = at.operator()<__nv_bfloat16>(l.h_final_offset);
    p.l_base = at.operator()<__nv_bfloat16>(l.l_base_offset);
    p.lc_h_norm_all = at.operator()<__nv_bfloat16>(l.lc_h_norm_all_offset);
    p.lc_gate_h = at.operator()<float>(l.lc_gate_h_offset);
    p.lc_up_h = at.operator()<float>(l.lc_up_h_offset);
    p.lc_conf_h = at.operator()<float>(l.lc_conf_h_offset);
    p.lc_embed_norm = at.operator()<__nv_bfloat16>(l.lc_embed_norm_offset);
    p.lc_mid = at.operator()<__nv_bfloat16>(l.lc_mid_offset);
    p.lc_r = at.operator()<__nv_bfloat16>(l.lc_r_offset);
    p.lc_logits = at.operator()<__nv_bfloat16>(l.lc_logits_offset);
    p.argmax_vals = at.operator()<float>(l.argmax_partial_vals_offset);
    p.argmax_ids = at.operator()<int32_t>(l.argmax_partial_ids_offset);
    p.dev_early_stop = at.operator()<int32_t>(l.dev_early_stop_offset);
    p.default_pos_t = at.operator()<int32_t>(l.dev_pos_t_offset);
    p.mla_split_o = at.operator()<float>(l.mla_split_o_offset);
    p.mla_split_m = at.operator()<float>(l.mla_split_m_offset);
    p.mla_split_l = at.operator()<float>(l.mla_split_l_offset);
    p.gemm_ws = static_cast<void*>(base + l.gemm_scratch_offset);
    p.gemm_ws_bytes = l.gemm_scratch_bytes;
    p.fp8_ws = (l.fp8_workspace_bytes > 0u) ? static_cast<void*>(base + l.fp8_workspace_offset) : nullptr;
    p.fp8_ws_bytes = l.fp8_workspace_bytes;
    p.stoch.block_max = at.operator()<float>(l.stoch_block_max_offset);
    p.stoch.block_argmax = at.operator()<int32_t>(l.stoch_block_argmax_offset);
    p.stoch.block_sum = at.operator()<float>(l.stoch_block_sum_offset);
    p.stoch.block_eq_cnt = at.operator()<uint32_t>(l.stoch_block_eq_cnt_offset);
    p.stoch.hist_cnt = at.operator()<uint32_t>(l.stoch_hist_cnt_offset);
    p.stoch.hist_mass = at.operator()<float>(l.stoch_hist_mass_offset);
    p.stoch.row_state = at.operator()<Dfly2StochRowState>(l.stoch_row_state_offset);
    p.stoch.draw_plan = at.operator()<Dfly2StochDrawPlan>(l.stoch_draw_plan_offset);
    return p;
}

} // namespace

// ============================================================================
// Public Host Launchers (All Existing Signatures Preserved + New Graph/Batched APIs)
// ============================================================================

void launch_dfly2_embed_slots(
    const __nv_bfloat16* embed_tokens,
    __nv_bfloat16* out_slots,
    int32_t anchor_token_id,
    int32_t mask_token_id,
    int num_slots,
    int hidden_size,
    int vocab_size,
    cudaStream_t stream) {
    if (num_slots <= 0 || hidden_size <= 0 || vocab_size <= 0) {
        throw std::invalid_argument("launch_dfly2_embed_slots: invalid dimensions");
    }
    const int work_items = ((hidden_size & 7) == 0) ? (hidden_size >> 3) : hidden_size;
    constexpr int kBlock = 256;
    const dim3 grid(static_cast<unsigned int>((work_items + kBlock - 1) / kBlock),
                    static_cast<unsigned int>(num_slots));
    dfly2_embed_slots_kernel<<<grid, kBlock, 0, stream>>>(
        embed_tokens, out_slots, anchor_token_id, mask_token_id,
        num_slots, hidden_size, vocab_size);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_mtp_fusion_fuse012(
    __nv_bfloat16* slots_x,
    const __nv_bfloat16* h_prev,
    const __nv_bfloat16* enorm,
    const __nv_bfloat16* hnorm,
    const __nv_bfloat16* eh_proj,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* gate1,
    const __nv_bfloat16* gate2,
    __nv_bfloat16* concat_scratch,
    int num_slots,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_slots <= 0 || hidden_size <= 0) {
        throw std::invalid_argument("launch_dfly2_mtp_fusion_fuse012: invalid dimensions");
    }
    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    launch_dfly2_pdl_kernel(
        dfly2_fuse012_norm_concat_kernel, dim3(2), dim3(256), 0u, stream,
        slots_x, h_prev, enorm, hnorm, concat_scratch, hidden_size, inv_h, eps);

    const int k = hidden_size * 2;
    const int blocks = ((k & 15) == 0) ? ((hidden_size + 7) / 8) : ((hidden_size + 3) / 4);
    launch_dfly2_pdl_kernel(
        dfly2_fuse012_proj_add_kernel, dim3(static_cast<unsigned int>(blocks)), dim3(128), 0u, stream,
        slots_x, concat_scratch, eh_proj, gate, gate1, gate2, num_slots, hidden_size);
}

void launch_dfly2_residual_add(
    __nv_bfloat16* y,
    const __nv_bfloat16* delta,
    int count,
    cudaStream_t stream) {
    if (count <= 0) return;
    const int work = ((count & 7) == 0) ? (count >> 3) : count;
    constexpr int kBlock = 256;
    const int blocks = (work + kBlock - 1) / kBlock;
    dfly2_residual_add_kernel<<<blocks, kBlock, 0, stream>>>(y, delta, count);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_swiglu_plain(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int count,
    cudaStream_t stream) {
    if (count <= 0) return;
    constexpr int kBlock = 256;
    const int blocks = (count + kBlock - 1) / kBlock;
    dfly2_swiglu_plain_kernel<<<blocks, kBlock, 0, stream>>>(gate, up, out, count);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_bf16_to_f32(
    const __nv_bfloat16* in,
    float* out,
    int count,
    cudaStream_t stream) {
    if (count <= 0) return;
    constexpr int kBlock = 256;
    const int blocks = (count + kBlock - 1) / kBlock;
    dfly2_bf16_to_f32_kernel<<<blocks, kBlock, 0, stream>>>(in, out, count);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_confidence_head(
    const __nv_bfloat16* h_k,
    const __nv_bfloat16* r_k,
    const __nv_bfloat16* proj_weight,
    const __nv_bfloat16* proj_bias,
    int hidden_size,
    int lc_rank,
    int slot_idx,
    float confidence_threshold,
    int min_draft_tokens,
    float* dev_confidences,
    int32_t* dev_early_stop,
    cudaStream_t stream) {
    if (hidden_size <= 0 || lc_rank <= 0 || slot_idx < 0) {
        throw std::invalid_argument("launch_dfly2_confidence_head: invalid arguments");
    }
    dfly2_confidence_head_kernel<<<1, 256, 0, stream>>>(
        h_k, r_k, proj_weight, proj_bias,
        hidden_size, lc_rank, slot_idx,
        confidence_threshold, min_draft_tokens,
        dev_confidences, dev_early_stop);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_logit_correction_greedy_slot(
    const __nv_bfloat16* h_final,
    const __nv_bfloat16* embed_tokens,
    const __nv_bfloat16* l_base_k,
    const __nv_bfloat16* hidden_norm,
    const __nv_bfloat16* embed_norm,
    const __nv_bfloat16* slot_scale,
    const int32_t* gate_packed,
    const __nv_bfloat16* gate_scale,
    const int32_t* up_packed,
    const __nv_bfloat16* up_scale,
    const int32_t* down_packed,
    const __nv_bfloat16* down_scale,
    const int32_t* out_packed,
    const __nv_bfloat16* out_scale,
    const __nv_bfloat16* conf_weight,
    const __nv_bfloat16* conf_bias,
    int32_t anchor_token_id,
    int slot_idx,
    int hidden_size,
    int lc_inter,
    int lc_rank,
    int vocab_size,
    int group_size,
    float rms_eps,
    float confidence_threshold,
    int min_draft_tokens,
    __nv_bfloat16* lc_in_scratch,
    __nv_bfloat16* lc_mid_scratch,
    __nv_bfloat16* lc_r_scratch,
    float* argmax_partial_vals,
    int32_t* argmax_partial_ids,
    int32_t* dev_draft_tokens,
    float* dev_confidences,
    int32_t* dev_draft_count,
    int32_t* dev_early_stop,
    cudaStream_t stream) {
    const int k_in = hidden_size * 2;
    if (hidden_size <= 0 || lc_inter <= 0 || lc_rank <= 0 || vocab_size <= 0 ||
        group_size <= 0 || (k_in & 7) != 0 || (lc_inter & 7) != 0 || (lc_rank & 7) != 0 ||
        (k_in % group_size) != 0 || (lc_inter % group_size) != 0 || (lc_rank % group_size) != 0) {
        throw std::invalid_argument("launch_dfly2_logit_correction_greedy_slot: invalid shapes");
    }

    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    dfly2_lc_prep_input_kernel<<<2, 256, 0, stream>>>(
        h_final, embed_tokens, hidden_norm, embed_norm,
        dev_draft_tokens, dev_early_stop, lc_in_scratch,
        anchor_token_id, slot_idx, hidden_size, vocab_size, inv_h, rms_eps);
    Q4_CHECK_CUDA_LAUNCH();

    const size_t gate_up_smem = static_cast<size_t>(k_in) * sizeof(__nv_bfloat16);
    dfly2_lc_int4_gate_up_swiglu_kernel<<<(lc_inter + 3) / 4, 128, gate_up_smem, stream>>>(
        lc_in_scratch, gate_packed, gate_scale, up_packed, up_scale,
        dev_early_stop, lc_mid_scratch, lc_inter, k_in, group_size);
    Q4_CHECK_CUDA_LAUNCH();

    const size_t down_smem = static_cast<size_t>(lc_inter) * sizeof(__nv_bfloat16);
    dfly2_lc_int4_down_proj_kernel<<<(lc_rank + 3) / 4, 128, down_smem, stream>>>(
        lc_mid_scratch, down_packed, down_scale, slot_scale,
        dev_early_stop, lc_r_scratch, slot_idx, lc_rank, lc_inter, group_size);
    Q4_CHECK_CUDA_LAUNCH();

    if (conf_weight != nullptr && conf_bias != nullptr) {
        launch_dfly2_confidence_head(
            h_final + static_cast<size_t>(slot_idx) * hidden_size,
            lc_r_scratch, conf_weight, conf_bias,
            hidden_size, lc_rank, slot_idx,
            confidence_threshold, min_draft_tokens,
            dev_confidences, dev_early_stop, stream);
    }

    if (lc_rank == 128 && group_size == 128) {
        const int blocks = std::min(kDfly2Sm120ArgmaxBlocks, std::max(1, (vocab_size + 63) / 64));
        launch_dfly2_pdl_kernel(
            dfly2_lc_int4_out_proj_argmax_stage1_fast128_kernel<1>,
            dim3(static_cast<unsigned int>(blocks)), dim3(256), 0u, stream,
            l_base_k, lc_r_scratch, out_packed, out_scale, dev_early_stop,
            argmax_partial_vals, argmax_partial_ids, 1, 1, 0, vocab_size);
        launch_dfly2_pdl_kernel(
            dfly2_lc_int4_out_proj_argmax_stage2_batched_kernel,
            dim3(1), dim3(32), 0u, stream,
            argmax_partial_vals, argmax_partial_ids, dev_early_stop,
            static_cast<const Dfly2BatchedMetaSlab*>(nullptr),
            static_cast<const Dfly2DraftMetaSlab*>(nullptr),
            dev_draft_tokens, dev_draft_count, 1, slot_idx + 1, blocks, slot_idx, vocab_size);
    } else {
        const int blocks = std::min(kDfly2Sm120ArgmaxBlocks, std::max(1, (vocab_size + 15) / 16));
        const size_t out_smem = static_cast<size_t>(lc_rank) * sizeof(float);
        dfly2_lc_int4_out_proj_argmax_stage1_generic_kernel<<<blocks, 256, out_smem, stream>>>(
            l_base_k, lc_r_scratch, out_packed, out_scale, dev_early_stop,
            argmax_partial_vals, argmax_partial_ids, vocab_size, lc_rank, group_size);
        Q4_CHECK_CUDA_LAUNCH();
        dfly2_lc_int4_out_proj_argmax_stage2_batched_kernel<<<1, 32, 0, stream>>>(
            argmax_partial_vals, argmax_partial_ids, dev_early_stop,
            nullptr, nullptr,
            dev_draft_tokens, dev_draft_count, 1, slot_idx + 1, blocks, slot_idx, vocab_size);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_dfly2_logit_correction_logits_slot(
    const __nv_bfloat16* h_final,
    const __nv_bfloat16* embed_tokens,
    const __nv_bfloat16* l_base_k,
    const __nv_bfloat16* hidden_norm,
    const __nv_bfloat16* embed_norm,
    const __nv_bfloat16* slot_scale,
    const int32_t* gate_packed,
    const __nv_bfloat16* gate_scale,
    const int32_t* up_packed,
    const __nv_bfloat16* up_scale,
    const int32_t* down_packed,
    const __nv_bfloat16* down_scale,
    const int32_t* out_packed,
    const __nv_bfloat16* out_scale,
    const __nv_bfloat16* conf_weight,
    const __nv_bfloat16* conf_bias,
    int32_t anchor_token_id,
    int slot_idx,
    int hidden_size,
    int lc_inter,
    int lc_rank,
    int vocab_size,
    int group_size,
    float rms_eps,
    float confidence_threshold,
    int min_draft_tokens,
    __nv_bfloat16* lc_in_scratch,
    __nv_bfloat16* lc_mid_scratch,
    __nv_bfloat16* lc_r_scratch,
    __nv_bfloat16* out_logits_bf16,
    const int32_t* dev_draft_tokens,
    float* dev_confidences,
    int32_t* dev_early_stop,
    cudaStream_t stream) {
    const int k_in = hidden_size * 2;
    if (hidden_size <= 0 || lc_inter <= 0 || lc_rank <= 0 || vocab_size <= 0 ||
        group_size <= 0 || (k_in & 7) != 0 || (lc_inter & 7) != 0 || (lc_rank & 7) != 0 ||
        (k_in % group_size) != 0 || (lc_inter % group_size) != 0 || (lc_rank % group_size) != 0) {
        throw std::invalid_argument("launch_dfly2_logit_correction_logits_slot: invalid shapes");
    }

    const float inv_h = 1.0f / static_cast<float>(hidden_size);
    dfly2_lc_prep_input_kernel<<<2, 256, 0, stream>>>(
        h_final, embed_tokens, hidden_norm, embed_norm,
        dev_draft_tokens, dev_early_stop, lc_in_scratch,
        anchor_token_id, slot_idx, hidden_size, vocab_size, inv_h, rms_eps);
    Q4_CHECK_CUDA_LAUNCH();

    const size_t gate_up_smem = static_cast<size_t>(k_in) * sizeof(__nv_bfloat16);
    dfly2_lc_int4_gate_up_swiglu_kernel<<<(lc_inter + 3) / 4, 128, gate_up_smem, stream>>>(
        lc_in_scratch, gate_packed, gate_scale, up_packed, up_scale,
        dev_early_stop, lc_mid_scratch, lc_inter, k_in, group_size);
    Q4_CHECK_CUDA_LAUNCH();

    const size_t down_smem = static_cast<size_t>(lc_inter) * sizeof(__nv_bfloat16);
    dfly2_lc_int4_down_proj_kernel<<<(lc_rank + 3) / 4, 128, down_smem, stream>>>(
        lc_mid_scratch, down_packed, down_scale, slot_scale,
        dev_early_stop, lc_r_scratch, slot_idx, lc_rank, lc_inter, group_size);
    Q4_CHECK_CUDA_LAUNCH();

    if (conf_weight != nullptr && conf_bias != nullptr) {
        launch_dfly2_confidence_head(
            h_final + static_cast<size_t>(slot_idx) * hidden_size,
            lc_r_scratch, conf_weight, conf_bias,
            hidden_size, lc_rank, slot_idx,
            confidence_threshold, min_draft_tokens,
            dev_confidences, dev_early_stop, stream);
    }

    if (lc_rank == 128 && group_size == 128) {
        const int blocks = std::min(kDfly2Sm120ArgmaxBlocks * 2, std::max(1, (vocab_size + 63) / 64));
        launch_dfly2_pdl_kernel(
            dfly2_lc_int4_out_proj_logits_fast128_kernel<1>,
            dim3(static_cast<unsigned int>(blocks)), dim3(256), 0u, stream,
            l_base_k, lc_r_scratch, out_packed, out_scale, dev_early_stop,
            out_logits_bf16, 1, 1, 0, vocab_size);
    } else {
        const int blocks = std::min(kDfly2Sm120ArgmaxBlocks * 2, std::max(1, (vocab_size + 15) / 16));
        const size_t out_smem = static_cast<size_t>(lc_rank) * sizeof(float);
        dfly2_lc_int4_out_proj_logits_generic_kernel<<<blocks, 256, out_smem, stream>>>(
            l_base_k, lc_r_scratch, out_packed, out_scale, dev_early_stop,
            out_logits_bf16, vocab_size, lc_rank, group_size);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

void launch_dfly2_verify_greedy(
    const int32_t* target_argmax_ids,
    const int32_t* draft_tokens,
    int draft_len,
    Dfly2VerifyDeviceOutput* out_result,
    cudaStream_t stream) {
    if (draft_len < 0 || draft_len > static_cast<int>(kDfly2MaxDraftSlots)) {
        throw std::invalid_argument("launch_dfly2_verify_greedy: invalid draft_len");
    }
    dfly2_verify_greedy_batched_kernel<<<1, 1, 0, stream>>>(
        target_argmax_ids, draft_tokens, nullptr, nullptr, 1, draft_len, draft_len,
        out_result, nullptr, nullptr);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_verify_greedy_from_logits(
    const __nv_bfloat16* target_logits_bf16,
    const int32_t* draft_tokens,
    int draft_len,
    int vocab_size,
    float* partial_vals,
    int32_t* partial_ids,
    int32_t* target_argmax_ids_scratch,
    Dfly2VerifyDeviceOutput* out_result,
    cudaStream_t stream) {
    if (draft_len < 0 || draft_len > static_cast<int>(kDfly2MaxDraftSlots) || vocab_size <= 0) {
        throw std::invalid_argument("launch_dfly2_verify_greedy_from_logits: invalid arguments");
    }
    const int num_rows = draft_len + 1;
    const int blocks_per_row = std::min(kSamplerBlocksPerRow, std::max(1, (vocab_size + 255) / 256));
    launch_greedy_argmax_bf16(
        target_logits_bf16,
        target_argmax_ids_scratch,
        partial_vals,
        partial_ids,
        num_rows,
        vocab_size,
        blocks_per_row,
        stream);
    launch_dfly2_verify_greedy(
        target_argmax_ids_scratch, draft_tokens, draft_len, out_result, stream);
}

void launch_dfly2_prepare_verify_gpu(
    const int32_t* dev_anchor_token_id,
    const int32_t* dev_draft_tokens,
    const int32_t* dev_draft_count,
    const int32_t* dev_start_pos,
    const int32_t* dev_rope_delta,
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    int32_t* out_verify_tokens,
    int32_t* out_verify_pos_t,
    int32_t* out_verify_pos_h,
    int32_t* out_verify_pos_w,
    cudaStream_t stream,
    const Dfly2BatchedMetaSlab* dev_meta_slab) {
    if (batch_size <= 0 || batch_size > static_cast<int>(kDfly2MaxBatchSize) ||
        max_draft_slots < 0 || max_draft_slots > static_cast<int>(kDfly2MaxDraftSlots) ||
        dev_anchor_token_id == nullptr || dev_draft_tokens == nullptr ||
        dev_start_pos == nullptr || out_verify_tokens == nullptr || out_verify_pos_t == nullptr) {
        throw std::invalid_argument("launch_dfly2_prepare_verify_gpu: invalid arguments");
    }
    const int block_sz = max_draft_slots + 1;
    dfly2_prepare_verify_kernel<<<batch_size, block_sz, 0, stream>>>(
        dev_anchor_token_id, dev_draft_tokens, dev_draft_count, dev_start_pos, dev_rope_delta,
        dev_meta_slab, batch_size, max_draft_slots, draft_stride,
        out_verify_tokens, out_verify_pos_t, out_verify_pos_h, out_verify_pos_w);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_verify_greedy_gpu(
    const int32_t* target_argmax_ids,
    const int32_t* draft_tokens,
    const int32_t* dev_draft_counts,
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    Dfly2VerifyDeviceOutput* out_results,
    int32_t* out_next_anchor_ids,
    int32_t* out_accepted_counts,
    cudaStream_t stream,
    const Dfly2BatchedMetaSlab* dev_meta_slab) {
    if (batch_size <= 0 || batch_size > static_cast<int>(kDfly2MaxBatchSize) ||
        max_draft_slots < 0 || max_draft_slots > static_cast<int>(kDfly2MaxDraftSlots) ||
        target_argmax_ids == nullptr || draft_tokens == nullptr || out_results == nullptr) {
        throw std::invalid_argument("launch_dfly2_verify_greedy_gpu: invalid arguments");
    }
    dfly2_verify_greedy_batched_kernel<<<batch_size, 1, 0, stream>>>(
        target_argmax_ids, draft_tokens, dev_draft_counts, dev_meta_slab,
        batch_size, max_draft_slots, draft_stride,
        out_results, out_next_anchor_ids, out_accepted_counts);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_verify_stochastic_gpu(
    const __nv_bfloat16* target_logits_bf16,
    const int32_t* dev_draft_tokens,
    const int32_t* dev_draft_count,
    const SamplingConfig& raw_cfg,
    const double* dev_u_accept,
    const double* dev_u_sample,
    int max_draft_slots,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    Dfly2VerifyDeviceOutput* out_result,
    int32_t* out_next_anchor_id,
    int32_t* out_accepted_count,
    cudaStream_t stream,
    const float* dev_draft_probs) {
    if (target_logits_bf16 == nullptr || dev_draft_tokens == nullptr ||
        dev_u_accept == nullptr || dev_u_sample == nullptr ||
        workspace == nullptr || out_result == nullptr ||
        max_draft_slots < 0 || max_draft_slots > static_cast<int>(kDfly2MaxDraftSlots) ||
        vocab_size <= 0) {
        throw std::invalid_argument("launch_dfly2_verify_stochastic_gpu: invalid arguments");
    }

    const Dfly2WorkspaceLayout layout = plan_dfly2_workspace(
        std::max<size_t>(static_cast<size_t>(max_draft_slots), 1u));
    if (workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_dfly2_verify_stochastic_gpu: workspace too small");
    }

    const SamplingConfig scfg = normalize_sampling_config(raw_cfg);
    const Dfly2CorePtrs p = bind_single_workspace_ptrs(workspace, layout);

    const int rows_per_seq = max_draft_slots + 1;
    const bool need_topk_radix = (scfg.temperature > 0.0f && scfg.top_k > 0 && scfg.top_k < vocab_size);
    const bool need_topp_radix = (scfg.temperature > 0.0f && scfg.top_p < 1.0f);
    const bool any_radix = need_topk_radix || need_topp_radix;

    launch_dfly2_stoch_prepare_rows_impl(
        target_logits_bf16, dev_draft_tokens, nullptr, nullptr, nullptr,
        scfg, need_topk_radix, need_topp_radix,
        1, rows_per_seq, max_draft_slots, vocab_size, p.stoch, stream);

    launch_dfly2_pdl_kernel(
        dfly2_stoch_verify_decide_kernel, dim3(1), dim3(32), 0u, stream,
        p.stoch.block_sum, any_radix ? p.stoch.block_eq_cnt : nullptr,
        p.stoch.row_state, dev_draft_tokens, dev_draft_count, dev_draft_probs,
        nullptr, dev_u_accept, dev_u_sample,
        scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
        1, max_draft_slots, max_draft_slots, vocab_size, kDfly2VerifyStochBlocksPerRow,
        p.stoch.draw_plan, out_result, out_next_anchor_id, out_accepted_count);

    launch_dfly2_pdl_kernel(
        dfly2_stoch_verify_draw_kernel, dim3(1), dim3(256), 0u, stream,
        target_logits_bf16, p.stoch.row_state, p.stoch.draw_plan, dev_draft_probs,
        nullptr, scfg.temperature, scfg.top_k, scfg.top_p, scfg.min_p,
        rows_per_seq, vocab_size, kDfly2VerifyStochBlocksPerRow,
        out_result, out_next_anchor_id, out_accepted_count);
}

void launch_dfly2_shift_state_gpu(
    __nv_bfloat16* slot_hidden_base,
    int32_t* slot_dfly_indices_base,
    const Dfly2VerifyDeviceOutput* verify_out,
    const int32_t* dev_swa_slots,
    int batch_size,
    int block_size,
    int hidden_size,
    int num_dfly_layers,
    int index_topk,
    cudaStream_t stream) {
    if (batch_size <= 0 || batch_size > static_cast<int>(kDfly2MaxBatchSize) ||
        verify_out == nullptr || block_size <= 0 || num_dfly_layers < 0) {
        throw std::invalid_argument("launch_dfly2_shift_state_gpu: invalid arguments");
    }
    const dim3 grid(static_cast<unsigned int>(1 + num_dfly_layers),
                    static_cast<unsigned int>(batch_size));
    dfly2_shift_state_kernel<<<grid, 256, 0, stream>>>(
        slot_hidden_base, slot_dfly_indices_base, verify_out, dev_swa_slots,
        batch_size, block_size, hidden_size, num_dfly_layers, index_topk);
    Q4_CHECK_CUDA_LAUNCH();
}

void launch_dfly2_draft_gpu(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,
    const Dfly2SharedLayerKvDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    int32_t anchor_token_id,
    const __nv_bfloat16* h_prev,
    const int32_t* dev_pos_t,
    const int32_t* dev_pos_h,
    const int32_t* dev_pos_w,
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& raw_sampling_cfg,
    std::span<const double> uniforms,
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_dev_draft_tokens,
    float* out_dev_confidences,
    int32_t* out_dev_draft_count,
    cudaStream_t stream) {
    if (!weights.loaded) {
        throw std::invalid_argument("launch_dfly2_draft_gpu: DFly2 weights are not loaded");
    }
    if (embed_tokens == nullptr || h_prev == nullptr || dev_pos_t == nullptr ||
        workspace == nullptr || out_dev_draft_tokens == nullptr) {
        throw std::invalid_argument("launch_dfly2_draft_gpu: null required pointer");
    }

    const size_t num_slots =
        std::clamp<size_t>(runtime_cfg.num_draft_slots, 1u, Hy41Config::kDflyNumDraftSlots);
    const Dfly2WorkspaceLayout layout = plan_dfly2_workspace(num_slots);
    if (workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_dfly2_draft_gpu: workspace buffer too small");
    }

    const SamplingConfig scfg = normalize_sampling_config(raw_sampling_cfg);
    const bool greedy = (scfg.temperature == 0.0f &&
                         scfg.repetition_penalty == 1.0f &&
                         scfg.frequency_penalty == 0.0f &&
                         scfg.presence_penalty == 0.0f);
    if (!greedy && uniforms.size() < num_slots) {
        throw std::invalid_argument("launch_dfly2_draft_gpu: missing uniforms for stochastic drafting");
    }

    Dfly2SharedLayerKvBatchedDeviceView b_kv[Hy41Config::kDflyNumLayers]{};
    int host_hist_lens[Hy41Config::kDflyNumLayers]{};
    for (size_t l = 0u; l < Hy41Config::kDflyNumLayers; ++l) {
        b_kv[l].dtype = shared_kv[l].kv_cache.dtype;
        b_kv[l].kv_bf16 = shared_kv[l].kv_cache.kv_bf16;
        b_kv[l].latent_fp8 = shared_kv[l].kv_cache.latent_fp8;
        b_kv[l].latent_scales = shared_kv[l].kv_cache.latent_scales;
        b_kv[l].k_rope_bf16 = shared_kv[l].kv_cache.k_rope_bf16;
        b_kv[l].page_tables = shared_kv[l].kv_cache.page_table;
        b_kv[l].max_pages_per_seq = 0;
        b_kv[l].page_size = shared_kv[l].kv_cache.page_size;
        b_kv[l].sparse_indices = shared_kv[l].sparse_indices;
        b_kv[l].sparse_indices_stride = shared_kv[l].num_sparse_indices;
        b_kv[l].num_sparse_indices = shared_kv[l].num_sparse_indices;
        host_hist_lens[l] = shared_kv[l].kv_cache.num_tokens;
    }

    auto* base = static_cast<std::byte*>(workspace);
    int32_t* count_ptr =
        (out_dev_draft_count != nullptr)
            ? out_dev_draft_count
            : reinterpret_cast<int32_t*>(base + layout.dev_draft_count_offset);
    float* conf_ptr =
        (out_dev_confidences != nullptr)
            ? out_dev_confidences
            : reinterpret_cast<float*>(base + layout.dev_confidences_offset);

    const Dfly2CorePtrs ptrs = bind_single_workspace_ptrs(workspace, layout);
    launch_dfly2_draft_core_impl(
        blas, weights, embed_tokens, b_kv,
        nullptr, anchor_token_id, nullptr, host_hist_lens,
        h_prev, Hy41Config::kHiddenSize,
        dev_pos_t, dev_pos_h, dev_pos_w,
        nullptr, nullptr, nullptr, uniforms,
        runtime_cfg, scfg, 1, ptrs,
        out_dev_draft_tokens, conf_ptr, count_ptr, stream);
}

void launch_dfly2_draft_gpu_dev(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,
    const Dfly2SharedLayerKvDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    const int32_t* dev_anchor_token_id,
    const int32_t* dev_hist_len,
    const __nv_bfloat16* h_prev,
    const int32_t* dev_pos_t,
    const int32_t* dev_pos_h,
    const int32_t* dev_pos_w,
    const Dfly2DraftMetaSlab* dev_meta_slab,
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& raw_sampling_cfg,
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_dev_draft_tokens,
    float* out_dev_confidences,
    int32_t* out_dev_draft_count,
    cudaStream_t stream) {
    if (!weights.loaded) {
        throw std::invalid_argument("launch_dfly2_draft_gpu_dev: DFly2 weights are not loaded");
    }
    if (embed_tokens == nullptr || h_prev == nullptr ||
        workspace == nullptr || out_dev_draft_tokens == nullptr) {
        throw std::invalid_argument("launch_dfly2_draft_gpu_dev: null required pointer");
    }

    const int32_t* anchor_ptr =
        (dev_anchor_token_id != nullptr)
            ? dev_anchor_token_id
            : ((dev_meta_slab != nullptr) ? &dev_meta_slab->anchor_token_id : nullptr);
    const int32_t* hist_ptr =
        (dev_hist_len != nullptr)
            ? dev_hist_len
            : ((dev_meta_slab != nullptr) ? &dev_meta_slab->hist_len : nullptr);
    if (anchor_ptr == nullptr || hist_ptr == nullptr) {
        throw std::invalid_argument(
            "launch_dfly2_draft_gpu_dev: dev_anchor_token_id and dev_hist_len (or dev_meta_slab) required");
    }

    const size_t num_slots =
        std::clamp<size_t>(runtime_cfg.num_draft_slots, 1u, Hy41Config::kDflyNumDraftSlots);
    const Dfly2WorkspaceLayout layout = plan_dfly2_workspace(num_slots);
    if (workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_dfly2_draft_gpu_dev: workspace buffer too small");
    }

    Dfly2SharedLayerKvBatchedDeviceView b_kv[Hy41Config::kDflyNumLayers]{};
    int host_hist_lens[Hy41Config::kDflyNumLayers]{};
    for (size_t l = 0u; l < Hy41Config::kDflyNumLayers; ++l) {
        b_kv[l].dtype = shared_kv[l].kv_cache.dtype;
        b_kv[l].kv_bf16 = shared_kv[l].kv_cache.kv_bf16;
        b_kv[l].latent_fp8 = shared_kv[l].kv_cache.latent_fp8;
        b_kv[l].latent_scales = shared_kv[l].kv_cache.latent_scales;
        b_kv[l].k_rope_bf16 = shared_kv[l].kv_cache.k_rope_bf16;
        b_kv[l].page_tables = shared_kv[l].kv_cache.page_table;
        b_kv[l].max_pages_per_seq = 0;
        b_kv[l].page_size = shared_kv[l].kv_cache.page_size;
        b_kv[l].sparse_indices = shared_kv[l].sparse_indices;
        b_kv[l].sparse_indices_stride = shared_kv[l].num_sparse_indices;
        b_kv[l].num_sparse_indices = shared_kv[l].num_sparse_indices;
        host_hist_lens[l] = 0;
    }

    const int32_t* pos_t = (dev_pos_t != nullptr)
                               ? dev_pos_t
                               : ((dev_meta_slab != nullptr) ? dev_meta_slab->pos_t : nullptr);
    const int32_t* pos_h = (dev_pos_h != nullptr)
                               ? dev_pos_h
                               : ((dev_meta_slab != nullptr && dev_pos_t == nullptr)
                                      ? dev_meta_slab->pos_h
                                      : nullptr);
    const int32_t* pos_w = (dev_pos_w != nullptr)
                               ? dev_pos_w
                               : ((dev_meta_slab != nullptr && dev_pos_t == nullptr)
                                      ? dev_meta_slab->pos_w
                                      : nullptr);
    const double* dev_uniforms = (dev_meta_slab != nullptr) ? dev_meta_slab->draft_uniforms : nullptr;

    auto* base = static_cast<std::byte*>(workspace);
    int32_t* count_ptr =
        (out_dev_draft_count != nullptr)
            ? out_dev_draft_count
            : reinterpret_cast<int32_t*>(base + layout.dev_draft_count_offset);
    float* conf_ptr =
        (out_dev_confidences != nullptr)
            ? out_dev_confidences
            : reinterpret_cast<float*>(base + layout.dev_confidences_offset);

    const Dfly2CorePtrs ptrs = bind_single_workspace_ptrs(workspace, layout);
    launch_dfly2_draft_core_impl(
        blas, weights, embed_tokens, b_kv,
        anchor_ptr, 0, hist_ptr, host_hist_lens,
        h_prev, Hy41Config::kHiddenSize,
        pos_t, pos_h, pos_w,
        nullptr, dev_meta_slab, dev_uniforms, {},
        runtime_cfg, raw_sampling_cfg, 1, ptrs,
        out_dev_draft_tokens, conf_ptr, count_ptr, stream);
}

void launch_dfly2_draft_gpu_batched(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,
    const Dfly2SharedLayerKvBatchedDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    const int32_t* dev_anchor_token_ids,
    const int32_t* dev_hist_lens,
    const __nv_bfloat16* h_prev_batch,
    const int32_t* dev_pos_t,
    const int32_t* dev_pos_h,
    const int32_t* dev_pos_w,
    const Dfly2BatchedMetaSlab* dev_meta_slab,
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& raw_sampling_cfg,
    int batch_size,
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_dev_draft_tokens,
    float* out_dev_confidences,
    int32_t* out_dev_draft_counts,
    cudaStream_t stream,
    size_t h_prev_row_stride) {
    if (!weights.loaded) {
        throw std::invalid_argument("launch_dfly2_draft_gpu_batched: DFly2 weights are not loaded");
    }
    if (batch_size <= 0 || batch_size > static_cast<int>(kDfly2MaxBatchSize) ||
        embed_tokens == nullptr || h_prev_batch == nullptr ||
        workspace == nullptr || out_dev_draft_tokens == nullptr) {
        throw std::invalid_argument("launch_dfly2_draft_gpu_batched: invalid arguments");
    }

    const int32_t* anchor_ptr =
        (dev_anchor_token_ids != nullptr)
            ? dev_anchor_token_ids
            : ((dev_meta_slab != nullptr) ? dev_meta_slab->anchor_token_ids : nullptr);
    const int32_t* hist_ptr =
        (dev_hist_lens != nullptr)
            ? dev_hist_lens
            : ((dev_meta_slab != nullptr) ? dev_meta_slab->hist_lens : nullptr);
    if (anchor_ptr == nullptr || hist_ptr == nullptr) {
        throw std::invalid_argument(
            "launch_dfly2_draft_gpu_batched: dev_anchor_token_ids and dev_hist_lens required");
    }

    const size_t num_slots =
        std::clamp<size_t>(runtime_cfg.num_draft_slots, 1u, Hy41Config::kDflyNumDraftSlots);
    const Dfly2BatchedWorkspaceLayout layout =
        plan_dfly2_batched_workspace(static_cast<size_t>(batch_size), num_slots);
    if (workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_dfly2_draft_gpu_batched: workspace buffer too small");
    }

    auto* base = static_cast<std::byte*>(workspace);
    int32_t* counts_ptr =
        (out_dev_draft_counts != nullptr)
            ? out_dev_draft_counts
            : reinterpret_cast<int32_t*>(base + layout.dev_draft_count_offset);
    float* confs_ptr =
        (out_dev_confidences != nullptr)
            ? out_dev_confidences
            : reinterpret_cast<float*>(base + layout.dev_confidences_offset);

    int host_hist_lens[Hy41Config::kDflyNumLayers]{};
    const Dfly2CorePtrs ptrs = bind_batched_workspace_ptrs(workspace, layout);
    launch_dfly2_draft_core_impl(
        blas, weights, embed_tokens, shared_kv,
        anchor_ptr, 0, hist_ptr, host_hist_lens,
        h_prev_batch, h_prev_row_stride,
        dev_pos_t, dev_pos_h, dev_pos_w,
        dev_meta_slab, nullptr, nullptr, {},
        runtime_cfg, raw_sampling_cfg, batch_size, ptrs,
        out_dev_draft_tokens, confs_ptr, counts_ptr, stream);
}

void launch_dfly2_verify_batched(
    const __nv_bfloat16* target_logits_bf16,
    const int32_t* target_argmax_ids,
    const int32_t* dev_draft_tokens,
    const int32_t* dev_draft_counts,
    const Dfly2BatchedMetaSlab* dev_meta_slab,
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    Dfly2VerifyDeviceOutput* out_results,
    int32_t* out_next_anchor_ids,
    int32_t* out_accepted_counts,
    cudaStream_t stream) {
    if (batch_size <= 0 || batch_size > static_cast<int>(kDfly2MaxBatchSize) ||
        max_draft_slots < 0 || max_draft_slots > static_cast<int>(kDfly2MaxDraftSlots) ||
        dev_draft_tokens == nullptr || out_results == nullptr || vocab_size <= 0) {
        throw std::invalid_argument("launch_dfly2_verify_batched: invalid arguments");
    }

    const int rows_per_seq = max_draft_slots + 1;
    const int total_rows = batch_size * rows_per_seq;

    // Fast greedy path: when dev_meta_slab == nullptr OR caller already passed precomputed
    // target_argmax_ids (with target_logits_bf16 == nullptr), run greedy verify while still
    // honoring dev_meta_slab->want_drafts[b] when dev_meta_slab != nullptr!
    if (dev_meta_slab == nullptr || (target_argmax_ids != nullptr && target_logits_bf16 == nullptr)) {
        if (target_argmax_ids != nullptr) {
            launch_dfly2_verify_greedy_gpu(
                target_argmax_ids, dev_draft_tokens, dev_draft_counts,
                batch_size, max_draft_slots, draft_stride,
                out_results, out_next_anchor_ids, out_accepted_counts, stream, dev_meta_slab);
            return;
        }
        if (target_logits_bf16 == nullptr || workspace == nullptr) {
            throw std::invalid_argument(
                "launch_dfly2_verify_batched: target_logits_bf16 and workspace required");
        }
        const Dfly2BatchedWorkspaceLayout layout = plan_dfly2_batched_workspace(
            static_cast<size_t>(batch_size), std::max<size_t>(static_cast<size_t>(max_draft_slots), 1u));
        if (workspace_bytes < layout.total_bytes) {
            throw std::invalid_argument("launch_dfly2_verify_batched: workspace buffer too small");
        }
        auto* base = static_cast<std::byte*>(workspace);
        auto* t_ids = reinterpret_cast<int32_t*>(base + layout.verify_target_ids_offset);
        auto* p_vals = reinterpret_cast<float*>(base + layout.verify_partial_vals_offset);
        auto* p_ids = reinterpret_cast<int32_t*>(base + layout.verify_partial_ids_offset);
        const int blocks_per_row = std::min(kSamplerBlocksPerRow, std::max(1, (vocab_size + 255) / 256));
        launch_greedy_argmax_bf16(
            target_logits_bf16, t_ids, p_vals, p_ids, total_rows, vocab_size, blocks_per_row, stream);
        launch_dfly2_verify_greedy_gpu(
            t_ids, dev_draft_tokens, dev_draft_counts,
            batch_size, max_draft_slots, draft_stride,
            out_results, out_next_anchor_ids, out_accepted_counts, stream, dev_meta_slab);
        return;
    }

    // Heterogeneous batched stochastic + greedy verification from dev_meta_slab (zero host sync).
    if (target_logits_bf16 == nullptr || workspace == nullptr) {
        throw std::invalid_argument(
            "launch_dfly2_verify_batched: target_logits_bf16 and workspace required for stochastic mode");
    }
    const Dfly2BatchedWorkspaceLayout layout = plan_dfly2_batched_workspace(
        static_cast<size_t>(batch_size), std::max<size_t>(static_cast<size_t>(max_draft_slots), 1u));
    if (workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_dfly2_verify_batched: workspace buffer too small");
    }

    const Dfly2CorePtrs p = bind_batched_workspace_ptrs(workspace, layout);
    const SamplingConfig dummy_cfg{}; // Per-request params come from dev_meta_slab on device.

    launch_dfly2_stoch_prepare_rows_impl(
        target_logits_bf16, dev_draft_tokens, dev_meta_slab, nullptr, nullptr,
        dummy_cfg, /*need_topk_radix=*/true, /*need_topp_radix=*/true,
        batch_size, rows_per_seq, draft_stride, vocab_size, p.stoch, stream);

    launch_dfly2_pdl_kernel(
        dfly2_stoch_verify_decide_kernel,
        dim3(static_cast<unsigned int>(batch_size)), dim3(32), 0u, stream,
        p.stoch.block_sum, p.stoch.block_eq_cnt,
        p.stoch.row_state, dev_draft_tokens, dev_draft_counts, nullptr,
        dev_meta_slab, nullptr, nullptr,
        0.0f, 0, 1.0f, 0.0f,
        batch_size, max_draft_slots, draft_stride, vocab_size, kDfly2VerifyStochBlocksPerRow,
        p.stoch.draw_plan, out_results, out_next_anchor_ids, out_accepted_counts);

    launch_dfly2_pdl_kernel(
        dfly2_stoch_verify_draw_kernel,
        dim3(static_cast<unsigned int>(batch_size)), dim3(256), 0u, stream,
        target_logits_bf16, p.stoch.row_state, p.stoch.draw_plan, nullptr,
        dev_meta_slab, 0.0f, 0, 1.0f, 0.0f,
        rows_per_seq, vocab_size, kDfly2VerifyStochBlocksPerRow,
        out_results, out_next_anchor_ids, out_accepted_counts);
}

Dfly2DraftOutput run_dfly2_draft_gpu(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,
    const Dfly2SharedLayerKvDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    int32_t anchor_token_id,
    const __nv_bfloat16* h_prev,
    std::span<const int32_t> host_pos_t,
    std::span<const int32_t> host_pos_h,
    std::span<const int32_t> host_pos_w,
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& sampling_cfg,
    std::span<const double> uniforms,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    const size_t num_slots =
        std::clamp<size_t>(runtime_cfg.num_draft_slots, 1u, Hy41Config::kDflyNumDraftSlots);
    if (host_pos_t.size() < num_slots) {
        throw std::invalid_argument("run_dfly2_draft_gpu: host_pos_t smaller than num_slots");
    }
    const Dfly2WorkspaceLayout layout = plan_dfly2_workspace(num_slots);
    if (workspace == nullptr || workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("run_dfly2_draft_gpu: workspace buffer too small");
    }

    auto* base = static_cast<std::byte*>(workspace);
    auto* dev_pos_t = reinterpret_cast<int32_t*>(base + layout.dev_pos_t_offset);
    auto* dev_pos_h = reinterpret_cast<int32_t*>(base + layout.dev_pos_h_offset);
    auto* dev_pos_w = reinterpret_cast<int32_t*>(base + layout.dev_pos_w_offset);
    auto* dev_tokens = reinterpret_cast<int32_t*>(base + layout.dev_draft_tokens_offset);
    auto* dev_confs = reinterpret_cast<float*>(base + layout.dev_confidences_offset);
    auto* dev_count = reinterpret_cast<int32_t*>(base + layout.dev_draft_count_offset);

    const size_t pos_bytes = num_slots * sizeof(int32_t);
    Q4_CHECK(cudaMemcpyAsync(dev_pos_t, host_pos_t.data(), pos_bytes, cudaMemcpyHostToDevice, stream));
    const int32_t* pos_h_ptr = nullptr;
    const int32_t* pos_w_ptr = nullptr;
    if (!host_pos_h.empty()) {
        if (host_pos_h.size() < num_slots) {
            throw std::invalid_argument("run_dfly2_draft_gpu: host_pos_h smaller than num_slots");
        }
        Q4_CHECK(cudaMemcpyAsync(dev_pos_h, host_pos_h.data(), pos_bytes, cudaMemcpyHostToDevice, stream));
        pos_h_ptr = dev_pos_h;
    }
    if (!host_pos_w.empty()) {
        if (host_pos_w.size() < num_slots) {
            throw std::invalid_argument("run_dfly2_draft_gpu: host_pos_w smaller than num_slots");
        }
        Q4_CHECK(cudaMemcpyAsync(dev_pos_w, host_pos_w.data(), pos_bytes, cudaMemcpyHostToDevice, stream));
        pos_w_ptr = dev_pos_w;
    }

    launch_dfly2_draft_gpu(
        blas, weights, embed_tokens, shared_kv, anchor_token_id, h_prev,
        dev_pos_t, pos_h_ptr, pos_w_ptr,
        runtime_cfg, sampling_cfg, uniforms,
        workspace, workspace_bytes,
        dev_tokens, dev_confs, dev_count, stream);

    Dfly2DraftOutput out{};
    int32_t host_count = 0;
    Q4_CHECK(cudaMemcpyAsync(
        out.tokens.data(), dev_tokens, num_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaMemcpyAsync(
        out.confidences.data(), dev_confs, num_slots * sizeof(float), cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaMemcpyAsync(
        &host_count, dev_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaStreamSynchronize(stream));

    out.count = static_cast<size_t>(std::clamp<int32_t>(host_count, 0, static_cast<int32_t>(num_slots)));
    for (size_t k = 0u; k < out.count; ++k) {
        out.draft_token_probs[k] = 1.0f;
    }
    return out;
}

Dfly2VerifyResult run_dfly2_verify_gpu(
    const __nv_bfloat16* target_logits_bf16,
    std::span<const int32_t> host_draft_tokens,
    const SamplingConfig& raw_cfg,
    std::span<const double> u_accept,
    std::span<const double> u_sample,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    std::span<const int32_t> prompt_ids,
    std::span<const int32_t> output_ids,
    std::span<const double> draft_probs) {
    const size_t k = host_draft_tokens.size();
    if (target_logits_bf16 == nullptr || k > kDfly2MaxDraftSlots || vocab_size <= 0) {
        throw std::invalid_argument("run_dfly2_verify_gpu: invalid arguments");
    }

    const SamplingConfig cfg = normalize_sampling_config(raw_cfg);
    const bool penalties_active = (cfg.repetition_penalty != 1.0f ||
                                   cfg.frequency_penalty != 0.0f ||
                                   cfg.presence_penalty != 0.0f);
    const bool pure_greedy = (cfg.temperature == 0.0f && !penalties_active);

    if (pure_greedy) {
        const Dfly2WorkspaceLayout layout = plan_dfly2_workspace(std::max<size_t>(k, 1u));
        if (workspace == nullptr || workspace_bytes < layout.total_bytes) {
            throw std::invalid_argument("run_dfly2_verify_gpu: workspace buffer too small");
        }
        auto* base = static_cast<std::byte*>(workspace);
        auto* dev_drafts = reinterpret_cast<int32_t*>(base + layout.dev_draft_tokens_offset);
        auto* dev_target_ids = reinterpret_cast<int32_t*>(base + layout.verify_target_ids_offset);
        auto* partial_vals = reinterpret_cast<float*>(base + layout.verify_partial_vals_offset);
        auto* partial_ids = reinterpret_cast<int32_t*>(base + layout.verify_partial_ids_offset);
        auto* dev_out = reinterpret_cast<Dfly2VerifyDeviceOutput*>(base + layout.verify_dev_out_offset);

        if (k > 0u) {
            Q4_CHECK(cudaMemcpyAsync(
                dev_drafts, host_draft_tokens.data(), k * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream));
        }
        launch_dfly2_verify_greedy_from_logits(
            target_logits_bf16, dev_drafts, static_cast<int>(k), vocab_size,
            partial_vals, partial_ids, dev_target_ids, dev_out, stream);

        Dfly2VerifyDeviceOutput host_dev{};
        Q4_CHECK(cudaMemcpyAsync(
            &host_dev, dev_out, sizeof(Dfly2VerifyDeviceOutput), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));

        Dfly2VerifyResult res{};
        res.accepted_drafts = static_cast<size_t>(host_dev.accepted_drafts);
        res.emitted_count = static_cast<size_t>(host_dev.emitted_count);
        res.next_token = host_dev.next_token;
        for (size_t i = 0u; i < res.emitted_count && i < kDfly2BlockSize; ++i) {
            res.emitted_tokens[i] = host_dev.emitted_tokens[i];
        }
        return res;
    }

    // Fast GPU lossless stochastic verification when penalties are inactive and no host FP64
    // draft_probs table is available, avoiding a logits copy and a CPU loop.
    if (!penalties_active && draft_probs.empty() && workspace != nullptr) {
        const Dfly2WorkspaceLayout layout = plan_dfly2_workspace(std::max<size_t>(k, 1u));
        if (workspace_bytes >= layout.total_bytes) {
            if (u_accept.size() < k || u_sample.size() < k + 1u) {
                throw std::invalid_argument("run_dfly2_verify_gpu: insufficient uniform samples");
            }
            auto* base = static_cast<std::byte*>(workspace);
            auto* dev_drafts = reinterpret_cast<int32_t*>(base + layout.dev_draft_tokens_offset);
            auto* dev_meta = reinterpret_cast<Dfly2DraftMetaSlab*>(base + layout.meta_slab_offset);
            auto* dev_out = reinterpret_cast<Dfly2VerifyDeviceOutput*>(base + layout.verify_dev_out_offset);

            Dfly2DraftMetaSlab host_meta{};
            for (size_t i = 0u; i < k; ++i) host_meta.verify_u_accept[i] = u_accept[i];
            for (size_t i = 0u; i <= k; ++i) host_meta.verify_u_sample[i] = u_sample[i];

            if (k > 0u) {
                Q4_CHECK(cudaMemcpyAsync(
                    dev_drafts, host_draft_tokens.data(), k * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream));
            }
            Q4_CHECK(cudaMemcpyAsync(
                dev_meta, &host_meta, sizeof(Dfly2DraftMetaSlab), cudaMemcpyHostToDevice, stream));

            launch_dfly2_verify_stochastic_gpu(
                target_logits_bf16, dev_drafts, nullptr, cfg,
                dev_meta->verify_u_accept, dev_meta->verify_u_sample,
                static_cast<int>(k), vocab_size, workspace, workspace_bytes,
                dev_out, nullptr, nullptr, stream, nullptr);

            Dfly2VerifyDeviceOutput host_dev{};
            Q4_CHECK(cudaMemcpyAsync(
                &host_dev, dev_out, sizeof(Dfly2VerifyDeviceOutput), cudaMemcpyDeviceToHost, stream));
            Q4_CHECK(cudaStreamSynchronize(stream));

            Dfly2VerifyResult res{};
            res.accepted_drafts = static_cast<size_t>(host_dev.accepted_drafts);
            res.emitted_count = static_cast<size_t>(host_dev.emitted_count);
            res.next_token = host_dev.next_token;
            for (size_t i = 0u; i < res.emitted_count && i < kDfly2BlockSize; ++i) {
                res.emitted_tokens[i] = host_dev.emitted_tokens[i];
            }
            return res;
        }
    }

    // Fallback for penalized verification or explicit host FP64 draft_probs: exact CPU FP64 path.
    const size_t total_elems = (k + 1u) * static_cast<size_t>(vocab_size);
    std::vector<uint16_t> host_logits(total_elems);
    Q4_CHECK(cudaMemcpyAsync(
        host_logits.data(), target_logits_bf16, total_elems * sizeof(uint16_t),
        cudaMemcpyDeviceToHost, stream));
    Q4_CHECK(cudaStreamSynchronize(stream));

    if (!draft_probs.empty()) {
        return dfly2_verify_stochastic_full_cpu(
            host_logits, draft_probs, host_draft_tokens, cfg, u_accept, u_sample,
            static_cast<size_t>(vocab_size), prompt_ids, output_ids);
    }
    return dfly2_verify_stochastic_delta_cpu(
        host_logits, host_draft_tokens, cfg, u_accept, u_sample,
        static_cast<size_t>(vocab_size), prompt_ids, output_ids);
}

#endif // defined(__CUDACC__)

} // namespace q4::engine::hy41
