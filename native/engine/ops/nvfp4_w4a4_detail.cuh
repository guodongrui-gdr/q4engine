#pragma once

// =============================================================================
// SM120 Blackwell Native NVFP4 W4A4 Kernels & Deterministic cuBLASLt Engine
// Included by native/engine/ops/nvfp4_w4a4.cu.
//
// Implements:
//   1. swizzle_nvfp4_scales_128x4         - Load-time 128x4 SF swizzle packer
//   2. quantize_bf16_to_nvfp4_swizzled    - BF16 -> FP4 E2M1 + swizzled UE4M3 SF
//   3. fused_swiglu_quantize_nvfp4_swizzled - Fused SwiGLU -> FP4 + swizzled SF
//   4. warmup_nvfp4_w4a4_lt               - Pre-warm deterministic cuBLASLt cache
//   5. nvfp4_gemm_w4a4_prequant           - SM120 NVFP4 W4A4 Tensor Core GEMM
//   6. nvfp4_gemm_w4a4                    - Convenience quantize + W4A4 TC GEMM
//   7. nvfp4_mlp_w4a4_fused[_prequant]    - End-to-end W4A4 SwiGLU MLP
//
// SASS red-line guarantees:
//   STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0 (strict FP32 accumulation).
// =============================================================================

#include "engine/ops/nvfp4_gemm.hpp"
#include "engine/ops/nvfp4_lt_runtime.hpp"
#include "cuda.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace q4::engine {
namespace nvfp4_w4a4_detail {

// -----------------------------------------------------------------------------
// Device-local fallback for 2-float {alpha, beta} when caller provides
// lt_workspace == nullptr or < 256 bytes in DEVICE pointer mode.
// Zero cudaMalloc => zero leak under compute-sanitizer --leak-check full.
// -----------------------------------------------------------------------------
__device__ float g_nvfp4_alpha_beta_fallback[2];

// -----------------------------------------------------------------------------
// Exact SM120 Blackwell FP32 <-> FP8 E4M3FN & FP32 -> FP4 E2M1 PTX Primitives
// -----------------------------------------------------------------------------
// Native SM120 PTX FP32 -> FP8 E4M3FN (supported on both compute_120 and compute_120a/f).
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_rn(float v) {
    uint16_t packed = 0u;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
        : "=h"(packed)
        : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
}

// Branchless IEEE RTNE saturating FP32 -> FP4 E2M1 nibble (bit-exact to cvt.rn.satfinite.e2m1x2.f32).
__device__ __forceinline__ uint32_t f32_to_fp4_nibble_sw(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) {
        return 7u; // NaN -> positive MAXNORM, matching SM120 hardware CVT
    }
    const float ax = __uint_as_float(abs_bits);
    const uint32_t sign = (bits >> 28) & 8u;
    const uint32_t mag =
        static_cast<uint32_t>(ax > 0.25f) +
        static_cast<uint32_t>(ax >= 0.75f) +
        static_cast<uint32_t>(ax > 1.25f) +
        static_cast<uint32_t>(ax >= 1.75f) +
        static_cast<uint32_t>(ax > 2.5f) +
        static_cast<uint32_t>(ax >= 3.5f) +
        static_cast<uint32_t>(ax > 5.0f);
    return sign | mag;
}

// Pack 8 FP32 values into 1 uint32_t (4 bytes = 8 FP4 E2M1 nibbles: lo=even, hi=odd).
__device__ __forceinline__ uint32_t f32x8_to_fp4x8_u32(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    uint32_t out = 0u;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
#else
    const uint32_t b0 = f32_to_fp4_nibble_sw(v0) | (f32_to_fp4_nibble_sw(v1) << 4);
    const uint32_t b1 = f32_to_fp4_nibble_sw(v2) | (f32_to_fp4_nibble_sw(v3) << 4);
    const uint32_t b2 = f32_to_fp4_nibble_sw(v4) | (f32_to_fp4_nibble_sw(v5) << 4);
    const uint32_t b3 = f32_to_fp4_nibble_sw(v6) | (f32_to_fp4_nibble_sw(v7) << 4);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

__device__ __forceinline__ float2 unpack_bf16x2_to_f32x2(uint32_t packed) {
    __nv_bfloat162 b2;
    b2 = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// Quantize 16 FP32 values (as 8 float2 pairs) with global scale safe_g2 -> (uint2 fp4x16, uint8_t sf_bits).
__device__ __forceinline__ void quantize_block16_regs(
    float2 p0, float2 p1, float2 p2, float2 p3,
    float2 p4, float2 p5, float2 p6, float2 p7,
    float safe_g2,
    uint2& out_fp4_u2,
    uint8_t& out_sf_bits) {
    float amax = fmaxf(fabsf(p0.x), fabsf(p0.y));
    amax = fmaxf(amax, fmaxf(fabsf(p1.x), fabsf(p1.y)));
    amax = fmaxf(amax, fmaxf(fabsf(p2.x), fabsf(p2.y)));
    amax = fmaxf(amax, fmaxf(fabsf(p3.x), fabsf(p3.y)));
    amax = fmaxf(amax, fmaxf(fabsf(p4.x), fabsf(p4.y)));
    amax = fmaxf(amax, fmaxf(fabsf(p5.x), fabsf(p5.y)));
    amax = fmaxf(amax, fmaxf(fabsf(p6.x), fabsf(p6.y)));
    amax = fmaxf(amax, fmaxf(fabsf(p7.x), fabsf(p7.y)));

    uint8_t sf_bits = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        const float raw_sf = fminf(
            fmaxf(amax / (kNvfp4MaxVal * safe_g2), kNvfp4MinBlockScale),
            kNvfp8E4M3MaxVal);
        sf_bits = f32_to_fp8_e4m3_rn(raw_sf);
        const float sf_q = nvfp4_detail::cvt_e4m3_to_f32_dev(sf_bits);
        if (sf_q > 0.0f) {
            inv_s = 1.0f / (sf_q * safe_g2);
        }
    }
    out_sf_bits = sf_bits;
    out_fp4_u2.x = f32x8_to_fp4x8_u32(
        p0.x * inv_s, p0.y * inv_s, p1.x * inv_s, p1.y * inv_s,
        p2.x * inv_s, p2.y * inv_s, p3.x * inv_s, p3.y * inv_s);
    out_fp4_u2.y = f32x8_to_fp4x8_u32(
        p4.x * inv_s, p4.y * inv_s, p5.x * inv_s, p5.y * inv_s,
        p6.x * inv_s, p6.y * inv_s, p7.x * inv_s, p7.y * inv_s);
}

__device__ __forceinline__ void load_bf16_block16(
    const __nv_bfloat16* ptr,
    float2& p0, float2& p1, float2& p2, float2& p3,
    float2& p4, float2& p5, float2& p6, float2& p7) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        p0 = unpack_bf16x2_to_f32x2(v0.x);
        p1 = unpack_bf16x2_to_f32x2(v0.y);
        p2 = unpack_bf16x2_to_f32x2(v0.z);
        p3 = unpack_bf16x2_to_f32x2(v0.w);
        p4 = unpack_bf16x2_to_f32x2(v1.x);
        p5 = unpack_bf16x2_to_f32x2(v1.y);
        p6 = unpack_bf16x2_to_f32x2(v1.z);
        p7 = unpack_bf16x2_to_f32x2(v1.w);
    } else {
        p0 = make_float2(__bfloat162float(ptr[0]),  __bfloat162float(ptr[1]));
        p1 = make_float2(__bfloat162float(ptr[2]),  __bfloat162float(ptr[3]));
        p2 = make_float2(__bfloat162float(ptr[4]),  __bfloat162float(ptr[5]));
        p3 = make_float2(__bfloat162float(ptr[6]),  __bfloat162float(ptr[7]));
        p4 = make_float2(__bfloat162float(ptr[8]),  __bfloat162float(ptr[9]));
        p5 = make_float2(__bfloat162float(ptr[10]), __bfloat162float(ptr[11]));
        p6 = make_float2(__bfloat162float(ptr[12]), __bfloat162float(ptr[13]));
        p7 = make_float2(__bfloat162float(ptr[14]), __bfloat162float(ptr[15]));
    }
}

__device__ __forceinline__ void store_fp4_block16(uint8_t* dst, uint2 val) {
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst) = val;
    } else {
        dst[0] = static_cast<uint8_t>(val.x & 0xFFu);
        dst[1] = static_cast<uint8_t>((val.x >> 8) & 0xFFu);
        dst[2] = static_cast<uint8_t>((val.x >> 16) & 0xFFu);
        dst[3] = static_cast<uint8_t>((val.x >> 24) & 0xFFu);
        dst[4] = static_cast<uint8_t>(val.y & 0xFFu);
        dst[5] = static_cast<uint8_t>((val.y >> 8) & 0xFFu);
        dst[6] = static_cast<uint8_t>((val.y >> 16) & 0xFFu);
        dst[7] = static_cast<uint8_t>((val.y >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ void store_sf_quad_u32(uint8_t* dst_aligned4, uint32_t packed4) {
    if ((reinterpret_cast<uintptr_t>(dst_aligned4) & 3u) == 0u) {
        *reinterpret_cast<uint32_t*>(dst_aligned4) = packed4;
    } else {
        dst_aligned4[0] = static_cast<uint8_t>(packed4 & 0xFFu);
        dst_aligned4[1] = static_cast<uint8_t>((packed4 >> 8) & 0xFFu);
        dst_aligned4[2] = static_cast<uint8_t>((packed4 >> 16) & 0xFFu);
        dst_aligned4[3] = static_cast<uint8_t>((packed4 >> 24) & 0xFFu);
    }
}

// Pack 4 consecutive k-block scale bytes from a 4-thread quad (lane & 3 == 0..3) into uint32_t.
// All 32 threads in the warp MUST execute this call unconditionally.
__device__ __forceinline__ uint32_t warp_pack_sf_quad(uint8_t my_sf) {
    const uint32_t b0 = static_cast<uint32_t>(my_sf);
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b0, 3);
    // For lanes with (lane & 3) == 0: b0=lane+0, b1=lane+1, b2=lane+2, b3=lane+3.
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// -----------------------------------------------------------------------------
// 1. Load-Time Blackwell 128x4 SF Swizzle Kernel
//    1 warp (32 threads) packs one complete 128x4 (512-byte) tile into 32
//    contiguous uint4 (128-bit) global stores with free tail zero-padding.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t load_linear_sf_quad(
    const uint8_t* scale_linear,
    size_t row,
    size_t k_block_base,
    size_t n,
    size_t k_blocks) {
    if (row >= n) {
        return 0u;
    }
    const uint8_t* row_ptr = scale_linear + row * k_blocks + k_block_base;
    if (k_block_base + 4u <= k_blocks &&
        (reinterpret_cast<uintptr_t>(row_ptr) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t*>(row_ptr);
    }
    uint32_t w = 0u;
    if (k_block_base + 0u < k_blocks) w |= static_cast<uint32_t>(row_ptr[0]);
    if (k_block_base + 1u < k_blocks) w |= static_cast<uint32_t>(row_ptr[1]) << 8;
    if (k_block_base + 2u < k_blocks) w |= static_cast<uint32_t>(row_ptr[2]) << 16;
    if (k_block_base + 3u < k_blocks) w |= static_cast<uint32_t>(row_ptr[3]) << 24;
    return w;
}

__global__ void swizzle_nvfp4_scales_128x4_kernel(
    const uint8_t* __restrict__ scale_linear,
    uint8_t* __restrict__ scale_swizzled,
    size_t n,
    size_t k_blocks,
    size_t m_tiles,
    size_t k_tiles) {
    const size_t total_tiles = m_tiles * k_tiles;
    const size_t warp_id = (static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5)) +
                           (static_cast<size_t>(threadIdx.x) >> 5);
    const size_t lane = static_cast<size_t>(threadIdx.x) & 31u;
    const size_t grid_warps = static_cast<size_t>(gridDim.x) * (blockDim.x >> 5);

    const bool aligned16 = (reinterpret_cast<uintptr_t>(scale_swizzled) & 15u) == 0u;

    for (size_t tile_idx = warp_id; tile_idx < total_tiles; tile_idx += grid_warps) {
        const size_t tile_m = tile_idx / k_tiles;
        const size_t tile_k = tile_idx - tile_m * k_tiles;
        const size_t row_base = (tile_m << 7) + lane;
        const size_t k_base = tile_k << 2;

        uint4 packed;
        packed.x = load_linear_sf_quad(scale_linear, row_base + 0u,  k_base, n, k_blocks);
        packed.y = load_linear_sf_quad(scale_linear, row_base + 32u, k_base, n, k_blocks);
        packed.z = load_linear_sf_quad(scale_linear, row_base + 64u, k_base, n, k_blocks);
        packed.w = load_linear_sf_quad(scale_linear, row_base + 96u, k_base, n, k_blocks);

        const size_t dst_vec_idx = (tile_idx << 5) + lane;
        if (aligned16) {
            reinterpret_cast<uint4*>(scale_swizzled)[dst_vec_idx] = packed;
        } else {
            uint8_t* dst = scale_swizzled + (dst_vec_idx << 4);
            store_sf_quad_u32(dst + 0,  packed.x);
            store_sf_quad_u32(dst + 4,  packed.y);
            store_sf_quad_u32(dst + 8,  packed.z);
            store_sf_quad_u32(dst + 12, packed.w);
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Global Amax Reduction Kernels (DynamicPerTensor, CUDA-Graph Safe)
//    Stores max(|v|) / 2688.0f via unsigned int atomicMax on non-negative FP32
//    (IEEE 754 monotonicity guarantees bit-exact max(a/c, b/c) == max(a,b)/c).
// -----------------------------------------------------------------------------
__global__ void reduce_amax_bf16_global_scale_kernel(
    const __nv_bfloat16* __restrict__ x,
    size_t total_elems,
    float* __restrict__ out_global_scale_dev) {
    __shared__ float smem[8]; // 256 threads = 8 warps
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float local_max = 0.0f;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (total_elems & 7u) == 0u) {
        const size_t total_v8 = total_elems >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        for (size_t i = gid; i < total_v8; i += stride) {
            const uint4 v = xv[i];
            const float2 f0 = unpack_bf16x2_to_f32x2(v.x);
            const float2 f1 = unpack_bf16x2_to_f32x2(v.y);
            const float2 f2 = unpack_bf16x2_to_f32x2(v.z);
            const float2 f3 = unpack_bf16x2_to_f32x2(v.w);
            local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f3.x), fabsf(f3.y)));
        }
    } else {
        for (size_t i = gid; i < total_elems; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(x[i])));
        }
    }

    local_max = warp_reduce_max_f32(local_max);
    if ((tid & 31u) == 0u) {
        smem[tid >> 5] = local_max;
    }
    __syncthreads();

    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        v = warp_reduce_max_f32(v);
        if (tid == 0u && v > 0.0f) {
            const float gscale = v / kNvfp4GlobalScaleNum;
            atomicMax(reinterpret_cast<unsigned int*>(out_global_scale_dev),
                      __float_as_uint(gscale));
        }
    }
}

__global__ void reduce_amax_swiglu_global_scale_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    size_t m,
    size_t intermediate_size,
    float* __restrict__ out_global_scale_dev) {
    __shared__ float smem[8];
    const size_t tid = static_cast<size_t>(threadIdx.x);
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float local_max = 0.0f;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u) &&
                           ((intermediate_size & 7u) == 0u);
    if (aligned16) {
        const size_t v8_per_row = intermediate_size >> 3;
        const size_t total_v8 = m * v8_per_row;
        for (size_t idx = gid; idx < total_v8; idx += stride) {
            const size_t row = idx / v8_per_row;
            const size_t col_v8 = idx - row * v8_per_row;
            const __nv_bfloat16* row_ptr = gate_up + row * (intermediate_size << 1);
            const uint4 gv = reinterpret_cast<const uint4*>(row_ptr)[col_v8];
            const uint4 uv = reinterpret_cast<const uint4*>(row_ptr + intermediate_size)[col_v8];
            const float2 g0 = unpack_bf16x2_to_f32x2(gv.x);
            const float2 u0 = unpack_bf16x2_to_f32x2(uv.x);
            const float2 g1 = unpack_bf16x2_to_f32x2(gv.y);
            const float2 u1 = unpack_bf16x2_to_f32x2(uv.y);
            const float2 g2 = unpack_bf16x2_to_f32x2(gv.z);
            const float2 u2 = unpack_bf16x2_to_f32x2(uv.z);
            const float2 g3 = unpack_bf16x2_to_f32x2(gv.w);
            const float2 u3 = unpack_bf16x2_to_f32x2(uv.w);
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g0.x, u0.x)),
                                               fabsf(silu_mul_f32(g0.y, u0.y))));
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g1.x, u1.x)),
                                               fabsf(silu_mul_f32(g1.y, u1.y))));
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g2.x, u2.x)),
                                               fabsf(silu_mul_f32(g2.y, u2.y))));
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g3.x, u3.x)),
                                               fabsf(silu_mul_f32(g3.y, u3.y))));
        }
    } else {
        const size_t total = m * intermediate_size;
        for (size_t idx = gid; idx < total; idx += stride) {
            const size_t row = idx / intermediate_size;
            const size_t col = idx - row * intermediate_size;
            const __nv_bfloat16* row_ptr = gate_up + row * (intermediate_size << 1);
            const float g = __bfloat162float(row_ptr[col]);
            const float u = __bfloat162float(row_ptr[intermediate_size + col]);
            local_max = fmaxf(local_max, fabsf(silu_mul_f32(g, u)));
        }
    }

    local_max = warp_reduce_max_f32(local_max);
    if ((tid & 31u) == 0u) {
        smem[tid >> 5] = local_max;
    }
    __syncthreads();

    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        v = warp_reduce_max_f32(v);
        if (tid == 0u && v > 0.0f) {
            const float gscale = v / kNvfp4GlobalScaleNum;
            atomicMax(reinterpret_cast<unsigned int*>(out_global_scale_dev),
                      __float_as_uint(gscale));
        }
    }
}

// -----------------------------------------------------------------------------
// 3. BF16 -> NVFP4 Quantize + 128x4 Swizzle Kernels
// -----------------------------------------------------------------------------
// StaticPerTensor (kReadGlobalFromDev=false) & DynamicPerTensor (kReadGlobalFromDev=true).
// Grid: x = ceil(k_blocks_padded / 256), y = m_padded; Block: 256 threads.
// All threads in a warp execute warp_pack_sf_quad unconditionally (zero warp divergence!).
template <bool kReadGlobalFromDev>
__global__ void quantize_bf16_to_nvfp4_swizzled_tensor_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ global_scale_dev,
    size_t m,
    size_t k,
    size_t k_blocks,
    size_t k_blocks_padded,
    float static_input_scale) {
    const size_t row = static_cast<size_t>(blockIdx.y);
    const size_t b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (!kReadGlobalFromDev && global_scale_dev != nullptr &&
        blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        global_scale_dev[0] = static_input_scale;
    }

    const float g2 = kReadGlobalFromDev ? global_scale_dev[0] : static_input_scale;
    const float safe_g2 = (g2 > 1e-30f) ? g2 : (1e-12f / kNvfp4GlobalScaleNum);

    uint8_t sf_bits = 0u;
    if (row < m && b < k_blocks) {
        float2 p0, p1, p2, p3, p4, p5, p6, p7;
        load_bf16_block16(x + row * k + (b << 4), p0, p1, p2, p3, p4, p5, p6, p7);
        uint2 fp4_u2;
        quantize_block16_regs(p0, p1, p2, p3, p4, p5, p6, p7, safe_g2, fp4_u2, sf_bits);
        store_fp4_block16(out_fp4 + row * (k >> 1) + (b << 3), fp4_u2);
    }

    const uint32_t packed_sf = warp_pack_sf_quad(sf_bits);
    if ((threadIdx.x & 3u) == 0u && b < k_blocks_padded) {
        const size_t dst_off = nvfp4_swizzled_sf_offset(row, b, k_blocks_padded);
        store_sf_quad_u32(out_scale_swizzled + dst_off, packed_sf);
    }
}

// DynamicPerToken: 1-pass per-CTA row amax + quantize + 128x4 swizzle.
// Grid: x = m_padded; Block: 256 threads. Padded rows [m, m_padded) cleanly zero-padded.
__global__ void quantize_bf16_to_nvfp4_swizzled_pertoken_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_global_scale_dev,
    size_t m,
    size_t k,
    size_t k_blocks,
    size_t k_blocks_padded) {
    __shared__ float smem[8];
    __shared__ float s_safe_g2;

    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t tid = static_cast<size_t>(threadIdx.x);

    if (row >= m) {
        for (size_t b = tid * 4u; b < k_blocks_padded; b += static_cast<size_t>(blockDim.x) * 4u) {
            const size_t dst_off = nvfp4_swizzled_sf_offset(row, b, k_blocks_padded);
            store_sf_quad_u32(out_scale_swizzled + dst_off, 0u);
        }
        return;
    }

    const __nv_bfloat16* row_x = x + row * k;
    float local_max = 0.0f;
    if ((reinterpret_cast<uintptr_t>(row_x) & 15u) == 0u && (k & 7u) == 0u) {
        const size_t v8_count = k >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(row_x);
        for (size_t i = tid; i < v8_count; i += blockDim.x) {
            const uint4 v = xv[i];
            const float2 f0 = unpack_bf16x2_to_f32x2(v.x);
            const float2 f1 = unpack_bf16x2_to_f32x2(v.y);
            const float2 f2 = unpack_bf16x2_to_f32x2(v.z);
            const float2 f3 = unpack_bf16x2_to_f32x2(v.w);
            local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f3.x), fabsf(f3.y)));
        }
    } else {
        for (size_t i = tid; i < k; i += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(row_x[i])));
        }
    }

    local_max = warp_reduce_max_f32(local_max);
    if ((tid & 31u) == 0u) {
        smem[tid >> 5] = local_max;
    }
    __syncthreads();

    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        v = warp_reduce_max_f32(v);
        if (tid == 0u) {
            const float g2 = v / kNvfp4GlobalScaleNum;
            out_global_scale_dev[row] = g2;
            s_safe_g2 = (g2 > 1e-30f) ? g2 : (1e-12f / kNvfp4GlobalScaleNum);
        }
    }
    __syncthreads();

    const float safe_g2 = s_safe_g2;
    uint8_t* row_fp4 = out_fp4 + row * (k >> 1);
    const size_t k_loop_end =
        ((k_blocks_padded + static_cast<size_t>(blockDim.x) - 1u) / static_cast<size_t>(blockDim.x)) *
        static_cast<size_t>(blockDim.x);
    for (size_t b = tid; b < k_loop_end; b += blockDim.x) {
        uint8_t sf_bits = 0u;
        if (b < k_blocks) {
            float2 p0, p1, p2, p3, p4, p5, p6, p7;
            load_bf16_block16(row_x + (b << 4), p0, p1, p2, p3, p4, p5, p6, p7);
            uint2 fp4_u2;
            quantize_block16_regs(p0, p1, p2, p3, p4, p5, p6, p7, safe_g2, fp4_u2, sf_bits);
            store_fp4_block16(row_fp4 + (b << 3), fp4_u2);
        }
        const uint32_t packed_sf = warp_pack_sf_quad(sf_bits);
        if ((tid & 3u) == 0u && b < k_blocks_padded) {
            const size_t dst_off = nvfp4_swizzled_sf_offset(row, b, k_blocks_padded);
            store_sf_quad_u32(out_scale_swizzled + dst_off, packed_sf);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Fused SwiGLU -> NVFP4 Quantize + 128x4 Swizzle Kernels
//    Eliminates intermediate [M, I] BF16 DRAM round-trip before MLP down_proj!
// -----------------------------------------------------------------------------
template <bool kReadGlobalFromDev>
__global__ void fused_swiglu_quantize_nvfp4_swizzled_tensor_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ global_scale_dev,
    size_t m,
    size_t intermediate_size,
    size_t k_blocks,
    size_t k_blocks_padded,
    float static_input_scale) {
    const size_t row = static_cast<size_t>(blockIdx.y);
    const size_t b = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (!kReadGlobalFromDev && global_scale_dev != nullptr &&
        blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        global_scale_dev[0] = static_input_scale;
    }

    const float g2 = kReadGlobalFromDev ? global_scale_dev[0] : static_input_scale;
    const float safe_g2 = (g2 > 1e-30f) ? g2 : (1e-12f / kNvfp4GlobalScaleNum);

    uint8_t sf_bits = 0u;
    if (row < m && b < k_blocks) {
        const __nv_bfloat16* gate_ptr = gate_up + row * (intermediate_size << 1) + (b << 4);
        const __nv_bfloat16* up_ptr = gate_ptr + intermediate_size;
        float2 g0, g1, g2v, g3, g4, g5, g6, g7;
        float2 u0, u1, u2, u3, u4, u5, u6, u7;
        load_bf16_block16(gate_ptr, g0, g1, g2v, g3, g4, g5, g6, g7);
        load_bf16_block16(up_ptr,   u0, u1, u2,  u3, u4, u5, u6, u7);

        const float2 p0 = make_float2(silu_mul_f32(g0.x, u0.x),   silu_mul_f32(g0.y, u0.y));
        const float2 p1 = make_float2(silu_mul_f32(g1.x, u1.x),   silu_mul_f32(g1.y, u1.y));
        const float2 p2 = make_float2(silu_mul_f32(g2v.x, u2.x),  silu_mul_f32(g2v.y, u2.y));
        const float2 p3 = make_float2(silu_mul_f32(g3.x, u3.x),   silu_mul_f32(g3.y, u3.y));
        const float2 p4 = make_float2(silu_mul_f32(g4.x, u4.x),   silu_mul_f32(g4.y, u4.y));
        const float2 p5 = make_float2(silu_mul_f32(g5.x, u5.x),   silu_mul_f32(g5.y, u5.y));
        const float2 p6 = make_float2(silu_mul_f32(g6.x, u6.x),   silu_mul_f32(g6.y, u6.y));
        const float2 p7 = make_float2(silu_mul_f32(g7.x, u7.x),   silu_mul_f32(g7.y, u7.y));

        uint2 fp4_u2;
        quantize_block16_regs(p0, p1, p2, p3, p4, p5, p6, p7, safe_g2, fp4_u2, sf_bits);
        store_fp4_block16(out_fp4 + row * (intermediate_size >> 1) + (b << 3), fp4_u2);
    }

    const uint32_t packed_sf = warp_pack_sf_quad(sf_bits);
    if ((threadIdx.x & 3u) == 0u && b < k_blocks_padded) {
        const size_t dst_off = nvfp4_swizzled_sf_offset(row, b, k_blocks_padded);
        store_sf_quad_u32(out_scale_swizzled + dst_off, packed_sf);
    }
}

__global__ void fused_swiglu_quantize_nvfp4_swizzled_pertoken_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_scale_swizzled,
    float* __restrict__ out_global_scale_dev,
    size_t m,
    size_t intermediate_size,
    size_t k_blocks,
    size_t k_blocks_padded) {
    __shared__ float smem[8];
    __shared__ float s_safe_g2;

    const size_t row = static_cast<size_t>(blockIdx.x);
    const size_t tid = static_cast<size_t>(threadIdx.x);

    if (row >= m) {
        for (size_t b = tid * 4u; b < k_blocks_padded; b += static_cast<size_t>(blockDim.x) * 4u) {
            const size_t dst_off = nvfp4_swizzled_sf_offset(row, b, k_blocks_padded);
            store_sf_quad_u32(out_scale_swizzled + dst_off, 0u);
        }
        return;
    }

    const __nv_bfloat16* row_gate = gate_up + row * (intermediate_size << 1);
    const __nv_bfloat16* row_up = row_gate + intermediate_size;

    float local_max = 0.0f;
    if ((reinterpret_cast<uintptr_t>(row_gate) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(row_up) & 15u) == 0u &&
        (intermediate_size & 7u) == 0u) {
        const size_t v8_count = intermediate_size >> 3;
        const uint4* gv_ptr = reinterpret_cast<const uint4*>(row_gate);
        const uint4* uv_ptr = reinterpret_cast<const uint4*>(row_up);
        for (size_t i = tid; i < v8_count; i += blockDim.x) {
            const uint4 gv = gv_ptr[i];
            const uint4 uv = uv_ptr[i];
            const float2 g0 = unpack_bf16x2_to_f32x2(gv.x);
            const float2 u0 = unpack_bf16x2_to_f32x2(uv.x);
            const float2 g1 = unpack_bf16x2_to_f32x2(gv.y);
            const float2 u1 = unpack_bf16x2_to_f32x2(uv.y);
            const float2 g2 = unpack_bf16x2_to_f32x2(gv.z);
            const float2 u2 = unpack_bf16x2_to_f32x2(uv.z);
            const float2 g3 = unpack_bf16x2_to_f32x2(gv.w);
            const float2 u3 = unpack_bf16x2_to_f32x2(uv.w);
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g0.x, u0.x)),
                                               fabsf(silu_mul_f32(g0.y, u0.y))));
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g1.x, u1.x)),
                                               fabsf(silu_mul_f32(g1.y, u1.y))));
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g2.x, u2.x)),
                                               fabsf(silu_mul_f32(g2.y, u2.y))));
            local_max = fmaxf(local_max, fmaxf(fabsf(silu_mul_f32(g3.x, u3.x)),
                                               fabsf(silu_mul_f32(g3.y, u3.y))));
        }
    } else {
        for (size_t i = tid; i < intermediate_size; i += blockDim.x) {
            const float g = __bfloat162float(row_gate[i]);
            const float u = __bfloat162float(row_up[i]);
            local_max = fmaxf(local_max, fabsf(silu_mul_f32(g, u)));
        }
    }

    local_max = warp_reduce_max_f32(local_max);
    if ((tid & 31u) == 0u) {
        smem[tid >> 5] = local_max;
    }
    __syncthreads();

    if (tid < 32u) {
        float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        v = warp_reduce_max_f32(v);
        if (tid == 0u) {
            const float g2 = v / kNvfp4GlobalScaleNum;
            out_global_scale_dev[row] = g2;
            s_safe_g2 = (g2 > 1e-30f) ? g2 : (1e-12f / kNvfp4GlobalScaleNum);
        }
    }
    __syncthreads();

    const float safe_g2 = s_safe_g2;
    uint8_t* row_fp4 = out_fp4 + row * (intermediate_size >> 1);
    const size_t k_loop_end =
        ((k_blocks_padded + static_cast<size_t>(blockDim.x) - 1u) / static_cast<size_t>(blockDim.x)) *
        static_cast<size_t>(blockDim.x);
    for (size_t b = tid; b < k_loop_end; b += blockDim.x) {
        uint8_t sf_bits = 0u;
        if (b < k_blocks) {
            float2 g0, g1, g2v, g3, g4, g5, g6, g7;
            float2 u0, u1, u2, u3, u4, u5, u6, u7;
            load_bf16_block16(row_gate + (b << 4), g0, g1, g2v, g3, g4, g5, g6, g7);
            load_bf16_block16(row_up + (b << 4),   u0, u1, u2,  u3, u4, u5, u6, u7);

            const float2 p0 = make_float2(silu_mul_f32(g0.x, u0.x),  silu_mul_f32(g0.y, u0.y));
            const float2 p1 = make_float2(silu_mul_f32(g1.x, u1.x),  silu_mul_f32(g1.y, u1.y));
            const float2 p2 = make_float2(silu_mul_f32(g2v.x, u2.x), silu_mul_f32(g2v.y, u2.y));
            const float2 p3 = make_float2(silu_mul_f32(g3.x, u3.x),  silu_mul_f32(g3.y, u3.y));
            const float2 p4 = make_float2(silu_mul_f32(g4.x, u4.x),  silu_mul_f32(g4.y, u4.y));
            const float2 p5 = make_float2(silu_mul_f32(g5.x, u5.x),  silu_mul_f32(g5.y, u5.y));
            const float2 p6 = make_float2(silu_mul_f32(g6.x, u6.x),  silu_mul_f32(g6.y, u6.y));
            const float2 p7 = make_float2(silu_mul_f32(g7.x, u7.x),  silu_mul_f32(g7.y, u7.y));

            uint2 fp4_u2;
            quantize_block16_regs(p0, p1, p2, p3, p4, p5, p6, p7, safe_g2, fp4_u2, sf_bits);
            store_fp4_block16(row_fp4 + (b << 3), fp4_u2);
        }
        const uint32_t packed_sf = warp_pack_sf_quad(sf_bits);
        if ((tid & 3u) == 0u && b < k_blocks_padded) {
            const size_t dst_off = nvfp4_swizzled_sf_offset(row, b, k_blocks_padded);
            store_sf_quad_u32(out_scale_swizzled + dst_off, packed_sf);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Epilogue / Alpha Helpers for Device-Scalar & DynamicPerToken W4A4 GEMM
// -----------------------------------------------------------------------------
__global__ void prepare_device_alpha_beta_kernel(
    const float* __restrict__ a_global_scale_dev,
    float weight_scale_2,
    float* __restrict__ out_alpha_beta_dev) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_alpha_beta_dev[0] = a_global_scale_dev[0] * weight_scale_2;
        out_alpha_beta_dev[1] = 0.0f;
    }
}

__global__ void apply_row_scale_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ row_scales,
    size_t m,
    size_t n) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    if ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u && (n & 7u) == 0u) {
        const size_t v8_per_row = n >> 3;
        const size_t total_v8 = m * v8_per_row;
        uint4* yv = reinterpret_cast<uint4*>(y);
        for (size_t idx = tid; idx < total_v8; idx += stride) {
            const size_t row = idx / v8_per_row;
            const float s = row_scales[row];
            const uint4 v = yv[idx];
            const float2 f0 = unpack_bf16x2_to_f32x2(v.x);
            const float2 f1 = unpack_bf16x2_to_f32x2(v.y);
            const float2 f2 = unpack_bf16x2_to_f32x2(v.z);
            const float2 f3 = unpack_bf16x2_to_f32x2(v.w);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * s, f0.y * s);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * s, f1.y * s);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * s, f2.y * s);
            const __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * s, f3.y * s);
            uint4 out;
            out.x = *reinterpret_cast<const uint32_t*>(&b0);
            out.y = *reinterpret_cast<const uint32_t*>(&b1);
            out.z = *reinterpret_cast<const uint32_t*>(&b2);
            out.w = *reinterpret_cast<const uint32_t*>(&b3);
            yv[idx] = out;
        }
    } else {
        const size_t total = m * n;
        for (size_t idx = tid; idx < total; idx += stride) {
            const size_t row = idx / n;
            const float s = row_scales[row];
            y[idx] = __float2bfloat16(__bfloat162float(y[idx]) * s);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Deterministic Cached cuBLASLt NVFP4 W4A4 Runtime (CUDA-Graph Safe)
//    - Uses stack-allocated cublasLtMatmulDescOpaque_t per call (zero mutex/alloc
//      on scale-pointer updates, 100% thread-safe and capture-safe).
//    - Enforces strict FP32 accumulation (CUBLAS_COMPUTE_32F, NONE or COMPUTE_TYPE
//      reduction only).
// -----------------------------------------------------------------------------
struct Nvfp4LtCacheKey {
    int device = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    size_t ws_bucket = 0;

    bool operator==(const Nvfp4LtCacheKey& o) const noexcept {
        return device == o.device && m == o.m && n == o.n && k == o.k &&
               ws_bucket == o.ws_bucket;
    }
};

struct Nvfp4LtCacheKeyHash {
    size_t operator()(const Nvfp4LtCacheKey& key) const noexcept {
        size_t h = static_cast<size_t>(key.device) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<size_t>(key.m) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.n) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(key.k) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= key.ws_bucket + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct Nvfp4LtCacheEntry {
    cublasLtMatrixLayout_t layout_a = nullptr; // W: [K, N] col-major, CUDA_R_4F_E2M1
    cublasLtMatrixLayout_t layout_b = nullptr; // X: [K, M] col-major, CUDA_R_4F_E2M1
    cublasLtMatrixLayout_t layout_c = nullptr; // Y: [N, M] col-major, CUDA_R_16BF
    cublasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
    bool valid = false;

    ~Nvfp4LtCacheEntry() {
        if (layout_c != nullptr) cublasLtMatrixLayoutDestroy(layout_c);
        if (layout_b != nullptr) cublasLtMatrixLayoutDestroy(layout_b);
        if (layout_a != nullptr) cublasLtMatrixLayoutDestroy(layout_a);
    }
};

struct Nvfp4LtRuntime {
    std::mutex mu;
    std::unordered_map<Nvfp4LtCacheKey, std::unique_ptr<Nvfp4LtCacheEntry>, Nvfp4LtCacheKeyHash> cache;
};

// Intentionally leaked on process exit so CUDA driver teardown never races static destructors.
inline Nvfp4LtRuntime& nvfp4_lt_runtime() {
    static Nvfp4LtRuntime* g_rt = new Nvfp4LtRuntime();
    return *g_rt;
}

using nvfp4_detail::get_or_create_nvfp4_lt_handle;

// Workspace buckets leave 256B headroom so Static (ws) and DynamicPerTensor (ws - 256)
// share the exact same pre-warmed cache entry.
inline constexpr size_t kNvfp4LtWsBuckets[] = {
    (size_t{32} << 20) - 256u,
    (size_t{16} << 20) - 256u,
    (size_t{8} << 20) - 256u,
    (size_t{4} << 20) - 256u,
    (size_t{2} << 20) - 256u,
    (size_t{1} << 20) - 256u,
    0u
};

inline constexpr size_t nvfp4_lt_ws_bucket(size_t avail_ws) noexcept {
    for (size_t b : kNvfp4LtWsBuckets) {
        if (avail_ws >= b) {
            return b;
        }
    }
    return 0u;
}

inline bool nvfp4_stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(stream, &status);
    if (err != cudaSuccess) {
        return true;
    }
    return status != cudaStreamCaptureStatusNone;
}

inline cublasStatus_t init_nvfp4_matmul_desc(
    cublasLtMatmulDescOpaque_t* desc_opaque,
    const void* w_scale_swizzled,
    const void* a_scale_swizzled,
    cublasLtPointerMode_t ptr_mode) noexcept {
    cublasStatus_t st = cublasLtMatmulDescInit(desc_opaque, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return st;

    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    const cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;

    st = cublasLtMatmulDescSetAttribute(desc_opaque, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasLtMatmulDescSetAttribute(desc_opaque, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasLtMatmulDescSetAttribute(desc_opaque, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasLtMatmulDescSetAttribute(desc_opaque, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasLtMatmulDescSetAttribute(desc_opaque, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_swizzled, sizeof(w_scale_swizzled));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasLtMatmulDescSetAttribute(desc_opaque, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_swizzled, sizeof(a_scale_swizzled));
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasLtMatmulDescSetAttribute(desc_opaque, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode));
    return st;
}

inline const Nvfp4LtCacheEntry* lookup_nvfp4_lt_entry(
    int device, int m, int n, int k, size_t avail_ws, size_t exact_bucket) {
    Nvfp4LtRuntime& rt = nvfp4_lt_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    auto it = rt.cache.find(Nvfp4LtCacheKey{device, m, n, k, exact_bucket});
    if (it != rt.cache.end()) {
        return it->second.get();
    }
    for (size_t b : kNvfp4LtWsBuckets) {
        if (b == exact_bucket) continue;
        auto it2 = rt.cache.find(Nvfp4LtCacheKey{device, m, n, k, b});
        if (it2 != rt.cache.end() && it2->second->valid &&
            it2->second->workspace_bytes <= avail_ws) {
            return it2->second.get();
        }
    }
    return nullptr;
}

inline std::unique_ptr<Nvfp4LtCacheEntry> build_nvfp4_lt_entry(
    cublasLtHandle_t lt, int m, int n, int k, size_t ws_budget) {
    auto entry = std::make_unique<Nvfp4LtCacheEntry>();

    // Column-major transpose identity: Y_col[N, M] = W_col[K, N]^T @ X_col[K, M].
    if (cublasLtMatrixLayoutCreate(&entry->layout_a, CUDA_R_4F_E2M1,
                                   static_cast<uint64_t>(k), static_cast<uint64_t>(n),
                                   static_cast<int64_t>(k)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&entry->layout_b, CUDA_R_4F_E2M1,
                                   static_cast<uint64_t>(k), static_cast<uint64_t>(m),
                                   static_cast<int64_t>(k)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&entry->layout_c, CUDA_R_16BF,
                                   static_cast<uint64_t>(n), static_cast<uint64_t>(m),
                                   static_cast<int64_t>(n)) != CUBLAS_STATUS_SUCCESS) {
        return entry;
    }

    // cuBLASLt requires non-null aligned scale pointers on desc during heuristic query.
    const void* dummy_sf = reinterpret_cast<const void*>(uintptr_t{0x1000});
    cublasLtMatmulDescOpaque_t desc_opaque{};
    if (init_nvfp4_matmul_desc(&desc_opaque, dummy_sf, dummy_sf, CUBLASLT_POINTER_MODE_HOST) !=
        CUBLAS_STATUS_SUCCESS) {
        return entry;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        return entry;
    }
    const uint64_t max_ws = static_cast<uint64_t>(ws_budget);
    const uint32_t red_mask =
        CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &max_ws, sizeof(max_ws)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &red_mask, sizeof(red_mask)) != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        return entry;
    }

    std::array<cublasLtMatmulHeuristicResult_t, 16> results{};
    int returned = 0;
    const cublasStatus_t h_st = cublasLtMatmulAlgoGetHeuristic(
        lt, &desc_opaque, entry->layout_a, entry->layout_b,
        entry->layout_c, entry->layout_c, pref,
        static_cast<int>(results.size()), results.data(), &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    if (h_st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
        return entry;
    }

    // Deterministically select the top strict-FP32 heuristic fitting ws_budget (zero live autotune).
    for (int i = 0; i < returned; ++i) {
        if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
        if (results[i].workspaceSize > ws_budget) continue;
        uint32_t red_scheme = 0u;
        size_t sz = 0u;
        if (cublasLtMatmulAlgoConfigGetAttribute(
                &results[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                &red_scheme, sizeof(red_scheme), &sz) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        if (red_scheme != CUBLASLT_REDUCTION_SCHEME_NONE &&
            red_scheme != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) {
            continue;
        }
        entry->algo = results[i].algo;
        entry->workspace_bytes = results[i].workspaceSize;
        entry->valid = true;
        return entry;
    }
    return entry;
}

inline const Nvfp4LtCacheEntry* get_or_build_nvfp4_lt_entry(
    int device, int m, int n, int k, size_t avail_ws, bool allow_create) {
    const size_t bucket = nvfp4_lt_ws_bucket(avail_ws);
    if (const Nvfp4LtCacheEntry* cached = lookup_nvfp4_lt_entry(device, m, n, k, avail_ws, bucket)) {
        return cached;
    }
    cublasLtHandle_t lt = ::q4::engine::get_shared_cublas_lt_handle(device, allow_create);
    if (lt == nullptr) {
        return nullptr;
    }
    auto built = build_nvfp4_lt_entry(lt, m, n, k, bucket);
    Nvfp4LtRuntime& rt = nvfp4_lt_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    auto [it, inserted] = rt.cache.emplace(Nvfp4LtCacheKey{device, m, n, k, bucket}, std::move(built));
    return it->second.get();
}

} // namespace nvfp4_w4a4_detail

// =============================================================================
// Public API Implementations (namespace q4::engine)
// =============================================================================

void swizzle_nvfp4_scales_128x4(
    const uint8_t* scale_linear,
    uint8_t* scale_swizzled,
    int n,
    int k,
    cudaStream_t stream) {
    if (n <= 0 || k <= 0) {
        return;
    }
    if (scale_linear == nullptr || scale_swizzled == nullptr) {
        throw std::invalid_argument("swizzle_nvfp4_scales_128x4: null pointer");
    }
    if ((k % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument("swizzle_nvfp4_scales_128x4: k must be a multiple of 16");
    }

    const size_t rows = static_cast<size_t>(n);
    const size_t k_blocks = static_cast<size_t>(k / kNvfp4BlockSize);
    const size_t m_tiles = nvfp4_swizzled_sf_rows(rows) >> 7;
    const size_t k_tiles = nvfp4_swizzled_sf_k_blocks(static_cast<size_t>(k)) >> 2;
    const size_t total_tiles = m_tiles * k_tiles;

    constexpr int kThreads = 128; // 4 warps = 4 tiles per CTA
    constexpr size_t kWarpsPerBlock = kThreads / 32;
    const size_t blocks = std::min<size_t>(
        (total_tiles + kWarpsPerBlock - 1u) / kWarpsPerBlock, size_t{65535});

    nvfp4_w4a4_detail::swizzle_nvfp4_scales_128x4_kernel<<<
        static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
        scale_linear, scale_swizzled, rows, k_blocks, m_tiles, k_tiles);
    Q4_CHECK(cudaGetLastError());
}

void quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_scale_swizzled,
    float* out_global_scale_dev,
    int m,
    int k,
    float static_input_scale,
    Nvfp4ActScaleMode scale_mode,
    cudaStream_t stream) {
    if (m <= 0 || k <= 0) {
        return;
    }
    if (x == nullptr || out_fp4 == nullptr || out_scale_swizzled == nullptr) {
        throw std::invalid_argument("quantize_bf16_to_nvfp4_swizzled: null pointer");
    }
    if ((k % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument("quantize_bf16_to_nvfp4_swizzled: k must be a multiple of 16");
    }

    const size_t rows = static_cast<size_t>(m);
    const size_t cols = static_cast<size_t>(k);
    const size_t m_padded = nvfp4_swizzled_sf_rows(rows);
    const size_t k_blocks = cols / static_cast<size_t>(kNvfp4BlockSize);
    const size_t k_blocks_padded = nvfp4_swizzled_sf_k_blocks(cols);

    constexpr int kThreads = 256;

    if (scale_mode == Nvfp4ActScaleMode::DynamicPerToken) {
        if (out_global_scale_dev == nullptr) {
            throw std::invalid_argument(
                "quantize_bf16_to_nvfp4_swizzled: DynamicPerToken requires out_global_scale_dev");
        }
        nvfp4_w4a4_detail::quantize_bf16_to_nvfp4_swizzled_pertoken_kernel<<<
            static_cast<unsigned int>(m_padded), kThreads, 0, stream>>>(
            x, out_fp4, out_scale_swizzled, out_global_scale_dev,
            rows, cols, k_blocks, k_blocks_padded);
        Q4_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(
        static_cast<unsigned int>((k_blocks_padded + kThreads - 1u) / kThreads),
        static_cast<unsigned int>(m_padded));

    if (scale_mode == Nvfp4ActScaleMode::DynamicPerTensor) {
        if (out_global_scale_dev == nullptr) {
            throw std::invalid_argument(
                "quantize_bf16_to_nvfp4_swizzled: DynamicPerTensor requires out_global_scale_dev");
        }
        Q4_CHECK(cudaMemsetAsync(out_global_scale_dev, 0, sizeof(float), stream));
        const size_t total_elems = rows * cols;
        const size_t work_items = ((total_elems & 7u) == 0u) ? (total_elems >> 3) : total_elems;
        const size_t max_red_blocks =
            static_cast<size_t>(std::max(1, q4_get_device_sm_count(kSm120DefaultSms)) * 2);
        const unsigned int red_blocks = static_cast<unsigned int>(
            std::min<size_t>((work_items + kThreads - 1u) / kThreads, max_red_blocks));
        nvfp4_w4a4_detail::reduce_amax_bf16_global_scale_kernel<<<
            std::max(red_blocks, 1u), kThreads, 0, stream>>>(
            x, total_elems, out_global_scale_dev);
        Q4_CHECK(cudaGetLastError());

        nvfp4_w4a4_detail::quantize_bf16_to_nvfp4_swizzled_tensor_kernel<true><<<
            grid, kThreads, 0, stream>>>(
            x, out_fp4, out_scale_swizzled, out_global_scale_dev,
            rows, cols, k_blocks, k_blocks_padded, 0.0f);
        Q4_CHECK(cudaGetLastError());
        return;
    }

    // StaticPerTensor: single-pass kernel
    nvfp4_w4a4_detail::quantize_bf16_to_nvfp4_swizzled_tensor_kernel<false><<<
        grid, kThreads, 0, stream>>>(
        x, out_fp4, out_scale_swizzled, out_global_scale_dev,
        rows, cols, k_blocks, k_blocks_padded, static_input_scale);
    Q4_CHECK(cudaGetLastError());
}

void fused_swiglu_quantize_nvfp4_swizzled(
    const __nv_bfloat16* gate_up,
    uint8_t* out_fp4,
    uint8_t* out_scale_swizzled,
    float* out_global_scale_dev,
    int m,
    int intermediate_size,
    float static_input_scale,
    Nvfp4ActScaleMode scale_mode,
    cudaStream_t stream) {
    if (m <= 0 || intermediate_size <= 0) {
        return;
    }
    if (gate_up == nullptr || out_fp4 == nullptr || out_scale_swizzled == nullptr) {
        throw std::invalid_argument("fused_swiglu_quantize_nvfp4_swizzled: null pointer");
    }
    if ((intermediate_size % kNvfp4BlockSize) != 0) {
        throw std::invalid_argument(
            "fused_swiglu_quantize_nvfp4_swizzled: intermediate_size must be a multiple of 16");
    }

    const size_t rows = static_cast<size_t>(m);
    const size_t inter = static_cast<size_t>(intermediate_size);
    const size_t m_padded = nvfp4_swizzled_sf_rows(rows);
    const size_t k_blocks = inter / static_cast<size_t>(kNvfp4BlockSize);
    const size_t k_blocks_padded = nvfp4_swizzled_sf_k_blocks(inter);

    constexpr int kThreads = 256;

    if (scale_mode == Nvfp4ActScaleMode::DynamicPerToken) {
        if (out_global_scale_dev == nullptr) {
            throw std::invalid_argument(
                "fused_swiglu_quantize_nvfp4_swizzled: DynamicPerToken requires out_global_scale_dev");
        }
        nvfp4_w4a4_detail::fused_swiglu_quantize_nvfp4_swizzled_pertoken_kernel<<<
            static_cast<unsigned int>(m_padded), kThreads, 0, stream>>>(
            gate_up, out_fp4, out_scale_swizzled, out_global_scale_dev,
            rows, inter, k_blocks, k_blocks_padded);
        Q4_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(
        static_cast<unsigned int>((k_blocks_padded + kThreads - 1u) / kThreads),
        static_cast<unsigned int>(m_padded));

    if (scale_mode == Nvfp4ActScaleMode::DynamicPerTensor) {
        if (out_global_scale_dev == nullptr) {
            throw std::invalid_argument(
                "fused_swiglu_quantize_nvfp4_swizzled: DynamicPerTensor requires out_global_scale_dev");
        }
        Q4_CHECK(cudaMemsetAsync(out_global_scale_dev, 0, sizeof(float), stream));
        const size_t total_elems = rows * inter;
        const size_t work_items = ((inter & 7u) == 0u) ? (total_elems >> 3) : total_elems;
        const size_t max_red_blocks =
            static_cast<size_t>(std::max(1, q4_get_device_sm_count(kSm120DefaultSms)) * 2);
        const unsigned int red_blocks = static_cast<unsigned int>(
            std::min<size_t>((work_items + kThreads - 1u) / kThreads, max_red_blocks));
        nvfp4_w4a4_detail::reduce_amax_swiglu_global_scale_kernel<<<
            std::max(red_blocks, 1u), kThreads, 0, stream>>>(
            gate_up, rows, inter, out_global_scale_dev);
        Q4_CHECK(cudaGetLastError());

        nvfp4_w4a4_detail::fused_swiglu_quantize_nvfp4_swizzled_tensor_kernel<true><<<
            grid, kThreads, 0, stream>>>(
            gate_up, out_fp4, out_scale_swizzled, out_global_scale_dev,
            rows, inter, k_blocks, k_blocks_padded, 0.0f);
        Q4_CHECK(cudaGetLastError());
        return;
    }

    // StaticPerTensor: single-pass fused SwiGLU + quantize + swizzle
    nvfp4_w4a4_detail::fused_swiglu_quantize_nvfp4_swizzled_tensor_kernel<false><<<
        grid, kThreads, 0, stream>>>(
        gate_up, out_fp4, out_scale_swizzled, out_global_scale_dev,
        rows, inter, k_blocks, k_blocks_padded, static_input_scale);
    Q4_CHECK(cudaGetLastError());
}

bool warmup_nvfp4_w4a4_lt(
    int m,
    int n,
    int k,
    size_t lt_workspace_bytes,
    cudaStream_t stream) {
    (void)stream;
    if (m <= 0 || n <= 0 || k <= 0 || (n % 16) != 0 || (k % 32) != 0) {
        return false;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return false;
    }
    const nvfp4_w4a4_detail::Nvfp4LtCacheEntry* entry =
        nvfp4_w4a4_detail::get_or_build_nvfp4_lt_entry(
            device, m, n, k, lt_workspace_bytes, /*allow_create=*/true);
    return entry != nullptr && entry->valid;
}

void nvfp4_gemm_w4a4_prequant(
    const uint8_t* a_fp4,
    const uint8_t* a_scale_swizzled,
    const float* a_global_scale_dev,
    float a_global_scale_host,
    Nvfp4ActScaleMode scale_mode,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y,
    int m,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    cudaStream_t stream,
    int num_sms) {
    (void)num_sms;
    if (m <= 0 || w.rows == 0 || w.cols == 0) {
        return;
    }
    if (a_fp4 == nullptr || a_scale_swizzled == nullptr ||
        w.data == nullptr || y == nullptr) {
        throw std::invalid_argument("nvfp4_gemm_w4a4_prequant: null pointer");
    }
    const int n = static_cast<int>(w.rows);
    const int k = static_cast<int>(w.cols);
    if ((n % 16) != 0 || (k % 32) != 0) {
        throw std::invalid_argument(
            "nvfp4_gemm_w4a4_prequant: requires n % 16 == 0 and k % 32 == 0");
    }

    const bool use_device_alpha =
        (scale_mode == Nvfp4ActScaleMode::DynamicPerTensor) ||
        (scale_mode == Nvfp4ActScaleMode::StaticPerTensor && a_global_scale_dev != nullptr);

    if (use_device_alpha && a_global_scale_dev == nullptr) {
        throw std::invalid_argument(
            "nvfp4_gemm_w4a4_prequant: DynamicPerTensor requires a_global_scale_dev");
    }
    if (scale_mode == Nvfp4ActScaleMode::DynamicPerToken && a_global_scale_dev == nullptr) {
        throw std::invalid_argument(
            "nvfp4_gemm_w4a4_prequant: DynamicPerToken requires a_global_scale_dev");
    }

    // SM120a Native mxf4nvf4 Small-M Fast Path (M = 1..32):
    // Fuses DynamicPerToken row scaling,
    // eliminates prepare_device_alpha_beta_kernel, and is 100% CUDA-Graph capture safe.
    if (m <= nvfp4_detail::kMxf4SmallmMaxM) {
        const bool use_w_sw =
            (w.scale == nullptr) || ((reinterpret_cast<uintptr_t>(w.scale) & 3u) != 0u);
        if (nvfp4_detail::launch_mxf4_smallm_gemm(
                a_fp4, a_scale_swizzled, /*x_sf_swizzled=*/true,
                a_global_scale_dev, a_global_scale_host, scale_mode,
                w, use_w_sw, y, m,
                lt_workspace, lt_workspace_bytes, stream,
                /*pdl_wait=*/false, /*pdl_trigger=*/false)) {
            Q4_CHECK(cudaGetLastError());
            return;
        }
    }

    if (w.scale_swizzled == nullptr) {
        throw std::invalid_argument("nvfp4_gemm_w4a4_prequant: null w.scale_swizzled");
    }

    // Align caller workspace to 256B and optionally carve 256B for {alpha_dev, beta_dev}.
    uint8_t* ws_ptr = nullptr;
    size_t ws_avail = 0u;
    if (lt_workspace != nullptr && lt_workspace_bytes > 0u) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(lt_workspace);
        const uintptr_t aligned = nvfp4_align_up(static_cast<size_t>(raw), 256u);
        const size_t pad = static_cast<size_t>(aligned - raw);
        if (lt_workspace_bytes > pad) {
            ws_ptr = reinterpret_cast<uint8_t*>(aligned);
            ws_avail = lt_workspace_bytes - pad;
        }
    }

    float* alpha_beta_dev = nullptr;
    if (use_device_alpha) {
        if (ws_ptr != nullptr && ws_avail >= 256u) {
            alpha_beta_dev = reinterpret_cast<float*>(ws_ptr);
            ws_ptr += 256u;
            ws_avail -= 256u;
        } else {
            Q4_CHECK(cudaGetSymbolAddress(
                reinterpret_cast<void**>(&alpha_beta_dev),
                nvfp4_w4a4_detail::g_nvfp4_alpha_beta_fallback));
        }
        nvfp4_w4a4_detail::prepare_device_alpha_beta_kernel<<<1, 1, 0, stream>>>(
            a_global_scale_dev, w.weight_scale_2, alpha_beta_dev);
        Q4_CHECK(cudaGetLastError());
    }

    int device = 0;
    Q4_CHECK(cudaGetDevice(&device));
    const bool capturing = nvfp4_w4a4_detail::nvfp4_stream_is_capturing(stream);
    cublasLtHandle_t lt = get_shared_cublas_lt_handle(device, !capturing);
    if (lt == nullptr) {
        throw std::runtime_error(
            "nvfp4_gemm_w4a4_prequant: cuBLASLt handle not initialized (call warmup_nvfp4_w4a4_lt before graph capture)");
    }

    const nvfp4_w4a4_detail::Nvfp4LtCacheEntry* entry =
        nvfp4_w4a4_detail::get_or_build_nvfp4_lt_entry(
            device, m, n, k, ws_avail, !capturing);
    if (entry == nullptr || !entry->valid || entry->workspace_bytes > ws_avail) {
        throw std::runtime_error(
            "nvfp4_gemm_w4a4_prequant: no valid strict-FP32 cuBLASLt NVFP4 algorithm for shape (" +
            std::to_string(m) + ", " + std::to_string(n) + ", " + std::to_string(k) + ")");
    }

    const cublasLtPointerMode_t ptr_mode =
        use_device_alpha ? CUBLASLT_POINTER_MODE_DEVICE : CUBLASLT_POINTER_MODE_HOST;

    cublasLtMatmulDescOpaque_t desc_opaque{};
    Q4_CHECK(nvfp4_w4a4_detail::init_nvfp4_matmul_desc(
        &desc_opaque, w.scale_swizzled, a_scale_swizzled, ptr_mode));

    float alpha_host = 0.0f;
    float beta_host = 0.0f;
    const void* p_alpha = nullptr;
    const void* p_beta = nullptr;
    if (use_device_alpha) {
        p_alpha = alpha_beta_dev;
        p_beta = alpha_beta_dev + 1;
    } else if (scale_mode == Nvfp4ActScaleMode::DynamicPerToken) {
        alpha_host = w.weight_scale_2;
        beta_host = 0.0f;
        p_alpha = &alpha_host;
        p_beta = &beta_host;
    } else {
        alpha_host = a_global_scale_host * w.weight_scale_2;
        beta_host = 0.0f;
        p_alpha = &alpha_host;
        p_beta = &beta_host;
    }

    Q4_CHECK(cublasLtMatmul(
        lt,
        &desc_opaque,
        p_alpha,
        w.data, entry->layout_a,
        a_fp4, entry->layout_b,
        p_beta,
        y, entry->layout_c,
        y, entry->layout_c,
        &entry->algo,
        (entry->workspace_bytes > 0u) ? static_cast<void*>(ws_ptr) : nullptr,
        (entry->workspace_bytes > 0u) ? ws_avail : 0u,
        stream));

    if (scale_mode == Nvfp4ActScaleMode::DynamicPerToken) {
        constexpr int kThreads = 256;
        const size_t rows = static_cast<size_t>(m);
        const size_t cols = static_cast<size_t>(n);
        const size_t work_items = ((cols & 7u) == 0u) ? (rows * (cols >> 3)) : (rows * cols);
        const size_t max_scale_blocks =
            static_cast<size_t>(std::max(1, q4_get_device_sm_count(kSm120DefaultSms)) * 4);
        const unsigned int blocks = static_cast<unsigned int>(
            std::min<size_t>((work_items + kThreads - 1u) / kThreads, max_scale_blocks));
        nvfp4_w4a4_detail::apply_row_scale_bf16_kernel<<<
            std::max(blocks, 1u), kThreads, 0, stream>>>(
            y, a_global_scale_dev, rows, cols);
        Q4_CHECK(cudaGetLastError());
    }
}

void nvfp4_gemm_w4a4(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w,
    __nv_bfloat16* y,
    int m,
    Nvfp4ActScaleMode scale_mode,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int num_sms) {
    if (m <= 0 || w.rows == 0 || w.cols == 0) {
        return;
    }
    if (x == nullptr || w.data == nullptr || w.scale_swizzled == nullptr ||
        y == nullptr || workspace == nullptr) {
        throw std::invalid_argument("nvfp4_gemm_w4a4: null pointer");
    }
    const size_t rows = static_cast<size_t>(m);
    const size_t cols = w.cols;
    if ((cols % static_cast<size_t>(kNvfp4BlockSize)) != 0u) {
        throw std::invalid_argument("nvfp4_gemm_w4a4: k must be a multiple of 16");
    }

    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = nvfp4_align_up(static_cast<size_t>(raw), 256u);
    const size_t pad = static_cast<size_t>(aligned - raw);

    const size_t a_fp4_bytes = nvfp4_align_up(rows * (cols >> 1), 256u);
    const size_t a_sf_bytes = nvfp4_align_up(nvfp4_swizzled_sf_size(rows, cols), 256u);
    const size_t a_gscale_bytes = nvfp4_align_up(std::max<size_t>(rows, 1u) * sizeof(float) + 256u, 256u);
    const size_t min_needed = pad + a_fp4_bytes + a_sf_bytes + a_gscale_bytes;
    if (workspace_bytes < min_needed) {
        throw std::invalid_argument("nvfp4_gemm_w4a4: workspace too small");
    }

    uint8_t* base = reinterpret_cast<uint8_t*>(aligned);
    uint8_t* a_fp4 = base;
    uint8_t* a_sf = a_fp4 + a_fp4_bytes;
    float* a_gscale = reinterpret_cast<float*>(a_sf + a_sf_bytes);
    void* lt_ws = reinterpret_cast<void*>(a_sf + a_sf_bytes + a_gscale_bytes);
    const size_t lt_ws_bytes = workspace_bytes - min_needed;

    Nvfp4ActScaleMode eff_mode = scale_mode;
    if (eff_mode == Nvfp4ActScaleMode::StaticPerTensor && w.input_scale <= 0.0f) {
        eff_mode = Nvfp4ActScaleMode::DynamicPerTensor;
    }

    if (eff_mode == Nvfp4ActScaleMode::StaticPerTensor) {
        quantize_bf16_to_nvfp4_swizzled(
            x, a_fp4, a_sf, /*out_global_scale_dev=*/nullptr,
            m, static_cast<int>(cols), w.input_scale, eff_mode, stream);
        nvfp4_gemm_w4a4_prequant(
            a_fp4, a_sf, /*a_global_scale_dev=*/nullptr, w.input_scale,
            eff_mode, w, y, m, lt_ws, lt_ws_bytes, stream, num_sms);
    } else {
        quantize_bf16_to_nvfp4_swizzled(
            x, a_fp4, a_sf, a_gscale,
            m, static_cast<int>(cols), 0.0f, eff_mode, stream);
        nvfp4_gemm_w4a4_prequant(
            a_fp4, a_sf, a_gscale, 0.0f,
            eff_mode, w, y, m, lt_ws, lt_ws_bytes, stream, num_sms);
    }
}

namespace nvfp4_w4a4_detail {

inline bool try_launch_mxf4_mlp_smallm(
    const uint8_t* a_fp4,
    const uint8_t* a_sf,
    bool a_sf_swizzled,
    const float* a_gs_dev,
    float a_static_scale,
    Nvfp4ActScaleMode gu_mode,
    Nvfp4ActScaleMode eff_down_mode,
    const Nvfp4WeightView& w_gate_up,
    const Nvfp4WeightView& w_down,
    __nv_bfloat16* y,
    int m,
    uint8_t* rem_ws,
    size_t rem_bytes,
    cudaStream_t stream,
    bool bf16_round_before_swiglu,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    const size_t rows = static_cast<size_t>(m);
    const size_t inter = w_down.cols;
    const bool use_w_sw =
        (w_gate_up.scale == nullptr) || (w_down.scale == nullptr) ||
        ((reinterpret_cast<uintptr_t>(w_gate_up.scale) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_down.scale) & 3u) != 0u);

    // Case 1A: StaticPerTensor Down -> 2-kernel PDL-chained GateUp+SwiGLU->NVFP4 + Down.
    if (eff_down_mode == Nvfp4ActScaleMode::StaticPerTensor && w_down.input_scale > 0.0f) {
        const size_t inter_fp4_sf_need = rows * (inter >> 1) + rows * (inter >> 4) + 32u;
        if (rem_bytes >= inter_fp4_sf_need) {
            if (nvfp4_detail::launch_mxf4_smallm_mlp_fused(
                    a_fp4, a_sf, a_sf_swizzled,
                    a_gs_dev, a_static_scale, gu_mode,
                    w_gate_up, w_down, use_w_sw, y, m,
                    rem_ws, rem_bytes, stream,
                    bf16_round_before_swiglu, pdl_wait, pdl_trigger)) {
                Q4_CHECK(cudaGetLastError());
                return true;
            }
        }
    }

    // Case 1B: Dynamic Down -> fused GateUp+SwiGLU->BF16 [m, I] + Down W4A4.
    const size_t inter_bf16_bytes = nvfp4_align_up(rows * inter * sizeof(__nv_bfloat16), 256u);
    const size_t down_ws_min = nvfp4_w4a4_workspace_bytes(rows, inter, 0u);
    if (rem_bytes >= inter_bf16_bytes + down_ws_min) {
        auto* inter_bf16 = reinterpret_cast<__nv_bfloat16*>(rem_ws);
        void* down_ws = rem_ws + inter_bf16_bytes;
        const size_t down_ws_bytes = rem_bytes - inter_bf16_bytes;
        if (nvfp4_detail::launch_mxf4_smallm_fused_gate_up_swiglu_bf16(
                a_fp4, a_sf, a_sf_swizzled,
                a_gs_dev, a_static_scale, gu_mode,
                w_gate_up, use_w_sw, inter_bf16, m, stream,
                bf16_round_before_swiglu, pdl_wait, /*pdl_trigger=*/false)) {
            Q4_CHECK(cudaGetLastError());
            nvfp4_gemm_w4a4(
                inter_bf16, w_down, y, m, eff_down_mode,
                down_ws, down_ws_bytes, stream, num_sms);
            return true;
        }
    }
    return false;
}

inline void run_mlp_swiglu_down_w4a4(
    const __nv_bfloat16* gu_bf16,
    const Nvfp4WeightView& w_down,
    __nv_bfloat16* y,
    int m,
    size_t inter,
    Nvfp4ActScaleMode eff_down_mode,
    uint8_t* down_ws,
    size_t down_ws_bytes,
    cudaStream_t stream,
    int num_sms) {
    const size_t rows = static_cast<size_t>(m);
    const size_t d_fp4_bytes = nvfp4_align_up(rows * (inter >> 1), 256u);
    const size_t d_sf_bytes = nvfp4_align_up(nvfp4_swizzled_sf_size(rows, inter), 256u);
    const size_t d_gs_bytes = nvfp4_align_up(std::max<size_t>(rows, 1u) * sizeof(float) + 256u, 256u);
    uint8_t* d_fp4 = down_ws;
    uint8_t* d_sf = d_fp4 + d_fp4_bytes;
    float* d_gs = reinterpret_cast<float*>(d_sf + d_sf_bytes);
    void* lt_ws = d_sf + d_sf_bytes + d_gs_bytes;
    const size_t lt_ws_bytes = down_ws_bytes - (d_fp4_bytes + d_sf_bytes + d_gs_bytes);

    const bool is_static = (eff_down_mode == Nvfp4ActScaleMode::StaticPerTensor);
    float* gs_out = is_static ? nullptr : d_gs;
    const float static_scale = is_static ? w_down.input_scale : 0.0f;
    fused_swiglu_quantize_nvfp4_swizzled(
        gu_bf16, d_fp4, d_sf, gs_out, m, static_cast<int>(inter),
        static_scale, eff_down_mode, stream);
    nvfp4_gemm_w4a4_prequant(
        d_fp4, d_sf, gs_out, static_scale, eff_down_mode,
        w_down, y, m, lt_ws, lt_ws_bytes, stream, num_sms);
}

} // namespace nvfp4_w4a4_detail

void nvfp4_mlp_w4a4_fused(
    const __nv_bfloat16* x,
    const Nvfp4WeightView& w_gate_up,
    const Nvfp4WeightView& w_down,
    __nv_bfloat16* y,
    int m,
    Nvfp4ActScaleMode gate_up_scale_mode,
    Nvfp4ActScaleMode down_scale_mode,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool bf16_round_before_swiglu,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    (void)pdl_wait;
    if (m <= 0 || w_gate_up.rows == 0 || w_gate_up.cols == 0 ||
        w_down.rows == 0 || w_down.cols == 0) {
        return;
    }
    if (x == nullptr || w_gate_up.data == nullptr || w_down.data == nullptr ||
        y == nullptr || workspace == nullptr) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused: null pointer");
    }
    const size_t rows = static_cast<size_t>(m);
    const size_t hidden = w_gate_up.cols;
    const size_t inter = w_down.cols;
    if (w_gate_up.rows != inter * 2u || w_down.rows != hidden) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused: mismatched GateUp/Down dimensions");
    }
    if ((hidden % static_cast<size_t>(kNvfp4BlockSize)) != 0u ||
        (inter % static_cast<size_t>(kNvfp4BlockSize)) != 0u) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused: hidden and inter must be mult of 16");
    }

    Nvfp4ActScaleMode eff_gu_mode = gate_up_scale_mode;
    if (eff_gu_mode == Nvfp4ActScaleMode::StaticPerTensor && w_gate_up.input_scale <= 0.0f) {
        eff_gu_mode = Nvfp4ActScaleMode::DynamicPerTensor;
    }
    Nvfp4ActScaleMode eff_down_mode = down_scale_mode;
    if (eff_down_mode == Nvfp4ActScaleMode::StaticPerTensor && w_down.input_scale <= 0.0f) {
        eff_down_mode = Nvfp4ActScaleMode::DynamicPerTensor;
    }

    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = nvfp4_align_up(static_cast<size_t>(raw), 256u);
    const size_t pad = static_cast<size_t>(aligned - raw);
    if (workspace_bytes <= pad) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused: workspace too small");
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(aligned);
    const size_t avail = workspace_bytes - pad;

    // Fast Path 1: SM120a M <= 32 custom mxf4nvf4 fused MLP (zero [m, 2*I] BF16 DRAM!)
    if (m <= nvfp4_detail::kMxf4SmallmMaxM && nvfp4_detail::mxf4_smallm_is_supported(stream)) {
        const size_t a_fp4_bytes = nvfp4_align_up(rows * (hidden >> 1), 256u);
        const size_t a_sf_bytes = nvfp4_align_up(nvfp4_swizzled_sf_size(rows, hidden), 256u);
        const size_t a_gscale_bytes =
            nvfp4_align_up(std::max<size_t>(rows, 1u) * sizeof(float) + 256u, 256u);
        const size_t quant_prefix = a_fp4_bytes + a_sf_bytes + a_gscale_bytes;

        if (avail > quant_prefix) {
            uint8_t* a_fp4 = base;
            uint8_t* a_sf = a_fp4 + a_fp4_bytes;
            float* a_gscale = reinterpret_cast<float*>(a_sf + a_sf_bytes);
            uint8_t* rem_ws = base + quant_prefix;
            const size_t rem_bytes = avail - quant_prefix;

            const bool is_static_gu = (eff_gu_mode == Nvfp4ActScaleMode::StaticPerTensor);
            float* a_gs_arg = is_static_gu ? nullptr : a_gscale;
            const float a_static_arg = is_static_gu ? w_gate_up.input_scale : 0.0f;

            const bool can_1a = (eff_down_mode == Nvfp4ActScaleMode::StaticPerTensor &&
                                 w_down.input_scale > 0.0f &&
                                 rem_bytes >= rows * (inter >> 1) + rows * (inter >> 4) + 32u);
            const bool can_1b = (rem_bytes >= nvfp4_align_up(rows * inter * sizeof(__nv_bfloat16), 256u) +
                                              nvfp4_w4a4_workspace_bytes(rows, inter, 0u));
            if (can_1a || can_1b) {
                quantize_bf16_to_nvfp4_swizzled(
                    x, a_fp4, a_sf, a_gs_arg,
                    m, static_cast<int>(hidden), a_static_arg, eff_gu_mode, stream);
                if (nvfp4_w4a4_detail::try_launch_mxf4_mlp_smallm(
                        a_fp4, a_sf, /*a_sf_swizzled=*/true,
                        a_gs_arg, a_static_arg, eff_gu_mode, eff_down_mode,
                        w_gate_up, w_down, y, m, rem_ws, rem_bytes, stream,
                        bf16_round_before_swiglu, /*pdl_wait=*/false, pdl_trigger, num_sms)) {
                    return;
                }
            }
        }
    }

    // General Path (M > 32 or fallback): GateUp W4A4 -> fused_swiglu_quantize -> Down W4A4
    const size_t gu_bf16_bytes = nvfp4_align_up(rows * (inter * 2u) * sizeof(__nv_bfloat16), 256u);
    const size_t max_k = std::max(hidden, inter);
    const size_t min_gemm_ws = nvfp4_w4a4_workspace_bytes(rows, max_k, 0u);
    if (avail < gu_bf16_bytes + min_gemm_ws) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused: workspace too small for fallback path");
    }
    auto* gu_bf16 = reinterpret_cast<__nv_bfloat16*>(base);
    uint8_t* gemm_ws = base + gu_bf16_bytes;
    const size_t gemm_ws_bytes = avail - gu_bf16_bytes;

    nvfp4_gemm_w4a4(x, w_gate_up, gu_bf16, m, eff_gu_mode, gemm_ws, gemm_ws_bytes, stream, num_sms);
    nvfp4_w4a4_detail::run_mlp_swiglu_down_w4a4(
        gu_bf16, w_down, y, m, inter, eff_down_mode, gemm_ws, gemm_ws_bytes, stream, num_sms);
}

void nvfp4_mlp_w4a4_fused_prequant(
    const uint8_t* a_fp4,
    const uint8_t* a_sf,
    bool a_sf_swizzled,
    const float* a_global_scale_dev,
    float a_global_scale_host,
    Nvfp4ActScaleMode gate_up_scale_mode,
    Nvfp4ActScaleMode down_scale_mode,
    const Nvfp4WeightView& w_gate_up,
    const Nvfp4WeightView& w_down,
    __nv_bfloat16* y,
    int m,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool bf16_round_before_swiglu,
    bool pdl_wait,
    bool pdl_trigger,
    int num_sms) {
    if (m <= 0 || w_gate_up.rows == 0 || w_gate_up.cols == 0 ||
        w_down.rows == 0 || w_down.cols == 0) {
        return;
    }
    if (a_fp4 == nullptr || a_sf == nullptr || w_gate_up.data == nullptr ||
        w_down.data == nullptr || y == nullptr || workspace == nullptr) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused_prequant: null pointer");
    }
    const size_t rows = static_cast<size_t>(m);
    const size_t hidden = w_gate_up.cols;
    const size_t inter = w_down.cols;
    if (w_gate_up.rows != inter * 2u || w_down.rows != hidden) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused_prequant: mismatched GateUp/Down dims");
    }
    if ((hidden % static_cast<size_t>(kNvfp4BlockSize)) != 0u ||
        (inter % static_cast<size_t>(kNvfp4BlockSize)) != 0u) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused_prequant: hidden/inter must be mult of 16");
    }

    Nvfp4ActScaleMode eff_down_mode = down_scale_mode;
    if (eff_down_mode == Nvfp4ActScaleMode::StaticPerTensor && w_down.input_scale <= 0.0f) {
        eff_down_mode = Nvfp4ActScaleMode::DynamicPerTensor;
    }

    const uintptr_t raw = reinterpret_cast<uintptr_t>(workspace);
    const uintptr_t aligned = nvfp4_align_up(static_cast<size_t>(raw), 256u);
    const size_t pad = static_cast<size_t>(aligned - raw);
    if (workspace_bytes <= pad) {
        throw std::invalid_argument("nvfp4_mlp_w4a4_fused_prequant: workspace too small");
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(aligned);
    const size_t avail = workspace_bytes - pad;

    // Fast Path 1: SM120a M <= 32 custom mxf4nvf4 fused MLP directly on pre-quantized X
    // (accepts linear OR swizzled a_sf, full PDL wait from fused PreFFNorm->NVFP4!)
    if (m <= nvfp4_detail::kMxf4SmallmMaxM && nvfp4_detail::mxf4_smallm_is_supported(stream) &&
        nvfp4_w4a4_detail::try_launch_mxf4_mlp_smallm(
            a_fp4, a_sf, a_sf_swizzled,
            a_global_scale_dev, a_global_scale_host, gate_up_scale_mode, eff_down_mode,
            w_gate_up, w_down, y, m, base, avail, stream,
            bf16_round_before_swiglu, pdl_wait, pdl_trigger, num_sms)) {
        return;
    }

    // General Path (M > 32 or fallback): auto-swizzle a_sf if linear, then W4A4 GateUp ->
    // fused_swiglu_quantize_nvfp4_swizzled -> W4A4 Down.
    const size_t gu_bf16_bytes = nvfp4_align_up(rows * (inter * 2u) * sizeof(__nv_bfloat16), 256u);
    const size_t sw_tmp_bytes = a_sf_swizzled
        ? 0u
        : nvfp4_align_up(nvfp4_swizzled_sf_size(rows, hidden), 256u);
    const size_t d_fp4_bytes = nvfp4_align_up(rows * (inter >> 1), 256u);
    const size_t d_sf_bytes = nvfp4_align_up(nvfp4_swizzled_sf_size(rows, inter), 256u);
    const size_t d_gs_bytes = nvfp4_align_up(std::max<size_t>(rows, 1u) * sizeof(float) + 256u, 256u);
    const size_t down_prefix = d_fp4_bytes + d_sf_bytes + d_gs_bytes;
    if (avail < gu_bf16_bytes + std::max(sw_tmp_bytes, down_prefix)) {
        throw std::invalid_argument(
            "nvfp4_mlp_w4a4_fused_prequant: workspace too small for fallback path");
    }

    auto* gu_bf16 = reinterpret_cast<__nv_bfloat16*>(base);
    uint8_t* rest = base + gu_bf16_bytes;
    const size_t rest_bytes = avail - gu_bf16_bytes;

    const uint8_t* a_sf_sw = a_sf;
    void* gu_lt_ws = rest;
    size_t gu_lt_ws_bytes = rest_bytes;
    if (!a_sf_swizzled) {
        swizzle_nvfp4_scales_128x4(a_sf, rest, rows, hidden, stream);
        a_sf_sw = rest;
        gu_lt_ws = rest + sw_tmp_bytes;
        gu_lt_ws_bytes = rest_bytes - sw_tmp_bytes;
    }

    nvfp4_gemm_w4a4_prequant(
        a_fp4, a_sf_sw, a_global_scale_dev, a_global_scale_host, gate_up_scale_mode,
        w_gate_up, gu_bf16, m, gu_lt_ws, gu_lt_ws_bytes, stream, num_sms);
    nvfp4_w4a4_detail::run_mlp_swiglu_down_w4a4(
        gu_bf16, w_down, y, m, inter, eff_down_mode, rest, rest_bytes, stream, num_sms);
}

} // namespace q4::engine
