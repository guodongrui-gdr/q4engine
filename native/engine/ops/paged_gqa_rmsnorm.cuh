#pragma once

// SM120 Zero-Spill Fused RMSNorm & Residual Kernels
// Included by native/engine/ops/paged_gqa_rmsnorm.cu at file scope.
// SASS Red Lines: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/paged_gqa_attn_common.cuh"
#include "engine/ops/nvfp4_gemm.hpp"

namespace q4::engine::gqa_rmsnorm_detail {

using gqa_detail::BF16;
using gqa_detail::ld_global_ca_u4;
using gqa_detail::ld_global_ca_v8;
using gqa_detail::pack_pair;
using gqa_detail::pdl_trigger_launch;
using gqa_detail::pdl_wait_primary;
using gqa_detail::st_global_v8;
using gqa_detail::u32x8;
using gqa_detail::warp_sum;

__device__ __forceinline__ float sum_sq_u4_bf16(uint4 v) {
    const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
    const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
    const float2 f0 = __bfloat1622float2(a0);
    const float2 f1 = __bfloat1622float2(a1);
    const float2 f2 = __bfloat1622float2(a2);
    const float2 f3 = __bfloat1622float2(a3);
    float s = f0.x * f0.x + f0.y * f0.y;
    s = fmaf(f1.x, f1.x, s);
    s = fmaf(f1.y, f1.y, s);
    s = fmaf(f2.x, f2.x, s);
    s = fmaf(f2.y, f2.y, s);
    s = fmaf(f3.x, f3.x, s);
    s = fmaf(f3.y, f3.y, s);
    return s;
}

template <bool kUnitOffset>
__device__ __forceinline__ uint4 scale_u4_bf16(
    uint4 x, const uint4* w_ptr, int vec_idx, float inv_rms) {
    const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&x.x);
    const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&x.y);
    const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&x.z);
    const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&x.w);
    const float2 fx0 = __bfloat1622float2(x0);
    const float2 fx1 = __bfloat1622float2(x1);
    const float2 fx2 = __bfloat1622float2(x2);
    const float2 fx3 = __bfloat1622float2(x3);

    float2 fw0{1.0f, 1.0f}, fw1{1.0f, 1.0f}, fw2{1.0f, 1.0f}, fw3{1.0f, 1.0f};
    if (w_ptr != nullptr) {
        const uint4 w = ld_global_ca_u4(w_ptr + vec_idx);
        fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
        if constexpr (kUnitOffset) {
            fw0.x += 1.0f; fw0.y += 1.0f;
            fw1.x += 1.0f; fw1.y += 1.0f;
            fw2.x += 1.0f; fw2.y += 1.0f;
            fw3.x += 1.0f; fw3.y += 1.0f;
        }
    }

    const __nv_bfloat162 o0 = __floats2bfloat162_rn(fx0.x * inv_rms * fw0.x, fx0.y * inv_rms * fw0.y);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(fx1.x * inv_rms * fw1.x, fx1.y * inv_rms * fw1.y);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(fx2.x * inv_rms * fw2.x, fx2.y * inv_rms * fw2.y);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(fx3.x * inv_rms * fw3.x, fx3.y * inv_rms * fw3.y);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&o0);
    out.y = *reinterpret_cast<const uint32_t*>(&o1);
    out.z = *reinterpret_cast<const uint32_t*>(&o2);
    out.w = *reinterpret_cast<const uint32_t*>(&o3);
    return out;
}

template <bool kPostUnitOffset>
__device__ __forceinline__ uint4 add_post_norm_u4_bf16(
    uint4 x, uint4 y, const uint4* w_post_ptr, int vec_idx, float inv_rms_y, float& sq_x_acc) {
    const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));

    const float2 fy0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.x));
    const float2 fy1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.y));
    const float2 fy2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.z));
    const float2 fy3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.w));

    float2 fw0{1.0f, 1.0f}, fw1{1.0f, 1.0f}, fw2{1.0f, 1.0f}, fw3{1.0f, 1.0f};
    if (w_post_ptr != nullptr) {
        const uint4 w = ld_global_ca_u4(w_post_ptr + vec_idx);
        fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
        fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
        fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
        fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
        if constexpr (kPostUnitOffset) {
            fw0.x += 1.0f; fw0.y += 1.0f;
            fw1.x += 1.0f; fw1.y += 1.0f;
            fw2.x += 1.0f; fw2.y += 1.0f;
            fw3.x += 1.0f; fw3.y += 1.0f;
        }
    }

    const __nv_bfloat162 r0 = __floats2bfloat162_rn(
        fmaf(fy0.x * inv_rms_y, fw0.x, fx0.x), fmaf(fy0.y * inv_rms_y, fw0.y, fx0.y));
    const __nv_bfloat162 r1 = __floats2bfloat162_rn(
        fmaf(fy1.x * inv_rms_y, fw1.x, fx1.x), fmaf(fy1.y * inv_rms_y, fw1.y, fx1.y));
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(
        fmaf(fy2.x * inv_rms_y, fw2.x, fx2.x), fmaf(fy2.y * inv_rms_y, fw2.y, fx2.y));
    const __nv_bfloat162 r3 = __floats2bfloat162_rn(
        fmaf(fy3.x * inv_rms_y, fw3.x, fx3.x), fmaf(fy3.y * inv_rms_y, fw3.y, fx3.y));

    // Accumulate sum_sq of BF16-rounded residual (bit-exact with sequential PyTorch BF16 path).
    const float2 n0 = __bfloat1622float2(r0);
    const float2 n1 = __bfloat1622float2(r1);
    const float2 n2 = __bfloat1622float2(r2);
    const float2 n3 = __bfloat1622float2(r3);
    sq_x_acc = fmaf(n0.x, n0.x, sq_x_acc);
    sq_x_acc = fmaf(n0.y, n0.y, sq_x_acc);
    sq_x_acc = fmaf(n1.x, n1.x, sq_x_acc);
    sq_x_acc = fmaf(n1.y, n1.y, sq_x_acc);
    sq_x_acc = fmaf(n2.x, n2.x, sq_x_acc);
    sq_x_acc = fmaf(n2.y, n2.y, sq_x_acc);
    sq_x_acc = fmaf(n3.x, n3.x, sq_x_acc);
    sq_x_acc = fmaf(n3.y, n3.y, sq_x_acc);

    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&r0);
    out.y = *reinterpret_cast<const uint32_t*>(&r1);
    out.z = *reinterpret_cast<const uint32_t*>(&r2);
    out.w = *reinterpret_cast<const uint32_t*>(&r3);
    return out;
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t v) {
    return __uint_as_float(v << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t v) {
    return __uint_as_float(v & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    return pack_pair<false>(a, b);
}

__device__ __forceinline__ float sum_sq_v8_bf16(const u32x8& v) {
    float a = 0.0f, b = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = bf16_lo_f32(v.u[i]);
        const float y = bf16_hi_f32(v.u[i]);
        a = fmaf(x, x, a);
        b = fmaf(y, y, b);
    }
    return a + b;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem8) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) smem8[warp] = val;
    __syncthreads();
    // 1-barrier all-warp reduction (eliminates second __syncthreads()!)
    const int j = lane & 7;
    float total = smem8[j];
    total += __shfl_xor_sync(0xffffffffu, total, 4, 8);
    total += __shfl_xor_sync(0xffffffffu, total, 2, 8);
    total += __shfl_xor_sync(0xffffffffu, total, 1, 8);
    return total;
}

__device__ __forceinline__ float block_reduce_sum_416(float val, float* smem13) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) smem13[warp] = val;
    __syncthreads();
    // 1-barrier all-warp reduction across 13 warps (cuts barriers in half!)
    const int j = lane & 15;
    float total = (j < 13) ? smem13[j] : 0.0f;
    total += __shfl_xor_sync(0xffffffffu, total, 8, 16);
    total += __shfl_xor_sync(0xffffffffu, total, 4, 16);
    total += __shfl_xor_sync(0xffffffffu, total, 2, 16);
    total += __shfl_xor_sync(0xffffffffu, total, 1, 16);
    return total;
}

// Specialized zero-divergence RMSNorm for exact Muse Glimmer hidden_size = 6656:
// 416 threads (13 warps) x 1 256-bit v8 load (16 BF16s) = 6656 EXACT!
// 1-barrier all-warp reduction, immutable weight prefetched before PDL wait!
template <bool kUnitOffset, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(416)
void gqa_rmsnorm_6656_kernel(
    const BF16* __restrict__ x,
    const BF16* __restrict__ weight,
    BF16* __restrict__ out,
    float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const BF16* x_ptr = x + static_cast<int64_t>(row) * 6656 + tid * 16;
    BF16* o_ptr = out + static_cast<int64_t>(row) * 6656 + tid * 16;

    // Prefetch immutable weight before PDL wait (overlaps with producer epilogue!).
    u32x8 wv{};
    if (weight != nullptr) {
        wv = ld_global_ca_v8(weight + tid * 16);
    }
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    u32x8 rv = ld_global_ca_v8(x_ptr);
    const float sq = sum_sq_v8_bf16(rv);

    __shared__ float smem[13];
    const float total_sq = block_reduce_sum_416(sq, smem);
    const float inv_rms = rsqrtf(fmaf(total_sq, 1.0f / 6656.0f, eps));

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }
    if (weight != nullptr) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x0 = bf16_lo_f32(rv.u[j]);
            const float x1 = bf16_hi_f32(rv.u[j]);
            float w0 = bf16_lo_f32(wv.u[j]);
            float w1 = bf16_hi_f32(wv.u[j]);
            if constexpr (kUnitOffset) { w0 += 1.0f; w1 += 1.0f; }
            rv.u[j] = pack_bf16x2_rn(x0 * inv_rms * w0, x1 * inv_rms * w1);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            rv.u[j] = pack_bf16x2_rn(bf16_lo_f32(rv.u[j]) * inv_rms,
                                     bf16_hi_f32(rv.u[j]) * inv_rms);
        }
    }
    st_global_v8(o_ptr, rv);
}

// Specialized zero-divergence 3-way fused PostNorm + Residual + PreNorm for H = 6656:
// 416 threads (13 warps) x 1 256-bit v8 load/store = 6656 EXACT!
// 1-barrier reduction per norm (2 total vs 4 in the baseline), immutable weights prefetched before waiting on predecessor launch!
template <bool kHasPreNorm, bool kPostUnitOffset, bool kPreUnitOffset, bool kPdlWait, bool kPdlTrigger, bool kEarly = false>
__global__ __launch_bounds__(416)
void gqa_fused_norm_residual_6656_kernel(
    BF16* __restrict__ x_inout,
    const BF16* __restrict__ y_in,
    const BF16* __restrict__ w_post,
    const BF16* __restrict__ w_pre,
    BF16* __restrict__ norm_out,
    float post_eps,
    float pre_eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    BF16* x_ptr = x_inout + static_cast<int64_t>(row) * 6656 + tid * 16;
    const BF16* y_ptr = y_in + static_cast<int64_t>(row) * 6656 + tid * 16;

    // Prefetch immutable norm weights before PDL wait (overlaps with preceding GEMM epilogue!).
    u32x8 wpv{}, wrv{};
    if (w_post != nullptr) wpv = ld_global_ca_v8(w_post + tid * 16);
    if constexpr (kHasPreNorm) {
        if (w_pre != nullptr) wrv = ld_global_ca_v8(w_pre + tid * 16);
    }
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    u32x8 rv = ld_global_ca_v8(y_ptr);
    const u32x8 xv = ld_global_ca_v8(x_ptr);
    // The next projection can prefetch immutable weights while both reductions run.
    if constexpr (kEarly && kPdlTrigger && kHasPreNorm) pdl_trigger_launch();
    const float sq_y = sum_sq_v8_bf16(rv);

    // Separate scratch banks avoid any WAR hazard between the 2 reductions!
    __shared__ float smem[kHasPreNorm ? 2 : 1][13];
    const float total_sq_y = block_reduce_sum_416(sq_y, smem[0]);
    const float inv_rms_y = rsqrtf(fmaf(total_sq_y, 1.0f / 6656.0f, post_eps));

    if (w_post != nullptr) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float y0 = bf16_lo_f32(rv.u[j]);
            const float y1 = bf16_hi_f32(rv.u[j]);
            float w0 = bf16_lo_f32(wpv.u[j]);
            float w1 = bf16_hi_f32(wpv.u[j]);
            if constexpr (kPostUnitOffset) { w0 += 1.0f; w1 += 1.0f; }
            rv.u[j] = pack_bf16x2_rn(fmaf(y0 * inv_rms_y, w0, bf16_lo_f32(xv.u[j])),
                                     fmaf(y1 * inv_rms_y, w1, bf16_hi_f32(xv.u[j])));
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            rv.u[j] = pack_bf16x2_rn(fmaf(bf16_lo_f32(rv.u[j]), inv_rms_y, bf16_lo_f32(xv.u[j])),
                                     fmaf(bf16_hi_f32(rv.u[j]), inv_rms_y, bf16_hi_f32(xv.u[j])));
        }
    }

    if constexpr (!kHasPreNorm && kPdlTrigger) {
        pdl_trigger_launch();
    }
    st_global_v8(x_ptr, rv);

    if constexpr (kHasPreNorm) {
        const float sq_x = sum_sq_v8_bf16(rv);
        const float total_sq_x = block_reduce_sum_416(sq_x, smem[1]);
        const float inv_rms_x = rsqrtf(fmaf(total_sq_x, 1.0f / 6656.0f, pre_eps));
        BF16* n_ptr = norm_out + static_cast<int64_t>(row) * 6656 + tid * 16;

        if constexpr (kPdlTrigger && !kEarly) {
            pdl_trigger_launch();
        }
        if (w_pre != nullptr) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float x0 = bf16_lo_f32(rv.u[j]);
                const float x1 = bf16_hi_f32(rv.u[j]);
                float w0 = bf16_lo_f32(wrv.u[j]);
                float w1 = bf16_hi_f32(wrv.u[j]);
                if constexpr (kPreUnitOffset) { w0 += 1.0f; w1 += 1.0f; }
                rv.u[j] = pack_bf16x2_rn(x0 * inv_rms_x * w0, x1 * inv_rms_x * w1);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                rv.u[j] = pack_bf16x2_rn(bf16_lo_f32(rv.u[j]) * inv_rms_x,
                                         bf16_hi_f32(rv.u[j]) * inv_rms_x);
            }
        }
        st_global_v8(n_ptr, rv);
    }
}

// Fast single-pass register-resident RMSNorm for hidden_size % 8 == 0 && hidden_size <= 8192.
// Covers aligned H <= 8192 (including non-32B-aligned H=6656; 32B-aligned H=6656 uses the 416T v8 kernel).
// Uses 4 explicit scalar uint4 registers (ZERO local memory, ZERO spills!).
template <bool kUnitOffset, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256)
void gqa_rmsnorm_fast_kernel(
    const BF16* __restrict__ x,
    const BF16* __restrict__ weight,
    BF16* __restrict__ out,
    int32_t hidden_size,
    float eps) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec = hidden_size >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(
        x + static_cast<int64_t>(row) * hidden_size);
    const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);
    uint4* o_row = reinterpret_cast<uint4*>(
        out + static_cast<int64_t>(row) * hidden_size);

    uint4 r0{}, r1{}, r2{}, r3{};
    float sq = 0.0f;
    const int i0 = tid;
    const int i1 = tid + 256;
    const int i2 = tid + 512;
    const int i3 = tid + 768;

    if (i0 < nvec) { r0 = ld_global_ca_u4(x_row + i0); sq += sum_sq_u4_bf16(r0); }
    if (i1 < nvec) { r1 = ld_global_ca_u4(x_row + i1); sq += sum_sq_u4_bf16(r1); }
    if (i2 < nvec) { r2 = ld_global_ca_u4(x_row + i2); sq += sum_sq_u4_bf16(r2); }
    if (i3 < nvec) { r3 = ld_global_ca_u4(x_row + i3); sq += sum_sq_u4_bf16(r3); }

    __shared__ float smem[8];
    const float total_sq = block_reduce_sum_256(sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }
    if (i0 < nvec) { o_row[i0] = scale_u4_bf16<kUnitOffset>(r0, w_ptr, i0, inv_rms); }
    if (i1 < nvec) { o_row[i1] = scale_u4_bf16<kUnitOffset>(r1, w_ptr, i1, inv_rms); }
    if (i2 < nvec) { o_row[i2] = scale_u4_bf16<kUnitOffset>(r2, w_ptr, i2, inv_rms); }
    if (i3 < nvec) { o_row[i3] = scale_u4_bf16<kUnitOffset>(r3, w_ptr, i3, inv_rms); }
}

template <bool kUnitOffset, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256)
void gqa_rmsnorm_generic_kernel(
    const BF16* __restrict__ x,
    const BF16* __restrict__ weight,
    BF16* __restrict__ out,
    int32_t hidden_size,
    float eps) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const BF16* x_row = x + static_cast<int64_t>(row) * hidden_size;
    BF16* o_row = out + static_cast<int64_t>(row) * hidden_size;

    float sq = 0.0f;
    for (int h = tid; h < hidden_size; h += 256) {
        const float v = __bfloat162float(x_row[h]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float smem[8];
    const float total_sq = block_reduce_sum_256(sq, smem);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }
    for (int h = tid; h < hidden_size; h += 256) {
        const float v = __bfloat162float(x_row[h]);
        float w = 1.0f;
        if (weight != nullptr) {
            w = __bfloat162float(weight[h]);
            if constexpr (kUnitOffset) w += 1.0f;
        }
        o_row[h] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

// Fast 1-pass fused kernel for hidden_size % 8 == 0 && hidden_size <= 8192 (32B-aligned H=6656 uses the 416T v8 kernel):
//   x_inout = x_inout + post_norm(y_in, w_post, post_eps)
//   if kHasPreNorm: norm_out = pre_norm(x_inout, w_pre, pre_eps)
// Eliminates 104 full [M, 6656] DRAM round-trips across 52 layers!
template <bool kHasPreNorm, bool kPostUnitOffset, bool kPreUnitOffset, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256)
void gqa_fused_norm_residual_fast_kernel(
    BF16* __restrict__ x_inout,
    const BF16* __restrict__ y_in,
    const BF16* __restrict__ w_post,
    const BF16* __restrict__ w_pre,
    BF16* __restrict__ norm_out,
    int32_t hidden_size,
    float post_eps,
    float pre_eps) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec = hidden_size >> 3;
    uint4* x_row = reinterpret_cast<uint4*>(
        x_inout + static_cast<int64_t>(row) * hidden_size);
    const uint4* y_row = reinterpret_cast<const uint4*>(
        y_in + static_cast<int64_t>(row) * hidden_size);
    const uint4* wp_ptr = reinterpret_cast<const uint4*>(w_post);

    const int i0 = tid;
    const int i1 = tid + 256;
    const int i2 = tid + 512;
    const int i3 = tid + 768;

    uint4 r0{}, r1{}, r2{}, r3{};
    float sq_y = 0.0f;
    if (i0 < nvec) { r0 = ld_global_ca_u4(y_row + i0); sq_y += sum_sq_u4_bf16(r0); }
    if (i1 < nvec) { r1 = ld_global_ca_u4(y_row + i1); sq_y += sum_sq_u4_bf16(r1); }
    if (i2 < nvec) { r2 = ld_global_ca_u4(y_row + i2); sq_y += sum_sq_u4_bf16(r2); }
    if (i3 < nvec) { r3 = ld_global_ca_u4(y_row + i3); sq_y += sum_sq_u4_bf16(r3); }

    __shared__ float smem[8];
    const float total_sq_y = block_reduce_sum_256(sq_y, smem);
    const float inv_rms_y = rsqrtf(total_sq_y / static_cast<float>(hidden_size) + post_eps);

    float sq_x = 0.0f;
    if (i0 < nvec) {
        r0 = add_post_norm_u4_bf16<kPostUnitOffset>(ld_global_ca_u4(x_row + i0), r0, wp_ptr, i0, inv_rms_y, sq_x);
    }
    if (i1 < nvec) {
        r1 = add_post_norm_u4_bf16<kPostUnitOffset>(ld_global_ca_u4(x_row + i1), r1, wp_ptr, i1, inv_rms_y, sq_x);
    }
    if (i2 < nvec) {
        r2 = add_post_norm_u4_bf16<kPostUnitOffset>(ld_global_ca_u4(x_row + i2), r2, wp_ptr, i2, inv_rms_y, sq_x);
    }
    if (i3 < nvec) {
        r3 = add_post_norm_u4_bf16<kPostUnitOffset>(ld_global_ca_u4(x_row + i3), r3, wp_ptr, i3, inv_rms_y, sq_x);
    }

    if constexpr (!kHasPreNorm && kPdlTrigger) {
        pdl_trigger_launch();
    }
    if (i0 < nvec) { x_row[i0] = r0; }
    if (i1 < nvec) { x_row[i1] = r1; }
    if (i2 < nvec) { x_row[i2] = r2; }
    if (i3 < nvec) { x_row[i3] = r3; }

    if constexpr (kHasPreNorm) {
        const float total_sq_x = block_reduce_sum_256(sq_x, smem);
        const float inv_rms_x = rsqrtf(total_sq_x / static_cast<float>(hidden_size) + pre_eps);
        const uint4* wpre_ptr = reinterpret_cast<const uint4*>(w_pre);
        uint4* n_row = reinterpret_cast<uint4*>(
            norm_out + static_cast<int64_t>(row) * hidden_size);

        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        if (i0 < nvec) { n_row[i0] = scale_u4_bf16<kPreUnitOffset>(r0, wpre_ptr, i0, inv_rms_x); }
        if (i1 < nvec) { n_row[i1] = scale_u4_bf16<kPreUnitOffset>(r1, wpre_ptr, i1, inv_rms_x); }
        if (i2 < nvec) { n_row[i2] = scale_u4_bf16<kPreUnitOffset>(r2, wpre_ptr, i2, inv_rms_x); }
        if (i3 < nvec) { n_row[i3] = scale_u4_bf16<kPreUnitOffset>(r3, wpre_ptr, i3, inv_rms_x); }
    }
}

template <bool kHasPreNorm, bool kPostUnitOffset, bool kPreUnitOffset, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256)
void gqa_fused_norm_residual_generic_kernel(
    BF16* __restrict__ x_inout,
    const BF16* __restrict__ y_in,
    const BF16* __restrict__ w_post,
    const BF16* __restrict__ w_pre,
    BF16* __restrict__ norm_out,
    int32_t hidden_size,
    float post_eps,
    float pre_eps) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    BF16* x_row = x_inout + static_cast<int64_t>(row) * hidden_size;
    const BF16* y_row = y_in + static_cast<int64_t>(row) * hidden_size;

    float sq_y = 0.0f;
    for (int h = tid; h < hidden_size; h += 256) {
        const float vy = __bfloat162float(y_row[h]);
        sq_y = fmaf(vy, vy, sq_y);
    }
    __shared__ float smem[8];
    const float total_sq_y = block_reduce_sum_256(sq_y, smem);
    const float inv_rms_y = rsqrtf(total_sq_y / static_cast<float>(hidden_size) + post_eps);

    if constexpr (!kHasPreNorm && kPdlTrigger) {
        pdl_trigger_launch();
    }
    float sq_x = 0.0f;
    for (int h = tid; h < hidden_size; h += 256) {
        const float vx = __bfloat162float(x_row[h]);
        const float vy = __bfloat162float(y_row[h]);
        float wp = 1.0f;
        if (w_post != nullptr) {
            wp = __bfloat162float(w_post[h]);
            if constexpr (kPostUnitOffset) wp += 1.0f;
        }
        const BF16 xn_bf16 = __float2bfloat16_rn(fmaf(vy * inv_rms_y, wp, vx));
        x_row[h] = xn_bf16;
        if constexpr (kHasPreNorm) {
            const float xn = __bfloat162float(xn_bf16);
            sq_x = fmaf(xn, xn, sq_x);
        }
    }

    if constexpr (kHasPreNorm) {
        const float total_sq_x = block_reduce_sum_256(sq_x, smem);
        const float inv_rms_x = rsqrtf(total_sq_x / static_cast<float>(hidden_size) + pre_eps);
        BF16* n_row = norm_out + static_cast<int64_t>(row) * hidden_size;
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        for (int h = tid; h < hidden_size; h += 256) {
            const float xn = __bfloat162float(x_row[h]);
            float wpr = 1.0f;
            if (w_pre != nullptr) {
                wpr = __bfloat162float(w_pre[h]);
                if constexpr (kPreUnitOffset) wpr += 1.0f;
            }
            n_row[h] = __float2bfloat16_rn(xn * inv_rms_x * wpr);
        }
    }
}

inline bool ptr_aligned16(const void* p) noexcept {
    return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool ptr_aligned32(const void* p) noexcept {
    return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
}

template <bool kHasBias, bool kDoNorm>
__device__ __forceinline__ uint4 add_residual_u4_bf16(
    uint4 x, uint4 y, const uint4* bias_ptr, int vec_idx, float& sq_x_acc) {
    const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));

    const float2 fy0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.x));
    const float2 fy1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.y));
    const float2 fy2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.z));
    const float2 fy3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y.w));

    float s0x = fx0.x + fy0.x, s0y = fx0.y + fy0.y;
    float s1x = fx1.x + fy1.x, s1y = fx1.y + fy1.y;
    float s2x = fx2.x + fy2.x, s2y = fx2.y + fy2.y;
    float s3x = fx3.x + fy3.x, s3y = fx3.y + fy3.y;

    if constexpr (kHasBias) {
        const uint4 b = ld_global_ca_u4(bias_ptr + vec_idx);
        const float2 fb0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
        const float2 fb1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
        const float2 fb2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.z));
        const float2 fb3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.w));
        s0x += fb0.x; s0y += fb0.y;
        s1x += fb1.x; s1y += fb1.y;
        s2x += fb2.x; s2y += fb2.y;
        s3x += fb3.x; s3y += fb3.y;
    } else {
        (void)bias_ptr;
        (void)vec_idx;
    }

    const __nv_bfloat162 r0 = __floats2bfloat162_rn(s0x, s0y);
    const __nv_bfloat162 r1 = __floats2bfloat162_rn(s1x, s1y);
    const __nv_bfloat162 r2 = __floats2bfloat162_rn(s2x, s2y);
    const __nv_bfloat162 r3 = __floats2bfloat162_rn(s3x, s3y);

    if constexpr (kDoNorm) {
        // Accumulate sum of squares from the BF16-rounded residual so the RMSNorm input
        // matches the exact values written to x_inout.
        const float2 n0 = __bfloat1622float2(r0);
        const float2 n1 = __bfloat1622float2(r1);
        const float2 n2 = __bfloat1622float2(r2);
        const float2 n3 = __bfloat1622float2(r3);
        sq_x_acc = fmaf(n0.x, n0.x, sq_x_acc);
        sq_x_acc = fmaf(n0.y, n0.y, sq_x_acc);
        sq_x_acc = fmaf(n1.x, n1.x, sq_x_acc);
        sq_x_acc = fmaf(n1.y, n1.y, sq_x_acc);
        sq_x_acc = fmaf(n2.x, n2.x, sq_x_acc);
        sq_x_acc = fmaf(n2.y, n2.y, sq_x_acc);
        sq_x_acc = fmaf(n3.x, n3.x, sq_x_acc);
        sq_x_acc = fmaf(n3.y, n3.y, sq_x_acc);
    } else {
        (void)sq_x_acc;
    }

    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&r0);
    out.y = *reinterpret_cast<const uint32_t*>(&r1);
    out.z = *reinterpret_cast<const uint32_t*>(&r2);
    out.w = *reinterpret_cast<const uint32_t*>(&r3);
    return out;
}

// Single-pass register-resident residual add + optional bias + optional RMSNorm
// for 16-byte-aligned hidden_size % 8 == 0 && hidden_size <= 8192.
// Holds up to 4 uint4 vectors in scalar registers per thread so x_inout is never re-read from DRAM.
template <bool kHasBias, bool kDoNorm, bool kUnitOffset, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256)
void gqa_residual_add_rmsnorm_fast_kernel(
    BF16* __restrict__ x_inout,
    const BF16* __restrict__ y_in,
    const BF16* __restrict__ y_bias,
    const BF16* __restrict__ weight,
    BF16* __restrict__ norm_out,
    int32_t hidden_size,
    float eps) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec = hidden_size >> 3;
    uint4* x_row = reinterpret_cast<uint4*>(
        x_inout + static_cast<int64_t>(row) * hidden_size);
    const uint4* y_row = reinterpret_cast<const uint4*>(
        y_in + static_cast<int64_t>(row) * hidden_size);
    const uint4* bias_ptr = reinterpret_cast<const uint4*>(y_bias);

    const int i0 = tid;
    const int i1 = tid + 256;
    const int i2 = tid + 512;
    const int i3 = tid + 768;

    uint4 r0{}, r1{}, r2{}, r3{};
    float sq_x = 0.0f;
    if (i0 < nvec) {
        r0 = add_residual_u4_bf16<kHasBias, kDoNorm>(
            ld_global_ca_u4(x_row + i0), ld_global_ca_u4(y_row + i0), bias_ptr, i0, sq_x);
    }
    if (i1 < nvec) {
        r1 = add_residual_u4_bf16<kHasBias, kDoNorm>(
            ld_global_ca_u4(x_row + i1), ld_global_ca_u4(y_row + i1), bias_ptr, i1, sq_x);
    }
    if (i2 < nvec) {
        r2 = add_residual_u4_bf16<kHasBias, kDoNorm>(
            ld_global_ca_u4(x_row + i2), ld_global_ca_u4(y_row + i2), bias_ptr, i2, sq_x);
    }
    if (i3 < nvec) {
        r3 = add_residual_u4_bf16<kHasBias, kDoNorm>(
            ld_global_ca_u4(x_row + i3), ld_global_ca_u4(y_row + i3), bias_ptr, i3, sq_x);
    }

    if constexpr (!kDoNorm && kPdlTrigger) {
        pdl_trigger_launch();
    }
    if (i0 < nvec) { x_row[i0] = r0; }
    if (i1 < nvec) { x_row[i1] = r1; }
    if (i2 < nvec) { x_row[i2] = r2; }
    if (i3 < nvec) { x_row[i3] = r3; }

    if constexpr (kDoNorm) {
        __shared__ float smem[8];
        const float total_sq_x = block_reduce_sum_256(sq_x, smem);
        const float inv_rms = rsqrtf(total_sq_x / static_cast<float>(hidden_size) + eps);
        const uint4* w_ptr = reinterpret_cast<const uint4*>(weight);
        uint4* n_row = reinterpret_cast<uint4*>(
            norm_out + static_cast<int64_t>(row) * hidden_size);

        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        if (i0 < nvec) { n_row[i0] = scale_u4_bf16<kUnitOffset>(r0, w_ptr, i0, inv_rms); }
        if (i1 < nvec) { n_row[i1] = scale_u4_bf16<kUnitOffset>(r1, w_ptr, i1, inv_rms); }
        if (i2 < nvec) { n_row[i2] = scale_u4_bf16<kUnitOffset>(r2, w_ptr, i2, inv_rms); }
        if (i3 < nvec) { n_row[i3] = scale_u4_bf16<kUnitOffset>(r3, w_ptr, i3, inv_rms); }
    } else {
        (void)weight;
        (void)norm_out;
        (void)eps;
    }
}

// Generic fallback residual add + optional bias + optional RMSNorm for arbitrary hidden_size.
template <bool kHasBias, bool kDoNorm, bool kUnitOffset, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256)
void gqa_residual_add_rmsnorm_generic_kernel(
    BF16* __restrict__ x_inout,
    const BF16* __restrict__ y_in,
    const BF16* __restrict__ y_bias,
    const BF16* __restrict__ weight,
    BF16* __restrict__ norm_out,
    int32_t hidden_size,
    float eps) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    BF16* x_row = x_inout + static_cast<int64_t>(row) * hidden_size;
    const BF16* y_row = y_in + static_cast<int64_t>(row) * hidden_size;

    if constexpr (!kDoNorm && kPdlTrigger) {
        pdl_trigger_launch();
    }
    float sq_x = 0.0f;
    for (int h = tid; h < hidden_size; h += 256) {
        float sum = __bfloat162float(x_row[h]) + __bfloat162float(y_row[h]);
        if constexpr (kHasBias) {
            sum += __bfloat162float(y_bias[h]);
        } else {
            (void)y_bias;
        }
        const BF16 xn_bf16 = __float2bfloat16_rn(sum);
        x_row[h] = xn_bf16;
        if constexpr (kDoNorm) {
            const float xn = __bfloat162float(xn_bf16);
            sq_x = fmaf(xn, xn, sq_x);
        }
    }

    if constexpr (kDoNorm) {
        __shared__ float smem[8];
        const float total_sq_x = block_reduce_sum_256(sq_x, smem);
        const float inv_rms = rsqrtf(total_sq_x / static_cast<float>(hidden_size) + eps);
        BF16* n_row = norm_out + static_cast<int64_t>(row) * hidden_size;

        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        for (int h = tid; h < hidden_size; h += 256) {
            const float xn = __bfloat162float(x_row[h]);
            float w = 1.0f;
            if (weight != nullptr) {
                w = __bfloat162float(weight[h]);
                if constexpr (kUnitOffset) w += 1.0f;
            }
            n_row[h] = __float2bfloat16_rn(xn * inv_rms * w);
        }
    } else {
        (void)weight;
        (void)norm_out;
        (void)eps;
    }
}

template <bool kHasBias, bool kDoNorm, bool kUnitOffset>
inline void dispatch_residual_add_rmsnorm_pdl(
    const GqaResidualRmsNormParams& p, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(p.num_tokens));
    const bool fast = ((p.hidden_size & 7) == 0) && (p.hidden_size <= 8192) &&
                      ptr_aligned16(p.x_inout) && ptr_aligned16(p.y_in) &&
                      ptr_aligned16(p.y_bias) && ptr_aligned16(p.weight) &&
                      ptr_aligned16(p.norm_out);
    const bool use_pdl = p.pdl_wait || p.pdl_trigger;

    auto run = [&]<bool kW, bool kT>() {
        if (fast) {
            gqa_detail::launch_gqa_kernel(
                gqa_residual_add_rmsnorm_fast_kernel<kHasBias, kDoNorm, kUnitOffset, kW, kT>,
                grid, dim3(256), 0, stream, use_pdl,
                p.x_inout, p.y_in, p.y_bias, p.weight, p.norm_out,
                p.hidden_size, p.eps);
        } else {
            gqa_detail::launch_gqa_kernel(
                gqa_residual_add_rmsnorm_generic_kernel<kHasBias, kDoNorm, kUnitOffset, kW, kT>,
                grid, dim3(256), 0, stream, use_pdl,
                p.x_inout, p.y_in, p.y_bias, p.weight, p.norm_out,
                p.hidden_size, p.eps);
        }
    };
    if (p.pdl_wait && p.pdl_trigger)       run.template operator()<true, true>();
    else if (p.pdl_wait)                   run.template operator()<true, false>();
    else if (p.pdl_trigger)                run.template operator()<false, true>();
    else                                   run.template operator()<false, false>();
}

template <bool kUnitOffset>
inline void dispatch_rmsnorm_pdl(const GqaRmsNormParams& p, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(p.num_tokens));
    const bool is_6656 = (p.hidden_size == 6656) &&
                         ptr_aligned32(p.x) && ptr_aligned32(p.weight) && ptr_aligned32(p.out);
    const bool fast = ((p.hidden_size & 7) == 0) && (p.hidden_size <= 8192);
    const bool use_pdl = p.pdl_wait || p.pdl_trigger;

    auto run = [&]<bool kW, bool kT>() {
        if (is_6656) {
            gqa_detail::launch_gqa_kernel(
                gqa_rmsnorm_6656_kernel<kUnitOffset, kW, kT>,
                grid, dim3(416), 0, stream, use_pdl,
                p.x, p.weight, p.out, p.eps);
        } else if (fast) {
            gqa_detail::launch_gqa_kernel(
                gqa_rmsnorm_fast_kernel<kUnitOffset, kW, kT>,
                grid, dim3(256), 0, stream, use_pdl,
                p.x, p.weight, p.out, p.hidden_size, p.eps);
        } else {
            gqa_detail::launch_gqa_kernel(
                gqa_rmsnorm_generic_kernel<kUnitOffset, kW, kT>,
                grid, dim3(256), 0, stream, use_pdl,
                p.x, p.weight, p.out, p.hidden_size, p.eps);
        }
    };
    if (p.pdl_wait && p.pdl_trigger)       run.template operator()<true, true>();
    else if (p.pdl_wait)                   run.template operator()<true, false>();
    else if (p.pdl_trigger)                run.template operator()<false, true>();
    else                                   run.template operator()<false, false>();
}

template <bool kHasPreNorm, bool kPostUnitOffset, bool kPreUnitOffset>
inline void dispatch_fused_norm_pdl(const GqaFusedNormResidualParams& p, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(p.num_tokens));
    const bool is_6656 = (p.hidden_size == 6656) &&
                         ptr_aligned32(p.x_inout) && ptr_aligned32(p.y_in) &&
                         ptr_aligned32(p.w_post) && ptr_aligned32(p.w_pre) &&
                         ptr_aligned32(p.norm_out);
    const bool fast = ((p.hidden_size & 7) == 0) && (p.hidden_size <= 8192);
    const bool use_pdl = p.pdl_wait || p.pdl_trigger;

    auto run = [&]<bool kW, bool kT>() {
        if (is_6656) {
            if constexpr (kW && kT && kHasPreNorm && kPostUnitOffset && kPreUnitOffset) {
                if (p.num_tokens == 1) {
                    gqa_detail::launch_gqa_kernel(
                        gqa_fused_norm_residual_6656_kernel<true, true, true, true, true, true>,
                        grid, dim3(416), 0, stream, use_pdl,
                        p.x_inout, p.y_in, p.w_post, p.w_pre, p.norm_out,
                        p.post_eps, p.pre_eps);
                    return;
                }
            }
            gqa_detail::launch_gqa_kernel(
                gqa_fused_norm_residual_6656_kernel<kHasPreNorm, kPostUnitOffset, kPreUnitOffset, kW, kT>,
                grid, dim3(416), 0, stream, use_pdl,
                p.x_inout, p.y_in, p.w_post, p.w_pre, p.norm_out,
                p.post_eps, p.pre_eps);
        } else if (fast) {
            gqa_detail::launch_gqa_kernel(
                gqa_fused_norm_residual_fast_kernel<kHasPreNorm, kPostUnitOffset, kPreUnitOffset, kW, kT>,
                grid, dim3(256), 0, stream, use_pdl,
                p.x_inout, p.y_in, p.w_post, p.w_pre, p.norm_out,
                p.hidden_size, p.post_eps, p.pre_eps);
        } else {
            gqa_detail::launch_gqa_kernel(
                gqa_fused_norm_residual_generic_kernel<kHasPreNorm, kPostUnitOffset, kPreUnitOffset, kW, kT>,
                grid, dim3(256), 0, stream, use_pdl,
                p.x_inout, p.y_in, p.w_post, p.w_pre, p.norm_out,
                p.hidden_size, p.post_eps, p.pre_eps);
        }
    };
    if (p.pdl_wait && p.pdl_trigger)       run.template operator()<true, true>();
    else if (p.pdl_wait)                   run.template operator()<true, false>();
    else if (p.pdl_trigger)                run.template operator()<false, true>();
    else                                   run.template operator()<false, false>();
}

// ============================================================================
// Fused PostNorm + Residual + PreNorm -> Direct NVFP4 + SF
// 416 threads (13 warps) x 16 elems/thread = 1 exact NVFP4 block-16 per thread!
// Bit-exact (0 byte diffs) vs launch_gqa_fused_norm_residual + quantize_bf16_to_nvfp4.
// ============================================================================
__device__ __forceinline__ size_t w3_swizzled_sf_offset_dev(
    size_t row, size_t k_block, size_t k_blocks_padded) {
    const size_t k_tiles = k_blocks_padded >> 2;
    const size_t tile_m = row >> 7;
    const size_t tile_k = k_block >> 2;
    const size_t r_mod_128 = row & 127u;
    const size_t inner_m_group = r_mod_128 >> 5;
    const size_t inner_m_lane = r_mod_128 & 31u;
    const size_t inner_k = k_block & 3u;
    return (((tile_m * k_tiles + tile_k) << 5) + inner_m_lane) * 16u +
           (inner_m_group << 2) + inner_k;
}

__device__ __forceinline__ uint32_t w3_f32_to_fp4_nibble_sw(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return 7u;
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

__device__ __forceinline__ uint32_t w3_f32x8_to_fp4x8_u32(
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
    const uint32_t b0 = w3_f32_to_fp4_nibble_sw(v0) | (w3_f32_to_fp4_nibble_sw(v1) << 4);
    const uint32_t b1 = w3_f32_to_fp4_nibble_sw(v2) | (w3_f32_to_fp4_nibble_sw(v3) << 4);
    const uint32_t b2 = w3_f32_to_fp4_nibble_sw(v4) | (w3_f32_to_fp4_nibble_sw(v5) << 4);
    const uint32_t b3 = w3_f32_to_fp4_nibble_sw(v6) | (w3_f32_to_fp4_nibble_sw(v7) << 4);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

__device__ __forceinline__ float w3_max16(const float (&v)[16]) {
    float a = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) a = fmaxf(a, fabsf(v[i]));
    return a;
}

__device__ __forceinline__ void w3_quantize16(
    const float (&v)[16], float amax, float g2, uint2& out, uint8_t& sf) {
    const float safe_g2 = (g2 > 1.0e-30f) ? g2 : (1.0e-12f / kNvfp4GlobalScaleNum);
    sf = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float s = fminf(
            fmaxf(amax / (kNvfp4MaxVal * safe_g2), kNvfp4MinBlockScale),
            kNvfp8E4M3MaxVal);
        sf = gqa_detail::f32_to_e4m3fn_dev(s);
        const float q = gqa_detail::e4m3fn_to_f32_dev(sf);
        if (q > 0.0f) inv = 1.0f / (q * safe_g2);
    }
    out.x = w3_f32x8_to_fp4x8_u32(
        v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv,
        v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    out.y = w3_f32x8_to_fp4x8_u32(
        v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv,
        v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv);
}

template <int kWarps>
__device__ __forceinline__ float w3_block_reduce_max(float v, float* partial) {
    constexpr int kWidth = (kWarps == 13) ? 16 : 8;
    v = gqa_detail::warp_max(v);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = v;
    __syncthreads();
    const int j = static_cast<int>(threadIdx.x) & (kWidth - 1);
    v = (j < kWarps) ? partial[j] : 0.0f;
    #pragma unroll
    for (int d = kWidth / 2; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d, kWidth));
    }
    return v;
}

__device__ __forceinline__ uint32_t w3_gather4_sf(uint32_t b) {
    b |= __shfl_xor_sync(0xffffffffu, b, 1) << 8;
    return b | (__shfl_xor_sync(0xffffffffu, b, 2) << 16);
}

struct W3NormNvfp4Outputs {
    uint8_t* packed;
    uint8_t* sf;
    float* row_s2;
    float host_scale;
    const float* dev_scale;
};

template <int kFlag>
__device__ __forceinline__ bool w3_static_flag(bool runtime) {
    if constexpr (kFlag < 0) return runtime;
    else return kFlag != 0;
}

template <Nvfp4ActScaleMode kScaleMode, bool kSwizzledSf, bool kWideSf,
          int kPostUnit, int kPreUnit, int kPdlWait, int kPdlTrigger, bool kEarly = false>
__global__ __launch_bounds__(416)
void gqa_fused_norm_residual_to_nvfp4_6656_kernel(
    GqaFusedNormResidualParams p, W3NormNvfp4Outputs o) {
    constexpr bool kDynamic = (kScaleMode == Nvfp4ActScaleMode::DynamicPerToken);
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const bool wait = w3_static_flag<kPdlWait>(p.pdl_wait);
    const bool trigger = w3_static_flag<kPdlTrigger>(p.pdl_trigger);

    if constexpr (kSwizzledSf) {
        if (row >= p.num_tokens) {
            // 32 extra CTAs zero the padded M-tail rows of the final 128x416 swizzled SF tile.
            const int i = (row - p.num_tokens) * 416 + tid;
            const int r = ((i >> 2) & 31) + ((i & 3) << 5);
            const size_t start = static_cast<size_t>(p.num_tokens & ~127) * 416u;
            if (wait) pdl_wait_primary();
            if (trigger) pdl_trigger_launch();
            if (r >= (p.num_tokens & 127)) {
                reinterpret_cast<uint32_t*>(o.sf + start)[i] = 0u;
            }
            return;
        }
    }

    const size_t b = static_cast<size_t>(row) * 416u + static_cast<size_t>(tid);
    u32x8 post{}, pre{};
    if (p.w_post != nullptr) post = ld_global_ca_v8(p.w_post + 16 * tid);
    if (p.w_pre != nullptr) pre = ld_global_ca_v8(p.w_pre + 16 * tid);
    if (wait) pdl_wait_primary();

    const u32x8 y = ld_global_ca_v8(p.y_in + 16 * b);
    const u32x8 x = ld_global_ca_v8(p.x_inout + 16 * b);
    // Gate/up reads the activation only after its dependency wait.
    if constexpr (kEarly) {
        if (trigger) pdl_trigger_launch();
    }
    __shared__ float scratch[kDynamic ? 3 : 2][13];
    const float sy = block_reduce_sum_416(sum_sq_v8_bf16(y), scratch[0]);
    const float iy = rsqrtf(fmaf(sy, 1.0f / 6656.0f, p.post_eps));

    u32x8 residual;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float y0 = bf16_lo_f32(y.u[j]);
        const float y1 = bf16_hi_f32(y.u[j]);
        const float x0 = bf16_lo_f32(x.u[j]);
        const float x1 = bf16_hi_f32(x.u[j]);
        if (p.w_post != nullptr) {
            float w0 = bf16_lo_f32(post.u[j]);
            float w1 = bf16_hi_f32(post.u[j]);
            if (w3_static_flag<kPostUnit>(p.post_unit_offset)) {
                w0 += 1.0f;
                w1 += 1.0f;
            }
            residual.u[j] = pack_bf16x2_rn(fmaf(y0 * iy, w0, x0), fmaf(y1 * iy, w1, x1));
        } else {
            residual.u[j] = pack_bf16x2_rn(fmaf(y0, iy, x0), fmaf(y1, iy, x1));
        }
    }

    const float sx = block_reduce_sum_416(sum_sq_v8_bf16(residual), scratch[1]);
    const float ix = rsqrtf(fmaf(sx, 1.0f / 6656.0f, p.pre_eps));

    float v[16];
    u32x8 norm;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = bf16_lo_f32(residual.u[j]) * ix;
        float c = bf16_hi_f32(residual.u[j]) * ix;
        if (p.w_pre != nullptr) {
            float w0 = bf16_lo_f32(pre.u[j]);
            float w1 = bf16_hi_f32(pre.u[j]);
            if (w3_static_flag<kPreUnit>(p.pre_unit_offset)) {
                w0 += 1.0f;
                w1 += 1.0f;
            }
            a *= w0;
            c *= w1;
        }
        norm.u[j] = pack_bf16x2_rn(a, c);
        v[2 * j] = bf16_lo_f32(norm.u[j]);
        v[2 * j + 1] = bf16_hi_f32(norm.u[j]);
    }

    const float amax = w3_max16(v);
    float g;
    if constexpr (kDynamic) {
        g = w3_block_reduce_max<13>(amax, scratch[2]) / kNvfp4GlobalScaleNum;
    } else {
        g = (o.dev_scale != nullptr) ? *o.dev_scale : o.host_scale;
    }

    uint2 bits;
    uint8_t sf;
    w3_quantize16(v, amax, g, bits, sf);
    const size_t offset = kSwizzledSf ? w3_swizzled_sf_offset_dev(row, tid, 416u) : b;
    const uint32_t word = kWideSf ? w3_gather4_sf(sf) : static_cast<uint32_t>(sf);

    if (!kEarly && trigger) pdl_trigger_launch();
    st_global_v8(p.x_inout + 16 * b, residual);
    reinterpret_cast<uint2*>(o.packed)[b] = bits;
    if constexpr (kWideSf) {
        if ((tid & 3) == 0) *reinterpret_cast<uint32_t*>(o.sf + offset) = word;
    } else {
        o.sf[offset] = sf;
    }
    if constexpr (kDynamic) {
        if (tid == 0) o.row_s2[row] = g;
    }
    if (p.norm_out != nullptr) st_global_v8(p.norm_out + 16 * b, norm);
}

__device__ __forceinline__ float w3_pre_value_generic(
    const GqaFusedNormResidualParams& p, const BF16* x, int i, float ix) {
    float a = __bfloat162float(x[i]) * ix;
    if (p.w_pre != nullptr) {
        float w = __bfloat162float(p.w_pre[i]);
        if (p.pre_unit_offset) w += 1.0f;
        a *= w;
    }
    return __bfloat162float(__float2bfloat16_rn(a));
}

template <Nvfp4ActScaleMode kScaleMode>
__global__ __launch_bounds__(256)
void gqa_fused_norm_residual_to_nvfp4_generic_kernel(
    GqaFusedNormResidualParams p, W3NormNvfp4Outputs o, bool swizzle, bool wide) {
    constexpr bool kDynamic = (kScaleMode == Nvfp4ActScaleMode::DynamicPerToken);
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int h = p.hidden_size;
    const int blocks = h / 16;
    const int stride = swizzle ? ((blocks + 3) & ~3) : blocks;

    if (p.pdl_wait) pdl_wait_primary();
    if (row >= p.num_tokens) {
        if (p.pdl_trigger) pdl_trigger_launch();
        for (int b = tid * 4; b < stride; b += 256 * 4) {
            *reinterpret_cast<uint32_t*>(
                o.sf + w3_swizzled_sf_offset_dev(row, b, stride)) = 0u;
        }
        return;
    }

    BF16* x = p.x_inout + static_cast<size_t>(row) * h;
    const BF16* y = p.y_in + static_cast<size_t>(row) * h;
    __shared__ float scratch[kDynamic ? 3 : 2][8];

    float sy = 0.0f;
    if (h <= 8192) {
        for (int i = tid; i < h / 8; i += 256) {
            sy += sum_sq_u4_bf16(ld_global_ca_u4(y + 8 * i));
        }
    } else {
        for (int i = tid; i < h; i += 256) {
            const float a = __bfloat162float(y[i]);
            sy = fmaf(a, a, sy);
        }
    }
    const float iy = rsqrtf(block_reduce_sum_256(sy, scratch[0]) / static_cast<float>(h) + p.post_eps);

    float sx = 0.0f;
    const int chunk = (h <= 8192) ? 8 : 1;
    for (int i = tid * chunk; i < h; i += 256 * chunk) {
        for (int j = i; j < i + chunk; ++j) {
            float w = 1.0f;
            if (p.w_post != nullptr) {
                w = __bfloat162float(p.w_post[j]);
                if (p.post_unit_offset) w += 1.0f;
            }
            const float a = fmaf(__bfloat162float(y[j]) * iy, w, __bfloat162float(x[j]));
            const BF16 r = __float2bfloat16_rn(a);
            x[j] = r;
            const float f = __bfloat162float(r);
            sx = fmaf(f, f, sx);
        }
    }
    const float ix = rsqrtf(block_reduce_sum_256(sx, scratch[1]) / static_cast<float>(h) + p.pre_eps);

    float g;
    if constexpr (kDynamic) {
        float local = 0.0f;
        for (int i = tid; i < h; i += 256) {
            local = fmaxf(local, fabsf(w3_pre_value_generic(p, x, i, ix)));
        }
        g = w3_block_reduce_max<8>(local, scratch[2]) / kNvfp4GlobalScaleNum;
    } else {
        g = (o.dev_scale != nullptr) ? *o.dev_scale : o.host_scale;
    }

    if (p.pdl_trigger) pdl_trigger_launch();
    if constexpr (kDynamic) {
        if (tid == 0) o.row_s2[row] = g;
    }
    for (int b = tid; b < ((blocks + 31) & ~31); b += 256) {
        uint8_t sf = 0u;
        if (b < blocks) {
            float v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = w3_pre_value_generic(p, x, 16 * b + i, ix);
                if (p.norm_out != nullptr) {
                    p.norm_out[static_cast<size_t>(row) * h + 16 * b + i] =
                        __float2bfloat16_rn(v[i]);
                }
            }
            uint2 bits;
            w3_quantize16(v, w3_max16(v), g, bits, sf);
            reinterpret_cast<uint2*>(o.packed)[static_cast<size_t>(row) * blocks + b] = bits;
        }
        const size_t off = swizzle
            ? w3_swizzled_sf_offset_dev(row, b, stride)
            : (static_cast<size_t>(row) * stride + b);
        if (wide) {
            const uint32_t word = w3_gather4_sf(sf);
            if (b < stride && (b & 3) == 0) {
                *reinterpret_cast<uint32_t*>(o.sf + off) = word;
            }
        } else if (b < stride) {
            o.sf[off] = sf;
        }
    }
}

} // namespace q4::engine::gqa_rmsnorm_detail

namespace q4::engine {

void launch_gqa_rmsnorm(const GqaRmsNormParams& params, cudaStream_t stream) {
    if (params.num_tokens <= 0 || params.hidden_size <= 0) return;
    if (params.x == nullptr || params.out == nullptr) {
        throw std::invalid_argument("launch_gqa_rmsnorm: x and out must be non-null");
    }
    if (params.add_unit_offset) {
        gqa_rmsnorm_detail::dispatch_rmsnorm_pdl<true>(params, stream);
    } else {
        gqa_rmsnorm_detail::dispatch_rmsnorm_pdl<false>(params, stream);
    }
}

void launch_gqa_residual_add_rmsnorm(
    const GqaResidualRmsNormParams& params, cudaStream_t stream) {
    if (params.num_tokens <= 0 || params.hidden_size <= 0) return;
    if (params.x_inout == nullptr || params.y_in == nullptr) {
        throw std::invalid_argument(
            "launch_gqa_residual_add_rmsnorm: x_inout and y_in must be non-null");
    }
    const bool has_bias = (params.y_bias != nullptr);
    const bool do_norm = (params.norm_out != nullptr);
    if (do_norm) {
        if (!has_bias && !params.add_unit_offset) {
            gqa_rmsnorm_detail::dispatch_residual_add_rmsnorm_pdl<false, true, false>(params, stream);
        } else if (!has_bias && params.add_unit_offset) {
            gqa_rmsnorm_detail::dispatch_residual_add_rmsnorm_pdl<false, true, true>(params, stream);
        } else if (has_bias && !params.add_unit_offset) {
            gqa_rmsnorm_detail::dispatch_residual_add_rmsnorm_pdl<true, true, false>(params, stream);
        } else {
            gqa_rmsnorm_detail::dispatch_residual_add_rmsnorm_pdl<true, true, true>(params, stream);
        }
    } else {
        if (!has_bias) {
            gqa_rmsnorm_detail::dispatch_residual_add_rmsnorm_pdl<false, false, false>(params, stream);
        } else {
            gqa_rmsnorm_detail::dispatch_residual_add_rmsnorm_pdl<true, false, false>(params, stream);
        }
    }
}

void launch_gqa_fused_norm_residual(
    const GqaFusedNormResidualParams& params, cudaStream_t stream) {
    if (params.num_tokens <= 0 || params.hidden_size <= 0) return;
    if (params.x_inout == nullptr || params.y_in == nullptr) {
        throw std::invalid_argument("launch_gqa_fused_norm_residual: x_inout and y_in must be non-null");
    }
    const bool has_pre = (params.norm_out != nullptr);
    if (has_pre) {
        if (!params.post_unit_offset && !params.pre_unit_offset) {
            gqa_rmsnorm_detail::dispatch_fused_norm_pdl<true, false, false>(params, stream);
        } else if (params.post_unit_offset && !params.pre_unit_offset) {
            gqa_rmsnorm_detail::dispatch_fused_norm_pdl<true, true, false>(params, stream);
        } else if (!params.post_unit_offset && params.pre_unit_offset) {
            gqa_rmsnorm_detail::dispatch_fused_norm_pdl<true, false, true>(params, stream);
        } else {
            gqa_rmsnorm_detail::dispatch_fused_norm_pdl<true, true, true>(params, stream);
        }
    } else {
        if (!params.post_unit_offset) {
            gqa_rmsnorm_detail::dispatch_fused_norm_pdl<false, false, false>(params, stream);
        } else {
            gqa_rmsnorm_detail::dispatch_fused_norm_pdl<false, true, false>(params, stream);
        }
    }
}

void launch_gqa_fused_norm_residual_to_nvfp4(
    const GqaFusedNormResidualParams& norm,
    uint8_t* fp4_out,
    uint8_t* sf_out,
    float* out_row_s2,
    float a_gscale,
    const float* a_gscale_dev,
    Nvfp4ActScaleMode mode,
    bool swizzled_sf,
    cudaStream_t stream) {
    using namespace gqa_rmsnorm_detail;
    if (norm.num_tokens == 0) return;
    const auto aligned = [](const void* ptr, unsigned n) -> bool {
        return (reinterpret_cast<uintptr_t>(ptr) & (n - 1u)) == 0u;
    };
    if (norm.num_tokens < 0 || norm.hidden_size <= 0 || (norm.hidden_size & 15) != 0 ||
        norm.x_inout == nullptr || norm.y_in == nullptr ||
        fp4_out == nullptr || sf_out == nullptr ||
        (mode != Nvfp4ActScaleMode::StaticPerTensor &&
         mode != Nvfp4ActScaleMode::DynamicPerToken) ||
        (mode == Nvfp4ActScaleMode::DynamicPerToken && out_row_s2 == nullptr) ||
        !aligned(fp4_out, 8u) || !aligned(sf_out, 4u) || !aligned(norm.y_in, 16u)) {
        throw std::invalid_argument(
            "launch_gqa_fused_norm_residual_to_nvfp4: invalid arguments or alignment");
    }

    const bool exact_6656 = (norm.hidden_size == 6656) &&
        aligned(norm.x_inout, 32u) && aligned(norm.y_in, 32u) &&
        aligned(norm.w_post, 32u) && aligned(norm.w_pre, 32u) &&
        aligned(norm.norm_out, 32u);
    const bool use_pdl = norm.pdl_wait || norm.pdl_trigger;
    // SM120 scale stores use L1 for M==1, L4 for M>1 linear and S1 for swizzled.
    const bool wide_sf = (!swizzled_sf) && (norm.num_tokens > 1);
    const W3NormNvfp4Outputs out{fp4_out, sf_out, out_row_s2, a_gscale, a_gscale_dev};

    auto launch_mode = [&]<Nvfp4ActScaleMode kMode>() {
        if (!exact_6656) {
            const unsigned grid = swizzled_sf
                ? ((static_cast<unsigned>(norm.num_tokens) + 127u) & ~127u)
                : static_cast<unsigned>(norm.num_tokens);
            gqa_detail::launch_gqa_kernel(
                gqa_fused_norm_residual_to_nvfp4_generic_kernel<kMode>,
                dim3(grid), dim3(256), 0, stream, use_pdl,
                norm, out, swizzled_sf, wide_sf && ((norm.hidden_size & 63) == 0));
            return;
        }
        const unsigned grid = static_cast<unsigned>(norm.num_tokens) +
            ((swizzled_sf && ((norm.num_tokens & 127) != 0)) ? 32u : 0u);
        auto launch_layout = [&]<bool kSw, bool kWide>() {
            auto dispatch = [&]<int kPost, int kPre, int kW, int kT>() {
                gqa_detail::launch_gqa_kernel(
                    gqa_fused_norm_residual_to_nvfp4_6656_kernel<
                        kMode, kSw, kWide, kPost, kPre, kW, kT>,
                    dim3(grid), dim3(416), 0, stream, use_pdl, norm, out);
            };
            if (norm.post_unit_offset && norm.pre_unit_offset &&
                norm.pdl_wait && norm.pdl_trigger) {
                if constexpr (!kSw && !kWide && kMode == Nvfp4ActScaleMode::StaticPerTensor) {
                    if (norm.num_tokens == 1) {
                        gqa_detail::launch_gqa_kernel(
                            gqa_fused_norm_residual_to_nvfp4_6656_kernel<
                                kMode, kSw, kWide, 1, 1, 1, 1, true>,
                            dim3(grid), dim3(416), 0, stream, use_pdl, norm, out);
                        return;
                    }
                }
                dispatch.template operator()<1, 1, 1, 1>();
            } else if (norm.post_unit_offset && norm.pre_unit_offset && !use_pdl) {
                dispatch.template operator()<1, 1, 0, 0>();
            } else if (!norm.post_unit_offset && !norm.pre_unit_offset &&
                       norm.pdl_wait && norm.pdl_trigger) {
                dispatch.template operator()<0, 0, 1, 1>();
            } else if (!norm.post_unit_offset && !norm.pre_unit_offset && !use_pdl) {
                dispatch.template operator()<0, 0, 0, 0>();
            } else {
                dispatch.template operator()<-1, -1, -1, -1>();
            }
        };
        if (swizzled_sf) launch_layout.template operator()<true, false>();
        else if (wide_sf) launch_layout.template operator()<false, true>();
        else launch_layout.template operator()<false, false>();
    };

    if (mode == Nvfp4ActScaleMode::DynamicPerToken) {
        launch_mode.template operator()<Nvfp4ActScaleMode::DynamicPerToken>();
    } else {
        launch_mode.template operator()<Nvfp4ActScaleMode::StaticPerTensor>();
    }
}

} // namespace q4::engine
