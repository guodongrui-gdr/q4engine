#include "engine/ops/sampler.hpp"
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace q4::engine {

// ABI-identical to mtp.hpp::MtpVerifyDeviceOutput (checked via static_assert).
struct MtpVerifyDeviceOutput {
    int32_t drafted = 0;
    int32_t accepted = 0;
    int32_t rejected = 0;
    int32_t needs_rollback = 0;
    int32_t emitted_token = 0;
    int32_t committed_tokens[6]{}; // kMtpMaxDraftSteps + 1 == 6
};
static_assert(sizeof(MtpVerifyDeviceOutput) == 44, "MtpVerifyDeviceOutput ABI size mismatch");

namespace {

struct SamplerScalarState {
    uint32_t prefix_key;
    uint32_t remaining_k;
    uint32_t threshold_key;
    uint32_t eq_keep;
    uint32_t n_above;
    uint32_t active;
    float max_val;
    float temp;
    double total_mass;
    double remaining_mass;
    double target_mass;
    double mass_above;
    int32_t top_k;
    float top_p;
};
static_assert(sizeof(SamplerScalarState) <= 128, "SamplerScalarState exceeds reserved slot");

// Coherent L1/L2 global reads (avoid non-coherent read-only texture cache on mutable buffers).
__device__ __forceinline__ int32_t samp_ld_ca_s32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t samp_ld_ca_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t samp_ld_ca_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u8 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ float samp_ld_ca_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.ca.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ double samp_ld_ca_f64(const double* ptr) {
    double v;
    asm volatile("ld.global.ca.f64 %0, [%1];\n" : "=d"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 samp_ld_ca_bf16(const __nv_bfloat16* ptr) {
    uint16_t v;
    asm volatile("ld.global.ca.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return __ushort_as_bfloat16(v);
}

struct alignas(32) samp_u32x8 {
    uint32_t x[8];
};

__device__ __forceinline__ samp_u32x8 samp_ld_ef_efl2_v8(const void* ptr) {
    // 绕过一级缓存、二级缓存优先淘汰的 256 位宽流式读取（不额外占统一寄存器，禁止走只读缓存）。
    samp_u32x8 v;
    asm("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ samp_u32x8 samp_ld_ef_l2en_v8(const void* ptr) {
    // Direct SM120 256-bit L1 evict-first, L2 normal load (keeps multi-pass logits hot in 128 MiB L2).
    samp_u32x8 v;
    asm("ld.global.L1::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.x[0]), "=r"(v.x[1]), "=r"(v.x[2]), "=r"(v.x[3]),
          "=r"(v.x[4]), "=r"(v.x[5]), "=r"(v.x[6]), "=r"(v.x[7])
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 samp_ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ bool is_active_logit(float v) {
    return !isnan(v) && !(isinf(v) && v < 0.0f);
}

__device__ __forceinline__ double safe_exp_weight(float v, float max_v_f32) {
    if (!is_active_logit(v)) {
        return 0.0;
    }
    if (isinf(max_v_f32) && max_v_f32 > 0.0f) {
        return (isinf(v) && v > 0.0f) ? 1.0 : 0.0;
    }
    if (!isfinite(max_v_f32) || !isfinite(v)) {
        return 0.0;
    }
    return exp(static_cast<double>(v) - static_cast<double>(max_v_f32));
}

__device__ __forceinline__ double sanitize_u01(double u) {
    if (!(u >= 0.0)) return 0.0;
    if (u >= 1.0) return nextafter(1.0, 0.0);
    return u;
}

__device__ __forceinline__ __nv_bfloat162 unpack_bf16x2_u32(uint32_t bits) {
    return __halves2bfloat162(
        __ushort_as_bfloat16(static_cast<uint16_t>(bits)),
        __ushort_as_bfloat16(static_cast<uint16_t>(bits >> 16)));
}

__device__ __forceinline__ void update_bf16x2_strict_gt(
    uint32_t pair_bits, int32_t base_id, __nv_bfloat16& best_bf, int32_t& best_id) {
    const __nv_bfloat16 lo = __ushort_as_bfloat16(static_cast<uint16_t>(pair_bits));
    if (__hgt(lo, best_bf)) {
        best_bf = lo;
        best_id = base_id;
    }
    const __nv_bfloat16 hi = __ushort_as_bfloat16(static_cast<uint16_t>(pair_bits >> 16));
    if (__hgt(hi, best_bf)) {
        best_bf = hi;
        best_id = base_id + 1;
    }
}

__device__ __forceinline__ void update_bf16x8_strict_gt(
    uint4 raw, int32_t base_id, __nv_bfloat16& best_bf, int32_t& best_id) {
    const __nv_bfloat162 b0 = unpack_bf16x2_u32(raw.x);
    const __nv_bfloat162 b1 = unpack_bf16x2_u32(raw.y);
    const __nv_bfloat162 b2 = unpack_bf16x2_u32(raw.z);
    const __nv_bfloat162 b3 = unpack_bf16x2_u32(raw.w);
    const __nv_bfloat162 mx = __hmax2(__hmax2(b0, b1), __hmax2(b2, b3));
    const __nv_bfloat16 top = __hmax(mx.x, mx.y);
    if (__hgt(top, best_bf)) {
        update_bf16x2_strict_gt(raw.x, base_id + 0, best_bf, best_id);
        update_bf16x2_strict_gt(raw.y, base_id + 2, best_bf, best_id);
        update_bf16x2_strict_gt(raw.z, base_id + 4, best_bf, best_id);
        update_bf16x2_strict_gt(raw.w, base_id + 6, best_bf, best_id);
    }
}

__device__ __forceinline__ void update_bf16x16_strict_gt(
    const samp_u32x8& raw, int32_t base_id, __nv_bfloat16& best_bf, int32_t& best_id) {
    const __nv_bfloat162 b0 = unpack_bf16x2_u32(raw.x[0]);
    const __nv_bfloat162 b1 = unpack_bf16x2_u32(raw.x[1]);
    const __nv_bfloat162 b2 = unpack_bf16x2_u32(raw.x[2]);
    const __nv_bfloat162 b3 = unpack_bf16x2_u32(raw.x[3]);
    const __nv_bfloat162 b4 = unpack_bf16x2_u32(raw.x[4]);
    const __nv_bfloat162 b5 = unpack_bf16x2_u32(raw.x[5]);
    const __nv_bfloat162 b6 = unpack_bf16x2_u32(raw.x[6]);
    const __nv_bfloat162 b7 = unpack_bf16x2_u32(raw.x[7]);
    const __nv_bfloat162 m0 = __hmax2(__hmax2(b0, b1), __hmax2(b2, b3));
    const __nv_bfloat162 m1 = __hmax2(__hmax2(b4, b5), __hmax2(b6, b7));
    const __nv_bfloat162 mx = __hmax2(m0, m1);
    const __nv_bfloat16 top = __hmax(mx.x, mx.y);
    if (__hgt(top, best_bf)) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            update_bf16x2_strict_gt(raw.x[i], base_id + i * 2, best_bf, best_id);
        }
    }
}

__device__ __forceinline__ float bf16x16_max_f32(const samp_u32x8& raw) {
    const __nv_bfloat162 b0 = unpack_bf16x2_u32(raw.x[0]);
    const __nv_bfloat162 b1 = unpack_bf16x2_u32(raw.x[1]);
    const __nv_bfloat162 b2 = unpack_bf16x2_u32(raw.x[2]);
    const __nv_bfloat162 b3 = unpack_bf16x2_u32(raw.x[3]);
    const __nv_bfloat162 b4 = unpack_bf16x2_u32(raw.x[4]);
    const __nv_bfloat162 b5 = unpack_bf16x2_u32(raw.x[5]);
    const __nv_bfloat162 b6 = unpack_bf16x2_u32(raw.x[6]);
    const __nv_bfloat162 b7 = unpack_bf16x2_u32(raw.x[7]);
    const __nv_bfloat162 m0 = __hmax2(__hmax2(b0, b1), __hmax2(b2, b3));
    const __nv_bfloat162 m1 = __hmax2(__hmax2(b4, b5), __hmax2(b6, b7));
    const __nv_bfloat162 mx = __hmax2(m0, m1);
    float f = __bfloat162float(__hmax(mx.x, mx.y));
    if (isnan(f)) return -INFINITY;
    return (f == 0.0f) ? 0.0f : f;
}

__device__ __forceinline__ uint16_t extract_bf16_v8(const samp_u32x8& raw, int e) {
    const uint32_t w = raw.x[e >> 1];
    return static_cast<uint16_t>((e & 1) ? (w >> 16) : (w & 0xFFFFu));
}

__device__ __forceinline__ int32_t first_non_nan_bf16x2(uint32_t pair_bits, int32_t base_id) {
    const __nv_bfloat16 lo = __ushort_as_bfloat16(static_cast<uint16_t>(pair_bits));
    if (!__hisnan(lo)) {
        return base_id;
    }
    const __nv_bfloat16 hi = __ushort_as_bfloat16(static_cast<uint16_t>(pair_bits >> 16));
    if (!__hisnan(hi)) {
        return base_id + 1;
    }
    return -1;
}

__device__ __forceinline__ uint32_t dev_sortable_f32_key(float v) {
    if (v == 0.0f) {
        v = 0.0f;
    }
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ bool better_candidate(float a_val, int32_t a_id,
                                                 float b_val, int32_t b_id) {
    return (a_val > b_val) || (a_val == b_val && a_id < b_id);
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int32_t& id) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float o_val = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t o_id = __shfl_xor_sync(0xFFFFFFFFu, id, offset);
        if (better_candidate(o_val, o_id, val, id)) {
            val = o_val;
            id = o_id;
        }
    }
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ void contiguous_block_range(int vocab_size, int block_id, int num_blocks,
                                                       int& begin, int& end) {
    const int chunk = (vocab_size + num_blocks - 1) / num_blocks;
    begin = block_id * chunk;
    end = min(vocab_size, begin + chunk);
}

// -----------------------------------------------------------------------------
// Fused Batched Greedy Argmax over BF16 logits (breaks ties by lower token ID)
// -----------------------------------------------------------------------------
__global__ void greedy_argmax_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int vocab_size,
    int actual_blocks) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_id[kWarps];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int batch = blockIdx.y;
    const __nv_bfloat16* row = logits + static_cast<int64_t>(batch) * vocab_size;

    // -INFINITY in BF16 (0xFF80). Since threads traverse ascending token IDs,
    // strict '>' updates always keep the lowest index on exact ties (including -0.0 == +0.0)
    // and ignore NaNs (__hgt returns false if either operand is NaN).
    __nv_bfloat16 best_bf = __ushort_as_bfloat16(0xFF80u);
    int32_t best_id = vocab_size;

    const bool aligned32 = ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int stride_threads = actual_blocks * kThreads;

    if (aligned32) {
        const int vec_count = vocab_size >> 4;
        const int tail_start = vec_count << 4;
        const samp_u32x8* row_v8 = reinterpret_cast<const samp_u32x8*>(row);

        int vi = bid * kThreads + tid;
        const int stride2 = stride_threads << 1;
        for (; vi + stride_threads < vec_count; vi += stride2) {
            const samp_u32x8 r0 = samp_ld_ef_efl2_v8(row_v8 + vi);
            const samp_u32x8 r1 = samp_ld_ef_efl2_v8(row_v8 + vi + stride_threads);
            update_bf16x16_strict_gt(r0, vi << 4, best_bf, best_id);
            update_bf16x16_strict_gt(r1, (vi + stride_threads) << 4, best_bf, best_id);
        }
        if (vi < vec_count) {
            const samp_u32x8 r0 = samp_ld_ef_efl2_v8(row_v8 + vi);
            update_bf16x16_strict_gt(r0, vi << 4, best_bf, best_id);
        }

        const int tail_len = vocab_size - tail_start;
        if (bid == 0 && tid < tail_len) {
            const int i = tail_start + tid;
            const __nv_bfloat16 e = samp_ld_ca_bf16(row + i);
            if (__hgt(e, best_bf)) {
                best_bf = e;
                best_id = i;
            }
        }

        // Rare fallback: only entered if every element seen by this thread was -INF or NaN.
        if (best_id == vocab_size) {
            for (int v = bid * kThreads + tid; v < vec_count; v += stride_threads) {
                const samp_u32x8 raw = samp_ld_ef_efl2_v8(row_v8 + v);
                const int32_t base_id = v << 4;
                int32_t found = -1;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (found < 0) found = first_non_nan_bf16x2(raw.x[w], base_id + w * 2);
                }
                if (found >= 0) {
                    best_id = found;
                    break;
                }
            }
            if (best_id == vocab_size && bid == 0 && tid < tail_len) {
                const int i = tail_start + tid;
                if (!__hisnan(samp_ld_ca_bf16(row + i))) {
                    best_id = i;
                }
            }
        }
    } else if (aligned16) {
        const int vec_count = vocab_size >> 3;
        const int tail_start = vec_count << 3;
        const uint4* row_u4 = reinterpret_cast<const uint4*>(row);

        int vi = bid * kThreads + tid;
        const int stride2 = stride_threads << 1;
        for (; vi + stride_threads < vec_count; vi += stride2) {
            const uint4 r0 = samp_ld_ca_u4(row_u4 + vi);
            const uint4 r1 = samp_ld_ca_u4(row_u4 + vi + stride_threads);
            update_bf16x8_strict_gt(r0, vi << 3, best_bf, best_id);
            update_bf16x8_strict_gt(r1, (vi + stride_threads) << 3, best_bf, best_id);
        }
        if (vi < vec_count) {
            const uint4 r0 = samp_ld_ca_u4(row_u4 + vi);
            update_bf16x8_strict_gt(r0, vi << 3, best_bf, best_id);
        }

        const int tail_len = vocab_size - tail_start;
        if (bid == 0 && tid < tail_len) {
            const int i = tail_start + tid;
            const __nv_bfloat16 e = samp_ld_ca_bf16(row + i);
            if (__hgt(e, best_bf)) {
                best_bf = e;
                best_id = i;
            }
        }

        // Rare fallback: only entered if every element seen by this thread was -INF or NaN.
        if (best_id == vocab_size) {
            for (int v = bid * kThreads + tid; v < vec_count; v += stride_threads) {
                const uint4 raw = samp_ld_ca_u4(row_u4 + v);
                const int32_t base_id = v << 3;
                int32_t found = first_non_nan_bf16x2(raw.x, base_id + 0);
                if (found < 0) found = first_non_nan_bf16x2(raw.y, base_id + 2);
                if (found < 0) found = first_non_nan_bf16x2(raw.z, base_id + 4);
                if (found < 0) found = first_non_nan_bf16x2(raw.w, base_id + 6);
                if (found >= 0) {
                    best_id = found;
                    break;
                }
            }
            if (best_id == vocab_size && bid == 0 && tid < tail_len) {
                const int i = tail_start + tid;
                if (!__hisnan(samp_ld_ca_bf16(row + i))) {
                    best_id = i;
                }
            }
        }
    } else {
        for (int i = bid * kThreads + tid; i < vocab_size; i += stride_threads) {
            const __nv_bfloat16 e = samp_ld_ca_bf16(row + i);
            if (__hgt(e, best_bf)) {
                best_bf = e;
                best_id = i;
            }
        }
        if (best_id == vocab_size) {
            for (int i = bid * kThreads + tid; i < vocab_size; i += stride_threads) {
                if (!__hisnan(samp_ld_ca_bf16(row + i))) {
                    best_id = i;
                    break;
                }
            }
        }
    }

    float best_val = __bfloat162float(best_bf);
    warp_reduce_argmax(best_val, best_id);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        float v = (lane < kWarps) ? s_val[lane] : -INFINITY;
        int32_t id = (lane < kWarps) ? s_id[lane] : vocab_size;
        warp_reduce_argmax(v, id);
        if (lane == 0) {
            const int out_idx = batch * actual_blocks + bid;
            partial_vals[out_idx] = v;
            partial_ids[out_idx] = id;
        }
    }
}

__global__ void greedy_argmax_stage2_warp_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_token_ids,
    int count,
    int vocab_size) {
    const int lane = threadIdx.x;
    const int batch = blockIdx.x;
    const int base = batch * count;
    float best_val = (lane < count) ? samp_ld_ca_f32(partial_vals + base + lane) : -INFINITY;
    int32_t best_id = (lane < count) ? samp_ld_ca_s32(partial_ids + base + lane) : 0x7FFFFFFF;
    warp_reduce_argmax(best_val, best_id);
    if (lane == 0) {
        out_token_ids[batch] = (best_id >= 0 && best_id < vocab_size) ? best_id : 0;
    }
}

__global__ void greedy_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    int32_t* __restrict__ out_token_ids,
    int blocks_per_row,
    int vocab_size) {
    constexpr int kMaxWarps = 8;
    __shared__ float s_val[kMaxWarps];
    __shared__ int32_t s_id[kMaxWarps];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    const int batch = blockIdx.x;
    const int base = batch * blocks_per_row;
    float best_val = -INFINITY;
    int32_t best_id = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < blocks_per_row; i += blockDim.x) {
        const float v = samp_ld_ca_f32(partial_vals + base + i);
        const int32_t id = samp_ld_ca_s32(partial_ids + base + i);
        if (better_candidate(v, id, best_val, best_id)) {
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
        float v = (lane < num_warps) ? s_val[lane] : -INFINITY;
        int32_t id = (lane < num_warps) ? s_id[lane] : 0x7FFFFFFF;
        warp_reduce_argmax(v, id);
        if (lane == 0) {
            out_token_ids[batch] = (id >= 0 && id < vocab_size) ? id : 0;
        }
    }
}

// -----------------------------------------------------------------------------
// Penalty count accumulation + logit processing + temperature scaling
// -----------------------------------------------------------------------------
__global__ void build_token_counts_kernel(
    const int32_t* __restrict__ prompt_ids,
    int prompt_len,
    const int32_t* __restrict__ output_ids,
    int output_len,
    int32_t* __restrict__ counts,
    uint8_t* __restrict__ seen,
    int vocab_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < output_len) {
        const int32_t tok = samp_ld_ca_s32(output_ids + idx);
        if (tok >= 0 && tok < vocab_size) {
            atomicAdd(&counts[tok], 1);
            seen[tok] = 1;
        }
    }
    if (idx < prompt_len) {
        const int32_t tok = samp_ld_ca_s32(prompt_ids + idx);
        if (tok >= 0 && tok < vocab_size) {
            seen[tok] = 1;
        }
    }
}

__global__ void apply_penalties_and_temp_kernel(
    const __nv_bfloat16* __restrict__ in_logits,
    float* __restrict__ work_logits,
    const int32_t* __restrict__ counts,
    const uint8_t* __restrict__ seen,
    int vocab_size,
    bool has_rep,
    float rep_penalty,
    float inv_rep_penalty,
    bool has_freq,
    float freq_penalty,
    bool has_pres,
    float pres_penalty,
    float temperature) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) {
        return;
    }
    float x = __bfloat162float(samp_ld_ca_bf16(in_logits + i));
    if (isnan(x)) {
        x = -INFINITY;
    }
    if (has_rep && samp_ld_ca_u8(seen + i) != 0) {
        x *= (x > 0.0f) ? inv_rep_penalty : rep_penalty;
    }
    if (has_freq || has_pres) {
        const int32_t c = samp_ld_ca_s32(counts + i);
        if (c > 0) {
            if (has_freq) {
                x -= freq_penalty * static_cast<float>(c);
            }
            if (has_pres) {
                x -= pres_penalty;
            }
        }
    }
    if (temperature != 0.0f && temperature != 1.0f) {
        x /= temperature;
    }
    if (isnan(x)) {
        x = -INFINITY;
    }
    work_logits[i] = x;
}

__global__ void greedy_argmax_f32_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int vocab_size,
    int blocks_per_row) {
    constexpr int kThreads = 256;
    __shared__ float s_val[kThreads / 32];
    __shared__ int32_t s_id[kThreads / 32];

    const int bid = blockIdx.x;
    float best_val = -INFINITY;
    int32_t best_id = vocab_size;
    for (int i = bid * kThreads + threadIdx.x; i < vocab_size; i += blocks_per_row * kThreads) {
        const float v = samp_ld_ca_f32(logits + i);
        if (better_candidate(v, i, best_val, best_id)) {
            best_val = v;
            best_id = i;
        }
    }
    warp_reduce_argmax(best_val, best_id);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_id[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kThreads / 32) ? s_val[lane] : -INFINITY;
        int32_t id = (lane < kThreads / 32) ? s_id[lane] : vocab_size;
        warp_reduce_argmax(v, id);
        if (lane == 0) {
            partial_vals[bid] = v;
            partial_ids[bid] = id;
        }
    }
}

// -----------------------------------------------------------------------------
// Max logit reduction + min_p filter
// -----------------------------------------------------------------------------
__global__ void reduce_max_f32_stage1_kernel(
    const float* __restrict__ x,
    float* __restrict__ partial_vals,
    int vocab_size,
    int blocks_per_row) {
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    float m = -INFINITY;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < vocab_size; i += blocks_per_row * kThreads) {
        m = fmaxf(m, samp_ld_ca_f32(x + i));
    }
    m = warp_reduce_max_f32(m);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = m;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kThreads / 32) ? smem[lane] : -INFINITY;
        v = warp_reduce_max_f32(v);
        if (lane == 0) {
            partial_vals[blockIdx.x] = v;
        }
    }
}

__global__ void reduce_max_f32_stage2_kernel(
    const float* __restrict__ partial_vals,
    SamplerScalarState* __restrict__ state,
    int blocks_per_row) {
    constexpr int kMaxWarps = 8;
    __shared__ float smem[kMaxWarps];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < blocks_per_row; i += blockDim.x) {
        m = fmaxf(m, samp_ld_ca_f32(partial_vals + i));
    }
    m = warp_reduce_max_f32(m);
    if (lane == 0) {
        smem[warp] = m;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < num_warps) ? smem[lane] : -INFINITY;
        v = warp_reduce_max_f32(v);
        if (lane == 0) {
            state->max_val = v;
        }
    }
}

__global__ void apply_min_p_kernel(
    float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    int vocab_size,
    float log_min_p) {
    const float threshold = samp_ld_ca_f32(&state->max_val) + log_min_p;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab_size && samp_ld_ca_f32(x + i) < threshold) {
        x[i] = -INFINITY;
    }
}

// -----------------------------------------------------------------------------
// Exact Top-K via 4-pass 8-bit order-preserving radix select + lower-ID tie-break
// -----------------------------------------------------------------------------
__global__ void init_topk_state_kernel(SamplerScalarState* __restrict__ state, int k) {
    state->prefix_key = 0u;
    state->remaining_k = static_cast<uint32_t>(k);
    state->threshold_key = 0u;
    state->n_above = 0u;
    state->eq_keep = 0u;
}

__global__ void clear_hist_u32_kernel(uint32_t* __restrict__ hist) {
    hist[threadIdx.x] = 0u;
}

__global__ void topk_radix_hist_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    uint32_t* __restrict__ hist,
    int vocab_size,
    int shift,
    uint32_t prefix_mask) {
    __shared__ uint32_t local_hist[kSamplerRadixBins];
    local_hist[threadIdx.x] = 0u;
    __syncthreads();

    const uint32_t prefix = samp_ld_ca_u32(&state->prefix_key);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&local_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();

    const uint32_t c = local_hist[threadIdx.x];
    if (c > 0u) {
        atomicAdd(&hist[threadIdx.x], c);
    }
}

__global__ void topk_radix_select_kernel(
    const uint32_t* __restrict__ hist,
    SamplerScalarState* __restrict__ state,
    int shift) {
    uint32_t rem = samp_ld_ca_u32(&state->remaining_k);
    int chosen = 0;
    int last_nonempty = 0;
    for (int b = 255; b >= 0; --b) {
        const uint32_t c = samp_ld_ca_u32(hist + b);
        if (c > 0u) {
            last_nonempty = b;
        }
        if (rem > c) {
            rem -= c;
        } else {
            chosen = b;
            rem = min(rem, c);
            break;
        }
        if (b == 0) {
            chosen = last_nonempty;
            rem = samp_ld_ca_u32(hist + last_nonempty);
        }
    }
    state->prefix_key |= (static_cast<uint32_t>(chosen) << shift);
    state->remaining_k = rem;
    if (shift == 0) {
        state->threshold_key = state->prefix_key;
    }
}

__global__ void topk_count_above_eq_kernel(
    const float* __restrict__ x,
    SamplerScalarState* __restrict__ state,
    int32_t* __restrict__ block_eq_counts,
    int vocab_size) {
    constexpr int kThreads = 256;
    __shared__ int32_t s_above;
    __shared__ int32_t s_eq;
    if (threadIdx.x == 0) {
        s_above = 0;
        s_eq = 0;
    }
    __syncthreads();

    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    int32_t my_above = 0;
    int32_t my_eq = 0;
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if (key > thresh) {
                ++my_above;
            } else if (key == thresh) {
                ++my_eq;
            }
        }
    }
    if (my_above > 0) {
        atomicAdd(&s_above, my_above);
    }
    if (my_eq > 0) {
        atomicAdd(&s_eq, my_eq);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        block_eq_counts[blockIdx.x] = s_eq;
        if (s_above > 0) {
            atomicAdd(&state->n_above, static_cast<uint32_t>(s_above));
        }
    }
}

__global__ void topk_scan_eq_offsets_kernel(
    int32_t* __restrict__ block_eq_counts,
    SamplerScalarState* __restrict__ state,
    int num_blocks,
    int k) {
    if (threadIdx.x != 0) {
        return;
    }
    int32_t running = 0;
    for (int b = 0; b < num_blocks; ++b) {
        const int32_t c = samp_ld_ca_s32(block_eq_counts + b);
        block_eq_counts[b] = running;
        running += c;
    }
    const uint32_t n_above = samp_ld_ca_u32(&state->n_above);
    state->eq_keep = (static_cast<uint32_t>(k) > n_above)
        ? (static_cast<uint32_t>(k) - n_above)
        : 0u;
}

__global__ void topk_apply_mask_kernel(
    float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const int32_t* __restrict__ block_eq_offsets,
    int vocab_size) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ int32_t warp_eq[kWarps];

    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const uint32_t eq_keep = samp_ld_ca_u32(&state->eq_keep);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    uint32_t eq_cursor = static_cast<uint32_t>(samp_ld_ca_s32(block_eq_offsets + blockIdx.x));

    // Step in exact ascending token-ID order inside each contiguous block range.
    for (int base = begin; base < end; base += kThreads) {
        const int i = base + threadIdx.x;
        bool valid = (i < end);
        float v = valid ? samp_ld_ca_f32(x + i) : -INFINITY;
        bool is_eq = false;
        if (valid && is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if (key < thresh) {
                x[i] = -INFINITY;
            } else if (key == thresh) {
                is_eq = true;
            }
        }
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const int lane_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) {
            warp_eq[warp] = __popc(ballot);
        }
        __syncthreads();
        if (is_eq) {
            uint32_t prior_warps = 0u;
            for (int w = 0; w < warp; ++w) {
                prior_warps += static_cast<uint32_t>(warp_eq[w]);
            }
            const uint32_t rank = eq_cursor + prior_warps + static_cast<uint32_t>(lane_rank);
            if (rank >= eq_keep) {
                x[i] = -INFINITY;
            }
        }
        uint32_t step_eq = 0u;
        for (int w = 0; w < kWarps; ++w) {
            step_eq += static_cast<uint32_t>(warp_eq[w]);
        }
        eq_cursor += step_eq;
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// Exact Top-P (nucleus) via 4-pass 8-bit radix mass select in FP64
// -----------------------------------------------------------------------------
__global__ void sum_exp_f64_stage1_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    double* __restrict__ block_sums,
    int vocab_size) {
    constexpr int kThreads = 256;
    __shared__ double smem[kThreads / 32];
    const float max_v = samp_ld_ca_f32(&state->max_val);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    double sum = 0.0;
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
        const float v = samp_ld_ca_f32(x + i);
        const double w = safe_exp_weight(v, max_v);
        if (w > 0.0) {
            sum += w;
        }
    }
    sum = warp_reduce_sum_f64(sum);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        double v = (lane < kThreads / 32) ? smem[lane] : 0.0;
        v = warp_reduce_sum_f64(v);
        if (lane == 0) {
            block_sums[blockIdx.x] = v;
        }
    }
}

__global__ void init_topp_state_kernel(
    const double* __restrict__ block_sums,
    SamplerScalarState* __restrict__ state,
    int num_blocks,
    double top_p) {
    if (threadIdx.x != 0) {
        return;
    }
    double total = 0.0;
    for (int b = 0; b < num_blocks; ++b) {
        total += samp_ld_ca_f64(block_sums + b);
    }
    state->total_mass = total;
    state->target_mass = top_p * total;
    state->remaining_mass = top_p * total;
    state->prefix_key = 0u;
    state->threshold_key = 0u;
    state->mass_above = 0.0;
}

__global__ void clear_hist_f64_kernel(double* __restrict__ hist) {
    hist[threadIdx.x] = 0.0;
}

__global__ void topp_radix_hist_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    double* __restrict__ hist,
    int vocab_size,
    int shift,
    uint32_t prefix_mask) {
    __shared__ double local_hist[kSamplerRadixBins];
    local_hist[threadIdx.x] = 0.0;
    __syncthreads();

    const uint32_t prefix = samp_ld_ca_u32(&state->prefix_key);
    const float max_v = samp_ld_ca_f32(&state->max_val);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if ((key & prefix_mask) == prefix) {
                const double w = safe_exp_weight(v, max_v);
                if (w > 0.0) {
                    atomicAdd(&local_hist[(key >> shift) & 0xFFu], w);
                }
            }
        }
    }
    __syncthreads();

    const double m = local_hist[threadIdx.x];
    if (m > 0.0) {
        atomicAdd(&hist[threadIdx.x], m);
    }
}

__global__ void topp_radix_select_kernel(
    const double* __restrict__ hist,
    SamplerScalarState* __restrict__ state,
    int shift) {
    double rem = samp_ld_ca_f64(&state->remaining_mass);
    int chosen = 0;
    int last_nonempty = 0;
    for (int b = 255; b >= 0; --b) {
        const double m = samp_ld_ca_f64(hist + b);
        if (m > 0.0) {
            last_nonempty = b;
        }
        if (rem > m) {
            rem -= m;
        } else {
            chosen = b;
            rem = fmin(rem, m);
            break;
        }
        if (b == 0) {
            chosen = last_nonempty;
            rem = samp_ld_ca_f64(hist + last_nonempty);
        }
    }
    state->prefix_key |= (static_cast<uint32_t>(chosen) << shift);
    state->remaining_mass = rem;
    if (shift == 0) {
        state->threshold_key = state->prefix_key;
    }
}

__global__ void topp_mass_above_eq_kernel(
    const float* __restrict__ x,
    SamplerScalarState* __restrict__ state,
    double* __restrict__ block_eq_sums,
    int vocab_size) {
    constexpr int kThreads = 256;
    __shared__ double smem_above[kThreads / 32];
    __shared__ double smem_eq[kThreads / 32];

    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const float max_v = samp_ld_ca_f32(&state->max_val);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    double my_above = 0.0;
    double my_eq = 0.0;
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            const double w = safe_exp_weight(v, max_v);
            if (key > thresh) {
                my_above += w;
            } else if (key == thresh) {
                my_eq += w;
            }
        }
    }
    my_above = warp_reduce_sum_f64(my_above);
    my_eq = warp_reduce_sum_f64(my_eq);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_above[warp] = my_above;
        smem_eq[warp] = my_eq;
    }
    __syncthreads();
    if (warp == 0) {
        double a = (lane < kThreads / 32) ? smem_above[lane] : 0.0;
        double e = (lane < kThreads / 32) ? smem_eq[lane] : 0.0;
        a = warp_reduce_sum_f64(a);
        e = warp_reduce_sum_f64(e);
        if (lane == 0) {
            block_eq_sums[blockIdx.x] = e;
            if (a > 0.0) {
                atomicAdd(&state->mass_above, a);
            }
        }
    }
}

// Fast parallel mask for top_p after computing exact eq_cutoff_idx in a single thread.
__global__ void topp_find_eq_cutoff_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const double* __restrict__ block_eq_sums,
    int32_t* __restrict__ out_cutoff_idx,
    int num_blocks,
    int vocab_size) {
    if (threadIdx.x != 0) {
        return;
    }
    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const double need_eq = samp_ld_ca_f64(&state->target_mass) - samp_ld_ca_f64(&state->mass_above);
    int32_t cutoff = vocab_size - 1;
    if (need_eq <= 0.0) {
        cutoff = -1;
    } else {
        double prefix = 0.0;
        int target_block = -1;
        for (int b = 0; b < num_blocks; ++b) {
            const double bs = samp_ld_ca_f64(block_eq_sums + b);
            if (prefix + bs >= need_eq && bs > 0.0) {
                target_block = b;
                break;
            }
            prefix += bs;
        }
        if (target_block >= 0) {
            int begin = 0, end = 0;
            contiguous_block_range(vocab_size, target_block, num_blocks, begin, end);
            const float max_v = samp_ld_ca_f32(&state->max_val);
            double running = prefix;
            for (int i = begin; i < end; ++i) {
                const float v = samp_ld_ca_f32(x + i);
                if (is_active_logit(v) && dev_sortable_f32_key(v) == thresh) {
                    running += safe_exp_weight(v, max_v);
                    if (running >= need_eq) {
                        cutoff = i;
                        break;
                    }
                }
            }
        }
    }
    *out_cutoff_idx = cutoff;
}

__global__ void topp_mask_parallel_kernel(
    float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const int32_t* __restrict__ cutoff_idx_ptr,
    int vocab_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) {
        return;
    }
    const float v = samp_ld_ca_f32(x + i);
    if (!is_active_logit(v)) {
        return;
    }
    const uint32_t key = dev_sortable_f32_key(v);
    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const int32_t cutoff = samp_ld_ca_s32(cutoff_idx_ptr);
    if (key < thresh || (key == thresh && i > cutoff)) {
        x[i] = -INFINITY;
    }
}

// -----------------------------------------------------------------------------
// Deterministic FP64 categorical CDF draw matching q4engine/reference/sampling.py
// -----------------------------------------------------------------------------
__global__ void categorical_draw_f64_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const double* __restrict__ block_sums,
    int32_t* __restrict__ out_token_id,
    int num_blocks,
    int vocab_size,
    double uniform_u) {
    if (threadIdx.x != 0) {
        return;
    }
    double total = 0.0;
    for (int b = 0; b < num_blocks; ++b) {
        total += samp_ld_ca_f64(block_sums + b);
    }
    if (!(total > 0.0) || !isfinite(total)) {
        *out_token_id = 0;
        return;
    }
    const double u_safe = sanitize_u01(uniform_u);
    const double target = fmin(u_safe * total, nextafter(total, 0.0));
    double prefix = 0.0;
    double last_nonzero_prefix = 0.0;
    int chosen_block = num_blocks - 1;
    int last_nonzero_block = 0;
    for (int b = 0; b < num_blocks; ++b) {
        const double bs = samp_ld_ca_f64(block_sums + b);
        if (bs > 0.0) {
            last_nonzero_block = b;
            last_nonzero_prefix = prefix;
            if (prefix + bs > target) {
                chosen_block = b;
                break;
            }
        }
        prefix += bs;
        if (b == num_blocks - 1) {
            chosen_block = last_nonzero_block;
            prefix = last_nonzero_prefix;
        }
    }
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, chosen_block, num_blocks, begin, end);
    const float max_v = samp_ld_ca_f32(&state->max_val);
    double running = prefix;
    int32_t last_nonzero_id = begin;
    for (int i = begin; i < end; ++i) {
        const float v = samp_ld_ca_f32(x + i);
        const double w = safe_exp_weight(v, max_v);
        if (w > 0.0) {
            last_nonzero_id = i;
            running += w;
            if (running > target) {
                *out_token_id = i;
                return;
            }
        }
    }
    *out_token_id = (last_nonzero_id >= 0 && last_nonzero_id < vocab_size) ? last_nonzero_id : 0;
}

// -----------------------------------------------------------------------------
// Fast SM120 2-Kernel Top-K (1 <= K <= 64) + FP64 Softmax + Top-P + Draw
// and Exact Lossless Delta-Drafter MTP Rejection Sampling
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint16_t extract_bf16_u4(uint4 raw, int e) {
    const uint32_t w = (e < 4) ? ((e < 2) ? raw.x : raw.y) : ((e < 6) ? raw.z : raw.w);
    return static_cast<uint16_t>((e & 1) ? (w >> 16) : (w & 0xFFFFu));
}

// Parallel bitonic sort of 256 (float val, int32_t id) pairs in shared memory
// using 128 active threads (of 256), descending in better_candidate(a, b).
__device__ __forceinline__ void block_bitonic_sort_256(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int tid) {
    if (tid < 128) {
        #pragma unroll
        for (int k = 2; k <= 64; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int low = tid & (j - 1);
                const int ix = ((tid - low) << 1) | low;
                const int iy = ix + j;
                const float vx = s_val[ix];
                const int32_t idx = s_id[ix];
                const float vy = s_val[iy];
                const int32_t idy = s_id[iy];
                const bool desc = ((ix & k) == 0);
                const bool y_better = better_candidate(vy, idy, vx, idx);
                if (desc ? y_better : !y_better) {
                    s_val[ix] = vy;
                    s_id[ix] = idy;
                    s_val[iy] = vx;
                    s_id[iy] = idx;
                }
                __syncwarp();
            }
        }
    }
    #pragma unroll
    for (int k = 128; k <= 256; k <<= 1) {
        __syncthreads();
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 128) {
                const int low = tid & (j - 1);
                const int ix = ((tid - low) << 1) | low;
                const int iy = ix + j;
                const float vx = s_val[ix];
                const int32_t idx = s_id[ix];
                const float vy = s_val[iy];
                const int32_t idy = s_id[iy];
                const bool desc = ((ix & k) == 0);
                const bool y_better = better_candidate(vy, idy, vx, idx);
                if (desc ? y_better : !y_better) {
                    s_val[ix] = vy;
                    s_id[ix] = idy;
                    s_val[iy] = vx;
                    s_id[iy] = idx;
                }
            }
            if (j >= 64) {
                __syncthreads();
            } else if (tid < 128) {
                __syncwarp();
            }
        }
    }
    __syncthreads();
}

// Warp-aggregated push into s_val[64 + s_count..] (1 atomicAdd per active warp instead of per thread).
__device__ __forceinline__ void warp_push_candidate(
    bool push,
    float v,
    int32_t id,
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int32_t* __restrict__ s_count) {
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, push);
    if (mask == 0u) return;
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(mask) - 1;
    int warp_base = 0;
    if (lane == leader) {
        warp_base = atomicAdd(s_count, __popc(mask));
    }
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, leader);
    if (push) {
        const int rank = __popc(mask & ((1u << lane) - 1u));
        const int dst = kFastTopKMax + warp_base + rank;
        s_val[dst] = v;
        s_id[dst] = id;
    }
}

// Parallel bitonic sort of 512 (float val, int32_t id) pairs in shared memory
// using 256 threads, descending in better_candidate(a, b) (index 0 = best).
// Intra-warp steps (j <= 32) stay within each warp's 64-element slice.
__device__ __forceinline__ void block_bitonic_sort_512(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int tid) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = tid & (j - 1);
            const int ix = ((tid - low) << 1) | low;
            const int iy = ix + j;
            const float vx = s_val[ix];
            const int32_t idx = s_id[ix];
            const float vy = s_val[iy];
            const int32_t idy = s_id[iy];
            const bool desc = ((ix & k) == 0);
            const bool y_better = better_candidate(vy, idy, vx, idx);
            if (desc ? y_better : !y_better) {
                s_val[ix] = vy;
                s_id[ix] = idy;
                s_val[iy] = vx;
                s_id[iy] = idx;
            }
            __syncwarp();
        }
    }
    #pragma unroll
    for (int k = 128; k <= 512; k <<= 1) {
        __syncthreads();
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = tid & (j - 1);
            const int ix = ((tid - low) << 1) | low;
            const int iy = ix + j;
            const float vx = s_val[ix];
            const int32_t idx = s_id[ix];
            const float vy = s_val[iy];
            const int32_t idy = s_id[iy];
            const bool desc = ((ix & k) == 0);
            const bool y_better = better_candidate(vy, idy, vx, idx);
            if (desc ? y_better : !y_better) {
                s_val[ix] = vy;
                s_id[ix] = idy;
                s_val[iy] = vx;
                s_id[iy] = idx;
            }
            if (j >= 64) {
                __syncthreads();
            } else {
                __syncwarp();
            }
        }
    }
    __syncthreads();
}

// 在共享内存中对 256 个浮点数做降序双调排序（仅排数值，不带编号）
// using 128 threads (only 3 __syncthreads() total). Used to seed exact top-K threshold.
__device__ __forceinline__ void block_bitonic_sort_256_f32(
    float* __restrict__ s_val,
    int tid) {
    if (tid < 128) {
        #pragma unroll
        for (int k = 2; k <= 64; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int low = tid & (j - 1);
                const int ix = ((tid - low) << 1) | low;
                const int iy = ix + j;
                const float vx = s_val[ix];
                const float vy = s_val[iy];
                const bool desc = ((ix & k) == 0);
                if (desc ? (vy > vx) : (vy < vx)) {
                    s_val[ix] = vy;
                    s_val[iy] = vx;
                }
                __syncwarp();
            }
        }
    }
    #pragma unroll
    for (int k = 128; k <= 256; k <<= 1) {
        __syncthreads();
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 128) {
                const int low = tid & (j - 1);
                const int ix = ((tid - low) << 1) | low;
                const int iy = ix + j;
                const float vx = s_val[ix];
                const float vy = s_val[iy];
                const bool desc = ((ix & k) == 0);
                if (desc ? (vy > vx) : (vy < vx)) {
                    s_val[ix] = vy;
                    s_val[iy] = vx;
                }
            }
            if (j >= 64) {
                __syncthreads();
            } else if (tid < 128) {
                __syncwarp();
            }
        }
    }
    __syncthreads();
}

// 在共享内存中用单线程束对 64 组（数值, 编号）做双调排序（无需块内同步）。
__device__ __forceinline__ void warp_bitonic_sort_64(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int tid) {
    if (tid < 32) {
        #pragma unroll
        for (int k = 2; k <= 64; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int low = tid & (j - 1);
                const int ix = ((tid - low) << 1) | low;
                const int iy = ix + j;
                const float vx = s_val[ix];
                const int32_t idx = s_id[ix];
                const float vy = s_val[iy];
                const int32_t idy = s_id[iy];
                const bool desc = ((ix & k) == 0);
                const bool y_better = better_candidate(vy, idy, vx, idx);
                if (desc ? y_better : !y_better) {
                    s_val[ix] = vy;
                    s_id[ix] = idy;
                    s_val[iy] = vx;
                    s_id[iy] = idx;
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();
}

// 在共享内存中用双线程束对 128 组（数值, 编号）做双调排序（仅需 1 次同步）。
__device__ __forceinline__ void block_bitonic_sort_128(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int tid) {
    if (tid < 64) {
        #pragma unroll
        for (int k = 2; k <= 64; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int low = tid & (j - 1);
                const int ix = ((tid - low) << 1) | low;
                const int iy = ix + j;
                const float vx = s_val[ix];
                const int32_t idx = s_id[ix];
                const float vy = s_val[iy];
                const int32_t idy = s_id[iy];
                const bool desc = ((ix & k) == 0);
                const bool y_better = better_candidate(vy, idy, vx, idx);
                if (desc ? y_better : !y_better) {
                    s_val[ix] = vy;
                    s_id[ix] = idy;
                    s_val[iy] = vx;
                    s_id[iy] = idx;
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();
    for (int j = 64; j > 0; j >>= 1) {
        if (tid < 64) {
            const int low = tid & (j - 1);
            const int ix = ((tid - low) << 1) | low;
            const int iy = ix + j;
            const float vx = s_val[ix];
            const int32_t idx = s_id[ix];
            const float vy = s_val[iy];
            const int32_t idy = s_id[iy];
            const bool desc = ((ix & 128) == 0);
            const bool y_better = better_candidate(vy, idy, vx, idx);
            if (desc ? y_better : !y_better) {
                s_val[ix] = vy;
                s_id[ix] = idy;
                s_val[iy] = vx;
                s_id[iy] = idx;
            }
        }
        if (j >= 64) {
            __syncthreads();
        } else if (tid < 64) {
            __syncwarp();
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void block_sort_compact(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int tid,
    int count) {
    if (count <= 64) {
        warp_bitonic_sort_64(s_val, s_id, tid);
    } else if (count <= 128) {
        block_bitonic_sort_128(s_val, s_id, tid);
    } else if (count <= 256) {
        block_bitonic_sort_256(s_val, s_id, tid);
    } else {
        block_bitonic_sort_512(s_val, s_id, tid);
    }
}

// Fast block-wide exclusive scan of per-thread small integer counts (256 threads = 8 warps).
// Returns thread's exclusive prefix offset and writes total block sum into *out_total.
__device__ __forceinline__ int block_exclusive_scan_256(
    int my_count,
    int32_t* __restrict__ s_warp_totals,
    int tid,
    int& out_total) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int inc = my_count;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += n;
    }
    if (lane == 31) {
        s_warp_totals[warp] = inc;
    }
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_totals[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) {
            s_warp_totals[lane] = wt;
        }
    }
    __syncthreads();
    out_total = s_warp_totals[7];
    const int warp_prefix = (warp > 0) ? s_warp_totals[warp - 1] : 0;
    return warp_prefix + (inc - my_count);
}

__device__ __forceinline__ void fast_topk_flush_512(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int32_t* __restrict__ s_count,
    int tid,
    int k_row,
    int vocab_size,
    float& thresh_val,
    int32_t& thresh_id) {
    block_bitonic_sort_512(s_val, s_id, tid);
    thresh_val = s_val[k_row - 1];
    thresh_id = s_id[k_row - 1];
    if (tid >= k_row) {
        s_val[tid] = -INFINITY;
        s_id[tid] = vocab_size;
    }
    s_val[tid + 256] = -INFINITY;
    s_id[tid + 256] = vocab_size;
    if (tid == 0) {
        *s_count = 0;
    }
    __syncthreads();
}

__device__ __forceinline__ float bf16x8_max_f32(uint4 raw) {
    const __nv_bfloat162 b0 = unpack_bf16x2_u32(raw.x);
    const __nv_bfloat162 b1 = unpack_bf16x2_u32(raw.y);
    const __nv_bfloat162 b2 = unpack_bf16x2_u32(raw.z);
    const __nv_bfloat162 b3 = unpack_bf16x2_u32(raw.w);
    const __nv_bfloat162 mx = __hmax2(__hmax2(b0, b1), __hmax2(b2, b3));
    float f = __bfloat162float(__hmax(mx.x, mx.y));
    if (isnan(f)) return -INFINITY;
    return (f == 0.0f) ? 0.0f : f;
}

// Warp inclusive scan of 64 doubles in contiguous pair layout:
// lane l owns index (2*l) with val a, and index (2*l + 1) with val b.
// Outputs inclusive prefix sums inc_a = sum[0..2*l], inc_b = sum[0..2*l+1], returns total.
__device__ __forceinline__ double warp_inclusive_scan_64_f64(
    double a, double b, int lane, double& inc_a, double& inc_b) {
    const double pair = a + b;
    double p_inc = pair;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double up = __shfl_up_sync(0xFFFFFFFFu, p_inc, off);
        if (lane >= off) p_inc += up;
    }
    const double prior = p_inc - pair;
    inc_a = prior + a;
    inc_b = p_inc;
    return __shfl_sync(0xFFFFFFFFu, p_inc, 31);
}

__device__ __forceinline__ int warp_first_match_64(bool cond_a, bool cond_b) {
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, cond_a || cond_b);
    if (mask == 0u) return 64;
    const int first_lane = __ffs(mask) - 1;
    const uint32_t mask_a = __ballot_sync(0xFFFFFFFFu, cond_a);
    const bool first_is_a = ((mask_a >> first_lane) & 1u) != 0u;
    return (first_lane << 1) + (first_is_a ? 0 : 1);
}

__device__ __forceinline__ int warp_last_match_64(bool cond_a, bool cond_b) {
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, cond_a || cond_b);
    if (mask == 0u) return -1;
    const int last_lane = 31 - __clz(mask);
    const uint32_t mask_b = __ballot_sync(0xFFFFFFFFu, cond_b);
    const bool last_is_b = ((mask_b >> last_lane) & 1u) != 0u;
    return (last_lane << 1) + (last_is_b ? 1 : 0);
}

// Single-warp bitonic sort of 64 (float val, int32_t id) pairs descending (ZERO __syncthreads()).
__device__ __forceinline__ void warp_bitonic_sort_64_desc_only(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    int lane) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = lane & (j - 1);
            const int ix = ((lane - low) << 1) | low;
            const int iy = ix + j;
            const float vx = s_val[ix];
            const int32_t idx = s_id[ix];
            const float vy = s_val[iy];
            const int32_t idy = s_id[iy];
            const bool desc = ((ix & k) == 0);
            const bool y_better = better_candidate(vy, idy, vx, idx);
            if (desc ? y_better : !y_better) {
                s_val[ix] = vy;
                s_id[ix] = idy;
                s_val[iy] = vx;
                s_id[iy] = idx;
            }
            __syncwarp();
        }
    }
}

// Single-warp bitonic sort of 64 (int32_t id, double prob) pairs by ASCENDING id (ZERO __syncthreads()).
__device__ __forceinline__ void warp_bitonic_sort_64_asc_id(
    int32_t* __restrict__ s_id,
    double* __restrict__ s_prob,
    int lane) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = lane & (j - 1);
            const int ix = ((lane - low) << 1) | low;
            const int iy = ix + j;
            const int32_t idx = s_id[ix];
            const int32_t idy = s_id[iy];
            const bool asc = ((ix & k) == 0);
            if (asc ? (idy < idx) : (idy > idx)) {
                const double px = s_prob[ix];
                const double py = s_prob[iy];
                s_id[ix] = idy;
                s_id[iy] = idx;
                s_prob[ix] = py;
                s_prob[iy] = px;
            }
            __syncwarp();
        }
    }
}

// 纯寄存器内完成单线程束 32 组（数值, 编号）降序双调排序（不用共享内存）。
__device__ __forceinline__ void warp_reg_bitonic_sort_32_desc(
    float& val, int32_t& id, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float oval = __shfl_xor_sync(0xFFFFFFFFu, val, j);
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, j);
            const bool desc_dir = ((lane & k) == 0);
            const bool is_hi = ((lane & j) != 0);
            const bool want_better = (desc_dir != is_hi);
            const bool o_better = better_candidate(oval, oid, val, id);
            if (want_better ? o_better : !o_better) {
                val = oval;
                id = oid;
            }
        }
    }
}

// Register-only warp bitonic sort of up to 32 (int32_t id, double prob) pairs by ASCENDING id
// （不用共享内存；max_n <= 16 时跳过 k=32 轮次）。
__device__ __forceinline__ void warp_reg_bitonic_sort_32_asc_id(
    int32_t& id, double& prob, int lane, int max_n) {
    #pragma unroll
    for (int k = 2; k <= 16; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, j);
            const double oprob = __shfl_xor_sync(0xFFFFFFFFu, prob, j);
            const bool asc_dir = ((lane & k) == 0);
            const bool is_hi = ((lane & j) != 0);
            const bool want_larger = (asc_dir == is_hi);
            if (want_larger ? (oid > id) : (oid < id)) {
                id = oid;
                prob = oprob;
            }
        }
    }
    if (max_n > 16) {
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, j);
            const double oprob = __shfl_xor_sync(0xFFFFFFFFu, prob, j);
            const bool is_hi = ((lane & j) != 0);
            if (is_hi ? (oid > id) : (oid < id)) {
                id = oid;
                prob = oprob;
            }
        }
    }
}

__device__ __forceinline__ double warp_inclusive_scan_32_f64(
    double v, int lane, double& inc_out) {
    double s = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double up = __shfl_up_sync(0xFFFFFFFFu, s, off);
        if (lane >= off) s += up;
    }
    inc_out = s;
    return __shfl_sync(0xFFFFFFFFu, s, 31);
}

// 纯寄存器内完成 keep <= 32 时的按编号升序抽样与投机拒绝尾部计算（不用共享内存）。
__device__ __forceinline__ void warp_reg_draw_32(
    int32_t id,
    double w,
    int lane,
    int keep,
    int vocab_size,
    bool is_mtp_draft_step,
    int32_t draft_tok,
    double u_acc,
    double u_samp,
    int32_t& out_tok,
    uint8_t& out_acc) {
    warp_reg_bitonic_sort_32_asc_id(id, w, lane, keep);

    double cdf = 0.0;
    const double sum_keep = warp_inclusive_scan_32_f64(w, lane, cdf);
    const uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, w > 0.0);
    const int last_nz_lane = (nz_mask != 0u) ? (31 - __clz(nz_mask)) : 0;
    const int32_t last_nz_id = (nz_mask != 0u) ? __shfl_sync(0xFFFFFFFFu, id, last_nz_lane) : 0;

    if (!is_mtp_draft_step) {
        const double u = sanitize_u01(u_samp);
        const double target = fmin(u * sum_keep, nextafter(sum_keep, 0.0));
        const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, (w > 0.0) && (cdf > target));
        const int hit_lane = (hit_mask != 0u) ? (__ffs(hit_mask) - 1) : -1;
        const int32_t chosen = (hit_lane >= 0) ? __shfl_sync(0xFFFFFFFFu, id, hit_lane) : last_nz_id;
        if (lane == 0) {
            out_tok = (chosen >= 0 && chosen < vocab_size) ? chosen : 0;
            out_acc = 1u;
        }
        return;
    }

    const bool hit_d = (w > 0.0) && (id == draft_tok);
    const uint32_t d_mask = __ballot_sync(0xFFFFFFFFu, hit_d);
    const bool found_d = (d_mask != 0u);
    const int d_lane = found_d ? (__ffs(d_mask) - 1) : 0;
    const double w_d = found_d ? __shfl_sync(0xFFFFFFFFu, w, d_lane) : 0.0;

    const double rw = hit_d ? 0.0 : w;
    double rcdf = 0.0;
    const double res_sum = warp_inclusive_scan_32_f64(rw, lane, rcdf);
    const uint32_t rnz_mask = __ballot_sync(0xFFFFFFFFu, rw > 0.0);
    const int res_last_lane = (rnz_mask != 0u) ? (31 - __clz(rnz_mask)) : -1;

    const double p_d = (sum_keep > 0.0) ? (w_d / sum_keep) : 0.0;
    const double ua = sanitize_u01(u_acc);
    if (ua < p_d || res_sum <= 1.0e-12 * sum_keep || res_last_lane < 0) {
        if (lane == 0) {
            const int32_t tok = found_d ? draft_tok : last_nz_id;
            out_tok = (tok >= 0 && tok < vocab_size) ? tok : 0;
            out_acc = (found_d || out_tok == draft_tok) ? 1u : 0u;
        }
    } else {
        const double us = sanitize_u01(u_samp);
        const double target = fmin(us * res_sum, nextafter(res_sum, 0.0));
        const uint32_t rhit_mask = __ballot_sync(0xFFFFFFFFu, (rw > 0.0) && (rcdf > target));
        const int rhit_lane = (rhit_mask != 0u) ? (__ffs(rhit_mask) - 1) : res_last_lane;
        const int32_t chosen = __shfl_sync(0xFFFFFFFFu, id, rhit_lane);
        if (lane == 0) {
            out_tok = (chosen >= 0 && chosen < vocab_size) ? chosen : 0;
            out_acc = 0u;
        }
    }
}

// 全寄存器单线程束前 K 筛选收尾（2 <= k_row <= 32，不用共享内存）。
__device__ __forceinline__ void warp_topk_epilogue_32_reg(
    float v,
    int32_t id,
    int lane,
    int k_row,
    float temp,
    float top_p,
    int vocab_size,
    bool is_mtp_draft_step,
    int32_t draft_tok,
    double u_acc,
    double u_samp,
    int32_t& out_tok,
    uint8_t& out_acc) {
    if (v == 0.0f) v = 0.0f;
    const bool act = (lane < k_row) && (id >= 0 && id < vocab_size) && is_active_logit(v);
    const bool pinf = act && isinf(v) && v > 0.0f;

    if (__ballot_sync(0xFFFFFFFFu, act) == 0u) {
        if (lane == 0) {
            out_tok = 0;
            out_acc = is_mtp_draft_step ? ((draft_tok == 0) ? 1u : 0u) : 1u;
        }
        return;
    }

    const bool any_pinf = (__ballot_sync(0xFFFFFFFFu, pinf) != 0u);
    v = act ? v : -INFINITY;
    id = act ? id : 0x7FFFFFFF;

    const float next_v = __shfl_down_sync(0xFFFFFFFFu, v, 1);
    const int32_t next_id = __shfl_down_sync(0xFFFFFFFFu, id, 1);
    const bool bad_ord = (lane + 1 < k_row) && better_candidate(next_v, next_id, v, id);
    if (__ballot_sync(0xFFFFFFFFu, bad_ord) != 0u) {
        warp_reg_bitonic_sort_32_desc(v, id, lane);
    }

    const bool a = (id < vocab_size);
    if (temp > 0.0f && temp < 0.01f) {
        temp = 0.01f;
    }
    const float raw_max_v = __shfl_sync(0xFFFFFFFFu, v, 0);

    double w = 0.0;
    if (any_pinf) {
        w = (a && isinf(v) && v > 0.0f) ? 1.0 : 0.0;
    } else {
        const float max_scaled_f32 = (temp != 1.0f) ? (raw_max_v / temp) : raw_max_v;
        if (isfinite(max_scaled_f32)) {
            const double m_d = static_cast<double>(max_scaled_f32);
            if (a) {
                const float vs = (temp != 1.0f) ? (v / temp) : v;
                w = exp(static_cast<double>(vs) - m_d);
            }
        } else {
            const double inv_t = 1.0 / static_cast<double>(temp);
            const double m_d = static_cast<double>(raw_max_v);
            if (a) w = exp((static_cast<double>(v) - m_d) * inv_t);
        }
    }

    double inc = 0.0;
    const double total_exp = warp_inclusive_scan_32_f64(w, lane, inc);
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, w > 0.0);
    if (valid_mask == 0u || !(total_exp > 0.0) || !isfinite(total_exp)) {
        if (lane == 0) {
            out_tok = 0;
            out_acc = is_mtp_draft_step ? ((draft_tok == 0) ? 1u : 0u) : 1u;
        }
        return;
    }
    int keep = (31 - __clz(valid_mask)) + 1;
    if (top_p < 1.0f) {
        const double cutoff = static_cast<double>(top_p) * total_exp;
        const uint32_t ge_mask = __ballot_sync(0xFFFFFFFFu, (lane < keep) && (inc >= cutoff));
        if (ge_mask != 0u) {
            const int first_ge = __ffs(ge_mask) - 1;
            if (first_ge < keep) {
                keep = first_ge + 1;
            }
        }
    }

    if (keep == 1) {
        if (lane == 0) {
            out_tok = (id >= 0 && id < vocab_size) ? id : 0;
            out_acc = is_mtp_draft_step ? ((draft_tok == out_tok) ? 1u : 0u) : 1u;
        }
        return;
    }

    const bool keep_me = (lane < keep) && (w > 0.0);
    warp_reg_draw_32(
        keep_me ? id : 0x7FFFFFFF, keep_me ? w : 0.0,
        lane, keep, vocab_size, is_mtp_draft_step, draft_tok, u_acc, u_samp, out_tok, out_acc);
}

// Single-warp (32-thread) deterministic, NaN/+Inf/-Inf/overflow-safe Top-K (K <= 64) epilogue.
// Parallelizes FP64 softmax, nucleus top-p scan, ascending-ID bitonic sort, and CDF/MTP draw.
__device__ __forceinline__ void warp_topk_epilogue_64(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    double* __restrict__ s_prob,
    int lane,
    int k_row,
    float temp,
    float top_p,
    int vocab_size,
    bool is_mtp_draft_step,
    int32_t draft_tok,
    double u_acc,
    double u_samp,
    int32_t& out_tok,
    uint8_t& out_acc) {
    const int i0 = lane << 1;
    const int i1 = i0 + 1;
    float v0 = (i0 < k_row) ? s_val[i0] : -INFINITY;
    float v1 = (i1 < k_row) ? s_val[i1] : -INFINITY;
    int32_t id0 = (i0 < k_row) ? s_id[i0] : 0x7FFFFFFF;
    int32_t id1 = (i1 < k_row) ? s_id[i1] : 0x7FFFFFFF;
    if (v0 == 0.0f) v0 = 0.0f;
    if (v1 == 0.0f) v1 = 0.0f;

    const bool act0 = (i0 < k_row) && (id0 >= 0 && id0 < vocab_size) && is_active_logit(v0);
    const bool act1 = (i1 < k_row) && (id1 >= 0 && id1 < vocab_size) && is_active_logit(v1);
    const bool pinf0 = act0 && isinf(v0) && v0 > 0.0f;
    const bool pinf1 = act1 && isinf(v1) && v1 > 0.0f;

    if (__ballot_sync(0xFFFFFFFFu, act0 || act1) == 0u) {
        if (lane == 0) {
            out_tok = 0;
            out_acc = is_mtp_draft_step ? ((draft_tok == 0) ? 1u : 0u) : 1u;
        }
        return;
    }

    const bool any_pinf = (__ballot_sync(0xFFFFFFFFu, pinf0 || pinf1) != 0u);
    const float nv0 = act0 ? v0 : -INFINITY;
    const int32_t nid0 = act0 ? id0 : 0x7FFFFFFF;
    const float nv1 = act1 ? v1 : -INFINITY;
    const int32_t nid1 = act1 ? id1 : 0x7FFFFFFF;
    s_val[i0] = nv0;
    s_id[i0] = nid0;
    s_val[i1] = nv1;
    s_id[i1] = nid1;
    __syncwarp();

    const float next_v0 = __shfl_down_sync(0xFFFFFFFFu, nv0, 1);
    const int32_t next_id0 = __shfl_down_sync(0xFFFFFFFFu, nid0, 1);
    bool bad_ord = false;
    if (i0 + 1 < k_row) {
        bad_ord |= better_candidate(nv1, nid1, nv0, nid0);
    }
    if (i1 + 1 < k_row) {
        bad_ord |= better_candidate(next_v0, next_id0, nv1, nid1);
    }
    if (__ballot_sync(0xFFFFFFFFu, bad_ord) != 0u) {
        warp_bitonic_sort_64_desc_only(s_val, s_id, lane);
    }

    v0 = s_val[i0];
    id0 = s_id[i0];
    v1 = s_val[i1];
    id1 = s_id[i1];
    const bool a0 = (id0 < vocab_size);
    const bool a1 = (id1 < vocab_size);

    if (temp > 0.0f && temp < 0.01f) {
        temp = 0.01f;
    }
    const float raw_max_v = __shfl_sync(0xFFFFFFFFu, v0, 0);

    double w0 = 0.0;
    double w1 = 0.0;
    if (any_pinf) {
        w0 = (a0 && isinf(v0) && v0 > 0.0f) ? 1.0 : 0.0;
        w1 = (a1 && isinf(v1) && v1 > 0.0f) ? 1.0 : 0.0;
    } else {
        const float max_scaled_f32 = (temp != 1.0f) ? (raw_max_v / temp) : raw_max_v;
        if (isfinite(max_scaled_f32)) {
            const double m_d = static_cast<double>(max_scaled_f32);
            if (a0) {
                const float vs = (temp != 1.0f) ? (v0 / temp) : v0;
                w0 = exp(static_cast<double>(vs) - m_d);
            }
            if (a1) {
                const float vs = (temp != 1.0f) ? (v1 / temp) : v1;
                w1 = exp(static_cast<double>(vs) - m_d);
            }
        } else {
            const double inv_t = 1.0 / static_cast<double>(temp);
            const double m_d = static_cast<double>(raw_max_v);
            if (a0) w0 = exp((static_cast<double>(v0) - m_d) * inv_t);
            if (a1) w1 = exp((static_cast<double>(v1) - m_d) * inv_t);
        }
    }

    double inc0 = 0.0, inc1 = 0.0;
    const double total_exp = warp_inclusive_scan_64_f64(w0, w1, lane, inc0, inc1);
    const int last_valid = warp_last_match_64(w0 > 0.0, w1 > 0.0);
    if (last_valid < 0 || !(total_exp > 0.0) || !isfinite(total_exp)) {
        if (lane == 0) {
            out_tok = 0;
            out_acc = is_mtp_draft_step ? ((draft_tok == 0) ? 1u : 0u) : 1u;
        }
        return;
    }
    int keep = last_valid + 1;
    if (top_p < 1.0f) {
        const double cutoff = static_cast<double>(top_p) * total_exp;
        const int first_ge = warp_first_match_64(
            (i0 < keep) && (inc0 >= cutoff),
            (i1 < keep) && (inc1 >= cutoff));
        if (first_ge < keep) {
            keep = first_ge + 1;
        }
    }

    if (keep == 1) {
        if (lane == 0) {
            const int32_t tok0 = s_id[0];
            out_tok = (tok0 >= 0 && tok0 < vocab_size) ? tok0 : 0;
            out_acc = is_mtp_draft_step ? ((draft_tok == out_tok) ? 1u : 0u) : 1u;
        }
        return;
    }

    s_id[i0] = (i0 < keep && w0 > 0.0) ? id0 : 0x7FFFFFFF;
    s_prob[i0] = (i0 < keep && w0 > 0.0) ? w0 : 0.0;
    s_id[i1] = (i1 < keep && w1 > 0.0) ? id1 : 0x7FFFFFFF;
    s_prob[i1] = (i1 < keep && w1 > 0.0) ? w1 : 0.0;
    __syncwarp();

    if (keep <= 32) {
        warp_reg_draw_32(
            s_id[lane], s_prob[lane], lane, keep, vocab_size,
            is_mtp_draft_step, draft_tok, u_acc, u_samp, out_tok, out_acc);
        return;
    }

    warp_bitonic_sort_64_asc_id(s_id, s_prob, lane);

    id0 = s_id[i0];
    w0 = s_prob[i0];
    id1 = s_id[i1];
    w1 = s_prob[i1];

    double cdf0 = 0.0, cdf1 = 0.0;
    const double sum_keep = warp_inclusive_scan_64_f64(w0, w1, lane, cdf0, cdf1);
    const int last_nz_idx = warp_last_match_64(w0 > 0.0, w1 > 0.0);
    const int32_t last_nz_id = (last_nz_idx >= 0) ? s_id[last_nz_idx] : 0;

    if (!is_mtp_draft_step) {
        const double u = sanitize_u01(u_samp);
        const double target = fmin(u * sum_keep, nextafter(sum_keep, 0.0));
        const int hit = warp_first_match_64(
            (w0 > 0.0) && (cdf0 > target),
            (w1 > 0.0) && (cdf1 > target));
        if (lane == 0) {
            const int32_t chosen = (hit < 64) ? s_id[hit] : last_nz_id;
            out_tok = (chosen >= 0 && chosen < vocab_size) ? chosen : 0;
            out_acc = 1u;
        }
        return;
    }

    const bool hit_d0 = (w0 > 0.0) && (id0 == draft_tok);
    const bool hit_d1 = (w1 > 0.0) && (id1 == draft_tok);
    const int d_idx = warp_first_match_64(hit_d0, hit_d1);
    const double w_d = (d_idx < 64) ? s_prob[d_idx] : 0.0;

    const double rw0 = hit_d0 ? 0.0 : w0;
    const double rw1 = hit_d1 ? 0.0 : w1;
    double rcdf0 = 0.0, rcdf1 = 0.0;
    const double res_sum = warp_inclusive_scan_64_f64(rw0, rw1, lane, rcdf0, rcdf1);
    const int res_last_idx = warp_last_match_64(rw0 > 0.0, rw1 > 0.0);

    const double p_d = (sum_keep > 0.0) ? (w_d / sum_keep) : 0.0;
    const double ua = sanitize_u01(u_acc);
    if (ua < p_d || res_sum <= 1.0e-12 * sum_keep || res_last_idx < 0) {
        if (lane == 0) {
            const int32_t tok = (d_idx < 64) ? draft_tok : last_nz_id;
            out_tok = (tok >= 0 && tok < vocab_size) ? tok : 0;
            out_acc = (d_idx < 64 || out_tok == draft_tok) ? 1u : 0u;
        }
    } else {
        const double us = sanitize_u01(u_samp);
        const double target = fmin(us * res_sum, nextafter(res_sum, 0.0));
        const int hit = warp_first_match_64(
            (rw0 > 0.0) && (rcdf0 > target),
            (rw1 > 0.0) && (rcdf1 > target));
        if (lane == 0) {
            const int32_t chosen = (hit < 64) ? s_id[hit] : s_id[res_last_idx];
            out_tok = (chosen >= 0 && chosen < vocab_size) ? chosen : 0;
            out_acc = 0u;
        }
    }
}

__global__ __launch_bounds__(256, 4) void fast_topk_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    float host_temp,
    int32_t host_top_k,
    float* __restrict__ partial_vals,
    int32_t* __restrict__ partial_ids,
    int batch_size,
    int batch_stride,
    int vocab_size,
    int actual_blocks,
    bool is_mtp) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ float s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ int32_t s_warp_totals[8];
    __shared__ int32_t s_count;

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = is_mtp ? (r % batch_size) : r;
    const int step = is_mtp ? (r / batch_size) : 0;
    const int src_row = is_mtp ? (step * batch_stride + lane) : r;

    float temp = (temperatures != nullptr) ? samp_ld_ca_f32(temperatures + lane) : host_temp;
    if (isnan(temp) || temp <= 0.0f) {
        temp = 0.0f;
    }
    const int32_t raw_k = (top_ks != nullptr) ? samp_ld_ca_s32(top_ks + lane) : host_top_k;
    if (temp > 0.0f && (raw_k <= 0 || raw_k > kFastTopKMax)) {
        return; // handled by exact radix fallback
    }
    int k_row = (temp <= 0.0f) ? 1 : raw_k;
    if (k_row > vocab_size) k_row = vocab_size;
    if (k_row < 1) k_row = 1;

    const __nv_bfloat16* row = logits + static_cast<int64_t>(src_row) * vocab_size;
    const int64_t row_out_base =
        static_cast<int64_t>(r) * actual_blocks * kFastTopKMax + static_cast<int64_t>(bid) * k_row;

    // Ultra-fast register-only argmax path for greedy (temp <= 0) or top_k == 1.
    if (k_row == 1) {
        __nv_bfloat16 best_bf = __ushort_as_bfloat16(0xFF80u);
        int32_t best_id = vocab_size;
        const bool aligned32 = ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u);
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        const int stride_threads = actual_blocks * kThreads;
        if (aligned32) {
            const int vec_count = vocab_size >> 4;
            const int tail_start = vec_count << 4;
            const samp_u32x8* row_v8 = reinterpret_cast<const samp_u32x8*>(row);
            int vi = bid * kThreads + tid;
            const int stride2 = stride_threads << 1;
            for (; vi + stride_threads < vec_count; vi += stride2) {
                const samp_u32x8 r0 = samp_ld_ef_efl2_v8(row_v8 + vi);
                const samp_u32x8 r1 = samp_ld_ef_efl2_v8(row_v8 + vi + stride_threads);
                update_bf16x16_strict_gt(r0, vi << 4, best_bf, best_id);
                update_bf16x16_strict_gt(r1, (vi + stride_threads) << 4, best_bf, best_id);
            }
            if (vi < vec_count) {
                const samp_u32x8 r0 = samp_ld_ef_efl2_v8(row_v8 + vi);
                update_bf16x16_strict_gt(r0, vi << 4, best_bf, best_id);
            }
            const int tail_len = vocab_size - tail_start;
            if (bid == 0 && tid < tail_len) {
                const int i = tail_start + tid;
                const __nv_bfloat16 e = samp_ld_ca_bf16(row + i);
                if (__hgt(e, best_bf)) {
                    best_bf = e;
                    best_id = i;
                }
            }
            if (best_id == vocab_size) {
                for (int v = bid * kThreads + tid; v < vec_count; v += stride_threads) {
                    const samp_u32x8 raw = samp_ld_ef_efl2_v8(row_v8 + v);
                    const int32_t base_id = v << 4;
                    int32_t found = -1;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (found < 0) found = first_non_nan_bf16x2(raw.x[w], base_id + w * 2);
                    }
                    if (found >= 0) {
                        best_id = found;
                        break;
                    }
                }
                if (best_id == vocab_size && bid == 0 && tid < tail_len) {
                    const int i = tail_start + tid;
                    if (!__hisnan(samp_ld_ca_bf16(row + i))) {
                        best_id = i;
                    }
                }
            }
        } else if (aligned16) {
            const int vec_count = vocab_size >> 3;
            const int tail_start = vec_count << 3;
            const uint4* row_u4 = reinterpret_cast<const uint4*>(row);
            int vi = bid * kThreads + tid;
            const int stride2 = stride_threads << 1;
            for (; vi + stride_threads < vec_count; vi += stride2) {
                const uint4 r0 = samp_ld_ca_u4(row_u4 + vi);
                const uint4 r1 = samp_ld_ca_u4(row_u4 + vi + stride_threads);
                update_bf16x8_strict_gt(r0, vi << 3, best_bf, best_id);
                update_bf16x8_strict_gt(r1, (vi + stride_threads) << 3, best_bf, best_id);
            }
            if (vi < vec_count) {
                const uint4 r0 = samp_ld_ca_u4(row_u4 + vi);
                update_bf16x8_strict_gt(r0, vi << 3, best_bf, best_id);
            }
            const int tail_len = vocab_size - tail_start;
            if (bid == 0 && tid < tail_len) {
                const int i = tail_start + tid;
                const __nv_bfloat16 e = samp_ld_ca_bf16(row + i);
                if (__hgt(e, best_bf)) {
                    best_bf = e;
                    best_id = i;
                }
            }
            if (best_id == vocab_size) {
                for (int v = bid * kThreads + tid; v < vec_count; v += stride_threads) {
                    const uint4 raw = samp_ld_ca_u4(row_u4 + v);
                    const int32_t base_id = v << 3;
                    int32_t found = first_non_nan_bf16x2(raw.x, base_id + 0);
                    if (found < 0) found = first_non_nan_bf16x2(raw.y, base_id + 2);
                    if (found < 0) found = first_non_nan_bf16x2(raw.z, base_id + 4);
                    if (found < 0) found = first_non_nan_bf16x2(raw.w, base_id + 6);
                    if (found >= 0) {
                        best_id = found;
                        break;
                    }
                }
                if (best_id == vocab_size && bid == 0 && tid < tail_len) {
                    const int i = tail_start + tid;
                    if (!__hisnan(samp_ld_ca_bf16(row + i))) {
                        best_id = i;
                    }
                }
            }
        } else {
            for (int i = bid * kThreads + tid; i < vocab_size; i += stride_threads) {
                const __nv_bfloat16 e = samp_ld_ca_bf16(row + i);
                if (__hgt(e, best_bf)) {
                    best_bf = e;
                    best_id = i;
                }
            }
            if (best_id == vocab_size) {
                for (int i = bid * kThreads + tid; i < vocab_size; i += stride_threads) {
                    if (!__hisnan(samp_ld_ca_bf16(row + i))) {
                        best_id = i;
                        break;
                    }
                }
            }
        }
        float best_val = __bfloat162float(best_bf);
        warp_reduce_argmax(best_val, best_id);
        const int wlane = tid & 31;
        const int warp = tid >> 5;
        if (wlane == 0) {
            s_val[warp] = best_val;
            s_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (wlane < kWarps) ? s_val[wlane] : -INFINITY;
            int32_t id = (wlane < kWarps) ? s_id[wlane] : vocab_size;
            warp_reduce_argmax(v, id);
            if (wlane == 0) {
                partial_vals[row_out_base] = v;
                partial_ids[row_out_base] = id;
            }
        }
        return;
    }

    // Fast all-iterations max-seeded exact top-K (2 <= k_row <= 64).
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int stride_threads = actual_blocks * kThreads;

    if (aligned32) {
        const int vec_count = vocab_size >> 4;
        const int tail_start = vec_count << 4;
        const int tail_len = vocab_size - tail_start;
        const samp_u32x8* row_v8 = reinterpret_cast<const samp_u32x8*>(row);
        const int num_iters = (vec_count + stride_threads - 1) / stride_threads;

        samp_u32x8 reg_raw[2];
        float reg_top[2];
        float my_max = -INFINITY;
        const bool use_reg_cache = (num_iters <= 2);

        if (use_reg_cache) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                reg_top[it] = -INFINITY;
                if (it < num_iters) {
                    const int vi = it * stride_threads + bid * kThreads + tid;
                    if (vi < vec_count) {
                        const samp_u32x8 r0 = samp_ld_ef_efl2_v8(row_v8 + vi);
                        reg_raw[it] = r0;
                        const float tf = bf16x16_max_f32(r0);
                        reg_top[it] = tf;
                        if (tf > my_max) my_max = tf;
                    }
                }
            }
        } else {
            // Keep logits resident in L2 (128 MiB) so sparse Pass-2 threads hit L2 instead of DRAM.
            for (int it = 0; it < num_iters; ++it) {
                const int vi = it * stride_threads + bid * kThreads + tid;
                if (vi < vec_count) {
                    const float tf = bf16x16_max_f32(samp_ld_ef_l2en_v8(row_v8 + vi));
                    if (tf > my_max) my_max = tf;
                }
            }
        }

        float tail_v = -INFINITY;
        bool tail_valid = false;
        if (bid == 0 && tid < tail_len) {
            const float tv = __bfloat162float(samp_ld_ca_bf16(row + tail_start + tid));
            if (is_active_logit(tv)) {
                tail_v = (tv == 0.0f) ? 0.0f : tv;
                tail_valid = true;
                if (tail_v > my_max) my_max = tail_v;
            }
        }

        s_val[tid] = my_max;
        __syncthreads();
        block_bitonic_sort_256_f32(s_val, tid);
        float thresh_val = s_val[k_row - 1];
        int32_t thresh_id = vocab_size;
        if (tid == 0) s_count = 0;
        __syncthreads();

        // 单遍直接写入共享内存（省去块内前缀扫描与第三遍遍历）。
        if (my_max > -INFINITY && my_max >= thresh_val) {
            if (use_reg_cache) {
                #pragma unroll
                for (int it = 0; it < 2; ++it) {
                    if (it < num_iters && reg_top[it] > -INFINITY && reg_top[it] >= thresh_val) {
                        const int vi = it * stride_threads + bid * kThreads + tid;
                        if (vi < vec_count) {
                            const samp_u32x8 r0 = reg_raw[it];
                            const int32_t base_id = vi << 4;
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                float v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_v8(r0, e)));
                                if (is_active_logit(v)) {
                                    if (v == 0.0f) v = 0.0f;
                                    if (v >= thresh_val) {
                                        const int dst = atomicAdd(&s_count, 1);
                                        if (dst < 512) {
                                            s_val[dst] = v;
                                            s_id[dst] = base_id + e;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (int it = 0; it < num_iters; ++it) {
                    const int vi = it * stride_threads + bid * kThreads + tid;
                    if (vi < vec_count) {
                        const samp_u32x8 r0 = samp_ld_ef_l2en_v8(row_v8 + vi);
                        const float tf = bf16x16_max_f32(r0);
                        if (tf > -INFINITY && tf >= thresh_val) {
                            const int32_t base_id = vi << 4;
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                float v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_v8(r0, e)));
                                if (is_active_logit(v)) {
                                    if (v == 0.0f) v = 0.0f;
                                    if (v >= thresh_val) {
                                        const int dst = atomicAdd(&s_count, 1);
                                        if (dst < 512) {
                                            s_val[dst] = v;
                                            s_id[dst] = base_id + e;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (tail_valid && tail_v >= thresh_val) {
                const int dst = atomicAdd(&s_count, 1);
                if (dst < 512) {
                    s_val[dst] = tail_v;
                    s_id[dst] = tail_start + tid;
                }
            }
        }
        __syncthreads();
        const int total_push = s_count;

        if (total_push <= 512) {
            const int sort_n = (total_push <= 64) ? 64
                             : (total_push <= 128) ? 128
                             : (total_push <= 256) ? 256 : 512;
            if (tid >= total_push && tid < sort_n) {
                s_val[tid] = -INFINITY;
                s_id[tid] = vocab_size;
            }
            if (tid + 256 >= total_push && tid + 256 < sort_n) {
                s_val[tid + 256] = -INFINITY;
                s_id[tid + 256] = vocab_size;
            }
            __syncthreads();
            if (total_push > 0) {
                block_sort_compact(s_val, s_id, tid, total_push);
            }
            if (tid < k_row) {
                partial_vals[row_out_base + tid] = s_val[tid];
                partial_ids[row_out_base + tid] = s_id[tid];
            }
            return;
        }

        __syncthreads();
        s_val[tid] = -INFINITY;
        s_id[tid] = vocab_size;
        s_val[tid + 256] = -INFINITY;
        s_id[tid + 256] = vocab_size;
        if (tid == 0) s_count = 0;
        __syncthreads();

        for (int it = 0; it < num_iters; ++it) {
            const int vi = it * stride_threads + bid * kThreads + tid;
            samp_u32x8 raw{};
            bool any_pass = false;
            if (vi < vec_count) {
                raw = samp_ld_ef_efl2_v8(row_v8 + vi);
                const float tf = bf16x16_max_f32(raw);
                const int32_t base_id = vi << 4;
                any_pass = (tf > -INFINITY) && ((tf > thresh_val) || (tf == thresh_val && base_id < thresh_id));
            }
            if (!__syncthreads_or(any_pass)) continue;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                bool push = false;
                float v = -INFINITY;
                int32_t id = vocab_size;
                if (any_pass) {
                    v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_v8(raw, e)));
                    id = (vi << 4) + e;
                    if (is_active_logit(v)) {
                        if (v == 0.0f) v = 0.0f;
                        push = better_candidate(v, id, thresh_val, thresh_id);
                    }
                }
                warp_push_candidate(push, v, id, s_val, s_id, &s_count);
                __syncthreads();
                const int32_t cur_count = s_count;
                if (cur_count >= 192) {
                    fast_topk_flush_512(s_val, s_id, &s_count, tid, k_row, vocab_size,
                                        thresh_val, thresh_id);
                } else {
                    __syncthreads();
                }
            }
        }
        if (bid == 0 && tail_len > 0) {
            const int32_t id = tail_start + tid;
            const bool push = tail_valid && better_candidate(tail_v, id, thresh_val, thresh_id);
            warp_push_candidate(push, tail_v, id, s_val, s_id, &s_count);
            __syncthreads();
        }
        if (s_count > 0) {
            block_sort_compact(s_val, s_id, tid, kFastTopKMax + s_count);
        }
        if (tid < k_row) {
            partial_vals[row_out_base + tid] = s_val[tid];
            partial_ids[row_out_base + tid] = s_id[tid];
        }
        return;
    }

    if (aligned16) {
        const int vec_count = vocab_size >> 3;
        const int tail_start = vec_count << 3;
        const int tail_len = vocab_size - tail_start;
        const uint4* row_u4 = reinterpret_cast<const uint4*>(row);
        const int num_iters = (vec_count + stride_threads - 1) / stride_threads;

        uint4 reg_raw[4];
        float reg_top[4];
        float my_max = -INFINITY;
        const bool use_reg_cache = (num_iters <= 4);

        if (use_reg_cache) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                reg_top[it] = -INFINITY;
                if (it < num_iters) {
                    const int vi = it * stride_threads + bid * kThreads + tid;
                    if (vi < vec_count) {
                        const uint4 r0 = samp_ld_ca_u4(row_u4 + vi);
                        reg_raw[it] = r0;
                        const float tf = bf16x8_max_f32(r0);
                        reg_top[it] = tf;
                        if (tf > my_max) my_max = tf;
                    }
                }
            }
        } else {
            for (int it = 0; it < num_iters; ++it) {
                const int vi = it * stride_threads + bid * kThreads + tid;
                if (vi < vec_count) {
                    const float tf = bf16x8_max_f32(samp_ld_ca_u4(row_u4 + vi));
                    if (tf > my_max) my_max = tf;
                }
            }
        }

        float tail_v = -INFINITY;
        bool tail_valid = false;
        if (bid == 0 && tid < tail_len) {
            const float tv = __bfloat162float(samp_ld_ca_bf16(row + tail_start + tid));
            if (is_active_logit(tv)) {
                tail_v = (tv == 0.0f) ? 0.0f : tv;
                tail_valid = true;
                if (tail_v > my_max) my_max = tail_v;
            }
        }

        s_val[tid] = my_max;
        __syncthreads();
        block_bitonic_sort_256_f32(s_val, tid);
        float thresh_val = s_val[k_row - 1];
        int32_t thresh_id = vocab_size;

        int my_push = 0;
        if (my_max > -INFINITY && my_max >= thresh_val) {
            if (use_reg_cache) {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    if (it < num_iters && reg_top[it] > -INFINITY && reg_top[it] >= thresh_val) {
                        const int vi = it * stride_threads + bid * kThreads + tid;
                        if (vi < vec_count) {
                            const uint4 r0 = reg_raw[it];
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                float v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_u4(r0, e)));
                                if (is_active_logit(v)) {
                                    if (v == 0.0f) v = 0.0f;
                                    if (v >= thresh_val) ++my_push;
                                }
                            }
                        }
                    }
                }
            } else {
                for (int it = 0; it < num_iters; ++it) {
                    const int vi = it * stride_threads + bid * kThreads + tid;
                    if (vi < vec_count) {
                        const uint4 r0 = samp_ld_ca_u4(row_u4 + vi);
                        const float tf = bf16x8_max_f32(r0);
                        if (tf > -INFINITY && tf >= thresh_val) {
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                float v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_u4(r0, e)));
                                if (is_active_logit(v)) {
                                    if (v == 0.0f) v = 0.0f;
                                    if (v >= thresh_val) ++my_push;
                                }
                            }
                        }
                    }
                }
            }
            if (tail_valid && tail_v >= thresh_val) {
                ++my_push;
            }
        }

        int total_push = 0;
        const int my_off = block_exclusive_scan_256(my_push, s_warp_totals, tid, total_push);

        if (total_push <= 512) {
            const int sort_n = (total_push <= 64) ? 64
                             : (total_push <= 128) ? 128
                             : (total_push <= 256) ? 256 : 512;
            if (tid < sort_n) {
                s_val[tid] = -INFINITY;
                s_id[tid] = vocab_size;
            }
            if (sort_n > 256) {
                s_val[tid + 256] = -INFINITY;
                s_id[tid + 256] = vocab_size;
            }
            __syncthreads();

            if (my_push > 0) {
                int dst = my_off;
                if (use_reg_cache) {
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        if (it < num_iters && reg_top[it] > -INFINITY && reg_top[it] >= thresh_val) {
                            const int vi = it * stride_threads + bid * kThreads + tid;
                            if (vi < vec_count) {
                                const uint4 r0 = reg_raw[it];
                                const int32_t base_id = vi << 3;
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    float v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_u4(r0, e)));
                                    if (is_active_logit(v)) {
                                        if (v == 0.0f) v = 0.0f;
                                        if (v >= thresh_val) {
                                            s_val[dst] = v;
                                            s_id[dst] = base_id + e;
                                            ++dst;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (int it = 0; it < num_iters; ++it) {
                        const int vi = it * stride_threads + bid * kThreads + tid;
                        if (vi < vec_count) {
                            const uint4 r0 = samp_ld_ca_u4(row_u4 + vi);
                            const float tf = bf16x8_max_f32(r0);
                            if (tf > -INFINITY && tf >= thresh_val) {
                                const int32_t base_id = vi << 3;
                                #pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    float v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_u4(r0, e)));
                                    if (is_active_logit(v)) {
                                        if (v == 0.0f) v = 0.0f;
                                        if (v >= thresh_val) {
                                            s_val[dst] = v;
                                            s_id[dst] = base_id + e;
                                            ++dst;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (tail_valid && tail_v >= thresh_val) {
                    s_val[dst] = tail_v;
                    s_id[dst] = tail_start + tid;
                }
            }
            __syncthreads();
            if (total_push > 0) {
                block_sort_compact(s_val, s_id, tid, total_push);
            }
            if (tid < k_row) {
                partial_vals[row_out_base + tid] = s_val[tid];
                partial_ids[row_out_base + tid] = s_id[tid];
            }
            return;
        }

        s_val[tid] = -INFINITY;
        s_id[tid] = vocab_size;
        s_val[tid + 256] = -INFINITY;
        s_id[tid + 256] = vocab_size;
        if (tid == 0) s_count = 0;
        __syncthreads();

        for (int it = 0; it < num_iters; ++it) {
            const int vi = it * stride_threads + bid * kThreads + tid;
            uint4 raw = {0u, 0u, 0u, 0u};
            bool any_pass = false;
            if (vi < vec_count) {
                raw = samp_ld_ca_u4(row_u4 + vi);
                const float tf = bf16x8_max_f32(raw);
                const int32_t base_id = vi << 3;
                any_pass = (tf > -INFINITY) && ((tf > thresh_val) || (tf == thresh_val && base_id < thresh_id));
            }
            if (!__syncthreads_or(any_pass)) continue;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                bool push = false;
                float v = -INFINITY;
                int32_t id = vocab_size;
                if (any_pass) {
                    v = __bfloat162float(__ushort_as_bfloat16(extract_bf16_u4(raw, e)));
                    id = (vi << 3) + e;
                    if (is_active_logit(v)) {
                        if (v == 0.0f) v = 0.0f;
                        push = better_candidate(v, id, thresh_val, thresh_id);
                    }
                }
                warp_push_candidate(push, v, id, s_val, s_id, &s_count);
                __syncthreads();
                const int32_t cur_count = s_count;
                if (cur_count >= 192) {
                    fast_topk_flush_512(s_val, s_id, &s_count, tid, k_row, vocab_size,
                                        thresh_val, thresh_id);
                } else {
                    __syncthreads();
                }
            }
        }
        if (bid == 0 && tail_len > 0) {
            const int32_t id = tail_start + tid;
            const bool push = tail_valid && better_candidate(tail_v, id, thresh_val, thresh_id);
            warp_push_candidate(push, tail_v, id, s_val, s_id, &s_count);
            __syncthreads();
        }
        if (s_count > 0) {
            block_sort_compact(s_val, s_id, tid, kFastTopKMax + s_count);
        }
        if (tid < k_row) {
            partial_vals[row_out_base + tid] = s_val[tid];
            partial_ids[row_out_base + tid] = s_id[tid];
        }
        return;
    }

    // Unaligned scalar fallback.
    s_val[tid] = -INFINITY;
    s_id[tid] = vocab_size;
    s_val[tid + 256] = -INFINITY;
    s_id[tid + 256] = vocab_size;
    if (tid == 0) {
        s_count = 0;
    }
    __syncthreads();

    float thresh_val = -INFINITY;
    int32_t thresh_id = vocab_size;
    const int num_iters = (vocab_size + stride_threads - 1) / stride_threads;
    for (int it = 0; it < num_iters; ++it) {
        const int32_t id = it * stride_threads + bid * kThreads + tid;
        bool push = false;
        float v = -INFINITY;
        if (id < vocab_size) {
            v = __bfloat162float(samp_ld_ca_bf16(row + id));
            if (is_active_logit(v)) {
                if (v == 0.0f) v = 0.0f;
                push = better_candidate(v, id, thresh_val, thresh_id);
            }
        }
        warp_push_candidate(push, v, id, s_val, s_id, &s_count);
        __syncthreads();
        const int32_t cur_count = s_count;
        if (cur_count >= 192) {
            fast_topk_flush_512(s_val, s_id, &s_count, tid, k_row, vocab_size,
                                thresh_val, thresh_id);
        } else {
            __syncthreads();
        }
    }

    if (s_count > 0) {
        block_sort_compact(s_val, s_id, tid, kFastTopKMax + s_count);
    }

    if (tid < k_row) {
        partial_vals[row_out_base + tid] = s_val[tid];
        partial_ids[row_out_base + tid] = s_id[tid];
    }
}

__global__ __launch_bounds__(256, 4) void fast_topk_bf16_stage2_kernel(
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_ids,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    const double* __restrict__ uniform_us,
    const int32_t* __restrict__ draft_tokens,
    const double* __restrict__ u_accept,
    const double* __restrict__ u_sample,
    float host_temp,
    int32_t host_top_k,
    float host_top_p,
    double host_u,
    int32_t* __restrict__ out_token_ids,
    uint8_t* __restrict__ mtp_row_accept,
    int32_t* __restrict__ mtp_row_token,
    int batch_size,
    int draft_len,
    int vocab_size,
    int actual_blocks,
    bool is_mtp) {
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ float s_val[512];
    __shared__ int32_t s_id[512];
    __shared__ double s_prob[kFastTopKMax];
    __shared__ int32_t s_count;

    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const int lane = is_mtp ? (r % batch_size) : r;
    const int step = is_mtp ? (r / batch_size) : 0;

    float temp = (temperatures != nullptr) ? samp_ld_ca_f32(temperatures + lane) : host_temp;
    if (isnan(temp) || temp <= 0.0f) {
        temp = 0.0f;
    }
    const int32_t raw_k = (top_ks != nullptr) ? samp_ld_ca_s32(top_ks + lane) : host_top_k;
    if (temp > 0.0f && (raw_k <= 0 || raw_k > kFastTopKMax)) {
        return; // handled by exact radix fallback
    }
    int k_row = (temp <= 0.0f) ? 1 : raw_k;
    if (k_row > vocab_size) k_row = vocab_size;
    if (k_row < 1) k_row = 1;

    const int64_t row_in_base = static_cast<int64_t>(r) * actual_blocks * kFastTopKMax;

    // Fast argmax merge for greedy (temp <= 0) or top_k == 1.
    if (k_row == 1) {
        float best_val = -INFINITY;
        int32_t best_id = vocab_size;
        for (int i = tid; i < actual_blocks; i += kThreads) {
            const float v = samp_ld_ca_f32(partial_vals + row_in_base + i);
            const int32_t id = samp_ld_ca_s32(partial_ids + row_in_base + i);
            if (id >= 0 && id < vocab_size && better_candidate(v, id, best_val, best_id)) {
                best_val = v;
                best_id = id;
            }
        }
        warp_reduce_argmax(best_val, best_id);
        const int wlane = tid & 31;
        const int warp = tid >> 5;
        if (wlane == 0) {
            s_val[warp] = best_val;
            s_id[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (wlane < kWarps) ? s_val[wlane] : -INFINITY;
            int32_t id = (wlane < kWarps) ? s_id[wlane] : vocab_size;
            warp_reduce_argmax(v, id);
            if (wlane == 0) {
                const int32_t chosen = (id >= 0 && id < vocab_size) ? id : 0;
                if (!is_mtp) {
                    out_token_ids[r] = chosen;
                } else {
                    if (step < draft_len) {
                        const int32_t d = samp_ld_ca_s32(draft_tokens + lane * draft_len + step);
                        mtp_row_accept[r] = (d == chosen) ? 1u : 0u;
                        mtp_row_token[r] = chosen;
                    } else {
                        mtp_row_accept[r] = 1u;
                        mtp_row_token[r] = chosen;
                    }
                }
            }
        }
        return;
    }

    // 已排序块的阈值播种合并：每线程先读 1 个种子阈值，再单遍合并写入。
    int per_block = (256 + actual_blocks - 1) / actual_blocks;
    if (per_block > k_row) per_block = k_row;
    if (per_block < 1) per_block = 1;
    const int seed_count = actual_blocks * per_block;
    float my_max = -INFINITY;
    for (int idx = tid; idx < seed_count; idx += kThreads) {
        const int b = idx / per_block;
        const int j = idx - b * per_block;
        const int64_t off = row_in_base + static_cast<int64_t>(b) * k_row + j;
        const int32_t id = samp_ld_ca_s32(partial_ids + off);
        if (id >= 0 && id < vocab_size) {
            const float v = samp_ld_ca_f32(partial_vals + off);
            if (is_active_logit(v) && v > my_max) my_max = v;
        }
    }
    s_val[tid] = my_max;
    __syncthreads();
    block_bitonic_sort_256_f32(s_val, tid);
    float thresh_val = s_val[k_row - 1];
    int32_t thresh_id = vocab_size;
    if (tid == 0) s_count = 0;
    __syncthreads();

    const int total_cands = actual_blocks * k_row;
    if (actual_blocks <= 64) {
        // 每个降序已排序块分配 4 个连续线程：合并读取并在数值小于阈值时提前退出！
        const int b = tid >> 2;
        if (b < actual_blocks) {
            const int64_t b_base = row_in_base + static_cast<int64_t>(b) * k_row;
            for (int j = (tid & 3); j < k_row; j += 4) {
                const int32_t id = samp_ld_ca_s32(partial_ids + b_base + j);
                if (id < 0 || id >= vocab_size) break;
                const float v = samp_ld_ca_f32(partial_vals + b_base + j);
                if (!is_active_logit(v) || v < thresh_val) break;
                const int dst = atomicAdd(&s_count, 1);
                if (dst < 512) {
                    s_val[dst] = v;
                    s_id[dst] = id;
                }
            }
        }
    } else {
        for (int idx = tid; idx < total_cands; idx += kThreads) {
            const int32_t id = samp_ld_ca_s32(partial_ids + row_in_base + idx);
            if (id >= 0 && id < vocab_size) {
                const float v = samp_ld_ca_f32(partial_vals + row_in_base + idx);
                if (is_active_logit(v) && v >= thresh_val) {
                    const int dst = atomicAdd(&s_count, 1);
                    if (dst < 512) {
                        s_val[dst] = v;
                        s_id[dst] = id;
                    }
                }
            }
        }
    }
    __syncthreads();
    const int total_push = s_count;

    if (total_push <= 512) {
        const int sort_n = (total_push <= 64) ? 64
                         : (total_push <= 128) ? 128
                         : (total_push <= 256) ? 256 : 512;
        if (tid >= total_push && tid < sort_n) {
            s_val[tid] = -INFINITY;
            s_id[tid] = vocab_size;
        }
        if (tid + 256 >= total_push && tid + 256 < sort_n) {
            s_val[tid + 256] = -INFINITY;
            s_id[tid + 256] = vocab_size;
        }
        __syncthreads();
        if (total_push > 0) {
            block_sort_compact(s_val, s_id, tid, total_push);
        }
    } else {
        __syncthreads();
        s_val[tid] = -INFINITY;
        s_id[tid] = vocab_size;
        s_val[tid + 256] = -INFINITY;
        s_id[tid + 256] = vocab_size;
        if (tid == 0) s_count = 0;
        __syncthreads();

        const int num_waves = (total_cands + kThreads - 1) / kThreads;
        for (int w = 0; w < num_waves; ++w) {
            const int idx = w * kThreads + tid;
            bool pass = false;
            float v = -INFINITY;
            int32_t id = vocab_size;
            if (idx < total_cands) {
                v = samp_ld_ca_f32(partial_vals + row_in_base + idx);
                id = samp_ld_ca_s32(partial_ids + row_in_base + idx);
                pass = (id >= 0 && id < vocab_size) && is_active_logit(v) &&
                       better_candidate(v, id, thresh_val, thresh_id);
            }
            if (!__syncthreads_or(pass)) continue;
            warp_push_candidate(pass, v, id, s_val, s_id, &s_count);
            __syncthreads();
            const int32_t cur_count = s_count;
            if (cur_count >= 192) {
                fast_topk_flush_512(s_val, s_id, &s_count, tid, k_row, vocab_size,
                                    thresh_val, thresh_id);
            } else {
                __syncthreads();
            }
        }
        if (s_count > 0) {
            block_sort_compact(s_val, s_id, tid, kFastTopKMax + s_count);
        }
    }

    if (tid >= 32) {
        return;
    }
    const float top_p = (top_ps != nullptr) ? samp_ld_ca_f32(top_ps + lane) : host_top_p;
    const bool is_draft = is_mtp && (step < draft_len);
    const int32_t d_tok = is_draft ? samp_ld_ca_s32(draft_tokens + lane * draft_len + step) : -1;
    const double ua = is_draft ? samp_ld_ca_f64(u_accept + lane * draft_len + step) : 0.0;
    const double us = !is_mtp
        ? ((uniform_us != nullptr) ? samp_ld_ca_f64(uniform_us + r) : host_u)
        : samp_ld_ca_f64(u_sample + lane * (draft_len + 1) + (is_draft ? step : draft_len));

    int32_t chosen = 0;
    uint8_t acc = 1u;
    if (k_row <= 32) {
        const float rv = (tid < k_row) ? s_val[tid] : -INFINITY;
        const int32_t rid = (tid < k_row) ? s_id[tid] : 0x7FFFFFFF;
        warp_topk_epilogue_32_reg(
            rv, rid, tid, k_row, temp, top_p, vocab_size,
            is_draft, d_tok, ua, us, chosen, acc);
    } else {
        warp_topk_epilogue_64(
            s_val, s_id, s_prob, tid, k_row, temp, top_p, vocab_size,
            is_draft, d_tok, ua, us, chosen, acc);
    }
    if (tid == 0) {
        if (!is_mtp) {
            out_token_ids[r] = chosen;
        } else {
            mtp_row_accept[r] = is_draft ? acc : 1u;
            mtp_row_token[r] = chosen;
        }
    }
}

__global__ void mtp_stochastic_finalize_kernel(
    const int32_t* __restrict__ draft_tokens,
    const uint8_t* __restrict__ mtp_row_accept,
    const int32_t* __restrict__ mtp_row_token,
    MtpVerifyDeviceOutput* __restrict__ out_results,
    int batch_size,
    int draft_len) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) {
        return;
    }
    int32_t accepted = 0;
    while (accepted < draft_len) {
        const uint8_t ok = samp_ld_ca_u8(mtp_row_accept + accepted * batch_size + b);
        if (ok == 0u) {
            break;
        }
        ++accepted;
    }
    const int32_t emitted = samp_ld_ca_s32(mtp_row_token + accepted * batch_size + b);

    MtpVerifyDeviceOutput* dst = out_results + b;
    dst->drafted = draft_len;
    dst->accepted = accepted;
    dst->rejected = draft_len - accepted;
    dst->needs_rollback = (accepted < draft_len) ? 1 : 0;
    dst->emitted_token = emitted;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int32_t val = 0;
        if (i < accepted) {
            val = samp_ld_ca_s32(draft_tokens + b * draft_len + i);
        } else if (i == accepted) {
            val = emitted;
        }
        dst->committed_tokens[i] = val;
    }
}

// =============================================================================
// Direct Top-K (float vals[M, k_max], int32 ids[M, k_max]) lossless samplers
// Paired with launch_lm_head_topk_bf16_batched (ZERO [M, 248320] logits DRAM).
// =============================================================================
__global__ __launch_bounds__(32, 16) void sample_from_topk_f32_kernel(
    const float* __restrict__ topk_vals,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    const double* __restrict__ uniform_us,
    int32_t* __restrict__ out_token_ids,
    int batch_size,
    int k_max,
    int vocab_size) {
    __shared__ float s_val[kFastTopKMax];
    __shared__ int32_t s_id[kFastTopKMax];
    __shared__ double s_prob[kFastTopKMax];

    const int lane = threadIdx.x;
    const int r = blockIdx.x;
    if (r >= batch_size) {
        return;
    }

    float temp = samp_ld_ca_f32(temperatures + r);
    if (isnan(temp) || temp <= 0.0f) {
        temp = 0.0f;
    }
    const int32_t raw_k = samp_ld_ca_s32(top_ks + r);
    const int64_t row_base = static_cast<int64_t>(r) * k_max;

    int k_row = (temp <= 0.0f) ? 1 : raw_k;
    if (k_row > k_max) k_row = k_max;
    if (k_row > vocab_size) k_row = vocab_size;
    if (k_row < 1) k_row = 1;

    if (k_row == 1) {
        if (lane == 0) {
            const float v0 = samp_ld_ca_f32(topk_vals + row_base);
            const int32_t id0 = samp_ld_ca_s32(topk_ids + row_base);
            out_token_ids[r] = (!isnan(v0) && id0 >= 0 && id0 < vocab_size) ? id0 : 0;
        }
        return;
    }

    const float top_p = samp_ld_ca_f32(top_ps + r);
    const double u = samp_ld_ca_f64(uniform_us + r);
    int32_t chosen = 0;
    uint8_t acc = 1u;
    if (k_row <= 32) {
        const float rv = (lane < k_row) ? samp_ld_ca_f32(topk_vals + row_base + lane) : -INFINITY;
        const int32_t rid = (lane < k_row) ? samp_ld_ca_s32(topk_ids + row_base + lane) : 0x7FFFFFFF;
        warp_topk_epilogue_32_reg(
            rv, rid, lane, k_row, temp, top_p, vocab_size,
            /*is_mtp_draft_step=*/false, -1, 0.0, u, chosen, acc);
    } else {
        if (lane < k_row) {
            s_val[lane] = samp_ld_ca_f32(topk_vals + row_base + lane);
            s_id[lane] = samp_ld_ca_s32(topk_ids + row_base + lane);
        }
        if (lane + 32 < k_row) {
            s_val[lane + 32] = samp_ld_ca_f32(topk_vals + row_base + lane + 32);
            s_id[lane + 32] = samp_ld_ca_s32(topk_ids + row_base + lane + 32);
        }
        __syncwarp();
        warp_topk_epilogue_64(
            s_val, s_id, s_prob, lane, k_row, temp, top_p, vocab_size,
            /*is_mtp_draft_step=*/false, -1, 0.0, u, chosen, acc);
    }
    if (lane == 0) {
        out_token_ids[r] = chosen;
    }
}

// Parallel-warp MTP verification: launches (draft_len + 1) warps per batch lane so all
// draft_len + 1 steps execute concurrently.
__global__ __launch_bounds__(192, 4) void mtp_verify_stochastic_from_topk_f32_kernel(
    const float* __restrict__ topk_vals,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ draft_tokens,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    const double* __restrict__ u_accept,
    const double* __restrict__ u_sample,
    MtpVerifyDeviceOutput* __restrict__ out_results,
    int batch_size,
    int batch_stride,
    int draft_len,
    int k_max,
    int vocab_size) {
    __shared__ float s_val[6][kFastTopKMax];
    __shared__ int32_t s_id[6][kFastTopKMax];
    __shared__ double s_prob[6][kFastTopKMax];
    __shared__ uint8_t s_acc[6];
    __shared__ int32_t s_tok[6];

    const int step = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x;
    if (b >= batch_size || step > draft_len) {
        return;
    }

    float temp = samp_ld_ca_f32(temperatures + b);
    if (isnan(temp) || temp <= 0.0f) {
        temp = 0.0f;
    }
    const int32_t raw_k = samp_ld_ca_s32(top_ks + b);
    int k_row = (temp <= 0.0f) ? 1 : raw_k;
    if (k_row > k_max) k_row = k_max;
    if (k_row > vocab_size) k_row = vocab_size;
    if (k_row < 1) k_row = 1;

    const int64_t row_base = static_cast<int64_t>(step * batch_stride + b) * k_max;
    const bool is_draft = (step < draft_len);
    const int32_t d_tok = is_draft ? samp_ld_ca_s32(draft_tokens + b * draft_len + step) : -1;

    if (k_row == 1) {
        if (lane == 0) {
            const float v0 = samp_ld_ca_f32(topk_vals + row_base);
            const int32_t id0 = samp_ld_ca_s32(topk_ids + row_base);
            const int32_t chosen = (!isnan(v0) && id0 >= 0 && id0 < vocab_size) ? id0 : 0;
            s_tok[step] = chosen;
            s_acc[step] = is_draft ? ((d_tok == chosen) ? 1u : 0u) : 1u;
        }
    } else {
        const float top_p = samp_ld_ca_f32(top_ps + b);
        const double ua = is_draft ? samp_ld_ca_f64(u_accept + b * draft_len + step) : 0.0;
        const double us = samp_ld_ca_f64(u_sample + b * (draft_len + 1) + step);
        int32_t chosen = 0;
        uint8_t acc = 1u;
        if (k_row <= 32) {
            const float rv = (lane < k_row) ? samp_ld_ca_f32(topk_vals + row_base + lane) : -INFINITY;
            const int32_t rid = (lane < k_row) ? samp_ld_ca_s32(topk_ids + row_base + lane) : 0x7FFFFFFF;
            warp_topk_epilogue_32_reg(
                rv, rid, lane, k_row, temp, top_p, vocab_size,
                is_draft, d_tok, ua, us, chosen, acc);
        } else {
            if (lane < k_row) {
                s_val[step][lane] = samp_ld_ca_f32(topk_vals + row_base + lane);
                s_id[step][lane] = samp_ld_ca_s32(topk_ids + row_base + lane);
            }
            if (lane + 32 < k_row) {
                s_val[step][lane + 32] = samp_ld_ca_f32(topk_vals + row_base + lane + 32);
                s_id[step][lane + 32] = samp_ld_ca_s32(topk_ids + row_base + lane + 32);
            }
            __syncwarp();
            warp_topk_epilogue_64(
                s_val[step], s_id[step], s_prob[step], lane, k_row, temp, top_p, vocab_size,
                is_draft, d_tok, ua, us, chosen, acc);
        }
        if (lane == 0) {
            s_tok[step] = chosen;
            s_acc[step] = is_draft ? acc : 1u;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t accepted = 0;
        while (accepted < draft_len && s_acc[accepted] != 0u) {
            ++accepted;
        }
        const int32_t emitted = s_tok[accepted];
        MtpVerifyDeviceOutput* dst = out_results + b;
        dst->drafted = draft_len;
        dst->accepted = accepted;
        dst->rejected = draft_len - accepted;
        dst->needs_rollback = (accepted < draft_len) ? 1 : 0;
        dst->emitted_token = emitted;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            int32_t val = 0;
            if (i < accepted) {
                val = samp_ld_ca_s32(draft_tokens + b * draft_len + i);
            } else if (i == accepted) {
                val = emitted;
            }
            dst->committed_tokens[i] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Device-guarded exact radix fallback kernels for rows with top_k == 0 || top_k > 64
// (Zero host sync: reads per-lane temperature/top_k/top_p from device arrays)
// -----------------------------------------------------------------------------
__global__ void radix_dev_init_row_kernel(
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    int lane,
    int vocab_size,
    SamplerScalarState* __restrict__ state) {
    if (threadIdx.x != 0) return;
    float temp = samp_ld_ca_f32(temperatures + lane);
    if (isnan(temp) || temp <= 0.0f) {
        temp = 0.0f;
    }
    const int32_t raw_k = samp_ld_ca_s32(top_ks + lane);
    const float top_p = samp_ld_ca_f32(top_ps + lane);
    const bool need = (temp > 0.0f) && (raw_k <= 0 || raw_k > kFastTopKMax);
    if (temp > 0.0f && temp < 0.01f) {
        temp = 0.01f;
    }
    state->active = need ? 1u : 0u;
    state->temp = temp;
    state->top_k = (raw_k > 0 && raw_k < vocab_size) ? raw_k : 0;
    state->top_p = top_p;
    state->prefix_key = 0u;
    state->remaining_k = static_cast<uint32_t>(state->top_k);
    state->threshold_key = 0u;
    state->n_above = 0u;
    state->eq_keep = 0u;
    state->max_val = -INFINITY;
    state->total_mass = 0.0;
    state->remaining_mass = 0.0;
    state->target_mass = 0.0;
    state->mass_above = 0.0;
}

__global__ void radix_dev_bf16_to_f32_temp_kernel(
    const __nv_bfloat16* __restrict__ in_row,
    float* __restrict__ work_logits,
    const SamplerScalarState* __restrict__ state,
    int vocab_size) {
    if (samp_ld_ca_u32(&state->active) == 0u) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) return;
    float x = __bfloat162float(samp_ld_ca_bf16(in_row + i));
    if (isnan(x)) {
        x = -INFINITY;
    }
    const float temp = samp_ld_ca_f32(&state->temp);
    if (temp != 0.0f && temp != 1.0f) {
        x /= temp;
    }
    if (isnan(x)) {
        x = -INFINITY;
    }
    work_logits[i] = x;
}

__global__ void radix_dev_reduce_max_stage1_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    float* __restrict__ partial_vals,
    int vocab_size,
    int blocks_per_row) {
    if (samp_ld_ca_u32(&state->active) == 0u) return;
    constexpr int kThreads = 256;
    __shared__ float smem[kThreads / 32];
    float m = -INFINITY;
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < vocab_size; i += blocks_per_row * kThreads) {
        m = fmaxf(m, samp_ld_ca_f32(x + i));
    }
    m = warp_reduce_max_f32(m);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < kThreads / 32) ? smem[lane] : -INFINITY;
        v = warp_reduce_max_f32(v);
        if (lane == 0) partial_vals[blockIdx.x] = v;
    }
}

__global__ void radix_dev_reduce_max_stage2_kernel(
    const float* __restrict__ partial_vals,
    SamplerScalarState* __restrict__ state,
    int blocks_per_row) {
    if (samp_ld_ca_u32(&state->active) == 0u) return;
    constexpr int kMaxWarps = 8;
    __shared__ float smem[kMaxWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < blocks_per_row; i += blockDim.x) {
        m = fmaxf(m, samp_ld_ca_f32(partial_vals + i));
    }
    m = warp_reduce_max_f32(m);
    if (lane == 0) smem[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < num_warps) ? smem[lane] : -INFINITY;
        v = warp_reduce_max_f32(v);
        if (lane == 0) state->max_val = v;
    }
}

__global__ void radix_dev_clear_hist_u32_kernel(
    const SamplerScalarState* __restrict__ state,
    uint32_t* __restrict__ hist) {
    if (samp_ld_ca_u32(&state->active) == 0u || samp_ld_ca_s32(&state->top_k) <= 0) return;
    hist[threadIdx.x] = 0u;
}

__global__ void radix_dev_topk_hist_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    uint32_t* __restrict__ hist,
    int vocab_size,
    int shift,
    uint32_t prefix_mask) {
    if (samp_ld_ca_u32(&state->active) == 0u || samp_ld_ca_s32(&state->top_k) <= 0) return;
    __shared__ uint32_t local_hist[kSamplerRadixBins];
    local_hist[threadIdx.x] = 0u;
    __syncthreads();
    const uint32_t prefix = samp_ld_ca_u32(&state->prefix_key);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&local_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();
    const uint32_t c = local_hist[threadIdx.x];
    if (c > 0u) atomicAdd(&hist[threadIdx.x], c);
}

__global__ void radix_dev_topk_select_kernel(
    const uint32_t* __restrict__ hist,
    SamplerScalarState* __restrict__ state,
    int shift) {
    if (samp_ld_ca_u32(&state->active) == 0u || samp_ld_ca_s32(&state->top_k) <= 0) return;
    uint32_t rem = samp_ld_ca_u32(&state->remaining_k);
    int chosen = 0;
    int last_nonempty = 0;
    for (int b = 255; b >= 0; --b) {
        const uint32_t c = samp_ld_ca_u32(hist + b);
        if (c > 0u) last_nonempty = b;
        if (rem > c) {
            rem -= c;
        } else {
            chosen = b;
            rem = min(rem, c);
            break;
        }
        if (b == 0) {
            chosen = last_nonempty;
            rem = samp_ld_ca_u32(hist + last_nonempty);
        }
    }
    state->prefix_key |= (static_cast<uint32_t>(chosen) << shift);
    state->remaining_k = rem;
    if (shift == 0) state->threshold_key = state->prefix_key;
}

__global__ void radix_dev_topk_count_kernel(
    const float* __restrict__ x,
    SamplerScalarState* __restrict__ state,
    int32_t* __restrict__ block_eq_counts,
    int vocab_size) {
    if (samp_ld_ca_u32(&state->active) == 0u || samp_ld_ca_s32(&state->top_k) <= 0) return;
    constexpr int kThreads = 256;
    __shared__ int32_t s_above;
    __shared__ int32_t s_eq;
    if (threadIdx.x == 0) { s_above = 0; s_eq = 0; }
    __syncthreads();
    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    int32_t my_above = 0, my_eq = 0;
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if (key > thresh) ++my_above;
            else if (key == thresh) ++my_eq;
        }
    }
    if (my_above > 0) atomicAdd(&s_above, my_above);
    if (my_eq > 0) atomicAdd(&s_eq, my_eq);
    __syncthreads();
    if (threadIdx.x == 0) {
        block_eq_counts[blockIdx.x] = s_eq;
        if (s_above > 0) atomicAdd(&state->n_above, static_cast<uint32_t>(s_above));
    }
}

__global__ void radix_dev_topk_scan_kernel(
    int32_t* __restrict__ block_eq_counts,
    SamplerScalarState* __restrict__ state,
    int num_blocks) {
    if (threadIdx.x != 0) return;
    if (samp_ld_ca_u32(&state->active) == 0u || samp_ld_ca_s32(&state->top_k) <= 0) return;
    const int k = samp_ld_ca_s32(&state->top_k);
    int32_t running = 0;
    for (int b = 0; b < num_blocks; ++b) {
        const int32_t c = samp_ld_ca_s32(block_eq_counts + b);
        block_eq_counts[b] = running;
        running += c;
    }
    const uint32_t n_above = samp_ld_ca_u32(&state->n_above);
    state->eq_keep = (static_cast<uint32_t>(k) > n_above)
        ? (static_cast<uint32_t>(k) - n_above)
        : 0u;
}

__global__ void radix_dev_topk_mask_kernel(
    float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const int32_t* __restrict__ block_eq_offsets,
    int vocab_size) {
    if (samp_ld_ca_u32(&state->active) == 0u || samp_ld_ca_s32(&state->top_k) <= 0) return;
    constexpr int kThreads = 256;
    constexpr int kWarps = kThreads / 32;
    __shared__ int32_t warp_eq[kWarps];
    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const uint32_t eq_keep = samp_ld_ca_u32(&state->eq_keep);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    uint32_t eq_cursor = static_cast<uint32_t>(samp_ld_ca_s32(block_eq_offsets + blockIdx.x));
    for (int base = begin; base < end; base += kThreads) {
        const int i = base + threadIdx.x;
        bool valid = (i < end);
        float v = valid ? samp_ld_ca_f32(x + i) : -INFINITY;
        bool is_eq = false;
        if (valid && is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if (key < thresh) {
                x[i] = -INFINITY;
            } else if (key == thresh) {
                is_eq = true;
            }
        }
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const int lane_rank = __popc(ballot & ((1u << lane) - 1u));
        if (lane == 0) warp_eq[warp] = __popc(ballot);
        __syncthreads();
        if (is_eq) {
            uint32_t prior_warps = 0u;
            for (int w = 0; w < warp; ++w) prior_warps += static_cast<uint32_t>(warp_eq[w]);
            const uint32_t rank = eq_cursor + prior_warps + static_cast<uint32_t>(lane_rank);
            if (rank >= eq_keep) x[i] = -INFINITY;
        }
        uint32_t step_eq = 0u;
        for (int w = 0; w < kWarps; ++w) step_eq += static_cast<uint32_t>(warp_eq[w]);
        eq_cursor += step_eq;
        __syncthreads();
    }
}

__global__ void radix_dev_sum_exp_stage1_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    double* __restrict__ block_sums,
    int vocab_size,
    bool only_if_topp) {
    if (samp_ld_ca_u32(&state->active) == 0u) return;
    if (only_if_topp && !(samp_ld_ca_f32(&state->top_p) < 1.0f)) return;
    constexpr int kThreads = 256;
    __shared__ double smem[kThreads / 32];
    const float max_v = samp_ld_ca_f32(&state->max_val);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    double sum = 0.0;
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
        const float v = samp_ld_ca_f32(x + i);
        const double w = safe_exp_weight(v, max_v);
        if (w > 0.0) sum += w;
    }
    sum = warp_reduce_sum_f64(sum);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < kThreads / 32) ? smem[lane] : 0.0;
        v = warp_reduce_sum_f64(v);
        if (lane == 0) block_sums[blockIdx.x] = v;
    }
}

__global__ void radix_dev_init_topp_kernel(
    const double* __restrict__ block_sums,
    SamplerScalarState* __restrict__ state,
    int num_blocks) {
    if (threadIdx.x != 0) return;
    if (samp_ld_ca_u32(&state->active) == 0u) return;
    const float top_p = samp_ld_ca_f32(&state->top_p);
    if (!(top_p < 1.0f)) return;
    double total = 0.0;
    for (int b = 0; b < num_blocks; ++b) total += samp_ld_ca_f64(block_sums + b);
    state->total_mass = total;
    state->target_mass = static_cast<double>(top_p) * total;
    state->remaining_mass = state->target_mass;
    state->prefix_key = 0u;
    state->threshold_key = 0u;
    state->mass_above = 0.0;
}

__global__ void radix_dev_clear_hist_f64_kernel(
    const SamplerScalarState* __restrict__ state,
    double* __restrict__ hist) {
    if (samp_ld_ca_u32(&state->active) == 0u || !(samp_ld_ca_f32(&state->top_p) < 1.0f)) return;
    hist[threadIdx.x] = 0.0;
}

__global__ void radix_dev_topp_hist_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    double* __restrict__ hist,
    int vocab_size,
    int shift,
    uint32_t prefix_mask) {
    if (samp_ld_ca_u32(&state->active) == 0u || !(samp_ld_ca_f32(&state->top_p) < 1.0f)) return;
    __shared__ double local_hist[kSamplerRadixBins];
    local_hist[threadIdx.x] = 0.0;
    __syncthreads();
    const uint32_t prefix = samp_ld_ca_u32(&state->prefix_key);
    const float max_v = samp_ld_ca_f32(&state->max_val);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    for (int i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            if ((key & prefix_mask) == prefix) {
                const double w = safe_exp_weight(v, max_v);
                if (w > 0.0) {
                    atomicAdd(&local_hist[(key >> shift) & 0xFFu], w);
                }
            }
        }
    }
    __syncthreads();
    const double m = local_hist[threadIdx.x];
    if (m > 0.0) atomicAdd(&hist[threadIdx.x], m);
}

__global__ void radix_dev_topp_select_kernel(
    const double* __restrict__ hist,
    SamplerScalarState* __restrict__ state,
    int shift) {
    if (samp_ld_ca_u32(&state->active) == 0u || !(samp_ld_ca_f32(&state->top_p) < 1.0f)) return;
    double rem = samp_ld_ca_f64(&state->remaining_mass);
    int chosen = 0;
    int last_nonempty = 0;
    for (int b = 255; b >= 0; --b) {
        const double m = samp_ld_ca_f64(hist + b);
        if (m > 0.0) last_nonempty = b;
        if (rem > m) {
            rem -= m;
        } else {
            chosen = b;
            rem = fmin(rem, m);
            break;
        }
        if (b == 0) {
            chosen = last_nonempty;
            rem = samp_ld_ca_f64(hist + last_nonempty);
        }
    }
    state->prefix_key |= (static_cast<uint32_t>(chosen) << shift);
    state->remaining_mass = rem;
    if (shift == 0) state->threshold_key = state->prefix_key;
}

__global__ void radix_dev_topp_mass_kernel(
    const float* __restrict__ x,
    SamplerScalarState* __restrict__ state,
    double* __restrict__ block_eq_sums,
    int vocab_size) {
    if (samp_ld_ca_u32(&state->active) == 0u || !(samp_ld_ca_f32(&state->top_p) < 1.0f)) return;
    constexpr int kThreads = 256;
    __shared__ double smem_above[kThreads / 32];
    __shared__ double smem_eq[kThreads / 32];
    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const float max_v = samp_ld_ca_f32(&state->max_val);
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, blockIdx.x, gridDim.x, begin, end);
    double my_above = 0.0, my_eq = 0.0;
    for (int i = begin + threadIdx.x; i < end; i += kThreads) {
        const float v = samp_ld_ca_f32(x + i);
        if (is_active_logit(v)) {
            const uint32_t key = dev_sortable_f32_key(v);
            const double w = safe_exp_weight(v, max_v);
            if (key > thresh) my_above += w;
            else if (key == thresh) my_eq += w;
        }
    }
    my_above = warp_reduce_sum_f64(my_above);
    my_eq = warp_reduce_sum_f64(my_eq);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { smem_above[warp] = my_above; smem_eq[warp] = my_eq; }
    __syncthreads();
    if (warp == 0) {
        double a = (lane < kThreads / 32) ? smem_above[lane] : 0.0;
        double e = (lane < kThreads / 32) ? smem_eq[lane] : 0.0;
        a = warp_reduce_sum_f64(a);
        e = warp_reduce_sum_f64(e);
        if (lane == 0) {
            block_eq_sums[blockIdx.x] = e;
            if (a > 0.0) atomicAdd(&state->mass_above, a);
        }
    }
}

__global__ void radix_dev_topp_cutoff_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const double* __restrict__ block_eq_sums,
    int32_t* __restrict__ out_cutoff_idx,
    int num_blocks,
    int vocab_size) {
    if (threadIdx.x != 0) return;
    if (samp_ld_ca_u32(&state->active) == 0u || !(samp_ld_ca_f32(&state->top_p) < 1.0f)) return;
    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const double need_eq = samp_ld_ca_f64(&state->target_mass) - samp_ld_ca_f64(&state->mass_above);
    int32_t cutoff = vocab_size - 1;
    if (need_eq <= 0.0) {
        cutoff = -1;
    } else {
        double prefix = 0.0;
        int target_block = -1;
        for (int b = 0; b < num_blocks; ++b) {
            const double bs = samp_ld_ca_f64(block_eq_sums + b);
            if (prefix + bs >= need_eq && bs > 0.0) {
                target_block = b;
                break;
            }
            prefix += bs;
        }
        if (target_block >= 0) {
            int begin = 0, end = 0;
            contiguous_block_range(vocab_size, target_block, num_blocks, begin, end);
            const float max_v = samp_ld_ca_f32(&state->max_val);
            double running = prefix;
            for (int i = begin; i < end; ++i) {
                const float v = samp_ld_ca_f32(x + i);
                if (is_active_logit(v) && dev_sortable_f32_key(v) == thresh) {
                    running += safe_exp_weight(v, max_v);
                    if (running >= need_eq) {
                        cutoff = i;
                        break;
                    }
                }
            }
        }
    }
    *out_cutoff_idx = cutoff;
}

__global__ void radix_dev_topp_mask_kernel(
    float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const int32_t* __restrict__ cutoff_idx_ptr,
    int vocab_size) {
    if (samp_ld_ca_u32(&state->active) == 0u || !(samp_ld_ca_f32(&state->top_p) < 1.0f)) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) return;
    const float v = samp_ld_ca_f32(x + i);
    if (!is_active_logit(v)) return;
    const uint32_t key = dev_sortable_f32_key(v);
    const uint32_t thresh = samp_ld_ca_u32(&state->threshold_key);
    const int32_t cutoff = samp_ld_ca_s32(cutoff_idx_ptr);
    if (key < thresh || (key == thresh && i > cutoff)) {
        x[i] = -INFINITY;
    }
}

__device__ __forceinline__ int32_t radix_draw_from_blocks(
    const float* __restrict__ x,
    const double* __restrict__ block_sums,
    float max_v,
    int num_blocks,
    int vocab_size,
    double uniform_u,
    int32_t skip_id) {
    double total = 0.0;
    for (int b = 0; b < num_blocks; ++b) {
        total += samp_ld_ca_f64(block_sums + b);
    }
    if (!(total > 0.0) || !isfinite(total)) {
        return 0;
    }
    const double u_safe = sanitize_u01(uniform_u);
    const double target = fmin(u_safe * total, nextafter(total, 0.0));
    double prefix = 0.0;
    double last_nz_prefix = 0.0;
    int chosen_block = num_blocks - 1;
    int last_nz_block = 0;
    for (int b = 0; b < num_blocks; ++b) {
        const double bs = samp_ld_ca_f64(block_sums + b);
        if (bs > 0.0) {
            last_nz_block = b;
            last_nz_prefix = prefix;
            if (prefix + bs > target) {
                chosen_block = b;
                break;
            }
        }
        prefix += bs;
        if (b == num_blocks - 1) {
            chosen_block = last_nz_block;
            prefix = last_nz_prefix;
        }
    }
    int begin = 0, end = 0;
    contiguous_block_range(vocab_size, chosen_block, num_blocks, begin, end);
    double running = prefix;
    int32_t last_nz_id = begin;
    for (int i = begin; i < end; ++i) {
        if (i == skip_id) continue;
        const float v = samp_ld_ca_f32(x + i);
        const double w = safe_exp_weight(v, max_v);
        if (w > 0.0) {
            last_nz_id = i;
            running += w;
            if (running > target) {
                return i;
            }
        }
    }
    return (last_nz_id >= 0 && last_nz_id < vocab_size) ? last_nz_id : 0;
}

__global__ void radix_dev_draw_decode_kernel(
    const float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    const double* __restrict__ block_sums,
    const double* __restrict__ uniform_us,
    int32_t* __restrict__ out_token_ids,
    int row,
    int num_blocks,
    int vocab_size) {
    if (threadIdx.x != 0) return;
    if (samp_ld_ca_u32(&state->active) == 0u) return;
    const float max_v = samp_ld_ca_f32(&state->max_val);
    const double u = samp_ld_ca_f64(uniform_us + row);
    out_token_ids[row] = radix_draw_from_blocks(
        x, block_sums, max_v, num_blocks, vocab_size, u, /*skip_id=*/-1);
}

__global__ void radix_dev_eval_mtp_kernel(
    float* __restrict__ x,
    const SamplerScalarState* __restrict__ state,
    double* __restrict__ block_sums,
    const int32_t* __restrict__ draft_tokens,
    const double* __restrict__ u_accept,
    const double* __restrict__ u_sample,
    uint8_t* __restrict__ mtp_row_accept,
    int32_t* __restrict__ mtp_row_token,
    int r,
    int lane,
    int step,
    int draft_len,
    int num_blocks,
    int vocab_size) {
    if (threadIdx.x != 0) return;
    if (samp_ld_ca_u32(&state->active) == 0u) return;
    const float max_v = samp_ld_ca_f32(&state->max_val);
    if (step >= draft_len) {
        const double us = samp_ld_ca_f64(u_sample + lane * (draft_len + 1) + draft_len);
        mtp_row_accept[r] = 1u;
        mtp_row_token[r] = radix_draw_from_blocks(
            x, block_sums, max_v, num_blocks, vocab_size, us, /*skip_id=*/-1);
        return;
    }

    const int32_t d = samp_ld_ca_s32(draft_tokens + lane * draft_len + step);
    double total = 0.0;
    for (int b = 0; b < num_blocks; ++b) {
        total += samp_ld_ca_f64(block_sums + b);
    }
    if (!(total > 0.0) || !isfinite(total)) {
        mtp_row_accept[r] = (d == 0) ? 1u : 0u;
        mtp_row_token[r] = 0;
        return;
    }
    double w_d = 0.0;
    if (d >= 0 && d < vocab_size) {
        const float vd = samp_ld_ca_f32(x + d);
        w_d = safe_exp_weight(vd, max_v);
    }
    const double p_d = (total > 0.0) ? (w_d / total) : 0.0;
    const double ua = sanitize_u01(samp_ld_ca_f64(u_accept + lane * draft_len + step));

    // Recompute exact residual mass without catastrophic cancellation if d was in support.
    int d_block = -1;
    double new_d_block_sum = 0.0;
    double res_total = total;
    if (w_d > 0.0 && d >= 0 && d < vocab_size) {
        const int chunk = (vocab_size + num_blocks - 1) / num_blocks;
        d_block = d / chunk;
        int begin = 0, end = 0;
        contiguous_block_range(vocab_size, d_block, num_blocks, begin, end);
        for (int i = begin; i < end; ++i) {
            if (i == d) continue;
            const float v = samp_ld_ca_f32(x + i);
            new_d_block_sum += safe_exp_weight(v, max_v);
        }
        res_total = 0.0;
        for (int b = 0; b < num_blocks; ++b) {
            res_total += (b == d_block) ? new_d_block_sum : samp_ld_ca_f64(block_sums + b);
        }
    }

    if ((ua < p_d || res_total <= 1.0e-12 * total) && (d >= 0 && d < vocab_size && w_d > 0.0)) {
        mtp_row_accept[r] = 1u;
        mtp_row_token[r] = d;
    } else {
        mtp_row_accept[r] = 0u;
        if (d_block >= 0) {
            block_sums[d_block] = new_d_block_sum;
        }
        const double us = samp_ld_ca_f64(u_sample + lane * (draft_len + 1) + step);
        mtp_row_token[r] = radix_draw_from_blocks(
            x, block_sums, max_v, num_blocks, vocab_size, us, /*skip_id=*/d);
    }
}

void run_radix_fallback_row(
    const __nv_bfloat16* logits_row,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* uniform_us,
    const int32_t* draft_tokens,
    const double* u_accept,
    const double* u_sample,
    int32_t* out_token_ids,
    uint8_t* mtp_row_accept,
    int32_t* mtp_row_token,
    int r,
    int lane,
    int step,
    int draft_len,
    int vocab_size,
    bool is_mtp,
    void* radix_ws,
    cudaStream_t stream) {
    const int blocks_per_row = kSamplerBlocksPerRow;
    const SamplerWorkspaceLayout rl = plan_sampler_workspace(vocab_size, blocks_per_row);
    auto* rbase = static_cast<uint8_t*>(radix_ws);
    auto* work_logits = reinterpret_cast<float*>(rbase + rl.work_logits_offset);
    auto* partial_vals = reinterpret_cast<float*>(rbase + rl.partial_vals_offset);
    auto* partial_ids = reinterpret_cast<int32_t*>(rbase + rl.partial_ids_offset);
    auto* block_counts = reinterpret_cast<int32_t*>(rbase + rl.block_counts_offset);
    auto* block_sums = reinterpret_cast<double*>(rbase + rl.block_sums_offset);
    auto* hist_counts = reinterpret_cast<uint32_t*>(rbase + rl.hist_counts_offset);
    auto* hist_sums = reinterpret_cast<double*>(rbase + rl.hist_sums_offset);
    auto* state = reinterpret_cast<SamplerScalarState*>(rbase + rl.scalar_state_offset);

    const int threads = 256;
    const int v_blocks = (vocab_size + threads - 1) / threads;

    radix_dev_init_row_kernel<<<1, 1, 0, stream>>>(
        temperatures, top_ks, top_ps, lane, vocab_size, state);
    Q4_CHECK(cudaGetLastError());
    radix_dev_bf16_to_f32_temp_kernel<<<v_blocks, threads, 0, stream>>>(
        logits_row, work_logits, state, vocab_size);
    Q4_CHECK(cudaGetLastError());
    radix_dev_reduce_max_stage1_kernel<<<blocks_per_row, threads, 0, stream>>>(
        work_logits, state, partial_vals, vocab_size, blocks_per_row);
    Q4_CHECK(cudaGetLastError());
    radix_dev_reduce_max_stage2_kernel<<<1, 128, 0, stream>>>(
        partial_vals, state, blocks_per_row);
    Q4_CHECK(cudaGetLastError());

    // Top-K radix (active only when state->top_k > 0).
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        radix_dev_clear_hist_u32_kernel<<<1, kSamplerRadixBins, 0, stream>>>(state, hist_counts);
        Q4_CHECK(cudaGetLastError());
        radix_dev_topk_hist_kernel<<<blocks_per_row, kSamplerRadixBins, 0, stream>>>(
            work_logits, state, hist_counts, vocab_size, shift, prefix_mask);
        Q4_CHECK(cudaGetLastError());
        radix_dev_topk_select_kernel<<<1, 1, 0, stream>>>(hist_counts, state, shift);
        Q4_CHECK(cudaGetLastError());
    }
    radix_dev_topk_count_kernel<<<blocks_per_row, threads, 0, stream>>>(
        work_logits, state, block_counts, vocab_size);
    Q4_CHECK(cudaGetLastError());
    radix_dev_topk_scan_kernel<<<1, 1, 0, stream>>>(block_counts, state, blocks_per_row);
    Q4_CHECK(cudaGetLastError());
    radix_dev_topk_mask_kernel<<<blocks_per_row, threads, 0, stream>>>(
        work_logits, state, block_counts, vocab_size);
    Q4_CHECK(cudaGetLastError());

    // Sum exp (always needed for draw and top_p).
    radix_dev_sum_exp_stage1_kernel<<<blocks_per_row, threads, 0, stream>>>(
        work_logits, state, block_sums, vocab_size, /*only_if_topp=*/false);
    Q4_CHECK(cudaGetLastError());

    // Top-P radix (active only when state->top_p < 1.0f).
    radix_dev_init_topp_kernel<<<1, 1, 0, stream>>>(block_sums, state, blocks_per_row);
    Q4_CHECK(cudaGetLastError());
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        radix_dev_clear_hist_f64_kernel<<<1, kSamplerRadixBins, 0, stream>>>(state, hist_sums);
        Q4_CHECK(cudaGetLastError());
        radix_dev_topp_hist_kernel<<<blocks_per_row, kSamplerRadixBins, 0, stream>>>(
            work_logits, state, hist_sums, vocab_size, shift, prefix_mask);
        Q4_CHECK(cudaGetLastError());
        radix_dev_topp_select_kernel<<<1, 1, 0, stream>>>(hist_sums, state, shift);
        Q4_CHECK(cudaGetLastError());
    }
    radix_dev_topp_mass_kernel<<<blocks_per_row, threads, 0, stream>>>(
        work_logits, state, block_sums, vocab_size);
    Q4_CHECK(cudaGetLastError());
    radix_dev_topp_cutoff_kernel<<<1, 1, 0, stream>>>(
        work_logits, state, block_sums, partial_ids, blocks_per_row, vocab_size);
    Q4_CHECK(cudaGetLastError());
    radix_dev_topp_mask_kernel<<<v_blocks, threads, 0, stream>>>(
        work_logits, state, partial_ids, vocab_size);
    Q4_CHECK(cudaGetLastError());
    radix_dev_sum_exp_stage1_kernel<<<blocks_per_row, threads, 0, stream>>>(
        work_logits, state, block_sums, vocab_size, /*only_if_topp=*/true);
    Q4_CHECK(cudaGetLastError());

    if (!is_mtp) {
        radix_dev_draw_decode_kernel<<<1, 1, 0, stream>>>(
            work_logits, state, block_sums, uniform_us, out_token_ids,
            r, blocks_per_row, vocab_size);
    } else {
        radix_dev_eval_mtp_kernel<<<1, 1, 0, stream>>>(
            work_logits, state, block_sums, draft_tokens, u_accept, u_sample,
            mtp_row_accept, mtp_row_token, r, lane, step, draft_len,
            blocks_per_row, vocab_size);
    }
    Q4_CHECK(cudaGetLastError());
}

} // namespace

void launch_greedy_argmax_bf16(
    const __nv_bfloat16* logits,
    int32_t* out_token_ids,
    float* partial_vals,
    int32_t* partial_ids,
    int batch_size,
    int vocab_size,
    int blocks_per_row,
    cudaStream_t stream) {
    if (batch_size <= 0 || vocab_size <= 0 || blocks_per_row <= 0) {
        return;
    }
    // 每线程每次用 256 位宽读取 16 个 BF16，256 线程的线程块每轮处理 4096 个元素
    // when 32B-aligned (or 2048 elements/iter on 16B v4 fallback).
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(logits) & 31u) == 0u) && ((vocab_size & 15) == 0);
    const int vec_blocks = aligned32 ? ((vocab_size + 4095) / 4096) : ((vocab_size + 2047) / 2048);
    const int sm_count = std::max(1, q4_get_device_sm_count(188));
    int target_blocks = 128;
    if (batch_size >= 16) {
        target_blocks = std::max(1, (sm_count * 2) / 16); // On 188 SMs: 376 / 16 = 23 (16 * 23 = 368 <= 376)
    } else if (batch_size >= 4) {
        target_blocks = 32;
    } else if (batch_size >= 2) {
        target_blocks = 64;
    }
    int actual_blocks = blocks_per_row;
    if (actual_blocks > target_blocks) actual_blocks = target_blocks;
    if (actual_blocks > vec_blocks) actual_blocks = vec_blocks;
    if (actual_blocks < 1) actual_blocks = 1;

    const dim3 grid1(actual_blocks, batch_size);
    greedy_argmax_bf16_stage1_kernel<<<grid1, 256, 0, stream>>>(
        logits, partial_vals, partial_ids, vocab_size, actual_blocks);
    Q4_CHECK(cudaGetLastError());
    if (actual_blocks <= 32) {
        greedy_argmax_stage2_warp_kernel<<<batch_size, 32, 0, stream>>>(
            partial_vals, partial_ids, out_token_ids, actual_blocks, vocab_size);
    } else {
        const int reduce_threads = (actual_blocks <= 128) ? 128 : 256;
        greedy_argmax_stage2_kernel<<<batch_size, reduce_threads, 0, stream>>>(
            partial_vals, partial_ids, out_token_ids, actual_blocks, vocab_size);
    }
    Q4_CHECK(cudaGetLastError());
}

void launch_sample_bf16(
    const __nv_bfloat16* logits,
    int32_t* out_token_id,
    const SamplingConfig& raw_cfg,
    const int32_t* prompt_ids,
    int prompt_len,
    const int32_t* output_ids,
    int output_len,
    double uniform_u,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream) {
    if (vocab_size <= 0) {
        throw std::invalid_argument("launch_sample_bf16: invalid vocab_size");
    }
    const SamplingConfig cfg = normalize_sampling_config(raw_cfg);
    const int blocks_per_row = kSamplerBlocksPerRow;
    const SamplerWorkspaceLayout layout = plan_sampler_workspace(vocab_size, blocks_per_row);
    if (workspace == nullptr || workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_sample_bf16: insufficient workspace");
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* work_logits = reinterpret_cast<float*>(base + layout.work_logits_offset);
    auto* counts = reinterpret_cast<int32_t*>(base + layout.counts_offset);
    auto* seen = reinterpret_cast<uint8_t*>(base + layout.seen_offset);
    auto* partial_vals = reinterpret_cast<float*>(base + layout.partial_vals_offset);
    auto* partial_ids = reinterpret_cast<int32_t*>(base + layout.partial_ids_offset);
    auto* block_counts = reinterpret_cast<int32_t*>(base + layout.block_counts_offset);
    auto* block_sums = reinterpret_cast<double*>(base + layout.block_sums_offset);
    auto* hist_counts = reinterpret_cast<uint32_t*>(base + layout.hist_counts_offset);
    auto* hist_sums = reinterpret_cast<double*>(base + layout.hist_sums_offset);
    auto* state = reinterpret_cast<SamplerScalarState*>(base + layout.scalar_state_offset);

    const bool has_rep = (cfg.repetition_penalty != 1.0f);
    const bool has_freq = (cfg.frequency_penalty != 0.0f);
    const bool has_pres = (cfg.presence_penalty != 0.0f);
    const bool has_penalties = has_rep || has_freq || has_pres;

    // Fast path: pure greedy directly over BF16 logits.
    if (cfg.temperature == 0.0f && !has_penalties) {
        launch_greedy_argmax_bf16(
            logits, out_token_id, partial_vals, partial_ids, 1, vocab_size, blocks_per_row, stream);
        return;
    }

    // Fast 2-kernel SM120 path for penalty-free, min_p==0, 1 <= top_k <= 64.
    // Reuses work_logits buffer (vocab_size * 4 >= 64 KiB for vocab >= 16384; checked explicitly).
    if (!has_penalties && cfg.min_p == 0.0f && cfg.temperature > 0.0f &&
        cfg.top_k >= 1 && cfg.top_k <= kFastTopKMax) {
        if (uniform_u < 0.0 || uniform_u >= 1.0) {
            throw std::invalid_argument("launch_sample_bf16: uniform_u must be in [0, 1)");
        }
        const bool aligned32 = ((reinterpret_cast<uintptr_t>(logits) & 31u) == 0u) && ((vocab_size & 15) == 0);
        const int v8_cap = aligned32 ? ((vocab_size + 4095) / 4096) : vocab_size;
        int actual_blocks = select_fast_topk_blocks_per_row(1, vocab_size);
        if (actual_blocks > v8_cap) actual_blocks = (v8_cap > 0) ? v8_cap : 1;
        const size_t part_bytes =
            static_cast<size_t>(actual_blocks) * static_cast<size_t>(kFastTopKMax) * sizeof(float);
        const size_t part_aligned = (part_bytes + 255u) & ~size_t{255u};
        if (workspace_bytes >= part_aligned * 2u) {
            auto* f_pvals = reinterpret_cast<float*>(base);
            auto* f_pids = reinterpret_cast<int32_t*>(base + part_aligned);
            const dim3 grid1(actual_blocks, 1);
            fast_topk_bf16_stage1_kernel<<<grid1, 256, 0, stream>>>(
                logits, nullptr, nullptr, cfg.temperature, cfg.top_k,
                f_pvals, f_pids, 1, 1, vocab_size, actual_blocks, /*is_mtp=*/false);
            Q4_CHECK(cudaGetLastError());
            fast_topk_bf16_stage2_kernel<<<1, 256, 0, stream>>>(
                f_pvals, f_pids, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr,
                cfg.temperature, cfg.top_k, cfg.top_p, uniform_u,
                out_token_id, nullptr, nullptr,
                1, 0, vocab_size, actual_blocks, /*is_mtp=*/false);
            Q4_CHECK(cudaGetLastError());
            return;
        }
    }

    // 1. Penalties + temperature scaling into FP32 work_logits.
    if (has_penalties) {
        Q4_CHECK(cudaMemsetAsync(counts, 0, static_cast<size_t>(vocab_size) * sizeof(int32_t), stream));
        Q4_CHECK(cudaMemsetAsync(seen, 0, static_cast<size_t>(vocab_size) * sizeof(uint8_t), stream));
        const int max_hist = (prompt_len > output_len) ? prompt_len : output_len;
        if (max_hist > 0) {
            const int h_threads = 256;
            const int h_blocks = (max_hist + h_threads - 1) / h_threads;
            build_token_counts_kernel<<<h_blocks, h_threads, 0, stream>>>(
                prompt_ids, prompt_len, output_ids, output_len, counts, seen, vocab_size);
            Q4_CHECK(cudaGetLastError());
        }
    }
    {
        const int threads = 256;
        const int blocks = (vocab_size + threads - 1) / threads;
        apply_penalties_and_temp_kernel<<<blocks, threads, 0, stream>>>(
            logits, work_logits, counts, seen, vocab_size,
            has_rep, cfg.repetition_penalty, 1.0f / cfg.repetition_penalty,
            has_freq, cfg.frequency_penalty,
            has_pres, cfg.presence_penalty,
            cfg.temperature);
        Q4_CHECK(cudaGetLastError());
    }

    // 2. Penalized greedy argmax.
    if (cfg.temperature == 0.0f) {
        greedy_argmax_f32_stage1_kernel<<<blocks_per_row, 256, 0, stream>>>(
            work_logits, partial_vals, partial_ids, vocab_size, blocks_per_row);
        Q4_CHECK(cudaGetLastError());
        greedy_argmax_stage2_kernel<<<1, 128, 0, stream>>>(
            partial_vals, partial_ids, out_token_id, blocks_per_row, vocab_size);
        Q4_CHECK(cudaGetLastError());
        return;
    }

    if (uniform_u < 0.0 || uniform_u >= 1.0) {
        throw std::invalid_argument("launch_sample_bf16: uniform_u must be in [0, 1)");
    }

    // 3. Max logit (used by min_p and numerically stable FP64 softmax).
    reduce_max_f32_stage1_kernel<<<blocks_per_row, 256, 0, stream>>>(
        work_logits, partial_vals, vocab_size, blocks_per_row);
    Q4_CHECK(cudaGetLastError());
    reduce_max_f32_stage2_kernel<<<1, 128, 0, stream>>>(partial_vals, state, blocks_per_row);
    Q4_CHECK(cudaGetLastError());

    // 4. Optional min_p filter.
    if (cfg.min_p > 0.0f) {
        const int threads = 256;
        const int blocks = (vocab_size + threads - 1) / threads;
        apply_min_p_kernel<<<blocks, threads, 0, stream>>>(
            work_logits, state, vocab_size, logf(cfg.min_p));
        Q4_CHECK(cudaGetLastError());
    }

    // 5. Optional exact top_k via 4-pass 8-bit radix select + lower-ID tie-break.
    if (cfg.top_k > 0 && cfg.top_k < vocab_size) {
        init_topk_state_kernel<<<1, 1, 0, stream>>>(state, cfg.top_k);
        Q4_CHECK(cudaGetLastError());
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
            clear_hist_u32_kernel<<<1, kSamplerRadixBins, 0, stream>>>(hist_counts);
            Q4_CHECK(cudaGetLastError());
            topk_radix_hist_kernel<<<blocks_per_row, kSamplerRadixBins, 0, stream>>>(
                work_logits, state, hist_counts, vocab_size, shift, prefix_mask);
            Q4_CHECK(cudaGetLastError());
            topk_radix_select_kernel<<<1, 1, 0, stream>>>(hist_counts, state, shift);
            Q4_CHECK(cudaGetLastError());
        }
        topk_count_above_eq_kernel<<<blocks_per_row, 256, 0, stream>>>(
            work_logits, state, block_counts, vocab_size);
        Q4_CHECK(cudaGetLastError());
        topk_scan_eq_offsets_kernel<<<1, 1, 0, stream>>>(
            block_counts, state, blocks_per_row, cfg.top_k);
        Q4_CHECK(cudaGetLastError());
        topk_apply_mask_kernel<<<blocks_per_row, 256, 0, stream>>>(
            work_logits, state, block_counts, vocab_size);
        Q4_CHECK(cudaGetLastError());
    }

    // 6. Compute FP64 shifted exp sum (also used by top_p and final draw).
    sum_exp_f64_stage1_kernel<<<blocks_per_row, 256, 0, stream>>>(
        work_logits, state, block_sums, vocab_size);
    Q4_CHECK(cudaGetLastError());

    // 7. Optional exact top_p (nucleus) via 4-pass 8-bit radix mass select in FP64.
    if (cfg.top_p < 1.0f) {
        init_topp_state_kernel<<<1, 1, 0, stream>>>(
            block_sums, state, blocks_per_row, static_cast<double>(cfg.top_p));
        Q4_CHECK(cudaGetLastError());
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t prefix_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
            clear_hist_f64_kernel<<<1, kSamplerRadixBins, 0, stream>>>(hist_sums);
            Q4_CHECK(cudaGetLastError());
            topp_radix_hist_kernel<<<blocks_per_row, kSamplerRadixBins, 0, stream>>>(
                work_logits, state, hist_sums, vocab_size, shift, prefix_mask);
            Q4_CHECK(cudaGetLastError());
            topp_radix_select_kernel<<<1, 1, 0, stream>>>(hist_sums, state, shift);
            Q4_CHECK(cudaGetLastError());
        }
        topp_mass_above_eq_kernel<<<blocks_per_row, 256, 0, stream>>>(
            work_logits, state, block_sums, vocab_size);
        Q4_CHECK(cudaGetLastError());
        // Reuse partial_ids[0] for eq_cutoff_idx (zero extra workspace).
        topp_find_eq_cutoff_kernel<<<1, 1, 0, stream>>>(
            work_logits, state, block_sums, partial_ids, blocks_per_row, vocab_size);
        Q4_CHECK(cudaGetLastError());
        const int threads = 256;
        const int blocks = (vocab_size + threads - 1) / threads;
        topp_mask_parallel_kernel<<<blocks, threads, 0, stream>>>(
            work_logits, state, partial_ids, vocab_size);
        Q4_CHECK(cudaGetLastError());
        // Recompute exact surviving FP64 mass for categorical draw.
        sum_exp_f64_stage1_kernel<<<blocks_per_row, 256, 0, stream>>>(
            work_logits, state, block_sums, vocab_size);
        Q4_CHECK(cudaGetLastError());
    }

    // 8. Final deterministic FP64 categorical CDF draw.
    categorical_draw_f64_kernel<<<1, 1, 0, stream>>>(
        work_logits, state, block_sums, out_token_id, blocks_per_row, vocab_size, uniform_u);
    Q4_CHECK(cudaGetLastError());
}

void launch_sample_bf16_batched(
    const __nv_bfloat16* logits,
    int32_t* out_token_ids,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* uniform_us,
    int batch_size,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    bool allow_radix_fallback) {
    if (batch_size <= 0) {
        return;
    }
    if (vocab_size <= 0 || logits == nullptr || out_token_ids == nullptr ||
        temperatures == nullptr || top_ks == nullptr || top_ps == nullptr ||
        uniform_us == nullptr) {
        throw std::invalid_argument("launch_sample_bf16_batched: invalid arguments");
    }
    const BatchedSamplerWorkspaceLayout layout =
        plan_batched_sampler_workspace(batch_size, vocab_size, allow_radix_fallback);
    if (workspace == nullptr || workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_sample_bf16_batched: insufficient workspace");
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* fast_pvals = reinterpret_cast<float*>(base + layout.fast_partial_vals_offset);
    auto* fast_pids = reinterpret_cast<int32_t*>(base + layout.fast_partial_ids_offset);

    const bool aligned32 = ((reinterpret_cast<uintptr_t>(logits) & 31u) == 0u) && ((vocab_size & 15) == 0);
    const int v8_cap = aligned32 ? ((vocab_size + 4095) / 4096) : vocab_size;
    int actual_blocks = select_fast_topk_blocks_per_row(batch_size, vocab_size);
    if (actual_blocks > v8_cap) actual_blocks = (v8_cap > 0) ? v8_cap : 1;
    const dim3 grid1(actual_blocks, batch_size);
    fast_topk_bf16_stage1_kernel<<<grid1, 256, 0, stream>>>(
        logits, temperatures, top_ks, 0.0f, 0,
        fast_pvals, fast_pids,
        batch_size, batch_size, vocab_size, actual_blocks, /*is_mtp=*/false);
    Q4_CHECK(cudaGetLastError());
    fast_topk_bf16_stage2_kernel<<<batch_size, 256, 0, stream>>>(
        fast_pvals, fast_pids,
        temperatures, top_ks, top_ps, uniform_us,
        nullptr, nullptr, nullptr,
        0.0f, 0, 1.0f, 0.0,
        out_token_ids, nullptr, nullptr,
        batch_size, 0, vocab_size, actual_blocks, /*is_mtp=*/false);
    Q4_CHECK(cudaGetLastError());

    if (allow_radix_fallback) {
        void* radix_ws = base + layout.radix_workspace_offset;
        for (int r = 0; r < batch_size; ++r) {
            run_radix_fallback_row(
                logits + static_cast<int64_t>(r) * vocab_size,
                temperatures, top_ks, top_ps, uniform_us,
                nullptr, nullptr, nullptr,
                out_token_ids, nullptr, nullptr,
                r, r, 0, 0, vocab_size, /*is_mtp=*/false,
                radix_ws, stream);
        }
    }
}

void launch_mtp_verify_stochastic_bf16(
    const __nv_bfloat16* logits,
    const int32_t* draft_tokens,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept,
    const double* u_sample,
    MtpVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    int batch_stride,
    bool allow_radix_fallback) {
    if (batch_size <= 0) {
        return;
    }
    const int stride = (batch_stride > 0) ? batch_stride : batch_size;
    if (draft_len < 1 || draft_len > 5 || vocab_size <= 0 || stride < batch_size ||
        logits == nullptr || draft_tokens == nullptr || temperatures == nullptr ||
        top_ks == nullptr || top_ps == nullptr || u_accept == nullptr ||
        u_sample == nullptr || out_results == nullptr) {
        throw std::invalid_argument("launch_mtp_verify_stochastic_bf16: invalid arguments");
    }

    const int steps = draft_len + 1;
    const int num_rows = batch_size * steps;
    const BatchedSamplerWorkspaceLayout layout =
        plan_batched_sampler_workspace(num_rows, vocab_size, allow_radix_fallback);
    if (workspace == nullptr || workspace_bytes < layout.total_bytes) {
        throw std::invalid_argument("launch_mtp_verify_stochastic_bf16: insufficient workspace");
    }

    auto* base = static_cast<uint8_t*>(workspace);
    auto* fast_pvals = reinterpret_cast<float*>(base + layout.fast_partial_vals_offset);
    auto* fast_pids = reinterpret_cast<int32_t*>(base + layout.fast_partial_ids_offset);
    auto* row_accept = reinterpret_cast<uint8_t*>(base + layout.mtp_row_accept_offset);
    auto* row_token = reinterpret_cast<int32_t*>(base + layout.mtp_row_token_offset);

    const bool aligned32 = ((reinterpret_cast<uintptr_t>(logits) & 31u) == 0u) && ((vocab_size & 15) == 0);
    const int v8_cap = aligned32 ? ((vocab_size + 4095) / 4096) : vocab_size;
    int actual_blocks = select_fast_topk_blocks_per_row(num_rows, vocab_size);
    if (actual_blocks > v8_cap) actual_blocks = (v8_cap > 0) ? v8_cap : 1;
    const dim3 grid1(actual_blocks, num_rows);
    fast_topk_bf16_stage1_kernel<<<grid1, 256, 0, stream>>>(
        logits, temperatures, top_ks, 0.0f, 0,
        fast_pvals, fast_pids,
        batch_size, stride, vocab_size, actual_blocks, /*is_mtp=*/true);
    Q4_CHECK(cudaGetLastError());
    fast_topk_bf16_stage2_kernel<<<num_rows, 256, 0, stream>>>(
        fast_pvals, fast_pids,
        temperatures, top_ks, top_ps, nullptr,
        draft_tokens, u_accept, u_sample,
        0.0f, 0, 1.0f, 0.0,
        nullptr, row_accept, row_token,
        batch_size, draft_len, vocab_size, actual_blocks, /*is_mtp=*/true);
    Q4_CHECK(cudaGetLastError());

    if (allow_radix_fallback) {
        void* radix_ws = base + layout.radix_workspace_offset;
        for (int r = 0; r < num_rows; ++r) {
            const int step = r / batch_size;
            const int lane = r % batch_size;
            const int src_row = step * stride + lane;
            run_radix_fallback_row(
                logits + static_cast<int64_t>(src_row) * vocab_size,
                temperatures, top_ks, top_ps, nullptr,
                draft_tokens, u_accept, u_sample,
                nullptr, row_accept, row_token,
                r, lane, step, draft_len, vocab_size, /*is_mtp=*/true,
                radix_ws, stream);
        }
    }

    const int fin_threads = 32;
    const int fin_blocks = (batch_size + fin_threads - 1) / fin_threads;
    mtp_stochastic_finalize_kernel<<<fin_blocks, fin_threads, 0, stream>>>(
        draft_tokens, row_accept, row_token, out_results, batch_size, draft_len);
    Q4_CHECK(cudaGetLastError());
}

void launch_sample_from_topk_f32_batched(
    const float* topk_vals,
    const int32_t* topk_ids,
    int32_t* out_token_ids,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* uniform_us,
    int batch_size,
    int k_max,
    int vocab_size,
    cudaStream_t stream) {
    if (batch_size <= 0) {
        return;
    }
    if (k_max < 1 || k_max > kFastTopKMax || vocab_size <= 0 ||
        topk_vals == nullptr || topk_ids == nullptr || out_token_ids == nullptr ||
        temperatures == nullptr || top_ks == nullptr || top_ps == nullptr ||
        uniform_us == nullptr) {
        throw std::invalid_argument("launch_sample_from_topk_f32_batched: invalid arguments");
    }
    sample_from_topk_f32_kernel<<<batch_size, 32, 0, stream>>>(
        topk_vals, topk_ids, temperatures, top_ks, top_ps, uniform_us,
        out_token_ids, batch_size, k_max, vocab_size);
    Q4_CHECK(cudaGetLastError());
}

void launch_mtp_verify_stochastic_from_topk_f32(
    const float* topk_vals,
    const int32_t* topk_ids,
    const int32_t* draft_tokens,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept,
    const double* u_sample,
    MtpVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int k_max,
    int vocab_size,
    cudaStream_t stream,
    int batch_stride) {
    if (batch_size <= 0) {
        return;
    }
    const int stride = (batch_stride > 0) ? batch_stride : batch_size;
    if (draft_len < 1 || draft_len > 5 || k_max < 1 || k_max > kFastTopKMax ||
        vocab_size <= 0 || stride < batch_size ||
        topk_vals == nullptr || topk_ids == nullptr || draft_tokens == nullptr ||
        temperatures == nullptr || top_ks == nullptr || top_ps == nullptr ||
        u_accept == nullptr || u_sample == nullptr || out_results == nullptr) {
        throw std::invalid_argument(
            "launch_mtp_verify_stochastic_from_topk_f32: invalid arguments");
    }
    const int threads = (draft_len + 1) * 32;
    mtp_verify_stochastic_from_topk_f32_kernel<<<batch_size, threads, 0, stream>>>(
        topk_vals, topk_ids, draft_tokens, temperatures, top_ks, top_ps,
        u_accept, u_sample, out_results, batch_size, stride, draft_len, k_max, vocab_size);
    Q4_CHECK(cudaGetLastError());
}

} // namespace q4::engine
