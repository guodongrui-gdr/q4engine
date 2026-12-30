// Reusable Layer-2 MoE router projection and Top-K gating operator for SM120.
// Supports TopKThenSoftmax (gpt-oss), SoftmaxThenTopK (Mixtral/Qwen), and
// SigmoidBiasTopK (DeepSeek-V3/Hy4.1) with strict FP32 accumulation,
// deterministic smaller-expert-index tie-breaking, and optional Programmatic
// Dependent Launch (PDL) overlap.
//
// Compiled GPU instruction guarantees:
//   STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/moe_routing.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

#include "cuda.hpp"
#include "engine/ops/sm120_primitives.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace q4::engine {

namespace {

inline bool router_ptr_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool router_ptr_aligned32(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 31u) == 0u;
}

__device__ __forceinline__ float router_neg_inf() noexcept {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

__device__ __forceinline__ float router_sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

// Volatile coherent loads so ptxas never hoists reads of mutable inputs above
// cudaGridDependencySynchronize() when Programmatic Dependent Launch is active.
__device__ __forceinline__ float router_ld_ca_f32(const float* ptr) noexcept {
    float val = 0.0f;
    asm volatile("ld.global.ca.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ uint4 router_ld_el_u4(const uint4* ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 router_ld_cs_u4(const uint4* ptr) noexcept {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// 256-bit (32-byte = 16 BF16) streaming weight load for read-once tiles
// (L1 bypass + L2 evict-first so streaming weights do not evict hot activations).
__device__ __forceinline__ void router_ld_na_ef_v8(const void* ptr, uint4& a, uint4& b) noexcept {
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// 256-bit weight load keeping small router weights resident in L2 across multiple
// M-tile blocks while evicting first from L1.
__device__ __forceinline__ void router_ld_ef_enl2_v8(const void* ptr, uint4& a, uint4& b) noexcept {
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_normal.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr));
}

// Coherent L1::evict_last 256-bit load for hot activation rows (memory-clobbered
// so reads of mutable activations stay strictly after pdl_wait_primary()).
__device__ __forceinline__ void router_ld_el_v8(const void* ptr, uint4& a, uint4& b) noexcept {
    asm volatile(
        "ld.global.L1::evict_last.v8.u32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
          "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(ptr)
        : "memory");
}

// Zero-shuffle 64-K step (4x mma.sync.aligned.m16n8k16) from matching 256-bit X
// and W loads using strict IEEE FP32 accumulation (zero TF32).
__device__ __forceinline__ void router_mma4_v8_bf16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint4 x0a, uint4 x0b, uint4 x1a, uint4 x1b,
    uint4 wa, uint4 wb) noexcept {
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.x, x1a.x, x0a.y, x1a.y, wa.x, wa.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0a.z, x1a.z, x0a.w, x1a.w, wa.z, wa.w);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.x, x1b.x, x0b.y, x1b.y, wb.x, wb.y);
    mma_m16n8k16_bf16_f32(c0, c1, c2, c3, x0b.z, x1b.z, x0b.w, x1b.w, wb.z, wb.w);
}

__device__ __forceinline__ float2 router_unpack_bf16x2_f32(uint32_t bits) noexcept {
    const __nv_bfloat162 h2 = __halves2bfloat162(
        __ushort_as_bfloat16(static_cast<uint16_t>(bits & 0xFFFFu)),
        __ushort_as_bfloat16(static_cast<uint16_t>(bits >> 16)));
    return __bfloat1622float2(h2);
}

__device__ __forceinline__ float router_dot_u4_bf16_fp32(
    uint4 wv, uint4 xv, float acc) noexcept {
    const float2 w0 = router_unpack_bf16x2_f32(wv.x);
    const float2 x0 = router_unpack_bf16x2_f32(xv.x);
    acc = fmaf(x0.x, w0.x, acc);
    acc = fmaf(x0.y, w0.y, acc);
    const float2 w1 = router_unpack_bf16x2_f32(wv.y);
    const float2 x1 = router_unpack_bf16x2_f32(xv.y);
    acc = fmaf(x1.x, w1.x, acc);
    acc = fmaf(x1.y, w1.y, acc);
    const float2 w2 = router_unpack_bf16x2_f32(wv.z);
    const float2 x2 = router_unpack_bf16x2_f32(xv.z);
    acc = fmaf(x2.x, w2.x, acc);
    acc = fmaf(x2.y, w2.y, acc);
    const float2 w3 = router_unpack_bf16x2_f32(wv.w);
    const float2 x3 = router_unpack_bf16x2_f32(xv.w);
    acc = fmaf(x3.x, w3.x, acc);
    acc = fmaf(x3.y, w3.y, acc);
    return acc;
}

__device__ __forceinline__ float router_dot_f32x8_u4_bf16(
    float2 w0, float2 w1, float2 w2, float2 w3, uint4 xv, float acc) noexcept {
    const float2 x0 = router_unpack_bf16x2_f32(xv.x);
    acc = fmaf(x0.x, w0.x, acc);
    acc = fmaf(x0.y, w0.y, acc);
    const float2 x1 = router_unpack_bf16x2_f32(xv.y);
    acc = fmaf(x1.x, w1.x, acc);
    acc = fmaf(x1.y, w1.y, acc);
    const float2 x2 = router_unpack_bf16x2_f32(xv.z);
    acc = fmaf(x2.x, w2.x, acc);
    acc = fmaf(x2.y, w2.y, acc);
    const float2 x3 = router_unpack_bf16x2_f32(xv.w);
    acc = fmaf(x3.x, w3.x, acc);
    acc = fmaf(x3.y, w3.y, acc);
    return acc;
}

// Strict total order over valid (score, expert_index) pairs:
// higher score wins; exact ties break toward smaller expert index.
// Any valid candidate (idx >= 0) beats an empty sentinel (idx < 0).
__device__ __forceinline__ bool router_better_candidate(
    float a_val, int32_t a_idx, float b_val, int32_t b_idx) noexcept {
    if (b_idx < 0) {
        return a_idx >= 0;
    }
    if (a_idx < 0) {
        return false;
    }
    return (a_val > b_val) || (a_val == b_val && a_idx < b_idx);
}

__device__ __forceinline__ float router_sanitize_sel(float v) noexcept {
    return isnan(v) ? router_neg_inf() : v;
}

__device__ __forceinline__ void router_warp_reduce_argmax(
    float& val, int32_t& idx) noexcept {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, offset);
        if (router_better_candidate(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ void router_warp_reduce_argmax_with_score(
    float& val, int32_t& idx, float& score) noexcept {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, offset);
        const float osc = __shfl_xor_sync(0xFFFFFFFFu, score, offset);
        if (router_better_candidate(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
            score = osc;
        }
    }
}

// Reduces 8 warp winners stored in lanes 0..7 and broadcasts the winning pair
// to all 32 lanes of the warp.
__device__ __forceinline__ void router_reduce_8_warps_argmax(
    float& val, int32_t& idx) noexcept {
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, offset);
        if (router_better_candidate(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
        }
    }
    val = __shfl_sync(0xFFFFFFFFu, val, 0);
    idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
}

__device__ __forceinline__ void router_reduce_8_warps_argmax_with_score(
    float& val, int32_t& idx, float& score) noexcept {
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, offset);
        const float osc = __shfl_xor_sync(0xFFFFFFFFu, score, offset);
        if (router_better_candidate(ov, oi, val, idx)) {
            val = ov;
            idx = oi;
            score = osc;
        }
    }
    val = __shfl_sync(0xFFFFFFFFu, val, 0);
    idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
    score = __shfl_sync(0xFFFFFFFFu, score, 0);
}

__device__ __forceinline__ float router_block_reduce_max_256(
    float val, float (&s_red)[8], int warp_id, int lane) noexcept {
    val = warp_reduce_max_f32(val);
    if (lane == 0) {
        s_red[warp_id] = val;
    }
    __syncthreads();
    float w = (lane < 8) ? s_red[lane] : router_neg_inf();
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        w = fmaxf(w, __shfl_xor_sync(0xFFFFFFFFu, w, offset));
    }
    const float result = __shfl_sync(0xFFFFFFFFu, w, 0);
    __syncthreads();
    return result;
}

__device__ __forceinline__ float router_block_reduce_sum_256(
    float val, float (&s_red)[8], int warp_id, int lane) noexcept {
    val = warp_reduce_sum_f32(val);
    if (lane == 0) {
        s_red[warp_id] = val;
    }
    __syncthreads();
    float w = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        w += __shfl_xor_sync(0xFFFFFFFFu, w, offset);
    }
    const float result = __shfl_sync(0xFFFFFFFFu, w, 0);
    __syncthreads();
    return result;
}

// Finalizes and writes Top-K outputs for top_k <= 32 inside a single warp
// without touching shared memory or rereading global output buffers.
template <MoeRoutingKind kKind>
__device__ __forceinline__ void router_finalize_warp32(
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    int32_t lane_id,
    float lane_score,
    int32_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    int lane) noexcept {
    float final_w = 0.0f;
    if constexpr (kKind == MoeRoutingKind::TopKThenSoftmax) {
        (void)norm_topk_prob;
        const float m_top = warp_reduce_max_f32((lane < top_k) ? lane_score : router_neg_inf());
        const float ev = (lane < top_k) ? expf(lane_score - m_top) : 0.0f;
        const float sum_w = warp_reduce_sum_f32(ev);
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        final_w = ev * (inv * routed_scaling_factor);
    } else {
        const float w_val = (lane < top_k) ? lane_score : 0.0f;
        if (norm_topk_prob) {
            const float sum_w = warp_reduce_sum_f32(w_val);
            const float denom = (sum_w > 1.0e-20f) ? sum_w : 1.0e-20f;
            final_w = (w_val / denom) * routed_scaling_factor;
        } else {
            final_w = w_val * routed_scaling_factor;
        }
    }
    if (lane < top_k) {
        out_ids[lane] = lane_id;
        out_w[lane] = final_w;
    }
}

// Finalizes Top-K weights already written to global out_w[0..top_k-1] for
// arbitrary top_k (including top_k > 32) using all 256 threads in the block.
template <MoeRoutingKind kKind>
__device__ __forceinline__ void router_finalize_global_weights_256(
    float* __restrict__ out_w,
    int32_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    float (&s_red)[8],
    int tid,
    int warp_id,
    int lane) noexcept {
    if constexpr (kKind == MoeRoutingKind::TopKThenSoftmax) {
        (void)norm_topk_prob;
        float local_max = router_neg_inf();
        for (int32_t j = tid; j < top_k; j += 256) {
            local_max = fmaxf(local_max, out_w[j]);
        }
        const float m_top = router_block_reduce_max_256(local_max, s_red, warp_id, lane);

        float local_sum = 0.0f;
        for (int32_t j = tid; j < top_k; j += 256) {
            local_sum += expf(out_w[j] - m_top);
        }
        const float sum_w = router_block_reduce_sum_256(local_sum, s_red, warp_id, lane);
        const float inv = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
        const float scale = inv * routed_scaling_factor;
        for (int32_t j = tid; j < top_k; j += 256) {
            out_w[j] = expf(out_w[j] - m_top) * scale;
        }
    } else {
        if (norm_topk_prob) {
            float local_sum = 0.0f;
            for (int32_t j = tid; j < top_k; j += 256) {
                local_sum += out_w[j];
            }
            const float sum_w = router_block_reduce_sum_256(local_sum, s_red, warp_id, lane);
            const float denom = (sum_w > 1.0e-20f) ? sum_w : 1.0e-20f;
            for (int32_t j = tid; j < top_k; j += 256) {
                out_w[j] = (out_w[j] / denom) * routed_scaling_factor;
            }
        } else {
            for (int32_t j = tid; j < top_k; j += 256) {
                out_w[j] = out_w[j] * routed_scaling_factor;
            }
        }
    }
}

// ============================================================================
// Kernel 1: Small-M parallel strict FP32 GEMV (M <= 8, E <= 256, H % 8 == 0)
// Launches 1 CTA (4 warps / 128 threads) per expert row so E=128 occupies 128
// SMs in a single wave instead of 1 SM per token. Weights are read once across
// all M tokens into explicit scalar accumulators (zero local arrays, zero
// spills) and written as exact FP32 logits into workspace for the chained Top-K
// kernel via Programmatic Dependent Launch (PDL).
// ============================================================================
template <int kMaxM>
__device__ __forceinline__ void router_accum_chunk_multim(
    uint4 wv,
    const uint4* __restrict__ x_base,
    int32_t k_vec,
    int32_t kv,
    int32_t num_tokens,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float& acc4, float& acc5, float& acc6, float& acc7) noexcept {
    // Unpack the 8 BF16 weight elements once and reuse across all M tokens.
    const float2 w0 = router_unpack_bf16x2_f32(wv.x);
    const float2 w1 = router_unpack_bf16x2_f32(wv.y);
    const float2 w2 = router_unpack_bf16x2_f32(wv.z);
    const float2 w3 = router_unpack_bf16x2_f32(wv.w);
    const int64_t kv_off = static_cast<int64_t>(kv);
    const int64_t stride = static_cast<int64_t>(k_vec);

    (void)acc2; (void)acc3; (void)acc4; (void)acc5; (void)acc6; (void)acc7;

    {
        const uint4 x0 = router_ld_el_u4(x_base + kv_off);
        uint4 x1{};
        if (num_tokens > 1) {
            x1 = router_ld_el_u4(x_base + stride + kv_off);
        }
        acc0 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x0, acc0);
        if (num_tokens > 1) {
            acc1 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x1, acc1);
        }
    }

    if constexpr (kMaxM >= 4) {
        if (num_tokens > 2) {
            const uint4 x2 = router_ld_el_u4(x_base + stride * 2 + kv_off);
            uint4 x3{};
            if (num_tokens > 3) {
                x3 = router_ld_el_u4(x_base + stride * 3 + kv_off);
            }
            acc2 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x2, acc2);
            if (num_tokens > 3) {
                acc3 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x3, acc3);
            }
        }
    }

    if constexpr (kMaxM >= 8) {
        if (num_tokens > 4) {
            const uint4 x4 = router_ld_el_u4(x_base + stride * 4 + kv_off);
            uint4 x5{};
            if (num_tokens > 5) {
                x5 = router_ld_el_u4(x_base + stride * 5 + kv_off);
            }
            acc4 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x4, acc4);
            if (num_tokens > 5) {
                acc5 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x5, acc5);
            }
        }
        if (num_tokens > 6) {
            const uint4 x6 = router_ld_el_u4(x_base + stride * 6 + kv_off);
            uint4 x7{};
            if (num_tokens > 7) {
                x7 = router_ld_el_u4(x_base + stride * 7 + kv_off);
            }
            acc6 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x6, acc6);
            if (num_tokens > 7) {
                acc7 = router_dot_f32x8_u4_bf16(w0, w1, w2, w3, x7, acc7);
            }
        }
    }
}

template <int kMaxM>
__global__ __launch_bounds__(128, 4) void moe_router_smallm_gemv_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ logits_f32,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t num_experts,
    bool pdl_wait,
    bool pdl_trigger) {
    static_assert(kMaxM == 1 || kMaxM == 2 || kMaxM == 4 || kMaxM == 8,
                  "moe_router_smallm_gemv_f32_kernel supports kMaxM in {1, 2, 4, 8}");

    __shared__ float s_red[4][kMaxM];

    const int32_t e = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (e >= num_experts) {
        if (pdl_wait) {
            pdl_wait_primary();
        }
        if (pdl_trigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int32_t k_vec = hidden_size >> 3;
    const uint4* __restrict__ w_vec =
        reinterpret_cast<const uint4*>(weight) + static_cast<int64_t>(e) * k_vec;
    const uint4* __restrict__ x_base = reinterpret_cast<const uint4*>(x);

    // For H <= 3072 (k_vec <= 384, including gpt-oss H=2880 -> k_vec=360),
    // prefetch all immutable weight vectors into registers before waiting on
    // the upstream producer so weight reads overlap with the preceding kernel.
    const bool fast_prefetch = (k_vec <= 384);
    const bool has_k0 = (tid < k_vec);
    const bool has_k1 = (tid + 128 < k_vec);
    const bool has_k2 = (tid + 256 < k_vec);
    uint4 wv0{};
    uint4 wv1{};
    uint4 wv2{};
    if (fast_prefetch) {
        if (has_k0) wv0 = router_ld_cs_u4(w_vec + tid);
        if (has_k1) wv1 = router_ld_cs_u4(w_vec + tid + 128);
        if (has_k2) wv2 = router_ld_cs_u4(w_vec + tid + 256);
    }

    if (pdl_wait) {
        pdl_wait_primary();
        asm volatile("" ::: "memory");
    }

    if constexpr (kMaxM == 1) {
        float acc0 = 0.0f;
        float acc0_b = 0.0f;
        if (fast_prefetch) {
            uint4 xv0{};
            uint4 xv1{};
            uint4 xv2{};
            if (has_k0) xv0 = router_ld_el_u4(x_base + tid);
            if (has_k1) xv1 = router_ld_el_u4(x_base + tid + 128);
            if (has_k2) xv2 = router_ld_el_u4(x_base + tid + 256);
            if (has_k0) acc0 = router_dot_u4_bf16_fp32(wv0, xv0, acc0);
            if (has_k1) acc0_b = router_dot_u4_bf16_fp32(wv1, xv1, acc0_b);
            if (has_k2) acc0 = router_dot_u4_bf16_fp32(wv2, xv2, acc0);
        } else {
            int32_t kv = tid;
            for (; kv + 128 < k_vec; kv += 256) {
                const uint4 lw0 = router_ld_cs_u4(w_vec + kv);
                const uint4 lw1 = router_ld_cs_u4(w_vec + kv + 128);
                const uint4 xv0 = router_ld_el_u4(x_base + kv);
                const uint4 xv1 = router_ld_el_u4(x_base + kv + 128);
                acc0 = router_dot_u4_bf16_fp32(lw0, xv0, acc0);
                acc0_b = router_dot_u4_bf16_fp32(lw1, xv1, acc0_b);
            }
            if (kv < k_vec) {
                const uint4 lw0 = router_ld_cs_u4(w_vec + kv);
                const uint4 xv0 = router_ld_el_u4(x_base + kv);
                acc0 = router_dot_u4_bf16_fp32(lw0, xv0, acc0);
            }
        }
        acc0 = warp_reduce_sum_f32(acc0 + acc0_b);
        if (lane == 0) {
            s_red[warp_id][0] = acc0;
        }
        __syncthreads();
        if (warp_id == 0 && lane == 0) {
            const float sum = (s_red[0][0] + s_red[1][0]) +
                              (s_red[2][0] + s_red[3][0]);
            logits_f32[e] = sum;
        }
    } else {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        float acc4 = 0.0f;
        float acc5 = 0.0f;
        float acc6 = 0.0f;
        float acc7 = 0.0f;

        if (fast_prefetch) {
            if (has_k0) {
                router_accum_chunk_multim<kMaxM>(
                    wv0, x_base, k_vec, tid, num_tokens,
                    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
            if (has_k1) {
                router_accum_chunk_multim<kMaxM>(
                    wv1, x_base, k_vec, tid + 128, num_tokens,
                    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
            if (has_k2) {
                router_accum_chunk_multim<kMaxM>(
                    wv2, x_base, k_vec, tid + 256, num_tokens,
                    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
        } else {
            for (int32_t kv = tid; kv < k_vec; kv += 128) {
                const uint4 lw = router_ld_cs_u4(w_vec + kv);
                router_accum_chunk_multim<kMaxM>(
                    lw, x_base, k_vec, kv, num_tokens,
                    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            }
        }

        acc0 = warp_reduce_sum_f32(acc0);
        acc1 = warp_reduce_sum_f32(acc1);
        if constexpr (kMaxM >= 4) {
            acc2 = warp_reduce_sum_f32(acc2);
            acc3 = warp_reduce_sum_f32(acc3);
        }
        if constexpr (kMaxM >= 8) {
            acc4 = warp_reduce_sum_f32(acc4);
            acc5 = warp_reduce_sum_f32(acc5);
            acc6 = warp_reduce_sum_f32(acc6);
            acc7 = warp_reduce_sum_f32(acc7);
        }

        if (lane == 0) {
            s_red[warp_id][0] = acc0;
            s_red[warp_id][1] = acc1;
            if constexpr (kMaxM >= 4) {
                s_red[warp_id][2] = acc2;
                s_red[warp_id][3] = acc3;
            }
            if constexpr (kMaxM >= 8) {
                s_red[warp_id][4] = acc4;
                s_red[warp_id][5] = acc5;
                s_red[warp_id][6] = acc6;
                s_red[warp_id][7] = acc7;
            }
        }
        __syncthreads();

        if (warp_id == 0 && lane < num_tokens) {
            const float sum = (s_red[0][lane] + s_red[1][lane]) +
                              (s_red[2][lane] + s_red[3][lane]);
            logits_f32[static_cast<int64_t>(lane) * num_experts + e] = sum;
        }
    }

    // Trigger the chained Top-K kernel strictly after all logits_f32 stores
    // are issued by warp 0 so Step-2 cannot observe stale workspace memory.
    if (pdl_trigger) {
        __syncthreads();
        asm volatile("" ::: "memory");
        pdl_trigger_launch();
    }
}

// ============================================================================
// Kernel 1b: SM120 BF16 Tensor Core Split-K router projection (M <= 128,
// E <= 128, H % 64 == 0, 32-byte aligned X and W).
// Each thread block computes a 16x8 output tile for one K-split using strict
// IEEE FP32 accumulation (mma.sync.aligned.m16n8k16, zero TF32). With
// kSplitK=4 and kWarpsK=12 (384 threads/block), 100% of immutable router
// weights for H <= 3072 (including H = 2880) are prefetched in a single
// 256-bit load per thread before waiting on the upstream kernel. Partial
// FP32 logits are written in [M, kSplitK, E] layout via 128-bit stores and
// reduced in ascending split order by the chained Top-K kernel via PDL.
// ============================================================================
template <int kMTile, int kWarpsK, int kSplitK, bool kRetainL2>
__global__ __launch_bounds__(kWarpsK * 32, 2) void moe_router_tc_splitk_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    float* __restrict__ out_f32,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t num_experts,
    bool pdl_wait,
    bool pdl_trigger) {
    static_assert(kMTile == 16, "moe_router_tc_splitk_f32_kernel requires kMTile == 16");
    alignas(16) __shared__ float s_red[kWarpsK][kMTile][8];

    const int32_t bid = static_cast<int32_t>(blockIdx.x);
    const int32_t n_tiles = (num_experts + 7) >> 3;
    const int32_t sk = (kSplitK > 1) ? (bid / n_tiles) : 0;
    const int32_t n_tile = (kSplitK > 1) ? (bid - sk * n_tiles) : bid;
    const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMTile;
    const int32_t m_rem = min(kMTile, num_tokens - m_base);

    if (m_rem <= 0 || n_tile * 8 >= num_experts) {
        if (pdl_wait) {
            pdl_wait_primary();
        }
        if (pdl_trigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int kw = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int32_t k_vec = hidden_size >> 3;
    const int32_t total_steps = hidden_size >> 6;
    const int32_t steps_per_sk = (total_steps + kSplitK - 1) / kSplitK;
    const int32_t step_beg = sk * steps_per_sk;
    const int32_t step_end = min(total_steps, step_beg + steps_per_sk);

    const uint4* __restrict__ xb =
        reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(m_base) * k_vec;
    const uint4* __restrict__ wb = reinterpret_cast<const uint4*>(weight);
    const int32_t e_idx = min(n_tile * 8 + g, num_experts - 1);
    const uint4* __restrict__ w_row = wb + static_cast<int64_t>(e_idx) * k_vec;

    // Prefetch the first immutable weight chunk before waiting on the upstream producer.
    int32_t step = step_beg + kw;
    uint4 wa_p{};
    uint4 wb_p{};
    const bool has_first = (step < step_end);
    if (has_first) {
        const int32_t kv0 = step * 8 + t * 2;
        if constexpr (kRetainL2) {
            router_ld_ef_enl2_v8(w_row + kv0, wa_p, wb_p);
        } else {
            router_ld_na_ef_v8(w_row + kv0, wa_p, wb_p);
        }
    }

    if (pdl_wait) {
        pdl_wait_primary();
        asm volatile("" ::: "memory");
    }

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;

    if (has_first) {
        const bool vm0 = (g < m_rem);
        const bool vm1 = (g + 8 < m_rem);
        const uint4* __restrict__ x0_row = vm0 ? (xb + static_cast<int64_t>(g) * k_vec) : xb;
        const uint4* __restrict__ x1_row = vm1 ? (xb + static_cast<int64_t>(g + 8) * k_vec) : xb;

        int32_t kv = step * 8 + t * 2;
        uint4 x0a{};
        uint4 x0b{};
        uint4 x1a{};
        uint4 x1b{};
        if (vm0) router_ld_el_v8(x0_row + kv, x0a, x0b);
        if (vm1) router_ld_el_v8(x1_row + kv, x1a, x1b);
        router_mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa_p, wb_p);

        step += kWarpsK;
        if (step < step_end) {
            #pragma unroll 1
            for (; step < step_end; step += kWarpsK) {
                kv = step * 8 + t * 2;
                uint4 wa{};
                uint4 wb_v{};
                if constexpr (kRetainL2) {
                    router_ld_ef_enl2_v8(w_row + kv, wa, wb_v);
                } else {
                    router_ld_na_ef_v8(w_row + kv, wa, wb_v);
                }
                if (vm0) router_ld_el_v8(x0_row + kv, x0a, x0b);
                if (vm1) router_ld_el_v8(x1_row + kv, x1a, x1b);
                router_mma4_v8_bf16_f32(c0, c1, c2, c3, x0a, x0b, x1a, x1b, wa, wb_v);
            }
        }
    }

    s_red[kw][g][2 * t] = c0;
    s_red[kw][g][2 * t + 1] = c1;
    s_red[kw][g + 8][2 * t] = c2;
    s_red[kw][g + 8][2 * t + 1] = c3;
    __syncthreads();

    // Bank-conflict-free 128-bit shared-memory reduction and 128-bit global stores
    // into [M, kSplitK, E] workspace (warp 0 covers up to 16 rows x 2 quads = 32 threads).
    const int n_quads = static_cast<int>(m_rem) * 2;
    if (static_cast<int>(threadIdx.x) < n_quads) {
        const int rm = static_cast<int>(threadIdx.x) >> 1;
        const int rn = (static_cast<int>(threadIdx.x) & 1) << 2;
        const int32_t gn = n_tile * 8 + rn;
        if (gn < num_experts) {
            float4 sum = *reinterpret_cast<const float4*>(&s_red[0][rm][rn]);
            #pragma unroll
            for (int w = 1; w < kWarpsK; ++w) {
                const float4 v = *reinterpret_cast<const float4*>(&s_red[w][rm][rn]);
                sum.x += v.x;
                sum.y += v.y;
                sum.z += v.z;
                sum.w += v.w;
            }
            float* dst = out_f32 +
                (static_cast<int64_t>(m_base + rm) * kSplitK + sk) * num_experts + gn;
            if (gn + 3 < num_experts && ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u)) {
                *reinterpret_cast<float4*>(dst) = sum;
            } else {
                dst[0] = sum.x;
                if (gn + 1 < num_experts) dst[1] = sum.y;
                if (gn + 2 < num_experts) dst[2] = sum.z;
                if (gn + 3 < num_experts) dst[3] = sum.w;
            }
        }
    }

    // Trigger the chained Top-K kernel strictly after all partial stores complete
    // so the dependent kernel cannot read stale workspace entries.
    if (pdl_trigger) {
        __syncthreads();
        asm volatile("" ::: "memory");
        pdl_trigger_launch();
    }
}

// ============================================================================
// Kernel 2: Zero-shared-memory 1-warp-per-token Top-K gating for E <= 128, top_k <= 32
// 4 warps/block (4 tokens/block), 4 explicit scalar slots per lane, 4-bit active mask.
// Supports kSplitK == 1 (direct logits_f32[M, E]) and kSplitK > 1 (partial_f32[M, kSplitK, E]).
// ============================================================================
template <MoeRoutingKind kKind, int kSplitK = 1>
__global__ __launch_bounds__(128, 4) void moe_router_topk_warp128_kernel(
    const float* __restrict__ logits_f32,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ e_score_correction_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    bool pdl_wait,
    bool pdl_trigger) {
    (void)e_score_correction_bias;
    (void)norm_topk_prob;

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t tok = static_cast<int32_t>(blockIdx.x) * 4 + warp_id;

    const int32_t e0 = lane;
    const int32_t e1 = lane + 32;
    const int32_t e2 = lane + 64;
    const int32_t e3 = lane + 96;

    // Prefetch immutable bias tensors before waiting on Step 1 GEMM.
    float b0 = 0.0f;
    float b1 = 0.0f;
    float b2 = 0.0f;
    float b3 = 0.0f;
    if (tok < num_tokens && bias != nullptr) {
        if (e0 < num_experts) b0 = __bfloat162float(bias[e0]);
        if (e1 < num_experts) b1 = __bfloat162float(bias[e1]);
        if (e2 < num_experts) b2 = __bfloat162float(bias[e2]);
        if (e3 < num_experts) b3 = __bfloat162float(bias[e3]);
    }

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;
    if constexpr (kKind == MoeRoutingKind::SigmoidBiasTopK) {
        if (tok < num_tokens && e_score_correction_bias != nullptr) {
            if (e0 < num_experts) c0 = e_score_correction_bias[e0];
            if (e1 < num_experts) c1 = e_score_correction_bias[e1];
            if (e2 < num_experts) c2 = e_score_correction_bias[e2];
            if (e3 < num_experts) c3 = e_score_correction_bias[e3];
        }
    }

    if (pdl_wait) {
        pdl_wait_primary();
        asm volatile("" ::: "memory");
    }

    if (tok < num_tokens) {
        const float* __restrict__ row =
            logits_f32 + static_cast<int64_t>(tok) * kSplitK * num_experts;
        const float neg_inf = router_neg_inf();

        uint32_t active_mask = 0u;
        float l0 = neg_inf;
        float l1 = neg_inf;
        float l2 = neg_inf;
        float l3 = neg_inf;
        if (e0 < num_experts) {
            float sum = router_ld_ca_f32(row + e0);
            if constexpr (kSplitK > 1) {
                #pragma unroll
                for (int sk = 1; sk < kSplitK; ++sk) {
                    sum += router_ld_ca_f32(row + static_cast<int64_t>(sk) * num_experts + e0);
                }
            }
            l0 = sum + b0;
            active_mask |= 1u;
        }
        if (e1 < num_experts) {
            float sum = router_ld_ca_f32(row + e1);
            if constexpr (kSplitK > 1) {
                #pragma unroll
                for (int sk = 1; sk < kSplitK; ++sk) {
                    sum += router_ld_ca_f32(row + static_cast<int64_t>(sk) * num_experts + e1);
                }
            }
            l1 = sum + b1;
            active_mask |= 2u;
        }
        if (e2 < num_experts) {
            float sum = router_ld_ca_f32(row + e2);
            if constexpr (kSplitK > 1) {
                #pragma unroll
                for (int sk = 1; sk < kSplitK; ++sk) {
                    sum += router_ld_ca_f32(row + static_cast<int64_t>(sk) * num_experts + e2);
                }
            }
            l2 = sum + b2;
            active_mask |= 4u;
        }
        if (e3 < num_experts) {
            float sum = router_ld_ca_f32(row + e3);
            if constexpr (kSplitK > 1) {
                #pragma unroll
                for (int sk = 1; sk < kSplitK; ++sk) {
                    sum += router_ld_ca_f32(row + static_cast<int64_t>(sk) * num_experts + e3);
                }
            }
            l3 = sum + b3;
            active_mask |= 8u;
        }

        float sc0 = 0.0f;
        float sc1 = 0.0f;
        float sc2 = 0.0f;
        float sc3 = 0.0f;
        float sel0 = neg_inf;
        float sel1 = neg_inf;
        float sel2 = neg_inf;
        float sel3 = neg_inf;

        if constexpr (kKind == MoeRoutingKind::TopKThenSoftmax) {
            sc0 = l0;
            sc1 = l1;
            sc2 = l2;
            sc3 = l3;
            sel0 = (active_mask & 1u) ? router_sanitize_sel(l0) : neg_inf;
            sel1 = (active_mask & 2u) ? router_sanitize_sel(l1) : neg_inf;
            sel2 = (active_mask & 4u) ? router_sanitize_sel(l2) : neg_inf;
            sel3 = (active_mask & 8u) ? router_sanitize_sel(l3) : neg_inf;
        } else if constexpr (kKind == MoeRoutingKind::SoftmaxThenTopK) {
            const float local_max = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            const float max_logit = warp_reduce_max_f32(local_max);
            const float ev0 = (active_mask & 1u) ? expf(l0 - max_logit) : 0.0f;
            const float ev1 = (active_mask & 2u) ? expf(l1 - max_logit) : 0.0f;
            const float ev2 = (active_mask & 4u) ? expf(l2 - max_logit) : 0.0f;
            const float ev3 = (active_mask & 8u) ? expf(l3 - max_logit) : 0.0f;
            const float sum_e = warp_reduce_sum_f32((ev0 + ev1) + (ev2 + ev3));
            const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            sc0 = ev0 * inv;
            sc1 = ev1 * inv;
            sc2 = ev2 * inv;
            sc3 = ev3 * inv;
            sel0 = (active_mask & 1u) ? router_sanitize_sel(sc0) : neg_inf;
            sel1 = (active_mask & 2u) ? router_sanitize_sel(sc1) : neg_inf;
            sel2 = (active_mask & 4u) ? router_sanitize_sel(sc2) : neg_inf;
            sel3 = (active_mask & 8u) ? router_sanitize_sel(sc3) : neg_inf;
        } else {
            sc0 = (active_mask & 1u) ? router_sigmoid_f32(l0) : 0.0f;
            sc1 = (active_mask & 2u) ? router_sigmoid_f32(l1) : 0.0f;
            sc2 = (active_mask & 4u) ? router_sigmoid_f32(l2) : 0.0f;
            sc3 = (active_mask & 8u) ? router_sigmoid_f32(l3) : 0.0f;
            sel0 = (active_mask & 1u) ? router_sanitize_sel(sc0 + c0) : neg_inf;
            sel1 = (active_mask & 2u) ? router_sanitize_sel(sc1 + c1) : neg_inf;
            sel2 = (active_mask & 4u) ? router_sanitize_sel(sc2 + c2) : neg_inf;
            sel3 = (active_mask & 8u) ? router_sanitize_sel(sc3 + c3) : neg_inf;
        }

        int32_t out_id = -1;
        float out_sc = 0.0f;

        for (int32_t k = 0; k < top_k; ++k) {
            float best_v = neg_inf;
            int32_t best_i = -1;
            float best_sc = 0.0f;
            if (active_mask & 1u) {
                best_v = sel0;
                best_i = e0;
                best_sc = sc0;
            }
            if ((active_mask & 2u) && router_better_candidate(sel1, e1, best_v, best_i)) {
                best_v = sel1;
                best_i = e1;
                best_sc = sc1;
            }
            if ((active_mask & 4u) && router_better_candidate(sel2, e2, best_v, best_i)) {
                best_v = sel2;
                best_i = e2;
                best_sc = sc2;
            }
            if ((active_mask & 8u) && router_better_candidate(sel3, e3, best_v, best_i)) {
                best_v = sel3;
                best_i = e3;
                best_sc = sc3;
            }

            router_warp_reduce_argmax_with_score(best_v, best_i, best_sc);

            if (e0 == best_i) active_mask &= ~1u;
            if (e1 == best_i) active_mask &= ~2u;
            if (e2 == best_i) active_mask &= ~4u;
            if (e3 == best_i) active_mask &= ~8u;

            if (lane == k) {
                out_id = best_i;
                out_sc = best_sc;
            }
        }

        const int64_t out_off = static_cast<int64_t>(tok) * top_k;
        router_finalize_warp32<kKind>(
            topk_ids + out_off,
            topk_weights + out_off,
            out_id,
            out_sc,
            top_k,
            norm_topk_prob,
            routed_scaling_factor,
            lane);
        __syncwarp();
        asm volatile("" ::: "memory");
    }

    if (pdl_trigger) {
        pdl_trigger_launch();
    }
}

// ============================================================================
// Kernel 3: Block-parallel Top-K gating for E <= 1024 and arbitrary top_k <= E
// 256 threads (8 warps) per token; each thread owns up to 4 explicit scalar slots.
// ============================================================================
template <MoeRoutingKind kKind>
__global__ __launch_bounds__(256, 3) void moe_router_topk_block1024_kernel(
    const float* __restrict__ logits_f32,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ e_score_correction_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    bool pdl_wait,
    bool pdl_trigger) {
    (void)e_score_correction_bias;
    (void)norm_topk_prob;

    __shared__ float s_scores[1024];
    __shared__ float s_w_val[2][8];
    __shared__ int32_t s_w_id[2][8];
    __shared__ float s_red[8];

    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int32_t e0 = tid;
    const int32_t e1 = tid + 256;
    const int32_t e2 = tid + 512;
    const int32_t e3 = tid + 768;

    float b0 = 0.0f;
    float b1 = 0.0f;
    float b2 = 0.0f;
    float b3 = 0.0f;
    if (tok < num_tokens && bias != nullptr) {
        if (e0 < num_experts) b0 = __bfloat162float(bias[e0]);
        if (e1 < num_experts) b1 = __bfloat162float(bias[e1]);
        if (e2 < num_experts) b2 = __bfloat162float(bias[e2]);
        if (e3 < num_experts) b3 = __bfloat162float(bias[e3]);
    }

    float c0 = 0.0f;
    float c1 = 0.0f;
    float c2 = 0.0f;
    float c3 = 0.0f;
    if constexpr (kKind == MoeRoutingKind::SigmoidBiasTopK) {
        if (tok < num_tokens && e_score_correction_bias != nullptr) {
            if (e0 < num_experts) c0 = e_score_correction_bias[e0];
            if (e1 < num_experts) c1 = e_score_correction_bias[e1];
            if (e2 < num_experts) c2 = e_score_correction_bias[e2];
            if (e3 < num_experts) c3 = e_score_correction_bias[e3];
        }
    }

    if (pdl_wait) {
        pdl_wait_primary();
        asm volatile("" ::: "memory");
    }

    if (tok >= num_tokens) {
        if (pdl_trigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const float* __restrict__ row =
        logits_f32 + static_cast<int64_t>(tok) * num_experts;
    const float neg_inf = router_neg_inf();

    uint32_t active_mask = 0u;
    float l0 = neg_inf;
    float l1 = neg_inf;
    float l2 = neg_inf;
    float l3 = neg_inf;
    if (e0 < num_experts) {
        l0 = router_ld_ca_f32(row + e0) + b0;
        active_mask |= 1u;
    }
    if (e1 < num_experts) {
        l1 = router_ld_ca_f32(row + e1) + b1;
        active_mask |= 2u;
    }
    if (e2 < num_experts) {
        l2 = router_ld_ca_f32(row + e2) + b2;
        active_mask |= 4u;
    }
    if (e3 < num_experts) {
        l3 = router_ld_ca_f32(row + e3) + b3;
        active_mask |= 8u;
    }

    float sc0 = 0.0f;
    float sc1 = 0.0f;
    float sc2 = 0.0f;
    float sc3 = 0.0f;
    float sel0 = neg_inf;
    float sel1 = neg_inf;
    float sel2 = neg_inf;
    float sel3 = neg_inf;

    if constexpr (kKind == MoeRoutingKind::TopKThenSoftmax) {
        sc0 = l0;
        sc1 = l1;
        sc2 = l2;
        sc3 = l3;
        sel0 = (active_mask & 1u) ? router_sanitize_sel(l0) : neg_inf;
        sel1 = (active_mask & 2u) ? router_sanitize_sel(l1) : neg_inf;
        sel2 = (active_mask & 4u) ? router_sanitize_sel(l2) : neg_inf;
        sel3 = (active_mask & 8u) ? router_sanitize_sel(l3) : neg_inf;
    } else if constexpr (kKind == MoeRoutingKind::SoftmaxThenTopK) {
        const float local_max = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float max_logit = router_block_reduce_max_256(local_max, s_red, warp_id, lane);
        const float ev0 = (active_mask & 1u) ? expf(l0 - max_logit) : 0.0f;
        const float ev1 = (active_mask & 2u) ? expf(l1 - max_logit) : 0.0f;
        const float ev2 = (active_mask & 4u) ? expf(l2 - max_logit) : 0.0f;
        const float ev3 = (active_mask & 8u) ? expf(l3 - max_logit) : 0.0f;
        const float sum_e =
            router_block_reduce_sum_256((ev0 + ev1) + (ev2 + ev3), s_red, warp_id, lane);
        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        sc0 = ev0 * inv;
        sc1 = ev1 * inv;
        sc2 = ev2 * inv;
        sc3 = ev3 * inv;
        sel0 = (active_mask & 1u) ? router_sanitize_sel(sc0) : neg_inf;
        sel1 = (active_mask & 2u) ? router_sanitize_sel(sc1) : neg_inf;
        sel2 = (active_mask & 4u) ? router_sanitize_sel(sc2) : neg_inf;
        sel3 = (active_mask & 8u) ? router_sanitize_sel(sc3) : neg_inf;
    } else {
        sc0 = (active_mask & 1u) ? router_sigmoid_f32(l0) : 0.0f;
        sc1 = (active_mask & 2u) ? router_sigmoid_f32(l1) : 0.0f;
        sc2 = (active_mask & 4u) ? router_sigmoid_f32(l2) : 0.0f;
        sc3 = (active_mask & 8u) ? router_sigmoid_f32(l3) : 0.0f;
        sel0 = (active_mask & 1u) ? router_sanitize_sel(sc0 + c0) : neg_inf;
        sel1 = (active_mask & 2u) ? router_sanitize_sel(sc1 + c1) : neg_inf;
        sel2 = (active_mask & 4u) ? router_sanitize_sel(sc2 + c2) : neg_inf;
        sel3 = (active_mask & 8u) ? router_sanitize_sel(sc3 + c3) : neg_inf;
    }

    if (active_mask & 1u) s_scores[e0] = sc0;
    if (active_mask & 2u) s_scores[e1] = sc1;
    if (active_mask & 4u) s_scores[e2] = sc2;
    if (active_mask & 8u) s_scores[e3] = sc3;
    __syncthreads();

    const int64_t out_off = static_cast<int64_t>(tok) * top_k;
    int32_t* __restrict__ out_ids = topk_ids + out_off;
    float* __restrict__ out_w = topk_weights + out_off;

    int32_t my_out_id = -1;
    float my_out_score = 0.0f;

    for (int32_t k = 0; k < top_k; ++k) {
        float best_v = neg_inf;
        int32_t best_i = -1;
        if (active_mask & 1u) {
            best_v = sel0;
            best_i = e0;
        }
        if ((active_mask & 2u) && router_better_candidate(sel1, e1, best_v, best_i)) {
            best_v = sel1;
            best_i = e1;
        }
        if ((active_mask & 4u) && router_better_candidate(sel2, e2, best_v, best_i)) {
            best_v = sel2;
            best_i = e2;
        }
        if ((active_mask & 8u) && router_better_candidate(sel3, e3, best_v, best_i)) {
            best_v = sel3;
            best_i = e3;
        }

        router_warp_reduce_argmax(best_v, best_i);

        const int buf = k & 1;
        if (lane == 0) {
            s_w_val[buf][warp_id] = best_v;
            s_w_id[buf][warp_id] = best_i;
        }
        __syncthreads();

        float b_val = (lane < 8) ? s_w_val[buf][lane] : neg_inf;
        int32_t b_idx = (lane < 8) ? s_w_id[buf][lane] : -1;
        router_reduce_8_warps_argmax(b_val, b_idx);

        if (e0 == b_idx) active_mask &= ~1u;
        if (e1 == b_idx) active_mask &= ~2u;
        if (e2 == b_idx) active_mask &= ~4u;
        if (e3 == b_idx) active_mask &= ~8u;

        if (top_k <= 32) {
            if (tid == k) {
                my_out_id = b_idx;
                my_out_score = (b_idx >= 0) ? s_scores[b_idx] : 0.0f;
            }
        } else {
            if (tid == 0) {
                out_ids[k] = b_idx;
                out_w[k] = (b_idx >= 0) ? s_scores[b_idx] : 0.0f;
            }
        }
    }

    if (top_k <= 32) {
        if (warp_id == 0) {
            router_finalize_warp32<kKind>(
                out_ids,
                out_w,
                my_out_id,
                my_out_score,
                top_k,
                norm_topk_prob,
                routed_scaling_factor,
                lane);
        }
    } else {
        __syncthreads();
        router_finalize_global_weights_256<kKind>(
            out_w, top_k, norm_topk_prob, routed_scaling_factor, s_red, tid, warp_id, lane);
    }

    if (pdl_trigger) {
        pdl_trigger_launch();
    }
}

// ============================================================================
// Kernel 4: Generic multi-pass Top-K gating for arbitrary E > 1024 and top_k <= E
// Uses the strict total order over (sel_score, expert_index) to filter out
// previously selected experts without unbounded shared memory or local arrays.
// ============================================================================
template <MoeRoutingKind kKind>
__global__ __launch_bounds__(256, 3) void moe_router_topk_generic_kernel(
    const float* __restrict__ logits_f32,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ e_score_correction_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    bool pdl_wait,
    bool pdl_trigger) {
    (void)e_score_correction_bias;
    (void)norm_topk_prob;

    __shared__ float s_w_val[2][8];
    __shared__ int32_t s_w_id[2][8];
    __shared__ float s_w_sc[2][8];
    __shared__ float s_red[8];

    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (pdl_wait) {
        pdl_wait_primary();
        asm volatile("" ::: "memory");
    }

    if (tok >= num_tokens) {
        if (pdl_trigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const float* __restrict__ row =
        logits_f32 + static_cast<int64_t>(tok) * num_experts;
    const float neg_inf = router_neg_inf();

    float max_logit = neg_inf;
    float inv_sum_e = 0.0f;
    if constexpr (kKind == MoeRoutingKind::SoftmaxThenTopK) {
        float local_max = neg_inf;
        for (int32_t e = tid; e < num_experts; e += 256) {
            float l = router_ld_ca_f32(row + e);
            if (bias != nullptr) {
                l += __bfloat162float(bias[e]);
            }
            local_max = fmaxf(local_max, l);
        }
        max_logit = router_block_reduce_max_256(local_max, s_red, warp_id, lane);

        float local_sum = 0.0f;
        for (int32_t e = tid; e < num_experts; e += 256) {
            float l = router_ld_ca_f32(row + e);
            if (bias != nullptr) {
                l += __bfloat162float(bias[e]);
            }
            local_sum += expf(l - max_logit);
        }
        const float sum_e = router_block_reduce_sum_256(local_sum, s_red, warp_id, lane);
        inv_sum_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    }

    const int64_t out_off = static_cast<int64_t>(tok) * top_k;
    int32_t* __restrict__ out_ids = topk_ids + out_off;
    float* __restrict__ out_w = topk_weights + out_off;

    bool has_prev = false;
    float prev_val = 0.0f;
    int32_t prev_idx = -1;

    for (int32_t k = 0; k < top_k; ++k) {
        float best_v = neg_inf;
        int32_t best_i = -1;
        float best_sc = 0.0f;

        for (int32_t e = tid; e < num_experts; e += 256) {
            float l = router_ld_ca_f32(row + e);
            if (bias != nullptr) {
                l += __bfloat162float(bias[e]);
            }
            float sc = 0.0f;
            float sel = neg_inf;
            if constexpr (kKind == MoeRoutingKind::TopKThenSoftmax) {
                sc = l;
                sel = router_sanitize_sel(l);
            } else if constexpr (kKind == MoeRoutingKind::SoftmaxThenTopK) {
                sc = expf(l - max_logit) * inv_sum_e;
                sel = router_sanitize_sel(sc);
            } else {
                sc = router_sigmoid_f32(l);
                const float corr =
                    (e_score_correction_bias != nullptr) ? e_score_correction_bias[e] : 0.0f;
                sel = router_sanitize_sel(sc + corr);
            }

            if (!has_prev || router_better_candidate(prev_val, prev_idx, sel, e)) {
                if (router_better_candidate(sel, e, best_v, best_i)) {
                    best_v = sel;
                    best_i = e;
                    best_sc = sc;
                }
            }
        }

        router_warp_reduce_argmax_with_score(best_v, best_i, best_sc);

        const int buf = k & 1;
        if (lane == 0) {
            s_w_val[buf][warp_id] = best_v;
            s_w_id[buf][warp_id] = best_i;
            s_w_sc[buf][warp_id] = best_sc;
        }
        __syncthreads();

        float b_val = (lane < 8) ? s_w_val[buf][lane] : neg_inf;
        int32_t b_idx = (lane < 8) ? s_w_id[buf][lane] : -1;
        float b_sc = (lane < 8) ? s_w_sc[buf][lane] : 0.0f;
        router_reduce_8_warps_argmax_with_score(b_val, b_idx, b_sc);

        has_prev = true;
        prev_val = b_val;
        prev_idx = b_idx;

        if (tid == 0) {
            out_ids[k] = b_idx;
            out_w[k] = b_sc;
        }
    }

    __syncthreads();
    router_finalize_global_weights_256<kKind>(
        out_w, top_k, norm_topk_prob, routed_scaling_factor, s_red, tid, warp_id, lane);

    if (pdl_trigger) {
        pdl_trigger_launch();
    }
}

template <typename KernelFn, typename... Args>
inline void launch_router_kernel(
    KernelFn fn,
    dim3 grid,
    dim3 block,
    bool pdl_wait,
    cudaStream_t stream,
    Args... args) {
    if (pdl_wait) {
        launch_pdl_kernel_ex(fn, grid, block, stream, args...);
    } else {
        fn<<<grid, block, 0, stream>>>(args...);
        Q4_CHECK_CUDA_LAUNCH();
    }
}

template <MoeRoutingKind kKind>
void dispatch_moe_router_kind(
    cublasHandle_t blas,
    const MoeRouterParams& params,
    const MoeRouterWorkspaceLayout& ws_layout,
    cudaStream_t stream) {
    auto* ws_bytes = static_cast<uint8_t*>(params.workspace);
    auto* logits_f32 = reinterpret_cast<float*>(ws_bytes + ws_layout.logits_bf16_offset);
    auto* gemm_ws_f32 = reinterpret_cast<float*>(ws_bytes + ws_layout.gemm_ws_offset);

    constexpr int kTcMTile = 16;
    constexpr int kTcWarpsK = 12;
    constexpr int kTcSplitK = 4;

    const size_t splitk_partial_bytes =
        static_cast<size_t>(params.num_tokens) *
        static_cast<size_t>(kTcSplitK) *
        static_cast<size_t>(params.num_experts) * sizeof(float);

    // For decode and small-to-medium batches (M <= 128, E <= 128, top_k <= 32,
    // H % 64 == 0, 32-byte aligned X and W), use the dedicated SM120 BF16
    // Tensor Core Split-K kernel chained to the Top-K warp kernel via PDL.
    // This eliminates cuBLAS launch overhead, prefetches immutable router
    // weights before waiting on the upstream kernel, and scales cleanly across
    // M = 1..128 while staying well within the reserved workspace scratch.
    const bool use_tc_splitk =
        (params.num_tokens <= 128) &&
        (params.num_experts <= 128) &&
        (params.top_k <= 32) &&
        ((params.hidden_size & 63) == 0) &&
        router_ptr_aligned32(params.x) &&
        router_ptr_aligned32(params.weight) &&
        (splitk_partial_bytes <= ws_layout.gemm_ws_bytes);

    // Fallback for small batches that do not satisfy the Tensor Core alignment
    // or hidden-dimension multiple-of-64 requirements (M <= 8, E <= 256,
    // 16-byte aligned, H % 8 == 0).
    const bool use_smallm_gemv =
        !use_tc_splitk &&
        (params.num_tokens <= 8) &&
        (params.num_experts <= 256) &&
        ((params.hidden_size & 7) == 0) &&
        router_ptr_aligned16(params.x) &&
        router_ptr_aligned16(params.weight);

    if (use_tc_splitk) {
        const unsigned int n_tiles = static_cast<unsigned int>((params.num_experts + 7) / 8);
        const unsigned int m_tiles =
            static_cast<unsigned int>((params.num_tokens + kTcMTile - 1) / kTcMTile);
        const dim3 grid(n_tiles * static_cast<unsigned int>(kTcSplitK), m_tiles);
        const dim3 block(static_cast<unsigned int>(kTcWarpsK * 32));
        constexpr bool step1_pdl_trigger = true;
        if (m_tiles == 1u) {
            launch_router_kernel(
                moe_router_tc_splitk_f32_kernel<kTcMTile, kTcWarpsK, kTcSplitK, false>,
                grid,
                block,
                params.pdl_wait,
                stream,
                params.x,
                params.weight,
                gemm_ws_f32,
                params.num_tokens,
                params.hidden_size,
                params.num_experts,
                params.pdl_wait,
                step1_pdl_trigger);
        } else {
            launch_router_kernel(
                moe_router_tc_splitk_f32_kernel<kTcMTile, kTcWarpsK, kTcSplitK, true>,
                grid,
                block,
                params.pdl_wait,
                stream,
                params.x,
                params.weight,
                gemm_ws_f32,
                params.num_tokens,
                params.hidden_size,
                params.num_experts,
                params.pdl_wait,
                step1_pdl_trigger);
        }
    } else if (use_smallm_gemv) {
        const dim3 grid(static_cast<unsigned int>(params.num_experts));
        const dim3 block(128u);
        constexpr bool step1_pdl_trigger = true;
        if (params.num_tokens == 1) {
            launch_router_kernel(
                moe_router_smallm_gemv_f32_kernel<1>,
                grid,
                block,
                params.pdl_wait,
                stream,
                params.x,
                params.weight,
                logits_f32,
                params.num_tokens,
                params.hidden_size,
                params.num_experts,
                params.pdl_wait,
                step1_pdl_trigger);
        } else if (params.num_tokens == 2) {
            launch_router_kernel(
                moe_router_smallm_gemv_f32_kernel<2>,
                grid,
                block,
                params.pdl_wait,
                stream,
                params.x,
                params.weight,
                logits_f32,
                params.num_tokens,
                params.hidden_size,
                params.num_experts,
                params.pdl_wait,
                step1_pdl_trigger);
        } else if (params.num_tokens <= 4) {
            launch_router_kernel(
                moe_router_smallm_gemv_f32_kernel<4>,
                grid,
                block,
                params.pdl_wait,
                stream,
                params.x,
                params.weight,
                logits_f32,
                params.num_tokens,
                params.hidden_size,
                params.num_experts,
                params.pdl_wait,
                step1_pdl_trigger);
        } else {
            launch_router_kernel(
                moe_router_smallm_gemv_f32_kernel<8>,
                grid,
                block,
                params.pdl_wait,
                stream,
                params.x,
                params.weight,
                logits_f32,
                params.num_tokens,
                params.hidden_size,
                params.num_experts,
                params.pdl_wait,
                step1_pdl_trigger);
        }
    } else {
        // Two-step path: strict-FP32 router GEMM via cuBLAS into workspace + Top-K gating kernel.
        // Writing FP32 logits directly avoids BF16 rounding (0.125 ULP at magnitude 15..30)
        // flipping near-tied expert ranks during Top-K selection.
        if (blas == nullptr) {
            throw std::invalid_argument(
                "launch_moe_router_topk: cuBLAS handle required for large or unaligned shape");
        }

        Q4_CHECK(cublasSetStream(blas, stream));
        Q4_CHECK(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        constexpr float alpha = 1.0f;
        constexpr float beta = 0.0f;
        // Row-major X[M, H] @ W[E, H]^T -> logits_f32[M, E] via column-major transpose identity.
        Q4_CHECK(cublasGemmEx(
            blas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            params.num_experts, params.num_tokens, params.hidden_size,
            &alpha,
            params.weight, CUDA_R_16BF, params.hidden_size,
            params.x, CUDA_R_16BF, params.hidden_size,
            &beta,
            logits_f32, CUDA_R_32F, params.num_experts,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT));
    }

    // Custom projection kernels trigger PDL so Step 2 overlaps launch and bias
    // prefetch. cublasGemmEx emits no PDL trigger, so larger batches rely on
    // stream order.
    const bool step2_pdl_wait = use_tc_splitk || use_smallm_gemv;
    if (use_tc_splitk) {
        const dim3 grid(static_cast<unsigned int>((params.num_tokens + 3) / 4));
        const dim3 block(128u);
        launch_router_kernel(
            moe_router_topk_warp128_kernel<kKind, kTcSplitK>,
            grid,
            block,
            step2_pdl_wait,
            stream,
            gemm_ws_f32,
            params.bias,
            params.e_score_correction_bias,
            params.topk_ids,
            params.topk_weights,
            params.num_tokens,
            params.num_experts,
            params.top_k,
            params.norm_topk_prob,
            params.routed_scaling_factor,
            step2_pdl_wait,
            params.pdl_trigger);
    } else if (params.num_experts <= 128 && params.top_k <= 32) {
        const dim3 grid(static_cast<unsigned int>((params.num_tokens + 3) / 4));
        const dim3 block(128u);
        launch_router_kernel(
            moe_router_topk_warp128_kernel<kKind, 1>,
            grid,
            block,
            step2_pdl_wait,
            stream,
            logits_f32,
            params.bias,
            params.e_score_correction_bias,
            params.topk_ids,
            params.topk_weights,
            params.num_tokens,
            params.num_experts,
            params.top_k,
            params.norm_topk_prob,
            params.routed_scaling_factor,
            step2_pdl_wait,
            params.pdl_trigger);
    } else if (params.num_experts <= 1024) {
        const dim3 grid(static_cast<unsigned int>(params.num_tokens));
        const dim3 block(256u);
        launch_router_kernel(
            moe_router_topk_block1024_kernel<kKind>,
            grid,
            block,
            step2_pdl_wait,
            stream,
            logits_f32,
            params.bias,
            params.e_score_correction_bias,
            params.topk_ids,
            params.topk_weights,
            params.num_tokens,
            params.num_experts,
            params.top_k,
            params.norm_topk_prob,
            params.routed_scaling_factor,
            step2_pdl_wait,
            params.pdl_trigger);
    } else {
        const dim3 grid(static_cast<unsigned int>(params.num_tokens));
        const dim3 block(256u);
        launch_router_kernel(
            moe_router_topk_generic_kernel<kKind>,
            grid,
            block,
            step2_pdl_wait,
            stream,
            logits_f32,
            params.bias,
            params.e_score_correction_bias,
            params.topk_ids,
            params.topk_weights,
            params.num_tokens,
            params.num_experts,
            params.top_k,
            params.norm_topk_prob,
            params.routed_scaling_factor,
            step2_pdl_wait,
            params.pdl_trigger);
    }
}

} // namespace

void launch_moe_router_topk(
    cublasHandle_t blas,
    const MoeRouterParams& params,
    cudaStream_t stream) {
    if (params.num_tokens < 0 || params.top_k < 0) {
        throw std::invalid_argument("launch_moe_router_topk: negative num_tokens or top_k");
    }
    if (params.num_tokens == 0 || params.top_k == 0) {
        return;
    }
    if (params.x == nullptr || params.weight == nullptr ||
        params.topk_ids == nullptr || params.topk_weights == nullptr) {
        throw std::invalid_argument("launch_moe_router_topk: null required pointer");
    }
    if (params.hidden_size <= 0 || params.num_experts <= 0 || params.top_k > params.num_experts) {
        throw std::invalid_argument("launch_moe_router_topk: invalid dimensions");
    }

    const MoeRouterWorkspaceLayout ws_layout =
        compute_moe_router_workspace_layout(params.num_tokens, params.num_experts);
    if (params.workspace == nullptr || params.workspace_bytes < ws_layout.total_bytes) {
        throw std::invalid_argument(
            "launch_moe_router_topk: workspace is null or smaller than moe_router_workspace_bytes");
    }

    switch (params.kind) {
        case MoeRoutingKind::TopKThenSoftmax:
            dispatch_moe_router_kind<MoeRoutingKind::TopKThenSoftmax>(
                blas, params, ws_layout, stream);
            return;
        case MoeRoutingKind::SoftmaxThenTopK:
            dispatch_moe_router_kind<MoeRoutingKind::SoftmaxThenTopK>(
                blas, params, ws_layout, stream);
            return;
        case MoeRoutingKind::SigmoidBiasTopK:
            dispatch_moe_router_kind<MoeRoutingKind::SigmoidBiasTopK>(
                blas, params, ws_layout, stream);
            return;
        default:
            throw std::invalid_argument("launch_moe_router_topk: unknown MoeRoutingKind");
    }
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
