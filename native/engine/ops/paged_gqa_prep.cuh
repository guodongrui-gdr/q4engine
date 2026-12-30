#pragma once

// SM120 Zero-Spill Fused QKV+Gate Preparation & KV Cache Write Kernels
// Included by native/engine/ops/paged_gqa_prep.cu at file scope.
// SASS Red Lines: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/paged_gqa_attn_common.cuh"

#include <cmath>

namespace q4::engine::gqa_prep_detail {

using gqa_detail::BF16;
using gqa_detail::ld_global_ca_u2;
using gqa_detail::pack_nvfp4_head128_warp;
using gqa_detail::paged_bf16_k_ptr;
using gqa_detail::paged_bf16_v_ptr;
using gqa_detail::paged_nvfp4_entry_ptr;
using gqa_detail::pdl_trigger_launch;
using gqa_detail::pdl_wait_primary;
using gqa_detail::swa_k_ptr;
using gqa_detail::swa_v_ptr;
using gqa_detail::warp_sum;

__device__ __forceinline__ void load_bf16x4(const BF16* ptr, float& v0, float& v1, float& v2, float& v3) {
    const uint2 u = ld_global_ca_u2(ptr);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v0 = f0.x;
    v1 = f0.y;
    v2 = f1.x;
    v3 = f1.y;
}

__device__ __forceinline__ void store_bf16x4(BF16* ptr, float v0, float v1, float v2, float v3) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&b0);
    u.y = *reinterpret_cast<const uint32_t*>(&b1);
    *reinterpret_cast<uint2*>(ptr) = u;
}

// Warp-level QK-Norm + optional RoPE on a head_dim=128 vector held as 4 floats per lane
// (lane l owns elements [4*l, 4*l+1, 4*l+2, 4*l+3]). ZERO shared memory, ZERO local spills!
__device__ __forceinline__ void apply_qk_norm_and_rope_128_warp(
    float& v0, float& v1, float& v2, float& v3,
    int lane,
    GqaQkNormKind norm_kind,
    float norm_eps,
    const BF16* norm_weight,
    bool norm_unit_offset,
    float post_norm_scale,
    bool apply_rope,
    int32_t pos,
    float neg_two_log2_theta_over_d,
    GqaRopeLayout rope_layout) {
    if (norm_kind != GqaQkNormKind::None) {
        float sq = v0 * v0 + v1 * v1;
        sq = fmaf(v2, v2, sq);
        sq = fmaf(v3, v3, sq);
        const float sum_sq = warp_sum(sq);
        const float denom = (norm_kind == GqaQkNormKind::RmsNorm)
            ? (sum_sq * (1.0f / 128.0f) + norm_eps)
            : (sum_sq + norm_eps);
        const float inv = rsqrtf(denom) * post_norm_scale;
        if (norm_weight != nullptr) {
            float w0, w1, w2, w3;
            load_bf16x4(norm_weight + lane * 4, w0, w1, w2, w3);
            if (norm_unit_offset) {
                w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f;
            }
            v0 *= inv * w0;
            v1 *= inv * w1;
            v2 *= inv * w2;
            v3 *= inv * w3;
        } else {
            v0 *= inv;
            v1 *= inv;
            v2 *= inv;
            v3 *= inv;
        }
    } else if (post_norm_scale != 1.0f) {
        v0 *= post_norm_scale;
        v1 *= post_norm_scale;
        v2 *= post_norm_scale;
        v3 *= post_norm_scale;
    }

    if (apply_rope) {
        const double pos_d = static_cast<double>(pos);
        if (rope_layout == GqaRopeLayout::HalfSplit) {
            // Lanes 0..15 own dims 0..63; lanes 16..31 own dims 64..127.
            // Partner of lane `l` is `l ^ 16`!
            const int base_pair = (lane & 15) * 4;
            const bool is_upper = (lane >= 16);
            const float p0 = __shfl_xor_sync(0xffffffffu, v0, 16);
            const float p1 = __shfl_xor_sync(0xffffffffu, v1, 16);
            const float p2 = __shfl_xor_sync(0xffffffffu, v2, 16);
            const float p3 = __shfl_xor_sync(0xffffffffu, v3, 16);

            auto rot_one = [&](float self_v, float partner_v, int pair_idx) -> float {
                const float inv_freq = exp2f(static_cast<float>(pair_idx) * neg_two_log2_theta_over_d);
                const float angle = static_cast<float>(pos_d * static_cast<double>(inv_freq));
                float s, c;
                __sincosf(angle, &s, &c);
                // Lower half: x0 * c - x1 * s; Upper half: x1 * c + x0 * s.
                return is_upper ? fmaf(self_v, c, partner_v * s)
                                : fmaf(self_v, c, -partner_v * s);
            };
            v0 = rot_one(v0, p0, base_pair + 0);
            v1 = rot_one(v1, p1, base_pair + 1);
            v2 = rot_one(v2, p2, base_pair + 2);
            v3 = rot_one(v3, p3, base_pair + 3);
        } else {
            // Interleaved: pairs (2*d, 2*d+1) already live in (v0, v1) and (v2, v3)!
            const int pair0 = lane * 2;
            const int pair1 = lane * 2 + 1;
            const float inv_freq0 = exp2f(static_cast<float>(pair0) * neg_two_log2_theta_over_d);
            const float inv_freq1 = exp2f(static_cast<float>(pair1) * neg_two_log2_theta_over_d);
            float s0, c0, s1, c1;
            __sincosf(static_cast<float>(pos_d * static_cast<double>(inv_freq0)), &s0, &c0);
            __sincosf(static_cast<float>(pos_d * static_cast<double>(inv_freq1)), &s1, &c1);
            const float nv0 = fmaf(v0, c0, -v1 * s0);
            const float nv1 = fmaf(v1, c0, v0 * s0);
            const float nv2 = fmaf(v2, c1, -v3 * s1);
            const float nv3 = fmaf(v3, c1, v2 * s1);
            v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
        }
    }
}

// Fast head_dim=128 fused QKV+Gate Prep & KV Write kernel (zero SMEM, zero local spills!).
// 1 warp per head (Q head or paired K+V head). Works with blockDim.x == 32 (low-M) or 128 (high-M).
template <GqaKvMode kKvMode, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(128)
void gqa_qkv_prep_d128_kernel(
    const BF16* __restrict__ qkv_in,
    BF16* __restrict__ q_out,
    const BF16* __restrict__ q_norm_weight,
    const BF16* __restrict__ k_norm_weight,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_ids,
    int32_t num_tokens,
    int32_t qkv_row_stride,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    GqaQkNormKind qk_norm_kind,
    float qk_norm_eps,
    bool qk_norm_unit_offset,
    float q_post_norm_scale,
    float k_post_norm_scale,
    bool apply_rope,
    float neg_two_log2_theta_over_d,
    GqaRopeLayout rope_layout,
    SwaRingKvView swa_kv,
    PagedBf16KvView paged_bf16_kv,
    PagedNvfp4KvView paged_nvfp4_kv) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }

    const int global_warp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                             static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int heads_per_tok = num_q_heads + num_kv_heads;
    const int total_warps = num_tokens * heads_per_tok;
    if (global_warp >= total_warps) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int tok = global_warp / heads_per_tok;
    const int h = global_warp - tok * heads_per_tok;
    const int32_t pos = positions[tok];
    const BF16* row = qkv_in + static_cast<int64_t>(tok) * qkv_row_stride;

    if (h < num_q_heads) {
        // Process Q head `h` -> write BF16 to q_out[tok, h, 0..127]
        const BF16* src_q = row + static_cast<int64_t>(h) * 128;
        float q0, q1, q2, q3;
        load_bf16x4(src_q + lane * 4, q0, q1, q2, q3);
        apply_qk_norm_and_rope_128_warp(
            q0, q1, q2, q3, lane,
            qk_norm_kind, qk_norm_eps, q_norm_weight, qk_norm_unit_offset,
            q_post_norm_scale, apply_rope, pos, neg_two_log2_theta_over_d, rope_layout);
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        BF16* dst_q = q_out + (static_cast<int64_t>(tok) * num_q_heads + h) * 128;
        store_bf16x4(dst_q + lane * 4, q0, q1, q2, q3);
    } else {
        // Process paired K & V head `kvh` -> write to target KV cache
        const int kvh = h - num_q_heads;
        const int32_t slot = slot_ids[tok];
        const BF16* src_k = row + static_cast<int64_t>(num_q_heads + kvh) * 128;
        const BF16* src_v = row + static_cast<int64_t>(num_q_heads + num_kv_heads + kvh) * 128;

        float k0, k1, k2, k3;
        load_bf16x4(src_k + lane * 4, k0, k1, k2, k3);
        apply_qk_norm_and_rope_128_warp(
            k0, k1, k2, k3, lane,
            qk_norm_kind, qk_norm_eps, k_norm_weight, qk_norm_unit_offset,
            k_post_norm_scale, apply_rope, pos, neg_two_log2_theta_over_d, rope_layout);

        float v0, v1, v2, v3;
        load_bf16x4(src_v + lane * 4, v0, v1, v2, v3);

        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }

        if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
            BF16* dst_k = const_cast<BF16*>(swa_k_ptr(swa_kv, slot, pos, kvh));
            BF16* dst_v = const_cast<BF16*>(swa_v_ptr(swa_kv, slot, pos, kvh));
            store_bf16x4(dst_k + lane * 4, k0, k1, k2, k3);
            store_bf16x4(dst_v + lane * 4, v0, v1, v2, v3);
        } else if constexpr (kKvMode == GqaKvMode::GlobalPagedBf16) {
            BF16* dst_k = const_cast<BF16*>(paged_bf16_k_ptr(paged_bf16_kv, slot, pos, kvh));
            BF16* dst_v = const_cast<BF16*>(paged_bf16_v_ptr(paged_bf16_kv, slot, pos, kvh));
            store_bf16x4(dst_k + lane * 4, k0, k1, k2, k3);
            store_bf16x4(dst_v + lane * 4, v0, v1, v2, v3);
        } else {
            uint8_t* entry = const_cast<uint8_t*>(
                paged_nvfp4_entry_ptr(paged_nvfp4_kv, slot, pos, kvh));
            const float k_arr[4] = {k0, k1, k2, k3};
            const float v_arr[4] = {v0, v1, v2, v3};
            pack_nvfp4_head128_warp(
                k_arr, lane, entry + kGqaNvfp4KDataOffset, entry + kGqaNvfp4KScaleOffset);
            pack_nvfp4_head128_warp(
                v_arr, lane, entry + kGqaNvfp4VDataOffset, entry + kGqaNvfp4VScaleOffset);
        }
    }
}

// Fast power-of-two ring wrap with exact modulo fallback for arbitrary window sizes.
__device__ __forceinline__ int32_t fast_ring_mod(int32_t pos, int32_t window_size) {
    return ((window_size & (window_size - 1)) == 0)
        ? (pos & (window_size - 1))
        : (pos % window_size);
}

__device__ __forceinline__ int64_t swa_kv_offset_fast(
    const SwaRingKvView& kv, int32_t slot, int32_t pos, int32_t kvh) {
    const int32_t ring_pos = fast_ring_mod(pos, kv.window_size);
    return static_cast<int64_t>(slot) * kv.slot_stride_elems +
           static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
           static_cast<int64_t>(ring_pos) * kv.token_stride_elems +
           static_cast<int64_t>(kvh) * kv.head_stride_elems;
}

__device__ __forceinline__ int64_t paged_bf16_kv_offset_fast(
    const PagedBf16KvView& kv, int32_t slot, int32_t pos, int32_t kvh) {
    const bool pow2 = (kv.page_tokens & (kv.page_tokens - 1)) == 0;
    const int32_t shift = __ffs(kv.page_tokens) - 1;
    const int32_t logical_page = pow2 ? (pos >> shift) : (pos / kv.page_tokens);
    const int32_t page_off = pow2 ? (pos & (kv.page_tokens - 1))
                                  : (pos - logical_page * kv.page_tokens);
    const int32_t phys_page =
        kv.page_table[static_cast<int64_t>(slot) * kv.max_pages_per_seq + logical_page];
    return static_cast<int64_t>(phys_page) * kv.page_stride_elems +
           static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
           static_cast<int64_t>(page_off) * kv.token_stride_elems +
           static_cast<int64_t>(kvh) * kv.head_stride_elems;
}

// Compute RoPE sin/cos with FP64 range reduction modulo 2*pi so long-context positions
// (128K-1M) keep exact phase while using hardware __sincosf (zero stack/local memory).
__device__ __forceinline__ void compute_rope_sincos_f32(
    int32_t pos,
    int pair_idx,
    const float* rope_inv_freq,
    float neg_two_log2_theta_over_d,
    float rope_concentration,
    float& s,
    float& c) {
    const double inv_freq = (rope_inv_freq != nullptr)
        ? static_cast<double>(__ldg(rope_inv_freq + pair_idx))
        : static_cast<double>(exp2f(static_cast<float>(pair_idx) * neg_two_log2_theta_over_d));
    const double a = static_cast<double>(pos) * inv_freq;
    const double turns = rint(a * 0x1.45f306dc9c883p-3);
    const double reduced = __fma_rn(
        -0x1.1a62633145c07p-52, turns, __fma_rn(-0x1.921fb54442d18p+2, turns, a));
    __sincosf(static_cast<float>(reduced), &s, &c);
    s *= rope_concentration;
    c *= rope_concentration;
}

// Warp-level QK-Norm + optional RoPE (with YaRN inv_freq table and concentration) for head_dim=64.
// Each lane owns its exact RoPE pair (d0, d1) in registers: zero RoPE warp shuffles, zero shared memory.
__device__ __forceinline__ void apply_qk_norm_and_rope_64_warp(
    float& v0, float& v1,
    int lane,
    int d0, int d1,
    GqaQkNormKind norm_kind,
    float norm_eps,
    const BF16* norm_weight,
    bool norm_unit_offset,
    float post_norm_scale,
    bool apply_rope,
    int32_t pos,
    float neg_two_log2_theta_over_d,
    const float* rope_inv_freq,
    float rope_concentration) {
    if (norm_kind != GqaQkNormKind::None) {
        const float sq = fmaf(v1, v1, v0 * v0);
        const float sum_sq = warp_sum(sq);
        const float denom = (norm_kind == GqaQkNormKind::RmsNorm)
            ? (sum_sq * (1.0f / 64.0f) + norm_eps)
            : (sum_sq + norm_eps);
        const float inv = rsqrtf(denom) * post_norm_scale;
        if (norm_weight != nullptr) {
            float w0 = __bfloat162float(norm_weight[d0]);
            float w1 = __bfloat162float(norm_weight[d1]);
            if (norm_unit_offset) {
                w0 += 1.0f;
                w1 += 1.0f;
            }
            v0 *= inv * w0;
            v1 *= inv * w1;
        } else {
            v0 *= inv;
            v1 *= inv;
        }
    } else if (post_norm_scale != 1.0f) {
        v0 *= post_norm_scale;
        v1 *= post_norm_scale;
    }

    if (apply_rope) {
        float s, c;
        compute_rope_sincos_f32(
            pos, lane, rope_inv_freq, neg_two_log2_theta_over_d, rope_concentration, s, c);
        const float nv0 = fmaf(v0, c, -v1 * s);
        const float nv1 = fmaf(v1, c, v0 * s);
        v0 = nv0;
        v1 = nv1;
    }
}

// Fast head_dim=64 fused QKV preparation & KV write kernel (zero RoPE shuffle, zero shared memory).
// 1 warp (32 lanes) per head:
// - HalfSplit: lane l owns (l, l + 32)
// - Interleaved: lane l owns (2*l, 2*l + 1)
// Supports optional QKV bias, QK-Norm, YaRN inv_freq + concentration, and contiguous chunk KV output.
template <GqaKvMode kKvMode, bool kHalfSplit, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(128)
void gqa_qkv_prep_d64_kernel(
    const BF16* __restrict__ qkv_in,
    BF16* __restrict__ q_out,
    const BF16* __restrict__ q_norm_weight,
    const BF16* __restrict__ k_norm_weight,
    const BF16* __restrict__ qkv_bias,
    const float* __restrict__ rope_inv_freq,
    float rope_concentration,
    BF16* __restrict__ k_chunk_out,
    BF16* __restrict__ v_chunk_out,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_ids,
    int32_t num_tokens,
    int32_t qkv_row_stride,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    GqaQkNormKind qk_norm_kind,
    float qk_norm_eps,
    bool qk_norm_unit_offset,
    float q_post_norm_scale,
    float k_post_norm_scale,
    bool apply_rope,
    float neg_two_log2_theta_over_d,
    SwaRingKvView swa_kv,
    PagedBf16KvView paged_bf16_kv) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        (void)paged_bf16_kv;
    } else {
        (void)swa_kv;
    }

    const int global_warp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                             static_cast<int>(threadIdx.x)) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int heads_per_tok = num_q_heads + num_kv_heads;
    const int total_warps = num_tokens * heads_per_tok;
    if (global_warp >= total_warps) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int tok = global_warp / heads_per_tok;
    const int h = global_warp - tok * heads_per_tok;
    const int d0 = kHalfSplit ? lane : (lane * 2);
    const int d1 = kHalfSplit ? (lane + 32) : (lane * 2 + 1);
    const BF16* row = qkv_in + static_cast<int64_t>(tok) * qkv_row_stride;

    if (h < num_q_heads) {
        const int32_t pos = apply_rope ? positions[tok] : 0;
        const int64_t head_off = static_cast<int64_t>(h) * 64;
        const BF16* src_q = row + head_off;
        float q0 = __bfloat162float(src_q[d0]);
        float q1 = __bfloat162float(src_q[d1]);
        if (qkv_bias != nullptr) {
            const BF16* b_q = qkv_bias + head_off;
            q0 += __bfloat162float(b_q[d0]);
            q1 += __bfloat162float(b_q[d1]);
        }
        apply_qk_norm_and_rope_64_warp(
            q0, q1, lane, d0, d1,
            qk_norm_kind, qk_norm_eps, q_norm_weight, qk_norm_unit_offset,
            q_post_norm_scale, apply_rope, pos, neg_two_log2_theta_over_d,
            rope_inv_freq, rope_concentration);
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        BF16* dst_q = q_out + (static_cast<int64_t>(tok) * num_q_heads + h) * 64;
        dst_q[d0] = __float2bfloat16_rn(q0);
        dst_q[d1] = __float2bfloat16_rn(q1);
    } else {
        const int kvh = h - num_q_heads;
        const bool use_chunk_out = (k_chunk_out != nullptr && v_chunk_out != nullptr);
        const int32_t pos = (apply_rope || !use_chunk_out) ? positions[tok] : 0;
        const int64_t k_off = static_cast<int64_t>(num_q_heads + kvh) * 64;
        const int64_t v_off = static_cast<int64_t>(num_q_heads + num_kv_heads + kvh) * 64;
        const BF16* src_k = row + k_off;
        const BF16* src_v = row + v_off;

        float k0 = __bfloat162float(src_k[d0]);
        float k1 = __bfloat162float(src_k[d1]);
        if (qkv_bias != nullptr) {
            const BF16* b_k = qkv_bias + k_off;
            k0 += __bfloat162float(b_k[d0]);
            k1 += __bfloat162float(b_k[d1]);
        }
        apply_qk_norm_and_rope_64_warp(
            k0, k1, lane, d0, d1,
            qk_norm_kind, qk_norm_eps, k_norm_weight, qk_norm_unit_offset,
            k_post_norm_scale, apply_rope, pos, neg_two_log2_theta_over_d,
            rope_inv_freq, rope_concentration);

        BF16 v0_out = src_v[d0];
        BF16 v1_out = src_v[d1];
        if (qkv_bias != nullptr) {
            const BF16* b_v = qkv_bias + v_off;
            v0_out = __float2bfloat16_rn(__bfloat162float(v0_out) + __bfloat162float(b_v[d0]));
            v1_out = __float2bfloat16_rn(__bfloat162float(v1_out) + __bfloat162float(b_v[d1]));
        }

        BF16* dst_k = nullptr;
        BF16* dst_v = nullptr;
        if (use_chunk_out) {
            const int64_t chunk_off =
                (static_cast<int64_t>(tok) * num_kv_heads + kvh) * 64;
            dst_k = k_chunk_out + chunk_off;
            dst_v = v_chunk_out + chunk_off;
        } else {
            const int32_t slot = slot_ids[tok];
            if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
                const int64_t off = swa_kv_offset_fast(swa_kv, slot, pos, kvh);
                dst_k = static_cast<BF16*>(swa_kv.k_base) + off;
                dst_v = static_cast<BF16*>(swa_kv.v_base) + off;
            } else {
                const int64_t off = paged_bf16_kv_offset_fast(paged_bf16_kv, slot, pos, kvh);
                dst_k = static_cast<BF16*>(paged_bf16_kv.k_base) + off;
                dst_v = static_cast<BF16*>(paged_bf16_kv.v_base) + off;
            }
        }

        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        dst_k[d0] = __float2bfloat16_rn(k0);
        dst_k[d1] = __float2bfloat16_rn(k1);
        dst_v[d0] = v0_out;
        dst_v[d1] = v1_out;
    }
}

// General fallback for arbitrary even head_dim (including head_dim=128 with optional extensions)
// in BF16 KV modes.
template <GqaKvMode kKvMode, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(128)
void gqa_qkv_prep_generic_kernel(
    const BF16* __restrict__ qkv_in,
    BF16* __restrict__ q_out,
    const BF16* __restrict__ q_norm_weight,
    const BF16* __restrict__ k_norm_weight,
    const BF16* __restrict__ qkv_bias,
    const float* __restrict__ rope_inv_freq,
    float rope_concentration,
    BF16* __restrict__ k_chunk_out,
    BF16* __restrict__ v_chunk_out,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_ids,
    int32_t num_tokens,
    int32_t qkv_row_stride,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    GqaQkNormKind qk_norm_kind,
    float qk_norm_eps,
    bool qk_norm_unit_offset,
    float q_post_norm_scale,
    float k_post_norm_scale,
    bool apply_rope,
    float neg_two_log2_theta_over_d,
    GqaRopeLayout rope_layout,
    SwaRingKvView swa_kv,
    PagedBf16KvView paged_bf16_kv) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        (void)paged_bf16_kv;
    } else {
        (void)swa_kv;
    }
    const int work_id = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(blockDim.x);
    const int heads_per_tok = num_q_heads + num_kv_heads;
    if (work_id >= num_tokens * heads_per_tok) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int tok = work_id / heads_per_tok;
    const int h = work_id - tok * heads_per_tok;
    const BF16* row = qkv_in + static_cast<int64_t>(tok) * qkv_row_stride;

    const bool is_q = (h < num_q_heads);
    const int kvh = h - num_q_heads;
    const bool use_chunk_out = (!is_q && k_chunk_out != nullptr && v_chunk_out != nullptr);
    const int32_t pos = (apply_rope || (!is_q && !use_chunk_out)) ? positions[tok] : 0;
    const int64_t src_off = is_q
        ? (static_cast<int64_t>(h) * head_dim)
        : (static_cast<int64_t>(num_q_heads + kvh) * head_dim);
    const BF16* src = row + src_off;
    const BF16* src_bias = (qkv_bias != nullptr) ? (qkv_bias + src_off) : nullptr;
    const BF16* w_norm = is_q ? q_norm_weight : k_norm_weight;
    const float post_scale = is_q ? q_post_norm_scale : k_post_norm_scale;

    // Stage into dynamic shared memory (head_dim floats) for arbitrary-D norm + RoPE.
    extern __shared__ float smem[];
    float* buf = smem;            // [head_dim]
    float* red = smem + head_dim; // [4]

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += stride) {
        float v = __bfloat162float(src[d]);
        if (src_bias != nullptr) {
            v += __bfloat162float(src_bias[d]);
        }
        buf[d] = v;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 4) ? red[tid] : 0.0f;
        t = warp_sum(t);
        if (tid == 0) red[0] = t;
    }
    __syncthreads();
    const float sum_sq = red[0];

    float scale = post_scale;
    if (qk_norm_kind != GqaQkNormKind::None) {
        const float denom = (qk_norm_kind == GqaQkNormKind::RmsNorm)
            ? (sum_sq / static_cast<float>(head_dim) + qk_norm_eps)
            : (sum_sq + qk_norm_eps);
        scale = rsqrtf(denom) * post_scale;
    }
    for (int d = tid; d < head_dim; d += stride) {
        float w = 1.0f;
        if (qk_norm_kind != GqaQkNormKind::None && w_norm != nullptr) {
            w = __bfloat162float(w_norm[d]);
            if (qk_norm_unit_offset) w += 1.0f;
        }
        buf[d] = buf[d] * scale * w;
    }
    __syncthreads();

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    BF16* dst = nullptr;
    if (is_q) {
        dst = q_out + (static_cast<int64_t>(tok) * num_q_heads + h) * head_dim;
    } else {
        const int64_t v_off = static_cast<int64_t>(num_q_heads + num_kv_heads + kvh) * head_dim;
        const BF16* src_v = row + v_off;
        const BF16* v_bias = (qkv_bias != nullptr) ? (qkv_bias + v_off) : nullptr;
        BF16* dst_v = nullptr;
        if (use_chunk_out) {
            const int64_t chunk_off =
                (static_cast<int64_t>(tok) * num_kv_heads + kvh) * head_dim;
            dst = k_chunk_out + chunk_off;
            dst_v = v_chunk_out + chunk_off;
        } else {
            const int32_t slot = slot_ids[tok];
            if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
                const int64_t off = swa_kv_offset_fast(swa_kv, slot, pos, kvh);
                dst = static_cast<BF16*>(swa_kv.k_base) + off;
                dst_v = static_cast<BF16*>(swa_kv.v_base) + off;
            } else {
                const int64_t off = paged_bf16_kv_offset_fast(paged_bf16_kv, slot, pos, kvh);
                dst = static_cast<BF16*>(paged_bf16_kv.k_base) + off;
                dst_v = static_cast<BF16*>(paged_bf16_kv.v_base) + off;
            }
        }
        for (int d = tid; d < head_dim; d += stride) {
            if (v_bias != nullptr) {
                dst_v[d] = __float2bfloat16_rn(
                    __bfloat162float(src_v[d]) + __bfloat162float(v_bias[d]));
            } else {
                dst_v[d] = src_v[d];
            }
        }
    }

    if (apply_rope) {
        const int half = head_dim >> 1;
        for (int p = tid; p < half; p += stride) {
            float s, c;
            compute_rope_sincos_f32(
                pos, p, rope_inv_freq, neg_two_log2_theta_over_d, rope_concentration, s, c);
            const int i0 = (rope_layout == GqaRopeLayout::HalfSplit) ? p : (2 * p);
            const int i1 = (rope_layout == GqaRopeLayout::HalfSplit) ? (p + half) : (2 * p + 1);
            const float x0 = buf[i0];
            const float x1 = buf[i1];
            dst[i0] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
            dst[i1] = __float2bfloat16_rn(fmaf(x1, c, x0 * s));
        }
    } else {
        for (int d = tid; d < head_dim; d += stride) {
            dst[d] = __float2bfloat16_rn(buf[d]);
        }
    }
}

// ============================================================================
// CUDA-Graph-Safe SWA Ring Tail Commit Kernel
// Copies trailing min(q_len, swa_kv.window_size) tokens per sequence from contiguous
// chunk K/V scratch buffers into the physical SWA ring at (pos % swa_kv.window_size).
// ============================================================================
template <bool kVec128, bool kPdlWait, bool kPdlTrigger>
__global__ __launch_bounds__(256)
void gqa_swa_ring_commit_tail_kernel(
    const BF16* __restrict__ k_chunk,
    const BF16* __restrict__ v_chunk,
    const int32_t* __restrict__ cu_q_seqlens,
    const int32_t* __restrict__ seq_slot_ids,
    const int32_t* __restrict__ seq_kv_lens,
    int32_t num_seqs,
    SwaRingKvView swa_kv) {
    if constexpr (kPdlWait) {
        pdl_wait_primary();
    }
    const int32_t seq = static_cast<int32_t>(blockIdx.y);
    if (seq >= num_seqs) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int32_t q_start = cu_q_seqlens[seq];
    const int32_t q_end = cu_q_seqlens[seq + 1];
    const int32_t q_len = q_end - q_start;
    if (q_len <= 0) {
        if constexpr (kPdlTrigger) {
            pdl_trigger_launch();
        }
        return;
    }

    const int32_t window_size = swa_kv.window_size;
    const int32_t copy_count = (q_len < window_size) ? q_len : window_size;
    const int32_t kv_len = seq_kv_lens[seq];
    const int32_t slot = seq_slot_ids[seq];
    const int32_t src_base_tok = q_end - copy_count;
    const int32_t pos_base = kv_len - copy_count;

    const int32_t num_kv_heads = swa_kv.num_kv_heads;
    const int32_t head_dim = swa_kv.head_dim;
    const int32_t units_per_head = kVec128 ? (head_dim >> 3) : head_dim;
    const int64_t units_per_tok = static_cast<int64_t>(num_kv_heads) * units_per_head;
    const int64_t total_units = static_cast<int64_t>(copy_count) * units_per_tok;

    const int64_t slot_layer_off =
        static_cast<int64_t>(slot) * swa_kv.slot_stride_elems +
        static_cast<int64_t>(swa_kv.layer_idx) * swa_kv.layer_stride_elems;
    BF16* dst_k_base = static_cast<BF16*>(swa_kv.k_base);
    BF16* dst_v_base = static_cast<BF16*>(swa_kv.v_base);

    if constexpr (kPdlTrigger) {
        pdl_trigger_launch();
    }

    const int64_t start_idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t stride =
        static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

    for (int64_t idx = start_idx; idx < total_units; idx += stride) {
        const int32_t i = static_cast<int32_t>(idx / units_per_tok);
        const int64_t rem = idx - static_cast<int64_t>(i) * units_per_tok;
        const int32_t kvh = static_cast<int32_t>(rem / units_per_head);
        const int32_t unit = static_cast<int32_t>(rem - static_cast<int64_t>(kvh) * units_per_head);
        const int32_t elem_off = kVec128 ? (unit << 3) : unit;

        const int32_t tok_idx = src_base_tok + i;
        const int32_t ring_pos = fast_ring_mod(pos_base + i, window_size);
        const int64_t src_off =
            (static_cast<int64_t>(tok_idx) * num_kv_heads + kvh) * head_dim + elem_off;
        const int64_t dst_off =
            slot_layer_off +
            static_cast<int64_t>(ring_pos) * swa_kv.token_stride_elems +
            static_cast<int64_t>(kvh) * swa_kv.head_stride_elems + elem_off;

        if constexpr (kVec128) {
            const uint4 kv_k = gqa_detail::ld_global_ca_u4(k_chunk + src_off);
            const uint4 kv_v = gqa_detail::ld_global_ca_u4(v_chunk + src_off);
            *reinterpret_cast<uint4*>(dst_k_base + dst_off) = kv_k;
            *reinterpret_cast<uint4*>(dst_v_base + dst_off) = kv_v;
        } else {
            dst_k_base[dst_off] = k_chunk[src_off];
            dst_v_base[dst_off] = v_chunk[src_off];
        }
    }
}

inline bool prep_ptr_aligned16(const void* p) noexcept {
    return p == nullptr || (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// ============================================================================
// Hyper-Optimized SM120a Fused QKV+Gate Prep & KV Write (Muse Q=32,KV=2,D=128)
// - Hoisted positions/slot_ids/page_table/norm_weights/RoPE strictly BEFORE pdl_wait_primary()
// - Compensated FP32 cycles for theta=500000 and FP64 for custom theta.
// - Native SM120a cvt.rn.satfinite.e2m1x2.f32.
// ============================================================================
constexpr float2 kW3RopeCoeff500k[64] = {
    {0x1.45f3060000000p-3f, 0x1.b939100000000p-28f},
    {0x1.0986200000000p-3f, 0x1.5f35140000000p-28f},
    {0x1.b099ca0000000p-4f, 0x1.5d65120000000p-29f},
    {0x1.60676e0000000p-4f, 0x1.b3dea80000000p-31f},
    {0x1.1f130c0000000p-4f, -0x1.3c7af00000000p-29f},
    {0x1.d3b6240000000p-5f, 0x1.1064b00000000p-30f},
    {0x1.7d01800000000p-5f, -0x1.fba23a0000000p-30f},
    {0x1.365fba0000000p-5f, -0x1.4cf8460000000p-31f},
    {0x1.f9ac020000000p-6f, -0x1.8b9a860000000p-32f},
    {0x1.9bedd60000000p-6f, -0x1.5266f20000000p-33f},
    {0x1.4f90820000000p-6f, 0x1.f11cfc0000000p-31f},
    {0x1.115b4c0000000p-6f, -0x1.4918400000000p-32f},
    {0x1.bd5cae0000000p-7f, 0x1.8fa24c0000000p-34f},
    {0x1.6accb20000000p-7f, -0x1.eccf840000000p-34f},
    {0x1.278af40000000p-7f, 0x1.666a7e0000000p-32f},
    {0x1.e1822e0000000p-8f, -0x1.08c5960000000p-34f},
    {0x1.883ec00000000p-8f, 0x1.cb0e160000000p-33f},
    {0x1.3f87960000000p-8f, 0x1.6edcd80000000p-33f},
    {0x1.044b5a0000000p-8f, 0x1.9c2aa80000000p-33f},
    {0x1.a8149e0000000p-9f, -0x1.1619c00000000p-36f},
    {0x1.59769c0000000p-9f, -0x1.b2ee040000000p-35f},
    {0x1.196b9e0000000p-9f, -0x1.a3f00c0000000p-34f},
    {0x1.ca7ff00000000p-10f, 0x1.9e621a0000000p-36f},
    {0x1.7580760000000p-10f, 0x1.ec3f260000000p-36f},
    {0x1.3042d20000000p-10f, -0x1.e850c80000000p-36f},
    {0x1.efb6680000000p-11f, -0x1.db53e80000000p-41f},
    {0x1.93d0e40000000p-11f, -0x1.d3b10c0000000p-36f},
    {0x1.48f4980000000p-11f, 0x1.e4fe800000000p-43f},
    {0x1.0bf9080000000p-11f, -0x1.133c5c0000000p-37f},
    {0x1.b4972a0000000p-12f, -0x1.2ad3ea0000000p-38f},
    {0x1.63a7760000000p-12f, -0x1.f7844e0000000p-37f},
    {0x1.21b8d40000000p-12f, -0x1.f2eb880000000p-40f},
    {0x1.d8066a0000000p-13f, -0x1.db57480000000p-38f},
    {0x1.80850e0000000p-13f, -0x1.8dbeca0000000p-38f},
    {0x1.393c840000000p-13f, 0x1.9685960000000p-38f},
    {0x1.fe55e60000000p-14f, 0x1.8751a20000000p-43f},
    {0x1.9fba660000000p-14f, 0x1.1522400000000p-39f},
    {0x1.52a8c80000000p-14f, -0x1.40a30a0000000p-40f},
    {0x1.13e0b00000000p-14f, 0x1.dbc2680000000p-39f},
    {0x1.c1782e0000000p-15f, 0x1.67d7a00000000p-41f},
    {0x1.6e25440000000p-15f, -0x1.80b6440000000p-42f},
    {0x1.2a44bc0000000p-15f, -0x1.715a7a0000000p-41f},
    {0x1.e5f3060000000p-16f, -0x1.268e460000000p-41f},
    {0x1.8bdcd80000000p-16f, 0x1.4916a00000000p-42f},
    {0x1.427a000000000p-16f, -0x1.31686c0000000p-42f},
    {0x1.06b1ea0000000p-16f, -0x1.fd93d40000000p-41f},
    {0x1.abfde00000000p-17f, -0x1.bcb0ac0000000p-42f},
    {0x1.5ca6400000000p-17f, -0x1.67f2f40000000p-42f},
    {0x1.1c040c0000000p-17f, 0x1.28f7e20000000p-43f},
    {0x1.ceba760000000p-18f, -0x1.8ed98c0000000p-43f},
    {0x1.78f24e0000000p-18f, -0x1.bc682e0000000p-43f},
    {0x1.33112e0000000p-18f, -0x1.b132380000000p-46f},
    {0x1.f448c80000000p-19f, 0x1.96a4c00000000p-44f},
    {0x1.978a4c0000000p-19f, 0x1.d42ec40000000p-47f},
    {0x1.4bfd420000000p-19f, 0x1.a258aa0000000p-47f},
    {0x1.0e71b60000000p-19f, 0x1.c9ff620000000p-44f},
    {0x1.b89df40000000p-20f, 0x1.8bd6c20000000p-47f},
    {0x1.66ef280000000p-20f, 0x1.e4a7ac0000000p-47f},
    {0x1.2464dc0000000p-20f, 0x1.3e6baa0000000p-45f},
    {0x1.dc60dc0000000p-21f, 0x1.942d2c0000000p-46f},
    {0x1.8410e80000000p-21f, -0x1.6b78ca0000000p-46f},
    {0x1.3c20120000000p-21f, 0x1.465d040000000p-50f},
    {0x1.0185660000000p-21f, 0x1.43901c0000000p-46f},
    {0x1.a38ff00000000p-22f, -0x1.0c2c3a0000000p-47f},
};

__device__ __constant__ __align__(16) float2 c_w3_inv_freq_500k[64] = {
    kW3RopeCoeff500k[ 0], kW3RopeCoeff500k[ 1], kW3RopeCoeff500k[ 2], kW3RopeCoeff500k[ 3],
    kW3RopeCoeff500k[ 4], kW3RopeCoeff500k[ 5], kW3RopeCoeff500k[ 6], kW3RopeCoeff500k[ 7],
    kW3RopeCoeff500k[ 8], kW3RopeCoeff500k[ 9], kW3RopeCoeff500k[10], kW3RopeCoeff500k[11],
    kW3RopeCoeff500k[12], kW3RopeCoeff500k[13], kW3RopeCoeff500k[14], kW3RopeCoeff500k[15],
    kW3RopeCoeff500k[16], kW3RopeCoeff500k[17], kW3RopeCoeff500k[18], kW3RopeCoeff500k[19],
    kW3RopeCoeff500k[20], kW3RopeCoeff500k[21], kW3RopeCoeff500k[22], kW3RopeCoeff500k[23],
    kW3RopeCoeff500k[24], kW3RopeCoeff500k[25], kW3RopeCoeff500k[26], kW3RopeCoeff500k[27],
    kW3RopeCoeff500k[28], kW3RopeCoeff500k[29], kW3RopeCoeff500k[30], kW3RopeCoeff500k[31],
    kW3RopeCoeff500k[32], kW3RopeCoeff500k[33], kW3RopeCoeff500k[34], kW3RopeCoeff500k[35],
    kW3RopeCoeff500k[36], kW3RopeCoeff500k[37], kW3RopeCoeff500k[38], kW3RopeCoeff500k[39],
    kW3RopeCoeff500k[40], kW3RopeCoeff500k[41], kW3RopeCoeff500k[42], kW3RopeCoeff500k[43],
    kW3RopeCoeff500k[44], kW3RopeCoeff500k[45], kW3RopeCoeff500k[46], kW3RopeCoeff500k[47],
    kW3RopeCoeff500k[48], kW3RopeCoeff500k[49], kW3RopeCoeff500k[50], kW3RopeCoeff500k[51],
    kW3RopeCoeff500k[52], kW3RopeCoeff500k[53], kW3RopeCoeff500k[54], kW3RopeCoeff500k[55],
    kW3RopeCoeff500k[56], kW3RopeCoeff500k[57], kW3RopeCoeff500k[58], kW3RopeCoeff500k[59],
    kW3RopeCoeff500k[60], kW3RopeCoeff500k[61], kW3RopeCoeff500k[62], kW3RopeCoeff500k[63],
};

// Bit-reversed layout so contiguous half-head lanes read coalesced cache lines for T=8/16/32.
__device__ __align__(128) float2 d_w3_ldg_freq_500k[64] = {
    kW3RopeCoeff500k[ 0], kW3RopeCoeff500k[32], kW3RopeCoeff500k[16], kW3RopeCoeff500k[48],
    kW3RopeCoeff500k[ 8], kW3RopeCoeff500k[40], kW3RopeCoeff500k[24], kW3RopeCoeff500k[56],
    kW3RopeCoeff500k[ 4], kW3RopeCoeff500k[36], kW3RopeCoeff500k[20], kW3RopeCoeff500k[52],
    kW3RopeCoeff500k[12], kW3RopeCoeff500k[44], kW3RopeCoeff500k[28], kW3RopeCoeff500k[60],
    kW3RopeCoeff500k[ 2], kW3RopeCoeff500k[34], kW3RopeCoeff500k[18], kW3RopeCoeff500k[50],
    kW3RopeCoeff500k[10], kW3RopeCoeff500k[42], kW3RopeCoeff500k[26], kW3RopeCoeff500k[58],
    kW3RopeCoeff500k[ 6], kW3RopeCoeff500k[38], kW3RopeCoeff500k[22], kW3RopeCoeff500k[54],
    kW3RopeCoeff500k[14], kW3RopeCoeff500k[46], kW3RopeCoeff500k[30], kW3RopeCoeff500k[62],
    kW3RopeCoeff500k[ 1], kW3RopeCoeff500k[33], kW3RopeCoeff500k[17], kW3RopeCoeff500k[49],
    kW3RopeCoeff500k[ 9], kW3RopeCoeff500k[41], kW3RopeCoeff500k[25], kW3RopeCoeff500k[57],
    kW3RopeCoeff500k[ 5], kW3RopeCoeff500k[37], kW3RopeCoeff500k[21], kW3RopeCoeff500k[53],
    kW3RopeCoeff500k[13], kW3RopeCoeff500k[45], kW3RopeCoeff500k[29], kW3RopeCoeff500k[61],
    kW3RopeCoeff500k[ 3], kW3RopeCoeff500k[35], kW3RopeCoeff500k[19], kW3RopeCoeff500k[51],
    kW3RopeCoeff500k[11], kW3RopeCoeff500k[43], kW3RopeCoeff500k[27], kW3RopeCoeff500k[59],
    kW3RopeCoeff500k[ 7], kW3RopeCoeff500k[39], kW3RopeCoeff500k[23], kW3RopeCoeff500k[55],
    kW3RopeCoeff500k[15], kW3RopeCoeff500k[47], kW3RopeCoeff500k[31], kW3RopeCoeff500k[63],
};

template <int kN>
struct W3PrepWords {
    uint32_t u[kN / 2];
};

template <int kN, bool kWide>
__device__ __forceinline__ W3PrepWords<kN> w3_prep_load_vec(const BF16* p) {
    W3PrepWords<kN> v;
    if constexpr (kN == 4) {
        const uint2 x = ld_global_ca_u2(p);
        v.u[0] = x.x;
        v.u[1] = x.y;
    } else {
#if Q4_GQA_HAS_E2M1_CVT
        if constexpr (kWide && kN == 16) {
            const gqa_detail::u32x8 z = gqa_detail::ld_global_ca_v8(p);
            #pragma unroll
            for (int i = 0; i < 8; ++i) v.u[i] = z.u[i];
        } else
#endif
        {
            #pragma unroll
            for (int i = 0; i < kN / 2; i += 4) {
                const uint4 z = gqa_detail::ld_global_ca_u4(p + 2 * i);
                v.u[i] = z.x;
                v.u[i + 1] = z.y;
                v.u[i + 2] = z.z;
                v.u[i + 3] = z.w;
            }
        }
    }
    return v;
}

template <int kN, bool kWide>
__device__ __forceinline__ void w3_prep_store_vec(BF16* p, W3PrepWords<kN> v) {
    if constexpr (kN == 4) {
        *reinterpret_cast<uint2*>(p) = make_uint2(v.u[0], v.u[1]);
    } else {
#if Q4_GQA_HAS_E2M1_CVT
        if constexpr (kWide && kN == 16) {
            gqa_detail::u32x8 z;
            #pragma unroll
            for (int i = 0; i < 8; ++i) z.u[i] = v.u[i];
            gqa_detail::st_global_v8(p, z);
        } else
#endif
        {
            #pragma unroll
            for (int i = 0; i < kN / 2; i += 4) {
                asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                             :: "l"(p + 2 * i), "r"(v.u[i]), "r"(v.u[i + 1]),
                                "r"(v.u[i + 2]), "r"(v.u[i + 3])
                             : "memory");
            }
        }
    }
}

template <int kN>
__device__ __forceinline__ void w3_prep_expand(W3PrepWords<kN> v, float (&x)[kN]) {
    #pragma unroll
    for (int i = 0; i < kN / 2; ++i) {
        x[2 * i] = __uint_as_float(v.u[i] << 16);
        x[2 * i + 1] = __uint_as_float(v.u[i] & 0xFFFF0000u);
    }
}

template <int kN>
__device__ __forceinline__ W3PrepWords<kN> w3_prep_round_bf16(const float (&x)[kN]) {
    W3PrepWords<kN> v;
    #pragma unroll
    for (int i = 0; i < kN / 2; ++i) {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;"
            : "=r"(v.u[i]) : "f"(x[2 * i]), "f"(x[2 * i + 1]));
    }
    return v;
}

__device__ __forceinline__ uint32_t w3_prep_pack4_e2m1(float a, float b, float c, float d) {
#if Q4_GQA_HAS_E2M1_CVT
    unsigned short r;
    asm("{ .reg .b8 x,y; cvt.rn.satfinite.e2m1x2.f32 x,%2,%1;"
        "  cvt.rn.satfinite.e2m1x2.f32 y,%4,%3; mov.b16 %0,{x,y}; }"
        : "=h"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
#else
    auto e2m1 = [](float v) -> uint32_t {
        const float x = fabsf(v);
        return ((__float_as_uint(v) >> 28) & 8u) | static_cast<uint32_t>(
            (x > 0.25f) + (x >= 0.75f) + (x > 1.25f) + (x >= 1.75f) +
            (x > 2.5f) + (x >= 3.5f) + (x > 5.0f));
    };
    return e2m1(a) | (e2m1(b) << 4) | (e2m1(c) << 8) | (e2m1(d) << 12);
#endif
}

struct W3PrepNvfp4Group {
    uint2 data;
    uint8_t sf;
};

template <int kN>
__device__ __forceinline__ W3PrepNvfp4Group w3_prep_quantize_nvfp4(
    const float (&x)[kN], unsigned mask) {
    uint32_t amax = 0u;
    #pragma unroll
    for (int i = 0; i < kN; ++i) {
        amax = max(amax, __float_as_uint(x[i]) & 0x7FFFFFFFu);
    }
    #pragma unroll
    for (int d = 1; d < 16 / kN; d *= 2) {
        amax = max(amax, __shfl_xor_sync(mask, amax, d));
    }
    const bool is_nan = (amax > 0x7F800000u);
    const float raw = fminf(448.0f, fmaxf(0x1p-9f, __uint_as_float(amax) * (1.0f / 6.0f)));
    const uint8_t sf = gqa_detail::f32_to_e4m3fn_dev(raw);
    const float s = gqa_detail::e4m3fn_to_f32_dev(sf);
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(s));

    float y[kN];
    #pragma unroll
    for (int i = 0; i < kN; ++i) {
        const float a = is_nan ? 0.0f : fminf(fabsf(x[i]), 2688.0f);
        const float q = __fmul_rn(a, r);
        y[i] = copysignf(__fmaf_rn(__fmaf_rn(-q, s, a), r, q), x[i]);
    }
    uint32_t w[kN / 4];
    #pragma unroll
    for (int i = 0; i < kN; i += 4) {
        w[i / 4] = w3_prep_pack4_e2m1(y[i], y[i + 1], y[i + 2], y[i + 3]);
    }
    uint2 data;
    if constexpr (kN == 4) {
        const uint32_t pair = w[0] | (__shfl_xor_sync(mask, w[0], 1) << 16);
        data = make_uint2(pair, __shfl_xor_sync(mask, pair, 2));
    } else if constexpr (kN == 8) {
        const uint32_t pair = w[0] | (w[1] << 16);
        data = make_uint2(pair, __shfl_xor_sync(mask, pair, 1));
    } else {
        data = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
    }
    return {data, static_cast<uint8_t>(is_nan ? 0x7Fu : sf)};
}

template <bool kFast, bool kCoalesced>
__device__ __forceinline__ void w3_prep_rope_phase(
    int i, int pos, float theta, double exponent, float& s, float& c) {
    float angle;
    if (kFast || theta == kGqaMuseRopeTheta) {
        const float2 f = kCoalesced
            ? __ldg(d_w3_ldg_freq_500k + (__brev(static_cast<unsigned>(i)) >> 26))
            : c_w3_inv_freq_500k[i];
        const float t = static_cast<float>(pos);
        const float turns = rintf(t * f.x);
        const float residual = __fmaf_rn(t, f.y, __fmaf_rn(t, f.x, -turns));
        angle = residual * 0x1.921fb6p+2f;
    } else {
        const double f = (pos <= 16)
            ? static_cast<double>(exp2f(static_cast<float>(i) * static_cast<float>(exponent)))
            : exp2(static_cast<double>(i) * exponent);
        const double a = static_cast<double>(pos) * f;
        const int turns = __double2int_rn(a * 0x1.45f306dc9c883p-3);
        angle = static_cast<float>(__fma_rn(-0x1.921fb54442d18p+2, static_cast<double>(turns), a));
    }
    __sincosf(angle, &s, &c);
}

template <int kT, bool kWide, GqaKvMode kMode, bool kFast, bool kCoalesced>
__global__ __launch_bounds__(288)
void gqa_qkv_prep_w3_muse_kernel(
    const __grid_constant__ GqaQkvPrepParams p,
    double exponent,
    uint32_t dep_mask) {
    constexpr int kN = 128 / kT;
    const uint32_t g = (blockIdx.x * blockDim.x + threadIdx.x) / kT;
    const int tok = static_cast<int>(g / 34u);
    const int h = static_cast<int>(g - static_cast<uint32_t>(tok) * 34u);
    const int lane = static_cast<int>(threadIdx.x) & (kT - 1);
    if (tok >= p.num_tokens) {
        if (p.pdl_wait) pdl_wait_primary();
        if (p.pdl_trigger) pdl_trigger_launch();
        return;
    }

    constexpr unsigned kMask = 0xffffffffu;
    const bool kv = (h >= 32);
    const bool rotary = kFast ? (kMode == GqaKvMode::LocalSwaBf16) : p.apply_rope;
    const bool split = kFast || (p.rope_layout == GqaRopeLayout::HalfSplit);
    const bool do_norm = kFast || (p.qk_norm_kind != GqaQkNormKind::None);
    const int pos = (kv || rotary) ? p.positions[tok] : 0;
    const int d0 = lane * kN;
    const BF16* in = p.qkv_in + static_cast<int64_t>(tok) * p.qkv_row_stride + h * 128 + d0;
    BF16* out = nullptr;
    BF16* out_v = nullptr;
    uint8_t* entry = nullptr;

    if (!kv) {
        out = p.q_out + (static_cast<int64_t>(tok) * 32 + h) * 128 + d0;
    } else {
        const int slot = p.slot_ids[tok];
        if constexpr (kMode == GqaKvMode::LocalSwaBf16) {
            const auto& v = p.swa_kv;
            const int row = (v.window_size == 2048) ? (pos & 2047) : (pos % v.window_size);
            const int64_t offset =
                static_cast<int64_t>(slot) * v.slot_stride_elems +
                static_cast<int64_t>(v.layer_idx) * v.layer_stride_elems +
                static_cast<int64_t>(row) * v.token_stride_elems +
                static_cast<int64_t>(h - 32) * v.head_stride_elems + d0;
            out = static_cast<BF16*>(v.k_base) + offset;
            out_v = static_cast<BF16*>(v.v_base) + offset;
        } else if constexpr (kMode == GqaKvMode::GlobalPagedBf16) {
            out = const_cast<BF16*>(paged_bf16_k_ptr(p.paged_bf16_kv, slot, pos, h - 32)) + d0;
            out_v = const_cast<BF16*>(paged_bf16_v_ptr(p.paged_bf16_kv, slot, pos, h - 32)) + d0;
        } else {
            const auto& v = p.paged_nvfp4_kv;
            const int page = (v.page_tokens == 256) ? (pos >> 8) : (pos / v.page_tokens);
            const int phys = v.page_table[static_cast<int64_t>(slot) * v.max_pages_per_seq + page];
            entry = v.kv_base +
                static_cast<int64_t>(phys) * v.page_stride_bytes +
                static_cast<int64_t>(v.layer_idx) * v.layer_stride_bytes +
                static_cast<int64_t>(pos - page * v.page_tokens) * v.token_stride_bytes +
                static_cast<int64_t>(h - 32) * v.head_stride_bytes;
        }
    }

    const BF16* w = (kFast || !do_norm) ? nullptr : (kv ? p.k_norm_weight : p.q_norm_weight);
    const float post = kFast ? 1.0f : (kv ? p.k_post_norm_scale : p.q_post_norm_scale);
    // Keep address/weight/RoPE calculations hoisted strictly before ACQBULK via opaque dep_mask=0.
    uint32_t ready = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(out)) ^
                     static_cast<uint32_t>(reinterpret_cast<uintptr_t>(out_v)) ^
                     static_cast<uint32_t>(reinterpret_cast<uintptr_t>(entry));
    float weights[kN];
    if (w != nullptr) {
        w3_prep_expand(w3_prep_load_vec<kN, kWide>(w + d0), weights);
        #pragma unroll
        for (int i = 0; i < kN; ++i) {
            if (p.qk_norm_unit_offset) weights[i] += 1.0f;
            ready ^= __float_as_uint(weights[i]);
        }
    }
    float s[kN], c[kN];
    if (rotary) {
        #pragma unroll
        for (int i = 0; i < kN; ++i) {
            if (split || i < kN / 2) {
                w3_prep_rope_phase<kFast, kCoalesced>(
                    split ? ((d0 & 63) + i) : (d0 / 2 + i), pos, p.rope_theta, exponent, s[i], c[i]);
                ready ^= __float_as_uint(s[i]) ^ __float_as_uint(c[i]);
            }
        }
    }

    asm volatile("" :: "l"(in), "l"(out), "l"(out_v), "l"(entry) : "memory");
    if (p.pdl_wait && ((ready & dep_mask) == 0u)) pdl_wait_primary();

    const W3PrepWords<kN> raw = w3_prep_load_vec<kN, kWide>(in);
    W3PrepWords<kN> value{};
    if (kv) value = w3_prep_load_vec<kN, kWide>(in + 256);

    if (p.pdl_trigger) pdl_trigger_launch();

    float x[kN];
    w3_prep_expand(raw, x);
    float inv = post;
    if (do_norm) {
        float sq0 = 0.0f, sq1 = 0.0f;
        #pragma unroll
        for (int i = 0; i < kN; i += 2) {
            sq0 = fmaf(x[i], x[i], sq0);
            sq1 = fmaf(x[i + 1], x[i + 1], sq1);
        }
        float sum = sq0 + sq1;
        #pragma unroll
        for (int i = 1; i < kT; i *= 2) {
            sum += __shfl_xor_sync(kMask, sum, i, kT);
        }
        const float factor = (kFast || p.qk_norm_kind == GqaQkNormKind::RmsNorm)
            ? (1.0f / 128.0f) : 1.0f;
        inv = post * rsqrtf(fmaf(sum, factor, p.qk_norm_eps));
    }
    #pragma unroll
    for (int i = 0; i < kN; ++i) {
        x[i] = (x[i] * inv) * ((w != nullptr) ? weights[i] : 1.0f);
    }

    if (rotary) {
        if (split) {
            #pragma unroll
            for (int i = 0; i < kN; ++i) {
                const float partner = __shfl_xor_sync(kMask, x[i], kT / 2, kT);
                x[i] = fmaf(x[i], c[i], ((lane < kT / 2) ? -partner : partner) * s[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < kN / 2; ++i) {
                const float a = x[2 * i];
                const float b = x[2 * i + 1];
                x[2 * i] = fmaf(a, c[i], -b * s[i]);
                x[2 * i + 1] = fmaf(b, c[i], a * s[i]);
            }
        }
    }

    if constexpr (kMode == GqaKvMode::GlobalPagedNvfp4) {
        if (kv) {
            float v[kN];
            w3_prep_expand(value, v);
            const unsigned kv_mask = (kT == 8) ? (0xffffu << (threadIdx.x & 16)) : kMask;
            const W3PrepNvfp4Group k_grp = w3_prep_quantize_nvfp4(x, kv_mask);
            const W3PrepNvfp4Group v_grp = w3_prep_quantize_nvfp4(v, kv_mask);
            if ((d0 & 15) == 0) {
                const int grp = d0 / 16;
                reinterpret_cast<uint2*>(entry + kGqaNvfp4KDataOffset)[grp] = k_grp.data;
                reinterpret_cast<uint2*>(entry + kGqaNvfp4VDataOffset)[grp] = v_grp.data;
                entry[kGqaNvfp4KScaleOffset + grp] = k_grp.sf;
                entry[kGqaNvfp4VScaleOffset + grp] = v_grp.sf;
            }
            return;
        }
    }

    const W3PrepWords<kN> result = w3_prep_round_bf16(x);
    w3_prep_store_vec<kN, kWide>(out, result);
    if constexpr (kMode != GqaKvMode::GlobalPagedNvfp4) {
        if (kv) w3_prep_store_vec<kN, kWide>(out_v, value);
    }
}

template <GqaKvMode kKvMode>
inline bool try_launch_qkv_prep_w3_muse(const GqaQkvPrepParams& p, cudaStream_t stream) {
    if (p.num_q_heads != 32 || p.num_kv_heads != 2 || p.head_dim != 128 ||
        p.qkv_row_stride < 4608 || (p.apply_rope && !(p.rope_theta > 0.0f))) {
        return false;
    }
    auto aligned = [&](unsigned bytes) -> bool {
        uintptr_t addr = reinterpret_cast<uintptr_t>(p.qkv_in) |
                         reinterpret_cast<uintptr_t>(p.q_out) |
                         reinterpret_cast<uintptr_t>(p.q_norm_weight) |
                         reinterpret_cast<uintptr_t>(p.k_norm_weight) |
                         static_cast<uintptr_t>(2 * p.qkv_row_stride);
        auto check_view = [&](const auto& v, int64_t outer) {
            addr |= reinterpret_cast<uintptr_t>(v.k_base) |
                    reinterpret_cast<uintptr_t>(v.v_base) |
                    static_cast<uintptr_t>(
                        2 * (outer | v.token_stride_elems | v.head_stride_elems |
                             v.layer_stride_elems));
        };
        if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
            check_view(p.swa_kv, p.swa_kv.slot_stride_elems);
        } else if constexpr (kKvMode == GqaKvMode::GlobalPagedBf16) {
            check_view(p.paged_bf16_kv, p.paged_bf16_kv.page_stride_elems);
        }
        return (addr & (bytes - 1u)) == 0u;
    };

    const bool fast = (p.qk_norm_kind == GqaQkNormKind::RmsNorm) &&
                      (p.q_norm_weight == nullptr) && (p.k_norm_weight == nullptr) &&
                      (p.q_post_norm_scale == 1.0f) && (p.k_post_norm_scale == 1.0f) &&
                      (p.apply_rope == (kKvMode == GqaKvMode::LocalSwaBf16)) &&
                      (!p.apply_rope || (p.rope_layout == GqaRopeLayout::HalfSplit &&
                                         p.rope_theta == kGqaMuseRopeTheta));
    const double exponent = p.apply_rope
        ? (-std::log2(static_cast<double>(p.rope_theta)) / 64.0) : 0.0;
    const bool use_pdl = p.pdl_wait || p.pdl_trigger;

    int threads_per_head = 32;
    int warps_per_cta = 8;
    bool want_wide = false;
    if (p.num_tokens <= 32) {
        threads_per_head = 32;
        if (p.num_tokens <= 1) warps_per_cta = 8;
        else if (p.num_tokens <= 8) warps_per_cta = 4;
        else if (p.num_tokens <= 16) warps_per_cta = 8;
        else warps_per_cta = 9;
    } else if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        threads_per_head = 8;
        warps_per_cta = 4;
        want_wide = (p.num_tokens <= 2048);
    } else if constexpr (kKvMode == GqaKvMode::GlobalPagedBf16) {
        threads_per_head = 8;
        warps_per_cta = (p.num_tokens <= 2048) ? 8 : 4;
        want_wide = true;
    } else {
        if (p.num_tokens <= 2048) {
            threads_per_head = 8;
            warps_per_cta = 9;
            want_wide = true;
        } else {
            threads_per_head = 16;
            warps_per_cta = 9;
            want_wide = false;
        }
    }

    if (!aligned(threads_per_head == 32 ? 8u : 16u)) {
        if (aligned(8u)) {
            threads_per_head = 32;
            want_wide = false;
        } else {
            return false;
        }
    }

    const int block_threads = warps_per_cta * 32;
    auto run = [&]<int kT, bool kWide>() {
        const dim3 grid(static_cast<unsigned>(
            (static_cast<int64_t>(34) * p.num_tokens * kT + block_threads - 1) / block_threads));
        constexpr bool kCoalesced = (kKvMode == GqaKvMode::LocalSwaBf16);
        auto fn = fast
            ? gqa_qkv_prep_w3_muse_kernel<kT, kWide, kKvMode, true, kCoalesced>
            : gqa_qkv_prep_w3_muse_kernel<kT, kWide, kKvMode, false, kCoalesced>;
        gqa_detail::launch_gqa_kernel(
            fn, grid, dim3(static_cast<unsigned>(block_threads)), 0, stream,
            use_pdl, p, exponent, 0u);
    };

    if (threads_per_head == 32) {
        run.template operator()<32, false>();
    } else if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        if (threads_per_head == 16) {
            run.template operator()<16, false>();
        } else if (want_wide && aligned(32u)) {
            run.template operator()<8, true>();
        } else {
            run.template operator()<8, false>();
        }
    } else if (want_wide && aligned(32u)) {
        run.template operator()<8, true>();
    } else {
        run.template operator()<8, false>();
    }
    return true;
}

template <GqaKvMode kKvMode>
inline void dispatch_qkv_prep_pdl(const GqaQkvPrepParams& p, cudaStream_t stream) {
    const bool has_extensions =
        (p.qkv_bias != nullptr) ||
        (p.rope_inv_freq != nullptr) ||
        (p.rope_concentration != 1.0f) ||
        (p.k_chunk_out != nullptr) ||
        (p.v_chunk_out != nullptr);

    if (!has_extensions && try_launch_qkv_prep_w3_muse<kKvMode>(p, stream)) {
        return;
    }
    const float neg_two_log2_theta_over_d =
        (p.apply_rope && p.rope_inv_freq == nullptr && p.rope_theta > 0.0f)
        ? static_cast<float>(-2.0 * std::log2(static_cast<double>(p.rope_theta)) /
                             static_cast<double>(p.head_dim))
        : 0.0f;
    const bool use_pdl = p.pdl_wait || p.pdl_trigger;

    if (p.head_dim == 128 && !has_extensions) {
        const int total_warps = p.num_tokens * (p.num_q_heads + p.num_kv_heads);
        const int warps_per_cta = (p.num_tokens <= 8) ? 1 : 4;
        const dim3 block(static_cast<unsigned int>(warps_per_cta * 32));
        const dim3 grid(static_cast<unsigned int>((total_warps + warps_per_cta - 1) / warps_per_cta));

        auto run = [&]<bool kW, bool kT>() {
            gqa_detail::launch_gqa_kernel(
                gqa_qkv_prep_d128_kernel<kKvMode, kW, kT>,
                grid, block, 0, stream, use_pdl,
                p.qkv_in, p.q_out, p.q_norm_weight, p.k_norm_weight,
                p.positions, p.slot_ids, p.num_tokens, p.qkv_row_stride,
                p.num_q_heads, p.num_kv_heads, p.qk_norm_kind, p.qk_norm_eps,
                p.qk_norm_unit_offset, p.q_post_norm_scale, p.k_post_norm_scale,
                p.apply_rope, neg_two_log2_theta_over_d, p.rope_layout,
                p.swa_kv, p.paged_bf16_kv, p.paged_nvfp4_kv);
        };
        if (p.pdl_wait && p.pdl_trigger)       run.template operator()<true, true>();
        else if (p.pdl_wait)                   run.template operator()<true, false>();
        else if (p.pdl_trigger)                run.template operator()<false, true>();
        else                                   run.template operator()<false, false>();
    } else if (p.head_dim == 64) {
        if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
            throw std::invalid_argument("launch_gqa_qkv_prep: GlobalPagedNvfp4 requires head_dim == 128");
        } else {
            const int total_warps = p.num_tokens * (p.num_q_heads + p.num_kv_heads);
            const int warps_per_cta = (p.num_tokens <= 8) ? 1 : 4;
            const dim3 block(static_cast<unsigned int>(warps_per_cta * 32));
            const dim3 grid(static_cast<unsigned int>((total_warps + warps_per_cta - 1) / warps_per_cta));
            const bool is_half_split = (p.rope_layout == GqaRopeLayout::HalfSplit);

            auto run_layout = [&]<bool kHalfSplit>() {
                auto run = [&]<bool kW, bool kT>() {
                    gqa_detail::launch_gqa_kernel(
                        gqa_qkv_prep_d64_kernel<kKvMode, kHalfSplit, kW, kT>,
                        grid, block, 0, stream, use_pdl,
                        p.qkv_in, p.q_out, p.q_norm_weight, p.k_norm_weight,
                        p.qkv_bias, p.rope_inv_freq, p.rope_concentration,
                        p.k_chunk_out, p.v_chunk_out,
                        p.positions, p.slot_ids, p.num_tokens, p.qkv_row_stride,
                        p.num_q_heads, p.num_kv_heads, p.qk_norm_kind, p.qk_norm_eps,
                        p.qk_norm_unit_offset, p.q_post_norm_scale, p.k_post_norm_scale,
                        p.apply_rope, neg_two_log2_theta_over_d,
                        p.swa_kv, p.paged_bf16_kv);
                };
                if (p.pdl_wait && p.pdl_trigger)       run.template operator()<true, true>();
                else if (p.pdl_wait)                   run.template operator()<true, false>();
                else if (p.pdl_trigger)                run.template operator()<false, true>();
                else                                   run.template operator()<false, false>();
            };
            if (is_half_split) run_layout.template operator()<true>();
            else               run_layout.template operator()<false>();
        }
    } else {
        if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
            throw std::invalid_argument(
                "launch_gqa_qkv_prep: GlobalPagedNvfp4 requires head_dim == 128 without optional extensions");
        } else {
            const int total_heads = p.num_tokens * (p.num_q_heads + p.num_kv_heads);
            const dim3 grid(static_cast<unsigned int>(total_heads));
            const dim3 block(128);
            const size_t smem_bytes = static_cast<size_t>(p.head_dim + 4) * sizeof(float);

            auto run = [&]<bool kW, bool kT>() {
                gqa_detail::launch_gqa_kernel(
                    gqa_qkv_prep_generic_kernel<kKvMode, kW, kT>,
                    grid, block, smem_bytes, stream, use_pdl,
                    p.qkv_in, p.q_out, p.q_norm_weight, p.k_norm_weight,
                    p.qkv_bias, p.rope_inv_freq, p.rope_concentration,
                    p.k_chunk_out, p.v_chunk_out,
                    p.positions, p.slot_ids, p.num_tokens, p.qkv_row_stride,
                    p.num_q_heads, p.num_kv_heads, p.head_dim, p.qk_norm_kind,
                    p.qk_norm_eps, p.qk_norm_unit_offset, p.q_post_norm_scale,
                    p.k_post_norm_scale, p.apply_rope, neg_two_log2_theta_over_d,
                    p.rope_layout, p.swa_kv, p.paged_bf16_kv);
            };
            if (p.pdl_wait && p.pdl_trigger)       run.template operator()<true, true>();
            else if (p.pdl_wait)                   run.template operator()<true, false>();
            else if (p.pdl_trigger)                run.template operator()<false, true>();
            else                                   run.template operator()<false, false>();
        }
    }
}

inline void dispatch_swa_ring_commit_tail_pdl(
    const GqaSwaRingCommitTailParams& p, cudaStream_t stream) {
    const auto& kv = p.swa_kv;
    const bool vec128 = ((kv.head_dim & 7) == 0) &&
                        prep_ptr_aligned16(p.k_chunk) &&
                        prep_ptr_aligned16(p.v_chunk) &&
                        prep_ptr_aligned16(kv.k_base) &&
                        prep_ptr_aligned16(kv.v_base) &&
                        ((kv.slot_stride_elems & 7) == 0) &&
                        ((kv.layer_stride_elems & 7) == 0) &&
                        ((kv.token_stride_elems & 7) == 0) &&
                        ((kv.head_stride_elems & 7) == 0);

    const int64_t units_per_head = vec128 ? (kv.head_dim >> 3) : kv.head_dim;
    const int64_t max_units_per_seq =
        static_cast<int64_t>(kv.window_size) * kv.num_kv_heads * units_per_head;
    const int64_t max_blocks_needed = (max_units_per_seq + 255) / 256;
    const int64_t cap_per_seq =
        std::max<int64_t>(1, (2 * static_cast<int64_t>(kGqaSm120DefaultSms) + p.num_seqs - 1) / p.num_seqs);
    const unsigned int blocks_x = static_cast<unsigned int>(
        std::max<int64_t>(1, std::min<int64_t>(max_blocks_needed, cap_per_seq)));
    const dim3 grid(blocks_x, static_cast<unsigned int>(p.num_seqs));
    const dim3 block(256);
    const bool use_pdl = p.pdl_wait || p.pdl_trigger;

    auto run_vec = [&]<bool kVec128>() {
        auto run = [&]<bool kW, bool kT>() {
            gqa_detail::launch_gqa_kernel(
                gqa_swa_ring_commit_tail_kernel<kVec128, kW, kT>,
                grid, block, 0, stream, use_pdl,
                p.k_chunk, p.v_chunk, p.cu_q_seqlens, p.seq_slot_ids,
                p.seq_kv_lens, p.num_seqs, p.swa_kv);
        };
        if (p.pdl_wait && p.pdl_trigger)       run.template operator()<true, true>();
        else if (p.pdl_wait)                   run.template operator()<true, false>();
        else if (p.pdl_trigger)                run.template operator()<false, true>();
        else                                   run.template operator()<false, false>();
    };
    if (vec128) run_vec.template operator()<true>();
    else        run_vec.template operator()<false>();
}

} // namespace q4::engine::gqa_prep_detail

namespace q4::engine {

void launch_gqa_qkv_prep(const GqaQkvPrepParams& params, cudaStream_t stream) {
    if (params.num_tokens <= 0) return;
    if ((params.k_chunk_out != nullptr) != (params.v_chunk_out != nullptr)) {
        throw std::invalid_argument(
            "launch_gqa_qkv_prep: k_chunk_out and v_chunk_out must both be null or both non-null");
    }
    const bool use_chunk_out =
        (params.k_chunk_out != nullptr && params.v_chunk_out != nullptr);
    if (params.qkv_in == nullptr || params.q_out == nullptr ||
        params.positions == nullptr || (!use_chunk_out && params.slot_ids == nullptr)) {
        throw std::invalid_argument("launch_gqa_qkv_prep: null required pointer");
    }
    if (params.num_q_heads <= 0 || params.num_kv_heads <= 0 ||
        params.head_dim <= 0 || (params.head_dim & 1) != 0) {
        throw std::invalid_argument("launch_gqa_qkv_prep: invalid head geometry");
    }
    switch (params.kv_mode) {
        case GqaKvMode::LocalSwaBf16:
            gqa_prep_detail::dispatch_qkv_prep_pdl<GqaKvMode::LocalSwaBf16>(params, stream);
            break;
        case GqaKvMode::GlobalPagedBf16:
            gqa_prep_detail::dispatch_qkv_prep_pdl<GqaKvMode::GlobalPagedBf16>(params, stream);
            break;
        case GqaKvMode::GlobalPagedNvfp4:
            gqa_prep_detail::dispatch_qkv_prep_pdl<GqaKvMode::GlobalPagedNvfp4>(params, stream);
            break;
        default:
            throw std::invalid_argument("launch_gqa_qkv_prep: unknown GqaKvMode");
    }
}

void launch_gqa_swa_ring_commit_tail(
    const GqaSwaRingCommitTailParams& params, cudaStream_t stream) {
    if (params.num_seqs <= 0) return;
    if (params.k_chunk == nullptr || params.v_chunk == nullptr ||
        params.cu_q_seqlens == nullptr || params.seq_slot_ids == nullptr ||
        params.seq_kv_lens == nullptr ||
        params.swa_kv.k_base == nullptr || params.swa_kv.v_base == nullptr) {
        throw std::invalid_argument(
            "launch_gqa_swa_ring_commit_tail: null required pointer");
    }
    if (params.swa_kv.window_size <= 0 || params.swa_kv.num_kv_heads <= 0 ||
        params.swa_kv.head_dim <= 0) {
        throw std::invalid_argument(
            "launch_gqa_swa_ring_commit_tail: invalid SwaRingKvView geometry");
    }
    gqa_prep_detail::dispatch_swa_ring_commit_tail_pdl(params, stream);
}

} // namespace q4::engine
