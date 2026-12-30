#pragma once

// High-Throughput SM120 (RTX PRO 6000 Blackwell) Paged & SWA GQA Prefill Kernels.
// Included by native/engine/ops/paged_gqa_prefill.cu.
//
// Features:
// - Supports all 3 KV cache modes:
//     * GqaKvMode::LocalSwaBf16     (ring buffer indexed by pos % window_size)
//     * GqaKvMode::GlobalPagedBf16  (paged KV via page_table)
//     * GqaKvMode::GlobalPagedNvfp4 (144 B/head QAT-native unit-scale NVFP4)
// - Variable-length ragged batches (cu_q_seqlens, seq_slot_ids, seq_kv_lens)
//   handling full prompt prefill (kv_len == q_len), incremental/chunked prefill
//   (kv_len > q_len), and empty sequences (q_len == 0).
// - SM120a Tensor Core FlashAttention fast paths for head_dim == 128 && gqa_group == 16:
//     * 8-warp (Br=8, Bc=64) Global BF16 & NVFP4 + optional Split-KV prefill
//     * 4-warp (Br=4, Bc=64) staggered-ahead FP16-MMA Global NVFP4 prefill
//     * 4-warp (Br=4, Bc=64) cp.async BF16 prefill (SWA & small-M Global BF16)
//   (strict FP32 accumulation, XOR-swizzled SMEM, hoisted page-table lookups).
// - General fallback kernels for arbitrary (num_q_heads, num_kv_heads, head_dim)
//   and unaligned page_tokens/window_size, with fast paths for D in {64, 128, 256}.
// - Fused Gated Attention epilogue (Sigmoid / SiLU) in strict FP32.
// - Full SM120 PDL support (pdl_wait / pdl_trigger on all exit paths).
// - Strictly satisfies SASS red lines: STACK:0, LOCAL:0, LDL/STL:0, STG.E.EF:0, TF32:0.

#include "engine/ops/paged_gqa_attn_common.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace q4::engine::gqa_prefill_detail {

using BF16 = __nv_bfloat16;
using Word = uint32_t;

static_assert(kGqaNvfp4KDataOffset == 0, "NVFP4 K data must start at offset 0");
static_assert(kGqaNvfp4VDataOffset == 64, "NVFP4 V data must start at offset 64");
static_assert(kGqaNvfp4KScaleOffset == 128, "NVFP4 K scale must start at offset 128");
static_assert(kGqaNvfp4VScaleOffset == 136, "NVFP4 V scale must start at offset 136");
static_assert(kGqaNvfp4EntryBytes == 144, "NVFP4 entry must be 144 bytes (16B aligned)");

__device__ __forceinline__ int32_t dmin(int32_t a, int32_t b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ int32_t dmax(int32_t a, int32_t b) {
    return (a > b) ? a : b;
}

// ============================================================================
// Warp Row-Group Reduction Helpers
// ============================================================================
__device__ __forceinline__ float row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float row4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

// ============================================================================
// Hoisted Per-Tile KV Row Base Resolution (Handles Arbitrary page_tokens / window_size)
// ============================================================================
struct Bf16TileKvLocator {
    const BF16* k_base0 = nullptr;
    const BF16* v_base0 = nullptr;
    const BF16* k_base1 = nullptr;
    const BF16* v_base1 = nullptr;
    int64_t token_stride = 0;
    int32_t off0 = 0;
    int32_t split_row = 0; // rows < split_row use base0 + (off0 + r)*stride; else base1 + (r - split_row)*stride
    bool fast_path = false;
};

__device__ __forceinline__ Bf16TileKvLocator make_swa_bf16_locator(
    const SwaRingKvView& kv, int32_t slot, int32_t kvh, int32_t k_base, int32_t tile_len) {
    Bf16TileKvLocator loc{};
    const int64_t base_off = static_cast<int64_t>(slot) * kv.slot_stride_elems +
                             static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                             static_cast<int64_t>(kvh) * kv.head_stride_elems;
    loc.k_base0 = static_cast<const BF16*>(kv.k_base) + base_off;
    loc.v_base0 = static_cast<const BF16*>(kv.v_base) + base_off;
    loc.k_base1 = loc.k_base0;
    loc.v_base1 = loc.v_base0;
    loc.token_stride = kv.token_stride_elems;
    if (tile_len <= kv.window_size) {
        const int32_t ring0 = k_base % kv.window_size;
        loc.off0 = ring0;
        loc.split_row = kv.window_size - ring0;
        loc.fast_path = true;
    } else {
        loc.fast_path = false;
    }
    return loc;
}

__device__ __forceinline__ Bf16TileKvLocator make_paged_bf16_locator(
    const PagedBf16KvView& kv, int32_t slot, int32_t kvh, int32_t k_base, int32_t tile_len) {
    Bf16TileKvLocator loc{};
    loc.token_stride = kv.token_stride_elems;
    if (tile_len <= kv.page_tokens) {
        const int32_t pt = kv.page_tokens;
        const int32_t lp0 = (pt == 256) ? (k_base >> 8) : (k_base / pt);
        const int32_t off0 = k_base - lp0 * pt;
        const int32_t phys0 =
            __ldg(&kv.page_table[static_cast<int64_t>(slot) * kv.max_pages_per_seq + lp0]);
        const int64_t head_layer_off = static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                                       static_cast<int64_t>(kvh) * kv.head_stride_elems;
        const int64_t off_p0 = static_cast<int64_t>(phys0) * kv.page_stride_elems + head_layer_off;
        loc.k_base0 = static_cast<const BF16*>(kv.k_base) + off_p0;
        loc.v_base0 = static_cast<const BF16*>(kv.v_base) + off_p0;
        loc.off0 = off0;
        loc.split_row = pt - off0;
        if (off0 + tile_len > pt) {
            const int32_t phys1 =
                __ldg(&kv.page_table[static_cast<int64_t>(slot) * kv.max_pages_per_seq + (lp0 + 1)]);
            const int64_t off_p1 = static_cast<int64_t>(phys1) * kv.page_stride_elems + head_layer_off;
            loc.k_base1 = static_cast<const BF16*>(kv.k_base) + off_p1;
            loc.v_base1 = static_cast<const BF16*>(kv.v_base) + off_p1;
        } else {
            loc.k_base1 = loc.k_base0;
            loc.v_base1 = loc.v_base0;
        }
        loc.fast_path = true;
    } else {
        loc.fast_path = false;
    }
    return loc;
}

template <GqaKvMode kKvMode>
__device__ __forceinline__ Bf16TileKvLocator make_bf16_tile_locator(
    const GqaPrefillParams& params, int32_t slot, int32_t kvh, int32_t k_base, int32_t tile_len) {
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        return make_swa_bf16_locator(params.swa_kv, slot, kvh, k_base, tile_len);
    } else {
        return make_paged_bf16_locator(params.paged_bf16_kv, slot, kvh, k_base, tile_len);
    }
}

template <GqaKvMode kKvMode>
__device__ __forceinline__ const BF16* resolve_bf16_row_ptr(
    const GqaPrefillParams& params,
    const Bf16TileKvLocator& loc,
    int32_t slot,
    int32_t kvh,
    int32_t k_base,
    int32_t row,
    bool is_v) {
    if (loc.fast_path) {
        if (row < loc.split_row) {
            const BF16* base = is_v ? loc.v_base0 : loc.k_base0;
            return base + static_cast<int64_t>(loc.off0 + row) * loc.token_stride;
        } else {
            const BF16* base = is_v ? loc.v_base1 : loc.k_base1;
            return base + static_cast<int64_t>(row - loc.split_row) * loc.token_stride;
        }
    }
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        return is_v ? gqa_detail::swa_v_ptr(params.swa_kv, slot, k_base + row, kvh)
                    : gqa_detail::swa_k_ptr(params.swa_kv, slot, k_base + row, kvh);
    } else {
        return is_v ? gqa_detail::paged_bf16_v_ptr(params.paged_bf16_kv, slot, k_base + row, kvh)
                    : gqa_detail::paged_bf16_k_ptr(params.paged_bf16_kv, slot, k_base + row, kvh);
    }
}

struct Nvfp4TileKvLocator {
    const uint8_t* base0 = nullptr;
    const uint8_t* base1 = nullptr;
    int64_t token_stride = 0;
    int32_t off0 = 0;
    int32_t split_row = 0;
    bool fast_path = false;
};

__device__ __forceinline__ Nvfp4TileKvLocator make_paged_nvfp4_locator(
    const PagedNvfp4KvView& kv, int32_t slot, int32_t kvh, int32_t k_base, int32_t tile_len) {
    Nvfp4TileKvLocator loc{};
    loc.token_stride = kv.token_stride_bytes;
    if (tile_len <= kv.page_tokens) {
        const int32_t lp0 = k_base / kv.page_tokens;
        const int32_t off0 = k_base - lp0 * kv.page_tokens;
        const int32_t phys0 = kv.page_table[static_cast<int64_t>(slot) * kv.max_pages_per_seq + lp0];
        const int64_t head_layer_off = static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_bytes +
                                       static_cast<int64_t>(kvh) * kv.head_stride_bytes;
        loc.base0 = kv.kv_base + static_cast<int64_t>(phys0) * kv.page_stride_bytes + head_layer_off;
        loc.off0 = off0;
        loc.split_row = kv.page_tokens - off0;
        if (off0 + tile_len > kv.page_tokens) {
            const int32_t phys1 =
                kv.page_table[static_cast<int64_t>(slot) * kv.max_pages_per_seq + (lp0 + 1)];
            loc.base1 =
                kv.kv_base + static_cast<int64_t>(phys1) * kv.page_stride_bytes + head_layer_off;
        } else {
            loc.base1 = loc.base0;
        }
        loc.fast_path = true;
    } else {
        loc.fast_path = false;
    }
    return loc;
}

__device__ __forceinline__ const uint8_t* resolve_nvfp4_row_ptr(
    const PagedNvfp4KvView& kv,
    const Nvfp4TileKvLocator& loc,
    int32_t slot,
    int32_t kvh,
    int32_t k_base,
    int32_t row) {
    if (loc.fast_path) {
        if (row < loc.split_row) {
            return loc.base0 + static_cast<int64_t>(loc.off0 + row) * loc.token_stride;
        } else {
            return loc.base1 + static_cast<int64_t>(row - loc.split_row) * loc.token_stride;
        }
    }
    return gqa_detail::paged_nvfp4_entry_ptr(kv, slot, k_base + row, kvh);
}

// ============================================================================
// General Fallback Kernel (Specialized for head_dim in {64, 128, 256})
// Supports ANY num_q_heads / num_kv_heads (any gqa_group >= 1) and all 3 KV modes.
//
// Geometry:
//   - grid  = (ceil(max_q_len / 4), num_q_heads, num_seqs)
//   - block = 128 threads = 4 warps (Br = 4 query tokens / CTA, 1 warp / token)
//   - Bc = 16 KV tokens cooperatively loaded into SMEM by all 4 warps (4x KV reuse)
//   - 4-key grouped online softmax update in strict FP32; zero local arrays / spills.
// ============================================================================
template <GqaKvMode kKvMode, int kHeadDim>
__global__ __launch_bounds__(128, 4) void gqa_prefill_general_d_kernel(
    GqaPrefillParams params) {
    static_assert(kHeadDim == 64 || kHeadDim == 128 || kHeadDim == 256,
                  "kHeadDim must be 64, 128, or 256");
    static_assert(kKvMode != GqaKvMode::GlobalPagedNvfp4 || kHeadDim == 128,
                  "GlobalPagedNvfp4 requires head_dim == 128");

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t qh = static_cast<int32_t>(blockIdx.y);
    const int32_t q_tile_start = static_cast<int32_t>(blockIdx.x) * 4;

    const int32_t q_start = params.cu_q_seqlens[seq_idx];
    const int32_t q_end = params.cu_q_seqlens[seq_idx + 1];
    const int32_t q_len = q_end - q_start;

    if (q_len <= 0 || q_tile_start >= q_len) {
        if (params.pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        return;
    }

    const int32_t gqa_group = params.num_q_heads / params.num_kv_heads;
    const int32_t kvh = qh / gqa_group;
    const int32_t kv_len = params.seq_kv_lens[seq_idx];
    const int32_t slot = params.seq_slot_ids[seq_idx];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;

    alignas(16) __shared__ BF16 s_k[16][kHeadDim];
    alignas(16) __shared__ BF16 s_v[16][kHeadDim];

    const int32_t seq_start_pos = kv_len - q_len;
    const int32_t qi = q_tile_start + warp_id;
    const bool warp_active = (qi < q_len);
    const int32_t tok_idx = q_start + qi;
    const int32_t q_pos = seq_start_pos + qi;
    const int32_t k_start_w =
        (params.sliding_window > 0) ? dmax(0, q_pos - params.sliding_window + 1) : 0;
    const int32_t k_end_w = dmax(0, dmin(kv_len, q_pos + 1));

    const int32_t qi_max = dmin(q_tile_start + 3, q_len - 1);
    const int32_t q_pos_min = seq_start_pos + q_tile_start;
    const int32_t q_pos_max = seq_start_pos + qi_max;
    const int32_t cta_k_start =
        (params.sliding_window > 0) ? dmax(0, q_pos_min - params.sliding_window + 1) : 0;
    const int32_t cta_k_end = dmax(0, dmin(kv_len, q_pos_max + 1));

    constexpr int kPairsPerLane = kHeadDim / 64; // 1, 2, or 4
    float q0[kPairsPerLane];
    float q1[kPairsPerLane];
    float o0[kPairsPerLane];
    float o1[kPairsPerLane];

    #pragma unroll
    for (int i = 0; i < kPairsPerLane; ++i) {
        q0[i] = 0.0f;
        q1[i] = 0.0f;
        o0[i] = 0.0f;
        o1[i] = 0.0f;
    }

    if (warp_active) {
        const BF16* q_ptr =
            params.q + (static_cast<int64_t>(tok_idx) * params.num_q_heads + qh) * kHeadDim;
        #pragma unroll
        for (int i = 0; i < kPairsPerLane; ++i) {
            const __nv_bfloat162 qv =
                *reinterpret_cast<const __nv_bfloat162*>(q_ptr + i * 64 + lane * 2);
            const float2 qf = __bfloat1622float2(qv);
            q0[i] = qf.x;
            q1[i] = qf.y;
        }
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const float scale_log2e = params.attn_scale * gqa_detail::kLog2E;

    for (int32_t k_base = cta_k_start; k_base < cta_k_end; k_base += 16) {
        const int32_t tile_len = dmin(16, cta_k_end - k_base);

        // Cooperative 16 x kHeadDim K & V load into SMEM.
        if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
            // 128 threads: tid 0..63 -> K (16 rows x 4 chunks), tid 64..127 -> V (16 rows x 4 chunks)
            const Nvfp4TileKvLocator loc =
                make_paged_nvfp4_locator(params.paged_nvfp4_kv, slot, kvh, k_base, tile_len);
            const int32_t is_v = tid >> 6;
            const int32_t row = (tid & 63) >> 2;
            const int32_t chunk = tid & 3;
            BF16 (*dst_smem)[kHeadDim] = is_v ? s_v : s_k;
            if (row < tile_len) {
                const uint8_t* entry =
                    resolve_nvfp4_row_ptr(params.paged_nvfp4_kv, loc, slot, kvh, k_base, row);
                const int32_t data_off = is_v ? kGqaNvfp4VDataOffset : kGqaNvfp4KDataOffset;
                const int32_t scale_off = is_v ? kGqaNvfp4VScaleOffset : kGqaNvfp4KScaleOffset;
                const uint4 pk = gqa_detail::ld_global_na_en_u4(entry + data_off + chunk * 16);
                const uint2 sc = gqa_detail::ld_global_na_en_u2(entry + scale_off);
                const uint32_t sf_w = (chunk < 2) ? sc.x : sc.y;
                const uint32_t shift = static_cast<uint32_t>(chunk & 1) * 16u;
                const uint8_t sf0 = static_cast<uint8_t>((sf_w >> shift) & 0xFFu);
                const uint8_t sf1 = static_cast<uint8_t>((sf_w >> (shift + 8u)) & 0xFFu);
                uint4 bf16_u4[4];
                gqa_detail::dequant_nvfp4_32_to_bf16(pk, sf0, sf1, bf16_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    *reinterpret_cast<uint4*>(&dst_smem[row][(chunk * 4 + i) * 8]) = bf16_u4[i];
                }
            }
        } else {
            const bool use_chunk =
                (kKvMode == GqaKvMode::LocalSwaBf16) &&
                (params.k_chunk != nullptr) && (params.v_chunk != nullptr);
            const bool need_ring_loc = !(use_chunk && (k_base >= seq_start_pos));
            const Bf16TileKvLocator loc = need_ring_loc
                ? make_bf16_tile_locator<kKvMode>(params, slot, kvh, k_base, tile_len)
                : Bf16TileKvLocator{};
            constexpr int kChunksPerRow = kHeadDim / 8; // 8, 16, or 32
            constexpr int kRowsPerStep = 64 / kChunksPerRow;
            constexpr int kLoadSteps = 16 / kRowsPerStep;
            const int32_t is_v = tid >> 6;
            const int32_t local_tid = tid & 63;
            const int32_t row_in_step = local_tid / kChunksPerRow;
            const int32_t c8 = local_tid % kChunksPerRow;
            BF16 (*dst_smem)[kHeadDim] = is_v ? s_v : s_k;
            #pragma unroll
            for (int step = 0; step < kLoadSteps; ++step) {
                const int32_t row = step * kRowsPerStep + row_in_step;
                if (row < tile_len) {
                    const BF16* src = nullptr;
                    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
                        const int32_t k_pos = k_base + row;
                        if (use_chunk && k_pos >= seq_start_pos) {
                            const int64_t chunk_tok =
                                static_cast<int64_t>(q_start) + (k_pos - seq_start_pos);
                            const int64_t off =
                                (chunk_tok * params.num_kv_heads + kvh) * kHeadDim;
                            src = (is_v ? params.v_chunk : params.k_chunk) + off;
                        } else {
                            src = resolve_bf16_row_ptr<kKvMode>(
                                params, loc, slot, kvh, k_base, row, is_v != 0);
                        }
                    } else {
                        src = resolve_bf16_row_ptr<kKvMode>(
                            params, loc, slot, kvh, k_base, row, is_v != 0);
                    }
                    *reinterpret_cast<uint4*>(&dst_smem[row][c8 * 8]) =
                        gqa_detail::ld_global_na_en_u4(src + c8 * 8);
                }
            }
        }
        __syncthreads();

        const bool warp_has_any =
            warp_active && (k_base < k_end_w) && (k_base + tile_len > k_start_w);

        if (warp_has_any) {
            auto compute_score = [&](int32_t r) -> float {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < kPairsPerLane; ++i) {
                    const __nv_bfloat162 kv =
                        *reinterpret_cast<const __nv_bfloat162*>(&s_k[r][i * 64 + lane * 2]);
                    const float2 kf = __bfloat1622float2(kv);
                    dot = fmaf(q0[i], kf.x, fmaf(q1[i], kf.y, dot));
                }
                return gqa_detail::warp_sum(dot) * scale_log2e;
            };

            // Process 4 keys per online-softmax update (zero local arrays, 4x fewer rescalings).
            for (int32_t r0 = 0; r0 < tile_len; r0 += 4) {
                const int32_t kp0 = k_base + r0;
                const bool v0 = (r0 + 0 < tile_len) && (kp0 + 0 >= k_start_w) && (kp0 + 0 < k_end_w);
                const bool v1 = (r0 + 1 < tile_len) && (kp0 + 1 >= k_start_w) && (kp0 + 1 < k_end_w);
                const bool v2 = (r0 + 2 < tile_len) && (kp0 + 2 >= k_start_w) && (kp0 + 2 < k_end_w);
                const bool v3 = (r0 + 3 < tile_len) && (kp0 + 3 >= k_start_w) && (kp0 + 3 < k_end_w);

                if (!(v0 || v1 || v2 || v3)) {
                    continue;
                }

                const float s0 = v0 ? compute_score(r0 + 0) : -INFINITY;
                const float s1 = v1 ? compute_score(r0 + 1) : -INFINITY;
                const float s2 = v2 ? compute_score(r0 + 2) : -INFINITY;
                const float s3 = v3 ? compute_score(r0 + 3) : -INFINITY;

                const float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                const float m_new = fmaxf(m_max, m_blk);
                const float alpha =
                    (l_sum > 0.0f) ? gqa_detail::ex2_approx_ftz_f32(m_max - m_new) : 0.0f;

                const float p0 = v0 ? gqa_detail::ex2_approx_ftz_f32(s0 - m_new) : 0.0f;
                const float p1 = v1 ? gqa_detail::ex2_approx_ftz_f32(s1 - m_new) : 0.0f;
                const float p2 = v2 ? gqa_detail::ex2_approx_ftz_f32(s2 - m_new) : 0.0f;
                const float p3 = v3 ? gqa_detail::ex2_approx_ftz_f32(s3 - m_new) : 0.0f;

                l_sum = fmaf(l_sum, alpha, (p0 + p1) + (p2 + p3));
                m_max = m_new;

                #pragma unroll
                for (int i = 0; i < kPairsPerLane; ++i) {
                    o0[i] *= alpha;
                    o1[i] *= alpha;
                    const int32_t d = i * 64 + lane * 2;
                    if (v0) {
                        const float2 vf =
                            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 0][d]));
                        o0[i] = fmaf(p0, vf.x, o0[i]);
                        o1[i] = fmaf(p0, vf.y, o1[i]);
                    }
                    if (v1) {
                        const float2 vf =
                            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 1][d]));
                        o0[i] = fmaf(p1, vf.x, o0[i]);
                        o1[i] = fmaf(p1, vf.y, o1[i]);
                    }
                    if (v2) {
                        const float2 vf =
                            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 2][d]));
                        o0[i] = fmaf(p2, vf.x, o0[i]);
                        o1[i] = fmaf(p2, vf.y, o1[i]);
                    }
                    if (v3) {
                        const float2 vf =
                            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 3][d]));
                        o0[i] = fmaf(p3, vf.x, o0[i]);
                        o1[i] = fmaf(p3, vf.y, o1[i]);
                    }
                }
            }
        }

        __syncthreads();
    }

    if (params.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }

    if (!warp_active) {
        return;
    }

    float inv_l = 0.0f;
    if (l_sum > 0.0f) {
        if (params.attn_sinks != nullptr) {
            const float sink_log2 =
                __bfloat162float(params.attn_sinks[qh]) * gqa_detail::kLog2E;
            const float m_final = fmaxf(m_max, sink_log2);
            const float w_kv = gqa_detail::ex2_approx_ftz_f32(m_max - m_final);
            const float w_sink = gqa_detail::ex2_approx_ftz_f32(sink_log2 - m_final);
            const float l_final = fmaf(l_sum, w_kv, w_sink);
            inv_l = w_kv * gqa_detail::fast_rcp_pos_f32(l_final);
        } else {
            inv_l = gqa_detail::fast_rcp_pos_f32(l_sum);
        }
    }
    BF16* out_ptr =
        params.out + (static_cast<int64_t>(tok_idx) * params.num_q_heads + qh) * kHeadDim;
    const bool has_gate = (params.gate != nullptr) && (params.gate_act != GqaGateActivation::None);
    const BF16* gate_ptr =
        has_gate ? (params.gate + static_cast<int64_t>(tok_idx) * params.gate_row_stride +
                    static_cast<int64_t>(qh) * kHeadDim)
                 : nullptr;
    const bool gate_aligned_4b = has_gate && ((reinterpret_cast<uintptr_t>(gate_ptr) & 3u) == 0u);

    #pragma unroll
    for (int i = 0; i < kPairsPerLane; ++i) {
        const int32_t d = i * 64 + lane * 2;
        float val0 = o0[i] * inv_l;
        float val1 = o1[i] * inv_l;
        if (has_gate) {
            float g0f, g1f;
            if (gate_aligned_4b) {
                const float2 gf =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate_ptr + d));
                g0f = gf.x;
                g1f = gf.y;
            } else {
                g0f = __bfloat162float(gate_ptr[d]);
                g1f = __bfloat162float(gate_ptr[d + 1]);
            }
            val0 *= gqa_detail::apply_gate_act_dev(g0f, params.gate_act);
            val1 *= gqa_detail::apply_gate_act_dev(g1f, params.gate_act);
        }
        *reinterpret_cast<__nv_bfloat162*>(out_ptr + d) = __floats2bfloat162_rn(val0, val1);
    }
}

// ============================================================================
// Arbitrary head_dim Dynamic Fallback Kernel (LocalSwaBf16 & GlobalPagedBf16)
// Uses dynamic SMEM for FP32 output accumulator (zero local arrays, any head_dim).
// ============================================================================
template <GqaKvMode kKvMode>
__global__ __launch_bounds__(128, 4) void gqa_prefill_dynamic_d_kernel(
    GqaPrefillParams params) {
    static_assert(kKvMode != GqaKvMode::GlobalPagedNvfp4,
                  "GlobalPagedNvfp4 requires head_dim == 128");

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
    const int32_t qh = static_cast<int32_t>(blockIdx.y);
    const int32_t q_tile_start = static_cast<int32_t>(blockIdx.x) * 4;

    const int32_t q_start = params.cu_q_seqlens[seq_idx];
    const int32_t q_end = params.cu_q_seqlens[seq_idx + 1];
    const int32_t q_len = q_end - q_start;

    if (q_len <= 0 || q_tile_start >= q_len) {
        if (params.pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        return;
    }

    const int32_t head_dim = params.head_dim;
    const int32_t gqa_group = params.num_q_heads / params.num_kv_heads;
    const int32_t kvh = qh / gqa_group;
    const int32_t kv_len = params.seq_kv_lens[seq_idx];
    const int32_t slot = params.seq_slot_ids[seq_idx];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;

    extern __shared__ float dyn_s_out[];
    float* s_o = dyn_s_out + static_cast<size_t>(warp_id) * head_dim;

    const int32_t qi = q_tile_start + warp_id;
    const bool warp_active = (qi < q_len);
    const int32_t tok_idx = q_start + qi;
    const int32_t seq_start_pos = kv_len - q_len;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    if (warp_active) {
        const int32_t q_pos = seq_start_pos + qi;
        const int32_t k_start_w =
            (params.sliding_window > 0) ? dmax(0, q_pos - params.sliding_window + 1) : 0;
        const int32_t k_end_w = dmax(0, dmin(kv_len, q_pos + 1));

        for (int32_t d = lane; d < head_dim; d += 32) {
            s_o[d] = 0.0f;
        }

        const BF16* q_ptr =
            params.q + (static_cast<int64_t>(tok_idx) * params.num_q_heads + qh) * head_dim;

        const float scale_log2e = params.attn_scale * gqa_detail::kLog2E;

        for (int32_t k_pos = k_start_w; k_pos < k_end_w; ++k_pos) {
            const BF16* k_ptr = nullptr;
            const BF16* v_ptr = nullptr;
            if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
                const bool use_chunk = (params.k_chunk != nullptr) && (params.v_chunk != nullptr);
                if (use_chunk && k_pos >= seq_start_pos) {
                    const int64_t chunk_tok =
                        static_cast<int64_t>(q_start) + (k_pos - seq_start_pos);
                    const int64_t off = (chunk_tok * params.num_kv_heads + kvh) * head_dim;
                    k_ptr = params.k_chunk + off;
                    v_ptr = params.v_chunk + off;
                } else {
                    k_ptr = gqa_detail::swa_k_ptr(params.swa_kv, slot, k_pos, kvh);
                    v_ptr = gqa_detail::swa_v_ptr(params.swa_kv, slot, k_pos, kvh);
                }
            } else {
                k_ptr = gqa_detail::paged_bf16_k_ptr(params.paged_bf16_kv, slot, k_pos, kvh);
                v_ptr = gqa_detail::paged_bf16_v_ptr(params.paged_bf16_kv, slot, k_pos, kvh);
            }

            float dot = 0.0f;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dot = fmaf(__bfloat162float(q_ptr[d]), __bfloat162float(k_ptr[d]), dot);
            }
            dot = gqa_detail::warp_sum(dot) * scale_log2e;

            const float m_new = fmaxf(m_max, dot);
            const float alpha =
                (l_sum > 0.0f) ? gqa_detail::ex2_approx_ftz_f32(m_max - m_new) : 0.0f;
            const float p = gqa_detail::ex2_approx_ftz_f32(dot - m_new);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = m_new;

            for (int32_t d = lane; d < head_dim; d += 32) {
                s_o[d] = fmaf(s_o[d], alpha, p * __bfloat162float(v_ptr[d]));
            }
        }
    }

    if (params.pdl_trigger) {
        __syncthreads();
        gqa_detail::pdl_trigger_launch();
    }

    if (warp_active) {
        float inv_l = 0.0f;
        if (l_sum > 0.0f) {
            if (params.attn_sinks != nullptr) {
                const float sink_log2 =
                    __bfloat162float(params.attn_sinks[qh]) * gqa_detail::kLog2E;
                const float m_final = fmaxf(m_max, sink_log2);
                const float w_kv = gqa_detail::ex2_approx_ftz_f32(m_max - m_final);
                const float w_sink = gqa_detail::ex2_approx_ftz_f32(sink_log2 - m_final);
                const float l_final = fmaf(l_sum, w_kv, w_sink);
                inv_l = w_kv * gqa_detail::fast_rcp_pos_f32(l_final);
            } else {
                inv_l = gqa_detail::fast_rcp_pos_f32(l_sum);
            }
        }
        BF16* out_ptr =
            params.out + (static_cast<int64_t>(tok_idx) * params.num_q_heads + qh) * head_dim;
        const bool has_gate =
            (params.gate != nullptr) && (params.gate_act != GqaGateActivation::None);
        const BF16* gate_ptr =
            has_gate ? (params.gate + static_cast<int64_t>(tok_idx) * params.gate_row_stride +
                        static_cast<int64_t>(qh) * head_dim)
                     : nullptr;

        for (int32_t d = lane; d < head_dim; d += 32) {
            float val = s_o[d] * inv_l;
            if (has_gate) {
                val *= gqa_detail::apply_gate_act_dev(__bfloat162float(gate_ptr[d]), params.gate_act);
            }
            out_ptr[d] = __float2bfloat16(val);
        }
    }
}

// ============================================================================
// High-Throughput SM120 Grouped FlashAttention Prefill Fast Path (D=64, GQA=8)
//
// Geometry:
//   - grid  = (ceil(max_q_len / 4), num_seqs, num_kv_heads)
//   - block = 256 threads = 8 warps (1 warp per Q head qh = kvh * 8 + warp_id)
//   - BR = 4 query tokens x 8 Q heads = 32x KV reuse per cooperative 32-token tile
//   - 8 KiB SMEM (s_k[32][64] + s_v[32][64]), zero bank conflicts, scalar FP32 state
//     (zero register arrays, zero register spills, strict FP32 accumulation).
//   - Supports LocalSwaBf16 (ring + optional contiguous k_chunk/v_chunk split at
//     seq_start_pos = kv_len - q_len) and GlobalPagedBf16 (hoisted page lookup),
//     plus optional per-head learnable attention sinks folded in the epilogue.
// ============================================================================
template <bool kCheckMask>
__device__ __forceinline__ void g8_d64_update_q_row_4keys(
    float q0,
    float q1,
    float& o0,
    float& o1,
    float& m_max,
    float& l_sum,
    float2 k0,
    float2 k1,
    float2 k2,
    float2 k3,
    float2 v0,
    float2 v1,
    float2 v2,
    float2 v3,
    bool ok0,
    bool ok1,
    bool ok2,
    bool ok3,
    float scale_log2e) {
    if constexpr (kCheckMask) {
        if (!(ok0 || ok1 || ok2 || ok3)) {
            return;
        }
    } else {
        (void)ok0;
        (void)ok1;
        (void)ok2;
        (void)ok3;
    }

    const float s0 = (!kCheckMask || ok0)
        ? (gqa_detail::warp_sum(fmaf(q0, k0.x, q1 * k0.y)) * scale_log2e)
        : -INFINITY;
    const float s1 = (!kCheckMask || ok1)
        ? (gqa_detail::warp_sum(fmaf(q0, k1.x, q1 * k1.y)) * scale_log2e)
        : -INFINITY;
    const float s2 = (!kCheckMask || ok2)
        ? (gqa_detail::warp_sum(fmaf(q0, k2.x, q1 * k2.y)) * scale_log2e)
        : -INFINITY;
    const float s3 = (!kCheckMask || ok3)
        ? (gqa_detail::warp_sum(fmaf(q0, k3.x, q1 * k3.y)) * scale_log2e)
        : -INFINITY;

    const float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
    const float m_new = fmaxf(m_max, m_blk);
    const float alpha =
        (l_sum > 0.0f) ? gqa_detail::ex2_approx_ftz_f32(m_max - m_new) : 0.0f;

    const float p0 = (!kCheckMask || ok0) ? gqa_detail::ex2_approx_ftz_f32(s0 - m_new) : 0.0f;
    const float p1 = (!kCheckMask || ok1) ? gqa_detail::ex2_approx_ftz_f32(s1 - m_new) : 0.0f;
    const float p2 = (!kCheckMask || ok2) ? gqa_detail::ex2_approx_ftz_f32(s2 - m_new) : 0.0f;
    const float p3 = (!kCheckMask || ok3) ? gqa_detail::ex2_approx_ftz_f32(s3 - m_new) : 0.0f;

    l_sum = fmaf(l_sum, alpha, (p0 + p1) + (p2 + p3));
    m_max = m_new;

    o0 *= alpha;
    o1 *= alpha;
    if constexpr (kCheckMask) {
        if (ok0) {
            o0 = fmaf(p0, v0.x, o0);
            o1 = fmaf(p0, v0.y, o1);
        }
        if (ok1) {
            o0 = fmaf(p1, v1.x, o0);
            o1 = fmaf(p1, v1.y, o1);
        }
        if (ok2) {
            o0 = fmaf(p2, v2.x, o0);
            o1 = fmaf(p2, v2.y, o1);
        }
        if (ok3) {
            o0 = fmaf(p3, v3.x, o0);
            o1 = fmaf(p3, v3.y, o1);
        }
    } else {
        o0 = fmaf(p3, v3.x, fmaf(p2, v2.x, fmaf(p1, v1.x, fmaf(p0, v0.x, o0))));
        o1 = fmaf(p3, v3.y, fmaf(p2, v2.y, fmaf(p1, v1.y, fmaf(p0, v0.y, o1))));
    }
}

template <GqaKvMode kKvMode, bool kHasSinks>
__global__ __launch_bounds__(256, 2) void gqa_prefill_g8_d64_kernel(
    GqaPrefillParams params) {
    static_assert(kKvMode == GqaKvMode::LocalSwaBf16 || kKvMode == GqaKvMode::GlobalPagedBf16,
                  "gqa_prefill_g8_d64_kernel supports BF16 KV modes only");
    constexpr int32_t kTileKv = 32;

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int32_t seq_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t kvh = static_cast<int32_t>(blockIdx.z);
    const int32_t q_start = __ldg(&params.cu_q_seqlens[seq_idx]);
    const int32_t q_end = __ldg(&params.cu_q_seqlens[seq_idx + 1]);
    const int32_t q_len = q_end - q_start;
    const int32_t num_seq_tiles = (q_len + 3) >> 2;

    if (q_len <= 0 || static_cast<int32_t>(blockIdx.x) >= num_seq_tiles) {
        if (params.pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        return;
    }

    // Reverse tile schedule launches the longest causal tiles first to reduce tail wave skew.
    const int32_t tile_idx = (num_seq_tiles - 1) - static_cast<int32_t>(blockIdx.x);
    const int32_t q_tile_start = tile_idx * 4;
    const int32_t rows_in_tile = dmin(4, q_len - q_tile_start);

    const int32_t kv_len = __ldg(&params.seq_kv_lens[seq_idx]);
    const int32_t slot = __ldg(&params.seq_slot_ids[seq_idx]);
    const int32_t seq_start_pos = kv_len - q_len;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t qh = kvh * 8 + warp_id;

    // Exact per-row visible KV range [k_start_r, k_end_r).
    const int32_t q_pos_0 = seq_start_pos + q_tile_start;
    const int32_t q_pos_1 = q_pos_0 + 1;
    const int32_t q_pos_2 = q_pos_0 + 2;
    const int32_t q_pos_3 = q_pos_0 + 3;

    const int32_t k_end_0 = (kv_len > 0 && q_pos_0 >= 0) ? dmin(kv_len, q_pos_0 + 1) : 0;
    const int32_t k_end_1 =
        (rows_in_tile > 1 && kv_len > 0 && q_pos_1 >= 0) ? dmin(kv_len, q_pos_1 + 1) : 0;
    const int32_t k_end_2 =
        (rows_in_tile > 2 && kv_len > 0 && q_pos_2 >= 0) ? dmin(kv_len, q_pos_2 + 1) : 0;
    const int32_t k_end_3 =
        (rows_in_tile > 3 && kv_len > 0 && q_pos_3 >= 0) ? dmin(kv_len, q_pos_3 + 1) : 0;

    int32_t k_start_0 =
        (params.sliding_window > 0) ? dmax(0, q_pos_0 - params.sliding_window + 1) : 0;
    int32_t k_start_1 =
        (params.sliding_window > 0) ? dmax(0, q_pos_1 - params.sliding_window + 1) : 0;
    int32_t k_start_2 =
        (params.sliding_window > 0) ? dmax(0, q_pos_2 - params.sliding_window + 1) : 0;
    int32_t k_start_3 =
        (params.sliding_window > 0) ? dmax(0, q_pos_3 - params.sliding_window + 1) : 0;
    if (k_start_0 > k_end_0) k_start_0 = k_end_0;
    if (k_start_1 > k_end_1) k_start_1 = k_end_1;
    if (k_start_2 > k_end_2) k_start_2 = k_end_2;
    if (k_start_3 > k_end_3) k_start_3 = k_end_3;

    const int32_t q_pos_last = q_pos_0 + (rows_in_tile - 1);
    const int32_t cta_k_end = (kv_len > 0 && q_pos_last >= 0) ? dmin(kv_len, q_pos_last + 1) : 0;
    int32_t cta_k_start =
        (params.sliding_window > 0) ? dmax(0, q_pos_0 - params.sliding_window + 1) : 0;
    if (cta_k_start > cta_k_end) cta_k_start = cta_k_end;

    const int32_t all_k_start =
        (params.sliding_window > 0) ? dmax(0, q_pos_last - params.sliding_window + 1) : 0;
    const int32_t all_k_end = k_end_0;

    // Load up to 4 query tokens for this warp's Q head into scalar registers.
    float q0_0 = 0.0f, q0_1 = 0.0f;
    float q1_0 = 0.0f, q1_1 = 0.0f;
    float q2_0 = 0.0f, q2_1 = 0.0f;
    float q3_0 = 0.0f, q3_1 = 0.0f;
    const int64_t q_row_stride = static_cast<int64_t>(params.num_q_heads) * 64;
    const BF16* q_head_base =
        params.q + (static_cast<int64_t>(q_start + q_tile_start) * params.num_q_heads + qh) * 64 +
        lane * 2;
    {
        const float2 f0 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_head_base));
        q0_0 = f0.x;
        q0_1 = f0.y;
        if (rows_in_tile > 1) {
            const float2 f1 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(q_head_base + q_row_stride));
            q1_0 = f1.x;
            q1_1 = f1.y;
        }
        if (rows_in_tile > 2) {
            const float2 f2 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(q_head_base + 2 * q_row_stride));
            q2_0 = f2.x;
            q2_1 = f2.y;
        }
        if (rows_in_tile > 3) {
            const float2 f3 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(q_head_base + 3 * q_row_stride));
            q3_0 = f3.x;
            q3_1 = f3.y;
        }
    }

    float o0_0 = 0.0f, o0_1 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f;
    float o2_0 = 0.0f, o2_1 = 0.0f;
    float o3_0 = 0.0f, o3_1 = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    alignas(16) __shared__ BF16 s_k[kTileKv][64];
    alignas(16) __shared__ BF16 s_v[kTileKv][64];

    const int32_t load_row = tid >> 3;
    const int32_t load_c8 = tid & 7;
    const float scale_log2e = params.attn_scale * gqa_detail::kLog2E;

    for (int32_t k_base = cta_k_start; k_base < cta_k_end; k_base += kTileKv) {
        const int32_t tile_len = dmin(kTileKv, cta_k_end - k_base);

        // Cooperative 32 x 64 K and V load: 256 threads load 256 uint4 chunks (1 per thread).
        if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
            const bool use_chunk = (params.k_chunk != nullptr) && (params.v_chunk != nullptr);
            if (use_chunk && k_base >= seq_start_pos) {
                if (load_row < tile_len) {
                    const int64_t chunk_tok =
                        static_cast<int64_t>(q_start) + ((k_base + load_row) - seq_start_pos);
                    const int64_t off =
                        (chunk_tok * params.num_kv_heads + kvh) * 64 + load_c8 * 8;
                    *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                        gqa_detail::ld_global_na_en_u4(params.k_chunk + off);
                    *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                        gqa_detail::ld_global_na_en_u4(params.v_chunk + off);
                } else {
                    *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            } else if (!use_chunk || (k_base + tile_len <= seq_start_pos)) {
                const Bf16TileKvLocator loc =
                    make_swa_bf16_locator(params.swa_kv, slot, kvh, k_base, tile_len);
                if (load_row < tile_len) {
                    const BF16* k_src = resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                        params, loc, slot, kvh, k_base, load_row, false);
                    const BF16* v_src = resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                        params, loc, slot, kvh, k_base, load_row, true);
                    *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                        gqa_detail::ld_global_na_en_u4(k_src + load_c8 * 8);
                    *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                        gqa_detail::ld_global_na_en_u4(v_src + load_c8 * 8);
                } else {
                    *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                // Tile straddles seq_start_pos: ring prefix for k_pos < seq_start_pos, chunk suffix otherwise.
                const int32_t ring_rows = seq_start_pos - k_base;
                const Bf16TileKvLocator loc =
                    make_swa_bf16_locator(params.swa_kv, slot, kvh, k_base, ring_rows);
                if (load_row < tile_len) {
                    const int32_t k_pos = k_base + load_row;
                    if (k_pos < seq_start_pos) {
                        const BF16* k_src = resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                            params, loc, slot, kvh, k_base, load_row, false);
                        const BF16* v_src = resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                            params, loc, slot, kvh, k_base, load_row, true);
                        *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                            gqa_detail::ld_global_na_en_u4(k_src + load_c8 * 8);
                        *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                            gqa_detail::ld_global_na_en_u4(v_src + load_c8 * 8);
                    } else {
                        const int64_t chunk_tok =
                            static_cast<int64_t>(q_start) + (k_pos - seq_start_pos);
                        const int64_t off =
                            (chunk_tok * params.num_kv_heads + kvh) * 64 + load_c8 * 8;
                        *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                            gqa_detail::ld_global_na_en_u4(params.k_chunk + off);
                        *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                            gqa_detail::ld_global_na_en_u4(params.v_chunk + off);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const Bf16TileKvLocator loc =
                make_paged_bf16_locator(params.paged_bf16_kv, slot, kvh, k_base, tile_len);
            if (load_row < tile_len) {
                const BF16* k_src = resolve_bf16_row_ptr<GqaKvMode::GlobalPagedBf16>(
                    params, loc, slot, kvh, k_base, load_row, false);
                const BF16* v_src = resolve_bf16_row_ptr<GqaKvMode::GlobalPagedBf16>(
                    params, loc, slot, kvh, k_base, load_row, true);
                *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                    gqa_detail::ld_global_na_en_u4(k_src + load_c8 * 8);
                *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                    gqa_detail::ld_global_na_en_u4(v_src + load_c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&s_k[load_row][load_c8 * 8]) =
                    make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_v[load_row][load_c8 * 8]) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tile_len == kTileKv && k_base >= all_k_start && (k_base + kTileKv) <= all_k_end) {
            // Unmasked full tile: every key is visible to all active query rows.
            #pragma unroll
            for (int32_t r0 = 0; r0 < kTileKv; r0 += 4) {
                const float2 k0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 0][lane * 2]));
                const float2 k1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 1][lane * 2]));
                const float2 k2 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 2][lane * 2]));
                const float2 k3 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 3][lane * 2]));
                const float2 v0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 0][lane * 2]));
                const float2 v1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 1][lane * 2]));
                const float2 v2 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 2][lane * 2]));
                const float2 v3 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 3][lane * 2]));

                g8_d64_update_q_row_4keys<false>(
                    q0_0, q0_1, o0_0, o0_1, m0, l0, k0, k1, k2, k3, v0, v1, v2, v3,
                    true, true, true, true, scale_log2e);
                if (rows_in_tile > 1) {
                    g8_d64_update_q_row_4keys<false>(
                        q1_0, q1_1, o1_0, o1_1, m1, l1, k0, k1, k2, k3, v0, v1, v2, v3,
                        true, true, true, true, scale_log2e);
                }
                if (rows_in_tile > 2) {
                    g8_d64_update_q_row_4keys<false>(
                        q2_0, q2_1, o2_0, o2_1, m2, l2, k0, k1, k2, k3, v0, v1, v2, v3,
                        true, true, true, true, scale_log2e);
                }
                if (rows_in_tile > 3) {
                    g8_d64_update_q_row_4keys<false>(
                        q3_0, q3_1, o3_0, o3_1, m3, l3, k0, k1, k2, k3, v0, v1, v2, v3,
                        true, true, true, true, scale_log2e);
                }
            }
        } else {
            // Partial or boundary tile: apply per-row causal and sliding-window bounds.
            for (int32_t r0 = 0; r0 < tile_len; r0 += 4) {
                const int32_t kp0 = k_base + r0;
                const bool t0 = (r0 + 0 < tile_len);
                const bool t1 = (r0 + 1 < tile_len);
                const bool t2 = (r0 + 2 < tile_len);
                const bool t3 = (r0 + 3 < tile_len);

                const float2 k0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 0][lane * 2]));
                const float2 k1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 1][lane * 2]));
                const float2 k2 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 2][lane * 2]));
                const float2 k3 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_k[r0 + 3][lane * 2]));
                const float2 v0 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 0][lane * 2]));
                const float2 v1 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 1][lane * 2]));
                const float2 v2 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 2][lane * 2]));
                const float2 v3 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(&s_v[r0 + 3][lane * 2]));

                g8_d64_update_q_row_4keys<true>(
                    q0_0, q0_1, o0_0, o0_1, m0, l0, k0, k1, k2, k3, v0, v1, v2, v3,
                    t0 && (kp0 + 0 >= k_start_0) && (kp0 + 0 < k_end_0),
                    t1 && (kp0 + 1 >= k_start_0) && (kp0 + 1 < k_end_0),
                    t2 && (kp0 + 2 >= k_start_0) && (kp0 + 2 < k_end_0),
                    t3 && (kp0 + 3 >= k_start_0) && (kp0 + 3 < k_end_0),
                    scale_log2e);
                if (rows_in_tile > 1) {
                    g8_d64_update_q_row_4keys<true>(
                        q1_0, q1_1, o1_0, o1_1, m1, l1, k0, k1, k2, k3, v0, v1, v2, v3,
                        t0 && (kp0 + 0 >= k_start_1) && (kp0 + 0 < k_end_1),
                        t1 && (kp0 + 1 >= k_start_1) && (kp0 + 1 < k_end_1),
                        t2 && (kp0 + 2 >= k_start_1) && (kp0 + 2 < k_end_1),
                        t3 && (kp0 + 3 >= k_start_1) && (kp0 + 3 < k_end_1),
                        scale_log2e);
                }
                if (rows_in_tile > 2) {
                    g8_d64_update_q_row_4keys<true>(
                        q2_0, q2_1, o2_0, o2_1, m2, l2, k0, k1, k2, k3, v0, v1, v2, v3,
                        t0 && (kp0 + 0 >= k_start_2) && (kp0 + 0 < k_end_2),
                        t1 && (kp0 + 1 >= k_start_2) && (kp0 + 1 < k_end_2),
                        t2 && (kp0 + 2 >= k_start_2) && (kp0 + 2 < k_end_2),
                        t3 && (kp0 + 3 >= k_start_2) && (kp0 + 3 < k_end_2),
                        scale_log2e);
                }
                if (rows_in_tile > 3) {
                    g8_d64_update_q_row_4keys<true>(
                        q3_0, q3_1, o3_0, o3_1, m3, l3, k0, k1, k2, k3, v0, v1, v2, v3,
                        t0 && (kp0 + 0 >= k_start_3) && (kp0 + 0 < k_end_3),
                        t1 && (kp0 + 1 >= k_start_3) && (kp0 + 1 < k_end_3),
                        t2 && (kp0 + 2 >= k_start_3) && (kp0 + 2 < k_end_3),
                        t3 && (kp0 + 3 >= k_start_3) && (kp0 + 3 < k_end_3),
                        scale_log2e);
                }
            }
        }

        if (k_base + kTileKv < cta_k_end) {
            __syncthreads();
        }
    }

    if (params.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }

    const float sink_log2 = kHasSinks
        ? (__bfloat162float(params.attn_sinks[qh]) * gqa_detail::kLog2E)
        : -INFINITY;
    (void)sink_log2;

    auto store_row = [&](int32_t r, float o0, float o1, float m_val, float l_val) {
        float out_scale = 0.0f;
        if (l_val > 0.0f) {
            if constexpr (kHasSinks) {
                const float m_final = fmaxf(m_val, sink_log2);
                const float w_kv = gqa_detail::ex2_approx_ftz_f32(m_val - m_final);
                const float w_sink = gqa_detail::ex2_approx_ftz_f32(sink_log2 - m_final);
                const float l_final = fmaf(l_val, w_kv, w_sink);
                out_scale = w_kv * gqa_detail::fast_rcp_pos_f32(l_final);
            } else {
                (void)m_val;
                out_scale = gqa_detail::fast_rcp_pos_f32(l_val);
            }
        }
        BF16* out_ptr =
            params.out + (static_cast<int64_t>(q_start + q_tile_start + r) * params.num_q_heads +
                          qh) * 64 + lane * 2;
        *reinterpret_cast<Word*>(out_ptr) =
            gqa_detail::pack_pair<false>(o0 * out_scale, o1 * out_scale);
    };

    store_row(0, o0_0, o0_1, m0, l0);
    if (rows_in_tile > 1) store_row(1, o1_0, o1_1, m1, l1);
    if (rows_in_tile > 2) store_row(2, o2_0, o2_1, m2, l2);
    if (rows_in_tile > 3) store_row(3, o3_0, o3_1, m3, l3);
}

// ============================================================================
// SM120 BF16 Tensor Core FlashAttention-2 Prefill (D=64, GQA=8, gate=nullptr)
//
// Geometry:
//   - grid  = (ceil(max_q_len / 16), num_seqs, num_kv_heads)
//   - block = 256 threads = 8 warps (1 warp per Q head qh = kvh * 8 + warp_id)
//   - BR = 16 query tokens x 8 Q heads (128 Q rows per CTA, 128x KV reuse!)
//   - kBc = 64 for GlobalPagedBf16 (32 KiB double-buffered static SMEM)
//   - kBc = 32 for LocalSwaBf16    (16 KiB double-buffered static SMEM)
//   - Strict FP32 accumulation via mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//     (TF32:0), XOR-swizzled SMEM (zero bank conflicts), register-resident P (zero
//     SMEM round-trip), cp.async double-buffered KV staging, reverse causal tile order.
//   - Supports LocalSwaBf16 (ring + contiguous k_chunk/v_chunk split at
//     seq_start_pos = kv_len - q_len) and GlobalPagedBf16, plus optional attn_sinks.
// ============================================================================
__device__ __forceinline__ int g64_swz(int row, int col8) {
    return row * 64 + ((col8 ^ (row & 7)) * 8);
}

__device__ __forceinline__ void g64_cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void g64_cp_wait_sync() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

struct G64TcState {
    float4 o[8]{};
    float m0 = -3.402823466e+38f;
    float m1 = -3.402823466e+38f;
    float l0 = 0.0f;
    float l1 = 0.0f;
};

__device__ __forceinline__ void g64_load_q_regs(
    uint4 (&q)[4],
    BF16* sm,
    const BF16* src,
    int64_t q_row_stride,
    int32_t valid_rows,
    int32_t lane) {
    const int c = lane & 7;
    const int r0 = lane >> 3;
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const int r = i + r0;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < valid_rows) {
            v = gqa_detail::ld_global_ca_u4(
                src + static_cast<int64_t>(r) * q_row_stride + c * 8);
        }
        *reinterpret_cast<uint4*>(sm + g64_swz(r, c)) = v;
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        gqa_detail::ldmatrix_x4_b16(
            q[i].x, q[i].y, q[i].z, q[i].w,
            sm + g64_swz(lane & 15, 2 * i + (lane >> 4)));
    }
}

template <GqaKvMode kKvMode, int kBc>
__device__ __forceinline__ void g64_cp_async_kv_tile(
    BF16* k_dst,
    BF16* v_dst,
    const GqaPrefillParams& p,
    int32_t slot,
    int32_t kvh,
    int32_t q_start,
    int32_t seq_start_pos,
    int32_t key_base,
    int32_t valid_rows,
    const BF16* safe_dummy) {
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid & 7;
    const int r0 = tid >> 3;

    auto emit_cp = [&](BF16* dst, int32_t r, const BF16* src, bool ok) {
        const uint32_t sm_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(dst + g64_swz(r, c)));
        const BF16* ptr = ok ? (src + c * 8) : safe_dummy;
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                     :: "r"(sm_addr), "l"(ptr), "r"(ok ? 16 : 0)
                     : "memory");
    };

    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        const bool use_chunk = (p.k_chunk != nullptr) && (p.v_chunk != nullptr);
        if (use_chunk && key_base >= seq_start_pos) {
            const int64_t row_stride = static_cast<int64_t>(p.num_kv_heads) * 64;
            const int64_t base_tok =
                static_cast<int64_t>(q_start) + (key_base - seq_start_pos);
            const BF16* k_base = p.k_chunk + (base_tok * p.num_kv_heads + kvh) * 64;
            const BF16* v_base = p.v_chunk + (base_tok * p.num_kv_heads + kvh) * 64;
            #pragma unroll
            for (int i = 0; i < kBc; i += 32) {
                const int32_t r = i + r0;
                const bool ok = (r < valid_rows);
                emit_cp(k_dst, r, k_base + static_cast<int64_t>(r) * row_stride, ok);
                emit_cp(v_dst, r, v_base + static_cast<int64_t>(r) * row_stride, ok);
            }
        } else if (!use_chunk || (key_base + valid_rows <= seq_start_pos)) {
            const Bf16TileKvLocator loc =
                make_swa_bf16_locator(p.swa_kv, slot, kvh, key_base, valid_rows);
            if (loc.fast_path && valid_rows <= loc.split_row) {
                const BF16* k_base =
                    loc.k_base0 + static_cast<int64_t>(loc.off0) * loc.token_stride;
                const BF16* v_base =
                    loc.v_base0 + static_cast<int64_t>(loc.off0) * loc.token_stride;
                #pragma unroll
                for (int i = 0; i < kBc; i += 32) {
                    const int32_t r = i + r0;
                    const bool ok = (r < valid_rows);
                    emit_cp(k_dst, r, k_base + static_cast<int64_t>(r) * loc.token_stride, ok);
                    emit_cp(v_dst, r, v_base + static_cast<int64_t>(r) * loc.token_stride, ok);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < kBc; i += 32) {
                    const int32_t r = i + r0;
                    const bool ok = (r < valid_rows);
                    const BF16* k_src = ok
                        ? resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                              p, loc, slot, kvh, key_base, r, false)
                        : safe_dummy;
                    const BF16* v_src = ok
                        ? resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                              p, loc, slot, kvh, key_base, r, true)
                        : safe_dummy;
                    emit_cp(k_dst, r, k_src, ok);
                    emit_cp(v_dst, r, v_src, ok);
                }
            }
        } else {
            // Tile straddles seq_start_pos: ring prefix + contiguous chunk suffix.
            const int32_t ring_rows = seq_start_pos - key_base;
            const Bf16TileKvLocator loc =
                make_swa_bf16_locator(p.swa_kv, slot, kvh, key_base, ring_rows);
            const int64_t chunk_stride = static_cast<int64_t>(p.num_kv_heads) * 64;
            #pragma unroll
            for (int i = 0; i < kBc; i += 32) {
                const int32_t r = i + r0;
                const bool ok = (r < valid_rows);
                const BF16* k_src = safe_dummy;
                const BF16* v_src = safe_dummy;
                if (ok) {
                    const int32_t k_pos = key_base + r;
                    if (k_pos < seq_start_pos) {
                        k_src = resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                            p, loc, slot, kvh, key_base, r, false);
                        v_src = resolve_bf16_row_ptr<GqaKvMode::LocalSwaBf16>(
                            p, loc, slot, kvh, key_base, r, true);
                    } else {
                        const int64_t chunk_tok =
                            static_cast<int64_t>(q_start) + (k_pos - seq_start_pos);
                        const int64_t off =
                            chunk_tok * chunk_stride + static_cast<int64_t>(kvh) * 64;
                        k_src = p.k_chunk + off;
                        v_src = p.v_chunk + off;
                    }
                }
                emit_cp(k_dst, r, k_src, ok);
                emit_cp(v_dst, r, v_src, ok);
            }
        }
    } else {
        (void)q_start;
        (void)seq_start_pos;
        const Bf16TileKvLocator loc =
            make_paged_bf16_locator(p.paged_bf16_kv, slot, kvh, key_base, valid_rows);
        if (loc.fast_path && valid_rows <= loc.split_row) {
            const BF16* k_base =
                loc.k_base0 + static_cast<int64_t>(loc.off0) * loc.token_stride;
            const BF16* v_base =
                loc.v_base0 + static_cast<int64_t>(loc.off0) * loc.token_stride;
            #pragma unroll
            for (int i = 0; i < kBc; i += 32) {
                const int32_t r = i + r0;
                const bool ok = (r < valid_rows);
                emit_cp(k_dst, r, k_base + static_cast<int64_t>(r) * loc.token_stride, ok);
                emit_cp(v_dst, r, v_base + static_cast<int64_t>(r) * loc.token_stride, ok);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < kBc; i += 32) {
                const int32_t r = i + r0;
                const bool ok = (r < valid_rows);
                const BF16* k_src = ok
                    ? resolve_bf16_row_ptr<GqaKvMode::GlobalPagedBf16>(
                          p, loc, slot, kvh, key_base, r, false)
                    : safe_dummy;
                const BF16* v_src = ok
                    ? resolve_bf16_row_ptr<GqaKvMode::GlobalPagedBf16>(
                          p, loc, slot, kvh, key_base, r, true)
                    : safe_dummy;
                emit_cp(k_dst, r, k_src, ok);
                emit_cp(v_dst, r, v_src, ok);
            }
        }
    }
}

template <int kBc, int kThreads>
__device__ __forceinline__ void g64_cp_async_global_paged(
    BF16* k_dst,
    BF16* v_dst,
    const PagedBf16KvView& kv,
    const BF16* k_pool,
    const BF16* v_pool,
    const int32_t* pt_row,
    bool aligned_pt,
    int32_t slot,
    int32_t kvh,
    int32_t key_base,
    int32_t valid_rows,
    const BF16* safe_dummy) {
    constexpr int kRowStep = kThreads / 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid & 7;
    const int r0 = tid >> 3;

    auto emit_cp = [&](BF16* dst, int32_t r, const BF16* src, bool ok) {
        const uint32_t sm_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(dst + g64_swz(r, c)));
        const BF16* ptr = ok ? (src + c * 8) : safe_dummy;
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                     :: "r"(sm_addr), "l"(ptr), "r"(ok ? 16 : 0)
                     : "memory");
    };

    if (aligned_pt) {
        const int32_t pt = kv.page_tokens;
        const int32_t lp = (pt == 256) ? (key_base >> 8) : (key_base / pt);
        const int32_t po = (pt == 256) ? (key_base & 255) : (key_base - lp * pt);
        const int32_t phys = __ldg(pt_row + lp);
        const int64_t base_off =
            static_cast<int64_t>(phys) * kv.page_stride_elems +
            static_cast<int64_t>(po) * kv.token_stride_elems;
        const BF16* k_base = k_pool + base_off;
        const BF16* v_base = v_pool + base_off;
        #pragma unroll
        for (int i = 0; i < kBc; i += kRowStep) {
            const int32_t r = i + r0;
            const bool ok = (r < valid_rows);
            const int64_t roff = static_cast<int64_t>(r) * kv.token_stride_elems;
            emit_cp(k_dst, r, k_base + roff, ok);
            emit_cp(v_dst, r, v_base + roff, ok);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kBc; i += kRowStep) {
            const int32_t r = i + r0;
            const bool ok = (r < valid_rows);
            const BF16* k_src = ok
                ? gqa_detail::paged_bf16_k_ptr(kv, slot, key_base + r, kvh)
                : safe_dummy;
            const BF16* v_src = ok
                ? gqa_detail::paged_bf16_v_ptr(kv, slot, key_base + r, kvh)
                : safe_dummy;
            emit_cp(k_dst, r, k_src, ok);
            emit_cp(v_dst, r, v_src, ok);
        }
    }
}

template <int kBc>
__device__ __forceinline__ void g64_tc_qk(
    float4 (&s)[kBc / 8], const uint4 (&q)[4], const BF16* ks, int lane) {
    const int r = (lane & 7) + ((lane >> 4) * 8);
    const int c = (lane >> 3) & 1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < kBc / 16; ++j) {
            uint4 b;
            gqa_detail::ldmatrix_x4_b16(
                b.x, b.y, b.z, b.w, ks + g64_swz(16 * j + r, 2 * i + c));
            gqa_detail::mma_m16n8k16_bf16_f32(
                s[2 * j].x, s[2 * j].y, s[2 * j].z, s[2 * j].w,
                q[i].x, q[i].y, q[i].z, q[i].w, b.x, b.y);
            gqa_detail::mma_m16n8k16_bf16_f32(
                s[2 * j + 1].x, s[2 * j + 1].y, s[2 * j + 1].z, s[2 * j + 1].w,
                q[i].x, q[i].y, q[i].z, q[i].w, b.z, b.w);
        }
    }
}

template <int kBc>
__device__ __forceinline__ void g64_tc_pv(
    G64TcState& st, const uint4 (&prob)[kBc / 16], const BF16* vs, int lane) {
    const int r = lane & 15;
    const int c = lane >> 4;
    #pragma unroll
    for (int j = 0; j < kBc / 16; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 b;
            gqa_detail::ldmatrix_x4_trans_b16(
                b.x, b.y, b.z, b.w,
                vs + g64_swz(16 * j + r, 2 * i + c));
            gqa_detail::mma_m16n8k16_bf16_f32(
                st.o[2 * i].x, st.o[2 * i].y, st.o[2 * i].z, st.o[2 * i].w,
                prob[j].x, prob[j].y, prob[j].z, prob[j].w, b.x, b.y);
            gqa_detail::mma_m16n8k16_bf16_f32(
                st.o[2 * i + 1].x, st.o[2 * i + 1].y, st.o[2 * i + 1].z, st.o[2 * i + 1].w,
                prob[j].x, prob[j].y, prob[j].z, prob[j].w, b.z, b.w);
        }
    }
}

template <int kBc>
__device__ __forceinline__ void g64_tc_qk_br32(
    float4 (&s0)[kBc / 8],
    float4 (&s1)[kBc / 8],
    const uint4 (&q0)[4],
    const uint4 (&q1)[4],
    const BF16* ks,
    int lane) {
    const int r = (lane & 7) + ((lane >> 4) * 8);
    const int c = (lane >> 3) & 1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < kBc / 16; ++j) {
            uint4 b;
            gqa_detail::ldmatrix_x4_b16(
                b.x, b.y, b.z, b.w, ks + g64_swz(16 * j + r, 2 * i + c));
            gqa_detail::mma_m16n8k16_bf16_f32(
                s0[2 * j].x, s0[2 * j].y, s0[2 * j].z, s0[2 * j].w,
                q0[i].x, q0[i].y, q0[i].z, q0[i].w, b.x, b.y);
            gqa_detail::mma_m16n8k16_bf16_f32(
                s0[2 * j + 1].x, s0[2 * j + 1].y, s0[2 * j + 1].z, s0[2 * j + 1].w,
                q0[i].x, q0[i].y, q0[i].z, q0[i].w, b.z, b.w);
            gqa_detail::mma_m16n8k16_bf16_f32(
                s1[2 * j].x, s1[2 * j].y, s1[2 * j].z, s1[2 * j].w,
                q1[i].x, q1[i].y, q1[i].z, q1[i].w, b.x, b.y);
            gqa_detail::mma_m16n8k16_bf16_f32(
                s1[2 * j + 1].x, s1[2 * j + 1].y, s1[2 * j + 1].z, s1[2 * j + 1].w,
                q1[i].x, q1[i].y, q1[i].z, q1[i].w, b.z, b.w);
        }
    }
}

template <int kBc>
__device__ __forceinline__ void g64_tc_pv_br32(
    G64TcState& st0,
    G64TcState& st1,
    const uint4 (&prob0)[kBc / 16],
    const uint4 (&prob1)[kBc / 16],
    const BF16* vs,
    int lane) {
    const int r = lane & 15;
    const int c = lane >> 4;
    #pragma unroll
    for (int j = 0; j < kBc / 16; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4 b;
            gqa_detail::ldmatrix_x4_trans_b16(
                b.x, b.y, b.z, b.w,
                vs + g64_swz(16 * j + r, 2 * i + c));
            gqa_detail::mma_m16n8k16_bf16_f32(
                st0.o[2 * i].x, st0.o[2 * i].y, st0.o[2 * i].z, st0.o[2 * i].w,
                prob0[j].x, prob0[j].y, prob0[j].z, prob0[j].w, b.x, b.y);
            gqa_detail::mma_m16n8k16_bf16_f32(
                st0.o[2 * i + 1].x, st0.o[2 * i + 1].y, st0.o[2 * i + 1].z, st0.o[2 * i + 1].w,
                prob0[j].x, prob0[j].y, prob0[j].z, prob0[j].w, b.z, b.w);
            gqa_detail::mma_m16n8k16_bf16_f32(
                st1.o[2 * i].x, st1.o[2 * i].y, st1.o[2 * i].z, st1.o[2 * i].w,
                prob1[j].x, prob1[j].y, prob1[j].z, prob1[j].w, b.x, b.y);
            gqa_detail::mma_m16n8k16_bf16_f32(
                st1.o[2 * i + 1].x, st1.o[2 * i + 1].y, st1.o[2 * i + 1].z, st1.o[2 * i + 1].w,
                prob1[j].x, prob1[j].y, prob1[j].z, prob1[j].w, b.z, b.w);
        }
    }
}

template <int kBc, int kHalf>
__device__ __forceinline__ float g64_tc_softmax_half(
    const float4 (&s)[kBc / 8],
    uint4 (&prob)[kBc / 16],
    float& m_state,
    float& l_state,
    float scale_log2e) {
    float mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < kBc / 8; ++i) {
        const float a = (kHalf == 0) ? s[i].x : s[i].z;
        const float b = (kHalf == 0) ? s[i].y : s[i].w;
        mx = fmaxf(mx, fmaxf(a, b));
    }
    mx = row4_max(mx);
    const float m_new = fmaxf(m_state, mx * scale_log2e);
    const float alpha = gqa_detail::ex2_approx_ftz_f32(m_state - m_new);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kBc / 8; ++i) {
        const float a = (kHalf == 0) ? s[i].x : s[i].z;
        const float b = (kHalf == 0) ? s[i].y : s[i].w;
        const float x = gqa_detail::ex2_approx_ftz_f32(fmaf(a, scale_log2e, -m_new));
        const float y = gqa_detail::ex2_approx_ftz_f32(fmaf(b, scale_log2e, -m_new));
        sum += x + y;
        const Word pack = gqa_detail::pack_pair<false>(x, y);
        uint4& p = prob[i / 2];
        if (i & 1) {
            if constexpr (kHalf == 0) p.z = pack;
            else p.w = pack;
        } else {
            if constexpr (kHalf == 0) p.x = pack;
            else p.y = pack;
        }
    }
    m_state = m_new;
    l_state = fmaf(l_state, alpha, sum);
    return alpha;
}

template <int kBc, bool kCheckMask>
__device__ __forceinline__ void g64_tc_softmax(
    G64TcState& st,
    float4 (&s)[kBc / 8],
    uint4 (&prob)[kBc / 16],
    int32_t key_base,
    int32_t lo0,
    int32_t hi0,
    int32_t lo1,
    int32_t hi1,
    int32_t lane,
    float scale_log2e) {
    if constexpr (kCheckMask) {
        #pragma unroll
        for (int i = 0; i < kBc / 8; ++i) {
            const int32_t col0 = key_base + 8 * i + 2 * (lane & 3);
            const int32_t col1 = col0 + 1;
            if (col0 < lo0 || col0 >= hi0) s[i].x = -INFINITY;
            if (col1 < lo0 || col1 >= hi0) s[i].y = -INFINITY;
            if (col0 < lo1 || col0 >= hi1) s[i].z = -INFINITY;
            if (col1 < lo1 || col1 >= hi1) s[i].w = -INFINITY;
        }
    } else {
        (void)key_base;
        (void)lo0;
        (void)hi0;
        (void)lo1;
        (void)hi1;
        (void)lane;
    }

    const float alpha0 = g64_tc_softmax_half<kBc, 0>(s, prob, st.m0, st.l0, scale_log2e);
    const float alpha1 = g64_tc_softmax_half<kBc, 1>(s, prob, st.m1, st.l1, scale_log2e);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        st.o[i].x *= alpha0;
        st.o[i].y *= alpha0;
        st.o[i].z *= alpha1;
        st.o[i].w *= alpha1;
    }
}

template <bool kHasSinks>
__device__ __forceinline__ void g64_store_epilogue(
    const GqaPrefillParams& p,
    const G64TcState& st,
    int32_t q_tok_base,
    int32_t valid_rows,
    int32_t qh,
    int32_t lane,
    BF16* sm,
    float sink_log2) {
    (void)sink_log2;
    const int64_t q_row_stride = static_cast<int64_t>(p.num_q_heads) * 64;

    auto compute_inv = [&](float m_val, float l_partial) -> float {
        const float lsum = row4_sum(l_partial);
        if (lsum <= 0.0f) {
            return 0.0f;
        }
        if constexpr (kHasSinks) {
            const float m_final = fmaxf(m_val, sink_log2);
            const float w_kv = gqa_detail::ex2_approx_ftz_f32(m_val - m_final);
            const float w_sink = gqa_detail::ex2_approx_ftz_f32(sink_log2 - m_final);
            const float l_final = fmaf(lsum, w_kv, w_sink);
            return w_kv * gqa_detail::fast_rcp_pos_f32(l_final);
        } else {
            (void)m_val;
            return gqa_detail::fast_rcp_pos_f32(lsum);
        }
    };

    const float inv0 = compute_inv(st.m0, st.l0);
    const float inv1 = compute_inv(st.m1, st.l1);
    const int32_t r0 = lane >> 2;
    const int32_t r1 = r0 + 8;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        *reinterpret_cast<__nv_bfloat162*>(sm + g64_swz(r0, i) + 2 * (lane & 3)) =
            __floats2bfloat162_rn(st.o[i].x * inv0, st.o[i].y * inv0);
        *reinterpret_cast<__nv_bfloat162*>(sm + g64_swz(r1, i) + 2 * (lane & 3)) =
            __floats2bfloat162_rn(st.o[i].z * inv1, st.o[i].w * inv1);
    }
    __syncwarp();

    BF16* out_base = p.out + (static_cast<int64_t>(q_tok_base) * p.num_q_heads + qh) * 64;
    const int c = lane & 7;
    const int lr = lane >> 3;
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        const int r = i + lr;
        if (r < valid_rows) {
            *reinterpret_cast<uint4*>(
                out_base + static_cast<int64_t>(r) * q_row_stride + c * 8) =
                *reinterpret_cast<uint4*>(sm + g64_swz(r, c));
        }
    }
}

template <GqaKvMode kKvMode, bool kHasSinks, int kBc>
__global__ __launch_bounds__(256, 2) void gqa_prefill_g8_d64_tc_kernel(
    GqaPrefillParams params) {
    static_assert(kKvMode == GqaKvMode::LocalSwaBf16 || kKvMode == GqaKvMode::GlobalPagedBf16,
                  "gqa_prefill_g8_d64_tc_kernel supports BF16 KV modes only");
    static_assert(kBc == 32 || kBc == 64, "kBc must be 32 or 64");

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    // Interleaved schedule: iterate KV heads and sequences fastest, query tiles outermost
    // in reverse causal order so the longest tiles across all heads finish first.
    const uint32_t lin = static_cast<uint32_t>(blockIdx.x);
    const uint32_t n_kvh = static_cast<uint32_t>(params.num_kv_heads);
    const uint32_t n_seq = static_cast<uint32_t>(params.num_seqs);
    const int32_t kvh = static_cast<int32_t>(lin % n_kvh);
    const uint32_t tmp = lin / n_kvh;
    const int32_t seq_idx = static_cast<int32_t>(tmp % n_seq);
    const int32_t q_block = static_cast<int32_t>(tmp / n_seq);

    const int32_t q_start = __ldg(&params.cu_q_seqlens[seq_idx]);
    const int32_t q_end = __ldg(&params.cu_q_seqlens[seq_idx + 1]);
    const int32_t q_len = q_end - q_start;
    const int32_t num_seq_tiles = (q_len + 15) >> 4;

    if (q_len <= 0 || q_block >= num_seq_tiles) {
        if (params.pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        return;
    }

    // Reverse tile schedule launches the longest causal tiles first to reduce tail skew.
    const int32_t tile_idx = (num_seq_tiles - 1) - q_block;
    const int32_t q_tile_start = tile_idx * 16;
    const int32_t cta_q_len = dmin(16, q_len - q_tile_start);

    const int32_t kv_len = __ldg(&params.seq_kv_lens[seq_idx]);
    const int32_t slot = __ldg(&params.seq_slot_ids[seq_idx]);
    const int32_t seq_start_pos = kv_len - q_len;
    const int32_t q_pos_0 = seq_start_pos + q_tile_start;
    const int32_t q_pos_last = q_pos_0 + (cta_q_len - 1);
    const int32_t sw = params.sliding_window;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t qh = kvh * 8 + warp_id;

    // Exact per-row visible KV ranges for the two rows owned by this lane.
    const int32_t r0 = lane >> 2;
    const int32_t r1 = r0 + 8;
    const int32_t qp0 = q_pos_0 + r0;
    const int32_t qp1 = q_pos_0 + r1;
    const bool valid0 = (r0 < cta_q_len) && (kv_len > 0) && (qp0 >= 0);
    const bool valid1 = (r1 < cta_q_len) && (kv_len > 0) && (qp1 >= 0);
    const int32_t hi0 = valid0 ? dmin(kv_len, qp0 + 1) : 0;
    const int32_t lo0 = valid0 ? ((sw > 0) ? dmax(0, qp0 - sw + 1) : 0) : hi0;
    const int32_t hi1 = valid1 ? dmin(kv_len, qp1 + 1) : 0;
    const int32_t lo1 = valid1 ? ((sw > 0) ? dmax(0, qp1 - sw + 1) : 0) : hi1;

    // CTA-wide aligned KV tile range and unmasked interior range.
    const int32_t first = (sw > 0) ? ((dmax(0, q_pos_0 - sw + 1) / kBc) * kBc) : 0;
    const int32_t end = (kv_len > 0 && q_pos_last >= 0) ? dmin(kv_len, q_pos_last + 1) : 0;
    const int32_t all_k_start = (sw > 0) ? dmax(0, q_pos_last - sw + 1) : 0;
    const int32_t all_k_end = (kv_len > 0 && q_pos_0 >= 0) ? dmin(kv_len, q_pos_0 + 1) : 0;

    // Static SMEM: double-buffered K and V tiles (32 KiB for kBc=64, 16 KiB for kBc=32).
    // Aliased with per-warp Q staging (8 warps x [16, 64] BF16 = 16 KiB) in prologue/epilogue.
    constexpr int32_t kStageElems = kBc * 64;
    __shared__ __align__(16) BF16 smem[4 * kStageElems];
    BF16* qs = smem + warp_id * 16 * 64;
    BF16* ks0 = smem;
    BF16* vs0 = smem + kStageElems;
    BF16* ks1 = smem + 2 * kStageElems;
    BF16* vs1 = smem + 3 * kStageElems;

    uint4 q[4];
    const int64_t q_row_stride = static_cast<int64_t>(params.num_q_heads) * 64;
    const int32_t q_tok_base = q_start + q_tile_start;
    g64_load_q_regs(
        q,
        qs,
        params.q + (static_cast<int64_t>(q_tok_base) * params.num_q_heads + qh) * 64,
        q_row_stride,
        cta_q_len,
        lane);
    __syncthreads();

    G64TcState st;
    if (first < end) {
        const float scale_log2e = params.attn_scale * gqa_detail::kLog2E;
        const BF16* safe_dummy = params.q;
        int32_t stage = 0;

        if constexpr (kKvMode == GqaKvMode::GlobalPagedBf16) {
            const auto& kv = params.paged_bf16_kv;
            const int64_t hl = static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                               static_cast<int64_t>(kvh) * kv.head_stride_elems;
            const BF16* k_pool = static_cast<const BF16*>(kv.k_base) + hl;
            const BF16* v_pool = static_cast<const BF16*>(kv.v_base) + hl;
            const int32_t* pt_row =
                kv.page_table + static_cast<int64_t>(slot) * kv.max_pages_per_seq;
            const bool aligned_pt =
                (kv.page_tokens >= kBc) && ((kv.page_tokens % kBc) == 0);

            g64_cp_async_global_paged<kBc, 256>(
                ks0, vs0, kv, k_pool, v_pool, pt_row, aligned_pt,
                slot, kvh, first, dmin(kBc, end - first), safe_dummy);
            g64_cp_commit();

            for (int32_t key = first; key < end; key += kBc) {
                const int32_t next = key + kBc;
                const bool more = (next < end);
                const int32_t alt = stage ^ 1;

                g64_cp_wait_sync();
                if (more) {
                    BF16* k_next = (alt == 0) ? ks0 : ks1;
                    BF16* v_next = (alt == 0) ? vs0 : vs1;
                    g64_cp_async_global_paged<kBc, 256>(
                        k_next, v_next, kv, k_pool, v_pool, pt_row, aligned_pt,
                        slot, kvh, next, dmin(kBc, end - next), safe_dummy);
                    g64_cp_commit();
                }

                BF16* k_cur = (stage == 0) ? ks0 : ks1;
                BF16* v_cur = (stage == 0) ? vs0 : vs1;

                float4 score[kBc / 8]{};
                g64_tc_qk<kBc>(score, q, k_cur, lane);

                uint4 prob[kBc / 16];
                if (q_pos_0 >= 0 && key >= all_k_start && (key + kBc) <= all_k_end) {
                    g64_tc_softmax<kBc, false>(
                        st, score, prob, key, lo0, hi0, lo1, hi1, lane, scale_log2e);
                } else {
                    g64_tc_softmax<kBc, true>(
                        st, score, prob, key, lo0, hi0, lo1, hi1, lane, scale_log2e);
                }

                g64_tc_pv<kBc>(st, prob, v_cur, lane);
                stage = alt;
            }
        } else {
            g64_cp_async_kv_tile<kKvMode, kBc>(
                ks0, vs0, params, slot, kvh, q_start, seq_start_pos,
                first, dmin(kBc, end - first), safe_dummy);
            g64_cp_commit();

            for (int32_t key = first; key < end; key += kBc) {
                const int32_t next = key + kBc;
                const bool more = (next < end);
                const int32_t alt = stage ^ 1;

                g64_cp_wait_sync();
                if (more) {
                    BF16* k_next = (alt == 0) ? ks0 : ks1;
                    BF16* v_next = (alt == 0) ? vs0 : vs1;
                    g64_cp_async_kv_tile<kKvMode, kBc>(
                        k_next, v_next, params, slot, kvh, q_start, seq_start_pos,
                        next, dmin(kBc, end - next), safe_dummy);
                    g64_cp_commit();
                }

                BF16* k_cur = (stage == 0) ? ks0 : ks1;
                BF16* v_cur = (stage == 0) ? vs0 : vs1;

                float4 score[kBc / 8]{};
                g64_tc_qk<kBc>(score, q, k_cur, lane);

                uint4 prob[kBc / 16];
                if (q_pos_0 >= 0 && key >= all_k_start && (key + kBc) <= all_k_end) {
                    g64_tc_softmax<kBc, false>(
                        st, score, prob, key, lo0, hi0, lo1, hi1, lane, scale_log2e);
                } else {
                    g64_tc_softmax<kBc, true>(
                        st, score, prob, key, lo0, hi0, lo1, hi1, lane, scale_log2e);
                }

                g64_tc_pv<kBc>(st, prob, v_cur, lane);
                stage = alt;
            }
        }
        __syncthreads();
    }

    if (params.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }

    const float sink_log2 = kHasSinks
        ? (__bfloat162float(params.attn_sinks[qh]) * gqa_detail::kLog2E)
        : -INFINITY;
    g64_store_epilogue<kHasSinks>(params, st, q_tok_base, cta_q_len, qh, lane, qs, sink_log2);
}

// Long-prefill BF16 Tensor Core specialization (D=64, GQA=8, Br=32, Bc=64, GlobalPagedBf16):
// Each CTA has 4 warps (128 threads, 2 active CTAs/SM for full Softmax/Tensor Core overlap),
// processing 4 query heads x 32 query rows (2 x 16 subtiles per warp). Two adjacent CTAs cover
// all 8 query heads of the same KV head and query tile in L2 lockstep (256x L2 KV reuse).
// Every K/V ldmatrix fragment is reused across both query subtiles, and the main KV loop is
// split into an unmasked hot loop and a short causal-diagonal tail loop to eliminate masking
// branches and reduce live register pressure. Static shared memory stays at 32 KiB.
template <bool kHasSinks>
__global__ __launch_bounds__(128, 2) void gqa_prefill_g8_d64_tc_br32_kernel(
    GqaPrefillParams params) {
    constexpr int32_t kBc = 64;
    constexpr int32_t kStageElems = kBc * 64;

    if (params.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    // Interleaved reverse schedule: pair the two 4-head CTAs for each KV head back-to-back,
    // iterate KV heads and sequences fastest, and launch the longest query tiles first.
    const uint32_t lin = static_cast<uint32_t>(blockIdx.x);
    const uint32_t n_sub = static_cast<uint32_t>(params.num_kv_heads * 2);
    const uint32_t n_seq = static_cast<uint32_t>(params.num_seqs);
    const uint32_t sub = lin % n_sub;
    const int32_t kvh = static_cast<int32_t>(sub >> 1);
    const int32_t half_h = static_cast<int32_t>(sub & 1u);
    const uint32_t tmp = lin / n_sub;
    const int32_t seq_idx = static_cast<int32_t>(tmp % n_seq);
    const int32_t q_block = static_cast<int32_t>(tmp / n_seq);

    const int32_t q_start = __ldg(&params.cu_q_seqlens[seq_idx]);
    const int32_t q_end = __ldg(&params.cu_q_seqlens[seq_idx + 1]);
    const int32_t q_len = q_end - q_start;
    const int32_t num_seq_tiles = (q_len + 31) >> 5;

    if (q_len <= 0 || q_block >= num_seq_tiles) {
        if (params.pdl_trigger) {
            gqa_detail::pdl_trigger_launch();
        }
        return;
    }

    const int32_t tile_idx = (num_seq_tiles - 1) - q_block;
    const int32_t q_tile_start = tile_idx * 32;
    const int32_t cta_q_len = dmin(32, q_len - q_tile_start);

    const int32_t kv_len = __ldg(&params.seq_kv_lens[seq_idx]);
    const int32_t slot = __ldg(&params.seq_slot_ids[seq_idx]);
    const int32_t q_pos_0 = (kv_len - q_len) + q_tile_start;
    const int32_t q_pos_last = q_pos_0 + (cta_q_len - 1);

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t qh = kvh * 8 + half_h * 4 + warp_id;

    const int32_t end = (kv_len > 0 && q_pos_last >= 0) ? dmin(kv_len, q_pos_last + 1) : 0;
    const int32_t all_k_end = (kv_len > 0 && q_pos_0 >= 0) ? dmin(kv_len, q_pos_0 + 1) : 0;
    const int32_t unmasked_end = (q_pos_0 >= 0) ? (all_k_end & ~(kBc - 1)) : 0;

    // Double-buffered K and V tiles (32 KiB total), aliased with per-warp 2 x [16, 64]
    // query staging (16 KiB across 4 warps) in prologue and epilogue.
    __shared__ __align__(16) BF16 smem[4 * kStageElems];

    uint4 q0[4];
    uint4 q1[4];
    {
        BF16* qs0 = smem + (warp_id * 2) * 16 * 64;
        BF16* qs1 = smem + (warp_id * 2 + 1) * 16 * 64;
        const int64_t q_row_stride = static_cast<int64_t>(params.num_q_heads) * 64;
        const int32_t q_tok_base0 = q_start + q_tile_start;
        const int32_t valid_rows0 = dmin(16, cta_q_len);
        const int32_t valid_rows1 = dmax(0, cta_q_len - 16);
        const BF16* q_base0 =
            params.q + (static_cast<int64_t>(q_tok_base0) * params.num_q_heads + qh) * 64;
        g64_load_q_regs(q0, qs0, q_base0, q_row_stride, valid_rows0, lane);
        if (valid_rows1 > 0) {
            g64_load_q_regs(
                q1, qs1, q_base0 + static_cast<int64_t>(16) * q_row_stride,
                q_row_stride, valid_rows1, lane);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                q1[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    G64TcState st0;
    G64TcState st1;
    if (end > 0) {
        const float scale_log2e = params.attn_scale * gqa_detail::kLog2E;
        const BF16* safe_dummy = params.q;
        const auto& kv = params.paged_bf16_kv;
        const int64_t hl = static_cast<int64_t>(kv.layer_idx) * kv.layer_stride_elems +
                           static_cast<int64_t>(kvh) * kv.head_stride_elems;
        const BF16* k_pool = static_cast<const BF16*>(kv.k_base) + hl;
        const BF16* v_pool = static_cast<const BF16*>(kv.v_base) + hl;
        const int32_t* pt_row =
            kv.page_table + static_cast<int64_t>(slot) * kv.max_pages_per_seq;
        const bool aligned_pt =
            (kv.page_tokens >= kBc) && ((kv.page_tokens % kBc) == 0);
        int32_t stage = 0;

        g64_cp_async_global_paged<kBc, 128>(
            smem, smem + kStageElems, kv, k_pool, v_pool, pt_row, aligned_pt,
            slot, kvh, 0, dmin(kBc, end), safe_dummy);
        g64_cp_commit();

        // Hot unmasked prefix loop: every key in [0, unmasked_end) is visible to all active rows.
        for (int32_t key = 0; key < unmasked_end; key += kBc) {
            const int32_t next = key + kBc;
            const int32_t alt = stage ^ 1;
            g64_cp_wait_sync();
            if (next < end) {
                BF16* k_next = smem + (alt * 2) * kStageElems;
                g64_cp_async_global_paged<kBc, 128>(
                    k_next, k_next + kStageElems, kv, k_pool, v_pool, pt_row, aligned_pt,
                    slot, kvh, next, dmin(kBc, end - next), safe_dummy);
                g64_cp_commit();
            }

            BF16* k_cur = smem + (stage * 2) * kStageElems;
            BF16* v_cur = k_cur + kStageElems;
            float4 score0[kBc / 8]{};
            float4 score1[kBc / 8]{};
            g64_tc_qk_br32<kBc>(score0, score1, q0, q1, k_cur, lane);

            uint4 prob0[kBc / 16];
            uint4 prob1[kBc / 16];
            g64_tc_softmax<kBc, false>(st0, score0, prob0, key, 0, 0, 0, 0, lane, scale_log2e);
            g64_tc_softmax<kBc, false>(st1, score1, prob1, key, 0, 0, 0, 0, lane, scale_log2e);
            g64_tc_pv_br32<kBc>(st0, st1, prob0, prob1, v_cur, lane);
            stage = alt;
        }

        // Causal-diagonal tail loop (at most 1-2 tiles per query block).
        if (unmasked_end < end) {
            const int32_t r0 = lane >> 2;
            const int32_t qp0 = q_pos_0 + r0;
            const int32_t qp1 = qp0 + 8;
            const int32_t qp2 = qp0 + 16;
            const int32_t qp3 = qp0 + 24;
            const int32_t hi0 = (r0 < cta_q_len && qp0 >= 0) ? dmin(kv_len, qp0 + 1) : 0;
            const int32_t hi1 = (r0 + 8 < cta_q_len && qp1 >= 0) ? dmin(kv_len, qp1 + 1) : 0;
            const int32_t hi2 = (r0 + 16 < cta_q_len && qp2 >= 0) ? dmin(kv_len, qp2 + 1) : 0;
            const int32_t hi3 = (r0 + 24 < cta_q_len && qp3 >= 0) ? dmin(kv_len, qp3 + 1) : 0;

            for (int32_t key = unmasked_end; key < end; key += kBc) {
                const int32_t next = key + kBc;
                const int32_t alt = stage ^ 1;
                g64_cp_wait_sync();
                if (next < end) {
                    BF16* k_next = smem + (alt * 2) * kStageElems;
                    g64_cp_async_global_paged<kBc, 128>(
                        k_next, k_next + kStageElems, kv, k_pool, v_pool, pt_row, aligned_pt,
                        slot, kvh, next, dmin(kBc, end - next), safe_dummy);
                    g64_cp_commit();
                }

                BF16* k_cur = smem + (stage * 2) * kStageElems;
                BF16* v_cur = k_cur + kStageElems;
                float4 score0[kBc / 8]{};
                float4 score1[kBc / 8]{};
                g64_tc_qk_br32<kBc>(score0, score1, q0, q1, k_cur, lane);

                uint4 prob0[kBc / 16];
                uint4 prob1[kBc / 16];
                g64_tc_softmax<kBc, true>(st0, score0, prob0, key, 0, hi0, 0, hi1, lane, scale_log2e);
                g64_tc_softmax<kBc, true>(st1, score1, prob1, key, 0, hi2, 0, hi3, lane, scale_log2e);
                g64_tc_pv_br32<kBc>(st0, st1, prob0, prob1, v_cur, lane);
                stage = alt;
            }
        }
        __syncthreads();
    }

    if (params.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }

    const float sink_log2 = kHasSinks
        ? (__bfloat162float(params.attn_sinks[qh]) * gqa_detail::kLog2E)
        : -INFINITY;
    BF16* qs0 = smem + (warp_id * 2) * 16 * 64;
    BF16* qs1 = smem + (warp_id * 2 + 1) * 16 * 64;
    const int32_t q_tok_base0 = q_start + q_tile_start;
    const int32_t valid_rows0 = dmin(16, cta_q_len);
    const int32_t valid_rows1 = dmax(0, cta_q_len - 16);
    g64_store_epilogue<kHasSinks>(params, st0, q_tok_base0, valid_rows0, qh, lane, qs0, sink_log2);
    if (valid_rows1 > 0) {
        g64_store_epilogue<kHasSinks>(
            params, st1, q_tok_base0 + 16, valid_rows1, qh, lane, qs1, sink_log2);
    }
}

// ============================================================================
// High-Throughput SM120a Staged cp.async (Bc=64) BF16
// FlashAttention Prefill Fast Path (D=128, GQA group=16, aligned page/ring).
// ============================================================================
enum class PrefillSchedule : int32_t {
    Reverse = 0,
    InterleavedReverse2 = 1,
};

template <GqaKvMode kKvMode>
__device__ __forceinline__ int64_t w2_tile_base_offset(
    const GqaPrefillParams& p, int32_t slot, int32_t kvh, int32_t key_aligned) {
    static_assert(kKvMode != GqaKvMode::GlobalPagedNvfp4,
                  "w2_tile_base_offset supports BF16 modes only");
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
        const auto& v = p.swa_kv;
        const int32_t cap = v.window_size;
        const int32_t ring = ((cap & (cap - 1)) == 0) ? (key_aligned & (cap - 1))
                                                      : (key_aligned % cap);
        return static_cast<int64_t>(slot) * v.slot_stride_elems +
               static_cast<int64_t>(v.layer_idx) * v.layer_stride_elems +
               static_cast<int64_t>(ring) * v.token_stride_elems +
               static_cast<int64_t>(kvh) * v.head_stride_elems;
    } else {
        const auto& v = p.paged_bf16_kv;
        const int32_t pt = v.page_tokens;
        const int32_t lp = (pt == 256) ? (key_aligned >> 8) : (key_aligned / pt);
        const int32_t po = key_aligned - lp * pt;
        const int32_t phys =
            __ldg(&v.page_table[static_cast<int64_t>(slot) * v.max_pages_per_seq + lp]);
        return static_cast<int64_t>(phys) * v.page_stride_elems +
               static_cast<int64_t>(v.layer_idx) * v.layer_stride_elems +
               static_cast<int64_t>(po) * v.token_stride_elems +
               static_cast<int64_t>(kvh) * v.head_stride_elems;
    }
}

__device__ __forceinline__ int w2_swz(int row, int col8) {
    return row * 128 + ((col8 ^ (row & 7)) * 8);
}

template <int kBc>
__device__ __forceinline__ void w2_cp_async_tile(
    BF16* dst, const BF16* src, int64_t row_stride, int valid_rows) {
    const int c = static_cast<int>(threadIdx.x) & 15;
    const int r0 = static_cast<int>(threadIdx.x) >> 4;
    #pragma unroll
    for (int i = 0; i < kBc; i += 8) {
        const int r = i + r0;
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst + w2_swz(r, c)));
        const bool ok = (r < valid_rows);
        const BF16* sptr = src + (ok ? static_cast<int64_t>(r) * row_stride : 0) + c * 8;
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                     :: "r"(addr), "l"(sptr), "r"(ok ? 16 : 0)
                     : "memory");
    }
}

__device__ __forceinline__ void w2_cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void w2_cp_wait_sync() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

struct W2PrefillState {
    float4 o[16]{};
    float m[2] = {-3.402823466e+38f, -3.402823466e+38f};
    float l[2]{};
};

__device__ __forceinline__ void w2_load_q_regs(
    uint4 (&q)[8], BF16* sm, const BF16* src, int lane) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const int r = i + (lane >> 4);
        const int c = lane & 15;
        *reinterpret_cast<uint4*>(sm + w2_swz(r, c)) =
            gqa_detail::ld_global_ca_u4(src + r * 128 + c * 8);
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        auto& a = q[i];
        gqa_detail::ldmatrix_x4_b16(
            a.x, a.y, a.z, a.w, sm + w2_swz(lane & 15, 2 * i + (lane >> 4)));
    }
}

template <bool kHalf, int kBegin, int kEnd>
__device__ __forceinline__ void w3_qk64(
    float4 (&s)[8], const uint4 (&q)[8], const BF16* k, int lane) {
    const int r = (lane & 7) + ((lane >> 4) * 8);
    const int c = (lane >> 3) & 1;
    #pragma unroll
    for (int i = kBegin; i < kEnd; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 b;
            gqa_detail::ldmatrix_x4_b16(b.x, b.y, b.z, b.w, k + w2_swz(16 * j + r, 2 * i + c));
            gqa_detail::mma_m16n8k16<kHalf>(
                s[2 * j].x, s[2 * j].y, s[2 * j].z, s[2 * j].w,
                q[i].x, q[i].y, q[i].z, q[i].w, b.x, b.y);
            gqa_detail::mma_m16n8k16<kHalf>(
                s[2 * j + 1].x, s[2 * j + 1].y, s[2 * j + 1].z, s[2 * j + 1].w,
                q[i].x, q[i].y, q[i].z, q[i].w, b.z, b.w);
        }
    }
}

template <bool kHalf, int kBegin, int kEnd>
__device__ __forceinline__ void w3_pv64(
    W2PrefillState& st, const uint4 (&prob)[4], const BF16* v, int lane) {
    #pragma unroll
    for (int i = kBegin; i < kEnd; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 b;
            gqa_detail::ldmatrix_x4_trans_b16(
                b.x, b.y, b.z, b.w, v + w2_swz(16 * j + (lane & 15), 2 * i + (lane >> 4)));
            gqa_detail::mma_m16n8k16<kHalf>(
                st.o[2 * i].x, st.o[2 * i].y, st.o[2 * i].z, st.o[2 * i].w,
                prob[j].x, prob[j].y, prob[j].z, prob[j].w, b.x, b.y);
            gqa_detail::mma_m16n8k16<kHalf>(
                st.o[2 * i + 1].x, st.o[2 * i + 1].y, st.o[2 * i + 1].z, st.o[2 * i + 1].w,
                prob[j].x, prob[j].y, prob[j].z, prob[j].w, b.z, b.w);
        }
    }
}

template <int kBc>
__device__ __forceinline__ void w2_softmax(
    W2PrefillState& st,
    float4 (&s)[kBc / 8],
    uint4 (&prob)[kBc / 16],
    int lo,
    int hi,
    int lane,
    float scale_log2e) {
    if (lo > 0 || hi < kBc) {
        #pragma unroll
        for (int i = 0; i < kBc / 8; ++i) {
            const int r = 8 * i + 2 * (lane & 3);
            if (r < lo || r >= hi) { s[i].x = -INFINITY; s[i].z = -INFINITY; }
            if (r + 1 < lo || r + 1 >= hi) { s[i].y = -INFINITY; s[i].w = -INFINITY; }
        }
    }
    float alpha[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < kBc / 8; ++i) {
            const float a = h ? s[i].z : s[i].x;
            const float b = h ? s[i].w : s[i].y;
            mx = fmaxf(mx, fmaxf(a, b));
        }
        mx = row4_max(mx);
        const float m_new = fmaxf(st.m[h], mx * scale_log2e);
        alpha[h] = gqa_detail::ex2_approx_ftz_f32(st.m[h] - m_new);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < kBc / 8; ++i) {
            const float a = h ? s[i].z : s[i].x;
            const float b = h ? s[i].w : s[i].y;
            const float x = gqa_detail::ex2_approx_ftz_f32(fmaf(a, scale_log2e, -m_new));
            const float y = gqa_detail::ex2_approx_ftz_f32(fmaf(b, scale_log2e, -m_new));
            sum += x + y;
            const Word pack = gqa_detail::pack_pair<false>(x, y);
            uint4& p = prob[i / 2];
            if (i & 1) {
                if (h) p.w = pack; else p.z = pack;
            } else {
                if (h) p.y = pack; else p.x = pack;
            }
        }
        st.m[h] = m_new;
        st.l[h] = fmaf(st.l[h], alpha[h], sum);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        st.o[i].x *= alpha[0];
        st.o[i].y *= alpha[0];
        st.o[i].z *= alpha[1];
        st.o[i].w *= alpha[1];
    }
}

__device__ __forceinline__ void w2_store_epilogue(
    const GqaPrefillParams& p, W2PrefillState& st, int tok, int kvh, int lane, BF16* sm) {
    const bool has_gate = (p.gate != nullptr) && (p.gate_act != GqaGateActivation::None);
    const int q_width = p.num_q_heads * 128;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float lsum = row4_sum(st.l[h]);
        const float inv = (lsum > 0.0f) ? gqa_detail::fast_rcp_pos_f32(lsum) : 0.0f;
        const int r = (lane >> 2) + h * 8;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = (h ? st.o[i].z : st.o[i].x) * inv;
            float y = (h ? st.o[i].w : st.o[i].y) * inv;
            if (has_gate) {
                const BF16* g = p.gate + static_cast<int64_t>(tok) * p.gate_row_stride +
                                (kvh * 16 + r) * 128 + 8 * i + 2 * (lane & 3);
                x *= gqa_detail::apply_gate_act_dev(__bfloat162float(g[0]), p.gate_act);
                y *= gqa_detail::apply_gate_act_dev(__bfloat162float(g[1]), p.gate_act);
            }
            *reinterpret_cast<__nv_bfloat162*>(sm + w2_swz(r, i) + 2 * (lane & 3)) =
                __floats2bfloat162_rn(x, y);
        }
    }
    __syncwarp();
    BF16* out = p.out + static_cast<int64_t>(tok) * q_width + kvh * 16 * 128;
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const int r = i + (lane >> 4);
        const int c = lane & 15;
        *reinterpret_cast<uint4*>(out + r * 128 + c * 8) =
            *reinterpret_cast<uint4*>(sm + w2_swz(r, c));
    }
}

// Staged 4-warp Prefill Kernel (BF16 modes only: LocalSwaBf16, GlobalPagedBf16):
// kBc = 64, staggered cp.async K/V overlap, InterleavedReverse2 (when num_kv_heads == 2)
// or reverse schedule.
template <GqaKvMode kKvMode, int kBc>
__global__ __launch_bounds__(128, 2)
void gqa_prefill_tc_g16_d128_w2_kernel(GqaPrefillParams p, PrefillSchedule sched) {
    static_assert(kKvMode != GqaKvMode::GlobalPagedNvfp4 && kBc == 64,
                  "w2_kernel supports BF16 modes with kBc == 64 only");
    if (p.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int start = __ldg(&p.cu_q_seqlens[seq]);
    const int len = __ldg(&p.cu_q_seqlens[seq + 1]) - start;
    if (len <= 0) {
        if (p.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }

    int kvh = static_cast<int>(blockIdx.y);
    int tile = static_cast<int>(blockIdx.x);
    const int nt = (len + 3) >> 2;
    if (sched == PrefillSchedule::InterleavedReverse2) {
        kvh = tile & 1;
        tile >>= 1;
    }
    if (tile >= nt) {
        if (p.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }
    tile = nt - 1 - tile;

    const int qi = tile * 4 + warp;
    const int tok = start + dmin(qi, len - 1);
    const int kvlen = __ldg(&p.seq_kv_lens[seq]);
    const int slot = __ldg(&p.seq_slot_ids[seq]);
    const int sw = p.sliding_window;
    const int pos = kvlen - len + tile * 4;
    const int first = (sw > 0) ? ((dmax(0, pos - (sw - 1)) / kBc) * kBc) : 0;
    const int end = dmin(kvlen, pos + 4);
    const int hi = dmin(kvlen, pos + warp + 1);
    const int lo = (sw > 0) ? dmax(0, hi - sw) : 0;
    const float scale_log2e = p.attn_scale * gqa_detail::kLog2E;

    // 48 KiB SMEM: Q staging [64, 128] (16 KiB) + K [64, 128] (16 KiB) + V [64, 128] (16 KiB).
    __shared__ __align__(16) BF16 buf[192 * 128];
    BF16* qs = buf + warp * 16 * 128;
    BF16* ks = buf + 64 * 128;
    BF16* vs = buf + 128 * 128;

    uint4 q[8];
    const int q_width = p.num_q_heads * 128;
    w2_load_q_regs(q, qs, p.q + static_cast<int64_t>(tok) * q_width + kvh * 16 * 128, lane);

    W2PrefillState st;
    if (first < end) {
        const BF16* kpool = (kKvMode == GqaKvMode::LocalSwaBf16)
            ? static_cast<const BF16*>(p.swa_kv.k_base)
            : static_cast<const BF16*>(p.paged_bf16_kv.k_base);
        const BF16* vpool = (kKvMode == GqaKvMode::LocalSwaBf16)
            ? static_cast<const BF16*>(p.swa_kv.v_base)
            : static_cast<const BF16*>(p.paged_bf16_kv.v_base);
        const int64_t row_stride = (kKvMode == GqaKvMode::LocalSwaBf16)
            ? p.swa_kv.token_stride_elems
            : p.paged_bf16_kv.token_stride_elems;

        int64_t cur_off = w2_tile_base_offset<kKvMode>(p, slot, kvh, first);
        w2_cp_async_tile<kBc>(ks, kpool + cur_off, row_stride, end - first);
        w2_cp_commit();

        for (int key = first; key < end; key += kBc) {
            const int next = key + kBc;
            const bool more = (next < end);
            const int64_t next_off =
                more ? w2_tile_base_offset<kKvMode>(p, slot, kvh, next) : 0;

            w2_cp_wait_sync(); // K[t] ready and V[t-1] reads complete
            w2_cp_async_tile<kBc>(vs, vpool + cur_off, row_stride, end - key);
            w2_cp_commit();

            float4 score[kBc / 8]{};
            w3_qk64<false, 0, 8>(score, q, ks, lane);

            uint4 prob[kBc / 16];
            w2_softmax<kBc>(st, score, prob, lo - key, hi - key, lane, scale_log2e);

            w2_cp_wait_sync(); // V[t] ready and K[t] no longer needed
            if (more) {
                w2_cp_async_tile<kBc>(ks, kpool + next_off, row_stride, end - next);
                w2_cp_commit();
            }

            w3_pv64<false, 0, 8>(st, prob, vs, lane);
            cur_off = next_off;
        }
    }

    if (p.pdl_trigger) {
        __syncthreads();
        gqa_detail::pdl_trigger_launch();
    }
    if (qi < len) {
        w2_store_epilogue(p, st, tok, kvh, lane, qs);
    }
}

// ============================================================================
// SM120a Zero-Cvt FP16-MMA Bc=64 Staggered-Ahead Global NVFP4 Prefill
// Automatically falls back to CTA-uniform BF16 MMA if any |Q|>16384 or subnormal (<2^-17)
// or when compiled for plain sm_120 (`120-real`). Strict FP32 accumulation (TF32:0).
// ============================================================================
__device__ __forceinline__ bool w3_load_q_regs(
    uint4 (&q)[8], BF16* sm, const BF16* src, int lane) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const int r = i + (lane >> 4);
        const int c = lane & 15;
        *reinterpret_cast<uint4*>(sm + w2_swz(r, c)) =
            gqa_detail::ld_global_ca_u4(src + r * 128 + c * 8);
    }
    __syncwarp();
    Word peak = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        auto& a = q[i];
        gqa_detail::ldmatrix_x4_b16(
            a.x, a.y, a.z, a.w, sm + w2_swz(lane & 15, 2 * i + (lane >> 4)));
        peak = max(peak, max(max(gqa_detail::max_abs_bf16x2(a.x), gqa_detail::max_abs_bf16x2(a.y)),
                             max(gqa_detail::max_abs_bf16x2(a.z), gqa_detail::max_abs_bf16x2(a.w))));
    }
    const bool safe = !__syncthreads_or(peak > 0x4680u);
#if Q4_GQA_HAS_E2M1_CVT
    if (safe) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 a = q[i];
            q[i] = make_uint4(gqa_detail::bf16x2_to_f16x2(a.x), gqa_detail::bf16x2_to_f16x2(a.y),
                              gqa_detail::bf16x2_to_f16x2(a.z), gqa_detail::bf16x2_to_f16x2(a.w));
        }
    }
    return safe;
#else
    (void)safe;
    return false;
#endif
}

struct W3PackedSlice {
    uint4 data;
    uint16_t scales;
};

struct W3Nvfp4Pages {
    const uint8_t* base;
    const int32_t* table;
    int64_t page_stride;
    int64_t token_stride;
    int32_t page_mask;
    int32_t page_shift;

    __device__ __forceinline__ const uint8_t* locate(int32_t key) const {
        const int32_t phys = __ldg(table + (key >> page_shift));
        return base + static_cast<int64_t>(phys) * page_stride +
               static_cast<int64_t>(key & page_mask) * token_stride;
    }
};

template <bool kValue>
__device__ __forceinline__ W3PackedSlice w3_fetch_nvfp4_slice(
    const uint8_t* entry, int32_t valid) {
    if (static_cast<int32_t>(threadIdx.x >> 2) >= valid) return {};
    const int32_t c = static_cast<int32_t>(threadIdx.x) & 3;
    const uint4 data = gqa_detail::ld_global_na_en_u4(
        entry + (kValue ? kGqaNvfp4VDataOffset : kGqaNvfp4KDataOffset) + 16 * c);
    const uint16_t scales = __ldg(
        reinterpret_cast<const uint16_t*>(
            entry + (kValue ? kGqaNvfp4VScaleOffset : kGqaNvfp4KScaleOffset)) + c);
    return {data, scales};
}

template <bool kHalf>
__device__ __forceinline__ void w3_expand_nvfp4_slice(BF16* dst, W3PackedSlice x) {
    const int32_t r = static_cast<int32_t>(threadIdx.x) >> 2;
    const int32_t sw = ((static_cast<int32_t>(threadIdx.x) & 3) * 4) ^ (r & 7);
    uint4* row = reinterpret_cast<uint4*>(dst + r * 128);
#if Q4_GQA_HAS_E2M1_CVT
    if constexpr (kHalf) {
        Word s;
        asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(s) : "h"(x.scales));
        const Word lo = __byte_perm(s, s, 0x1010u);
        const Word hi = __byte_perm(s, s, 0x3232u);
        row[sw ^ 0] = gqa_detail::expand8_f16(x.data.x, lo);
        row[sw ^ 1] = gqa_detail::expand8_f16(x.data.y, lo);
        row[sw ^ 2] = gqa_detail::expand8_f16(x.data.z, hi);
        row[sw ^ 3] = gqa_detail::expand8_f16(x.data.w, hi);
        return;
    }
#endif
    uint4 y[4];
    gqa_detail::dequant_nvfp4_32_to_bf16(
        x.data, static_cast<uint8_t>(x.scales & 0xFFu),
        static_cast<uint8_t>(x.scales >> 8), y);
    #pragma unroll
    for (int i = 0; i < 4; ++i) row[sw ^ i] = y[i];
}

template <bool kHalf>
__device__ __forceinline__ void w3_softmax64(
    W2PrefillState& st, float4 (&s)[8], uint4 (&prob)[4], int hi, int lane, float scale_log2e) {
    if (hi < 64) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 8 * i + 2 * (lane & 3);
            if (r >= hi) { s[i].x = -INFINITY; s[i].z = -INFINITY; }
            if (r + 1 >= hi) { s[i].y = -INFINITY; s[i].w = -INFINITY; }
        }
    }
    float alpha[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = h ? s[i].z : s[i].x;
            const float b = h ? s[i].w : s[i].y;
            mx = fmaxf(mx, fmaxf(a, b));
        }
        mx = row4_max(mx);
        const float m = fmaxf(st.m[h], mx);
        alpha[h] = gqa_detail::ex2_approx_ftz_f32((st.m[h] - m) * scale_log2e);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = h ? s[i].z : s[i].x;
            const float b = h ? s[i].w : s[i].y;
            const float x = gqa_detail::ex2_approx_ftz_f32((a - m) * scale_log2e);
            const float y = gqa_detail::ex2_approx_ftz_f32((b - m) * scale_log2e);
            sum += x + y;
            const Word packed = gqa_detail::pack_pair<kHalf>(x, y);
            uint4& p = prob[i / 2];
            if (i & 1) {
                if (h) p.w = packed; else p.z = packed;
            } else {
                if (h) p.y = packed; else p.x = packed;
            }
        }
        st.m[h] = m;
        st.l[h] = fmaf(st.l[h], alpha[h], sum);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        st.o[i].x *= alpha[0];
        st.o[i].y *= alpha[0];
        st.o[i].z *= alpha[1];
        st.o[i].w *= alpha[1];
    }
}

template <bool kHalf>
__device__ __forceinline__ void w3_stagger64_ahead(
    W2PrefillState& st, const uint4 (&q)[8], BF16* ks, BF16* vs,
    W3Nvfp4Pages pages, int end, int hi, int lane, float scale_log2e) {
    const int64_t half_tile_bytes = 32 * pages.token_stride;
    const uint8_t* entry = pages.locate(0);
    const W3PackedSlice k0 = w3_fetch_nvfp4_slice<false>(entry, end);
    const W3PackedSlice k1 = w3_fetch_nvfp4_slice<false>(entry + half_tile_bytes, end - 32);
    W3PackedSlice v0 = w3_fetch_nvfp4_slice<true>(entry, end);
    W3PackedSlice v1 = w3_fetch_nvfp4_slice<true>(entry + half_tile_bytes, end - 32);
    w3_expand_nvfp4_slice<kHalf>(ks, k0);
    w3_expand_nvfp4_slice<kHalf>(ks + 32 * 128, k1);

    for (int key = 0; key < end; key += 64) {
        const int next = key + 64;
        const bool more = (next < end);
        const uint8_t* future = more ? pages.locate(next) : nullptr;
        __syncthreads(); // K[t] ready; V[t-1] retired.

        float4 score[8]{};
        w3_qk64<kHalf, 0, 4>(score, q, ks, lane);
        w3_expand_nvfp4_slice<kHalf>(vs, v0);

        W3PackedSlice a{}, b{};
        if (more) {
            a = w3_fetch_nvfp4_slice<false>(future, end - next);
            v0 = w3_fetch_nvfp4_slice<true>(future, end - next);
        }
        w3_qk64<kHalf, 4, 8>(score, q, ks, lane);
        w3_expand_nvfp4_slice<kHalf>(vs + 32 * 128, v1);
        if (more) {
            b = w3_fetch_nvfp4_slice<false>(future + half_tile_bytes, end - next - 32);
            v1 = w3_fetch_nvfp4_slice<true>(future + half_tile_bytes, end - next - 32);
        }

        uint4 prob[4];
        w3_softmax64<kHalf>(st, score, prob, hi - key, lane, scale_log2e);
        __syncthreads(); // V[t] ready; K[t] retired.

        w3_pv64<kHalf, 0, 4>(st, prob, vs, lane);
        if (more) w3_expand_nvfp4_slice<kHalf>(ks, a);
        w3_pv64<kHalf, 4, 8>(st, prob, vs, lane);
        if (more) w3_expand_nvfp4_slice<kHalf>(ks + 32 * 128, b);
    }
}

__global__ __launch_bounds__(128, 2)
void gqa_prefill_tc_g16_d128_w3_nvfp4_kernel(GqaPrefillParams p, PrefillSchedule sched) {
    if (p.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }

    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int start = __ldg(&p.cu_q_seqlens[seq]);
    const int len = __ldg(&p.cu_q_seqlens[seq + 1]) - start;
    if (len <= 0) {
        if (p.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }

    int kvh = static_cast<int>(blockIdx.y);
    int tile = static_cast<int>(blockIdx.x);
    const int nt = (len + 3) >> 2;
    if (sched == PrefillSchedule::InterleavedReverse2) {
        kvh = tile & 1;
        tile >>= 1;
    }
    if (tile >= nt) {
        if (p.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }
    tile = nt - 1 - tile;

    const int qi = tile * 4 + warp;
    const int tok = start + dmin(qi, len - 1);
    const int kvlen = __ldg(&p.seq_kv_lens[seq]);
    const int slot = __ldg(&p.seq_slot_ids[seq]);
    const int pos = kvlen - len + tile * 4;
    const int end = dmin(kvlen, pos + 4);
    const int hi = dmin(kvlen, pos + warp + 1);
    const float scale_log2e = p.attn_scale * gqa_detail::kLog2E;

    // 48 KiB SMEM: Q staging [64, 128] (16 KiB) + K [64, 128] (16 KiB) + V [64, 128] (16 KiB).
    __shared__ __align__(16) BF16 buf[192 * 128];
    BF16* qs = buf + warp * 16 * 128;
    BF16* ks = buf + 64 * 128;
    BF16* vs = buf + 128 * 128;

    uint4 q[8];
    const int q_width = p.num_q_heads * 128;
    const bool half_path =
        w3_load_q_regs(q, qs, p.q + static_cast<int64_t>(tok) * q_width + kvh * 16 * 128, lane);

    W2PrefillState st;
    if (end > 0) {
        const auto& f = p.paged_nvfp4_kv;
        const W3Nvfp4Pages pages{
            f.kv_base + static_cast<int64_t>(f.layer_idx) * f.layer_stride_bytes +
                static_cast<int64_t>(kvh) * f.head_stride_bytes +
                static_cast<int64_t>(tid >> 2) * f.token_stride_bytes,
            f.page_table + static_cast<int64_t>(slot) * f.max_pages_per_seq,
            f.page_stride_bytes,
            f.token_stride_bytes,
            f.page_tokens - 1,
            __ffs(f.page_tokens) - 1,
        };
        if (half_path) {
            w3_stagger64_ahead<true>(st, q, ks, vs, pages, end, hi, lane, scale_log2e);
        } else {
            w3_stagger64_ahead<false>(st, q, ks, vs, pages, end, hi, lane, scale_log2e);
        }
    }

    if (p.pdl_trigger) {
        __syncthreads();
        gqa_detail::pdl_trigger_launch();
    }
    if (qi < len) {
        w2_store_epilogue(p, st, tok, kvh, lane, qs);
    }
}

// ============================================================================
// SM120a 8-Warp (Br=8, 256T) Global Prefill & Split-KV Prefill
// - BF16 uses 8w-db64-256 (64 KiB dynamic shared memory, double-buffered cp.async.L2::256B).
// - NVFP4 uses 8w-st64 (32 KiB shared memory, staggered FP16-MMA).
// - Split-KV is optional for long prefixes when workspace is available.
// ============================================================================
struct W4Bf16Pages256 {
    const BF16* k;
    const BF16* v;
    const int32_t* table;
    int64_t page_stride;

    __device__ __forceinline__ int64_t locate(int32_t key) const {
        return static_cast<int64_t>(__ldg(table + (key >> 8))) * page_stride +
               static_cast<int64_t>(key & 255) * 256;
    }
};

__device__ __forceinline__ void w4_cp64_256b(BF16* dst, const BF16* src, int32_t valid) {
    const int c = static_cast<int>(threadIdx.x) & 15;
    const int r = static_cast<int>(threadIdx.x) >> 4;
    const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(dst + w2_swz(r, c)));
    src += r * 256 + c * 8;
    #pragma unroll
    for (int i = 0; i < 64; i += 16) {
        const int bytes = (r + i < valid) ? 16 : 0;
        asm volatile("cp.async.cg.shared.global.L2::256B [%0],[%1],16,%2;"
                     :: "r"(sm + static_cast<uint32_t>(i * 256)),
                        "l"(src + i * 256), "r"(bytes) : "memory");
    }
}

__device__ __forceinline__ void w4_bf16_db64_loop(
    W2PrefillState& st, const uint4 (&q)[8], BF16* ks, BF16* vs,
    W4Bf16Pages256 pages, int end, int hi, int lane, float scale_log2e) {
    int stage = 0;
    int64_t off = pages.locate(0);
    w4_cp64_256b(ks, pages.k + off, end);
    w4_cp64_256b(vs, pages.v + off, end);
    w2_cp_commit();
    for (int key = 0; key < end; key += 64) {
        const int next = key + 64;
        const int alt = stage ^ (64 * 128);
        const bool more = (next < end);
        const int64_t future = more ? pages.locate(next) : 0;
        w2_cp_wait_sync();
        if (more) {
            w4_cp64_256b(ks + alt, pages.k + future, end - next);
            w4_cp64_256b(vs + alt, pages.v + future, end - next);
            w2_cp_commit();
        }
        float4 s[8]{};
        uint4 prob[4];
        w3_qk64<false, 0, 8>(s, q, ks + stage, lane);
        w3_softmax64<false>(st, s, prob, hi - key, lane, scale_log2e);
        w3_pv64<false, 0, 8>(st, prob, vs + stage, lane);
        stage = alt;
    }
}

template <bool kHalf>
__device__ __forceinline__ void w4_nvfp4_st64_loop(
    W2PrefillState& st, const uint4 (&q)[8], BF16* ks, BF16* vs,
    W3Nvfp4Pages pages, int end, int hi, int lane, float scale_log2e) {
    const uint8_t* entry = pages.locate(0);
    const W3PackedSlice k0 = w3_fetch_nvfp4_slice<false>(entry, end);
    W3PackedSlice v0 = w3_fetch_nvfp4_slice<true>(entry, end);
    w3_expand_nvfp4_slice<kHalf>(ks, k0);

    for (int key = 0; key < end; key += 64) {
        const int next = key + 64;
        const bool more = (next < end);
        const uint8_t* future = more ? pages.locate(next) : nullptr;
        __syncthreads(); // K[t] ready, V[t-1] retired

        float4 s[8]{};
        W3PackedSlice k_next{};
        w3_qk64<kHalf, 0, 4>(s, q, ks, lane);
        w3_expand_nvfp4_slice<kHalf>(vs, v0);
        if (more) {
            k_next = w3_fetch_nvfp4_slice<false>(future, end - next);
            v0 = w3_fetch_nvfp4_slice<true>(future, end - next);
        }
        w3_qk64<kHalf, 4, 8>(s, q, ks, lane);

        uint4 prob[4];
        w3_softmax64<kHalf>(st, s, prob, hi - key, lane, scale_log2e);
        __syncthreads(); // V[t] ready, K[t] retired

        w3_pv64<kHalf, 0, 4>(st, prob, vs, lane);
        if (more) w3_expand_nvfp4_slice<kHalf>(ks, k_next);
        w3_pv64<kHalf, 4, 8>(st, prob, vs, lane);
    }
}

// 8-warp (Br=8, 256T) Global BF16 (64 KiB dyn SMEM) & Global NVFP4 (32 KiB SMEM) Prefill.
// Uses InterleavedReverse2 scheduling (num_kv_heads == 2).
template <GqaKvMode kKvMode>
__global__ __launch_bounds__(256, 1)
void gqa_prefill_tc_g16_d128_w4_8w_kernel(GqaPrefillParams p) {
    static_assert(kKvMode != GqaKvMode::LocalSwaBf16,
                  "LocalSwaBf16 uses gqa_prefill_tc_g16_d128_w2_kernel");
    if (p.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }
    const int seq = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int start = __ldg(&p.cu_q_seqlens[seq]);
    const int len = __ldg(&p.cu_q_seqlens[seq + 1]) - start;
    if (len <= 0) {
        if (p.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }

    const int nt = (len + 7) >> 3;
    int tile = static_cast<int>(blockIdx.x);
    const int kvh = tile & 1;
    tile >>= 1;
    if (tile >= nt) {
        if (p.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }
    tile = nt - 1 - tile;

    const int qi = tile * 8 + warp;
    const int tok = start + dmin(qi, len - 1);
    const int kvlen = __ldg(&p.seq_kv_lens[seq]);
    const int slot = __ldg(&p.seq_slot_ids[seq]);
    const int pos = kvlen - len + tile * 8;
    const int end = dmin(kvlen, pos + 8);
    const int hi = dmin(kvlen, pos + warp + 1);
    const float scale_log2e = p.attn_scale * gqa_detail::kLog2E;

    extern __shared__ __align__(16) BF16 sm[];
    BF16* qs = sm + warp * 16 * 128;
    const BF16* src = p.q + static_cast<int64_t>(tok) * 4096 + kvh * 16 * 128;
    uint4 q[8];
    W2PrefillState st;

    if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        const bool half_path = w3_load_q_regs(q, qs, src, lane);
        if (end > 0) {
            const auto& f = p.paged_nvfp4_kv;
            const W3Nvfp4Pages pages{
                f.kv_base + static_cast<int64_t>(f.layer_idx) * f.layer_stride_bytes +
                    kvh * 144 + (tid >> 2) * 288,
                f.page_table + static_cast<int64_t>(slot) * f.max_pages_per_seq,
                f.page_stride_bytes, 288, 255, 8,
            };
            if (half_path) {
                w4_nvfp4_st64_loop<true>(st, q, sm, sm + 64 * 128, pages, end, hi, lane, scale_log2e);
            } else {
                w4_nvfp4_st64_loop<false>(st, q, sm, sm + 64 * 128, pages, end, hi, lane, scale_log2e);
            }
        }
    } else {
        w2_load_q_regs(q, qs, src, lane);
        __syncthreads();
        if (end > 0) {
            const auto& f = p.paged_bf16_kv;
            const int64_t bias = static_cast<int64_t>(f.layer_idx) * f.layer_stride_elems + kvh * 128;
            const W4Bf16Pages256 pages{
                static_cast<const BF16*>(f.k_base) + bias,
                static_cast<const BF16*>(f.v_base) + bias,
                f.page_table + static_cast<int64_t>(slot) * f.max_pages_per_seq,
                f.page_stride_elems,
            };
            w4_bf16_db64_loop(st, q, sm, sm + 128 * 128, pages, end, hi, lane, scale_log2e);
        }
    }

    __syncthreads(); // Return aliased KV storage to output staging warps
    if (p.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }
    if (qi < len) {
        w2_store_epilogue(p, st, tok, kvh, lane, qs);
    }
}

// Split-KV Prefill: partitions 256-token pages across `nsplit` thread blocks for long-prefix
// chunked or incremental prefill, then merges in FP32.
struct W4PrefillSplitPartial {
    float4 o[8][64];
    float4 ml[8];
};
static_assert(sizeof(W4PrefillSplitPartial) == 8320, "W4PrefillSplitPartial size mismatch");

template <bool kNvfp4>
__global__ __launch_bounds__(256, 1)
void gqa_prefill_tc_g16_d128_w4_split_segment_kernel(
    GqaPrefillParams p, int32_t nsplit) {
    if (p.pdl_wait) {
        gqa_detail::pdl_wait_primary();
    }
    const int split = static_cast<int>(blockIdx.z) % nsplit;
    const int seq = static_cast<int>(blockIdx.z) / nsplit;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int start = __ldg(&p.cu_q_seqlens[seq]);
    const int len = __ldg(&p.cu_q_seqlens[seq + 1]) - start;
    if (len <= 0) {
        gqa_detail::pdl_trigger_launch();
        return;
    }

    const int nt = (len + 7) >> 3;
    int tile = static_cast<int>(blockIdx.x);
    const int kvh = tile & 1;
    tile >>= 1;
    if (tile >= nt) {
        gqa_detail::pdl_trigger_launch();
        return;
    }
    tile = nt - 1 - tile;

    const int qi = tile * 8 + warp;
    const int tok = start + dmin(qi, len - 1);
    const int kvlen = __ldg(&p.seq_kv_lens[seq]);
    const int slot = __ldg(&p.seq_slot_ids[seq]);
    const int pos = kvlen - len + tile * 8;
    const int limit = dmin(kvlen, pos + 8);
    const int np = (limit + 255) >> 8;
    const int first_page = (np * split) / nsplit;
    const int end_page = (np * (split + 1)) / nsplit;
    const int seg_end = dmin(limit, end_page * 256) - first_page * 256;
    const int hi = dmin(seg_end, pos + warp + 1 - first_page * 256);
    const float scale_log2e = p.attn_scale * gqa_detail::kLog2E;

    extern __shared__ __align__(16) BF16 sm[];
    const BF16* src = p.q + static_cast<int64_t>(tok) * 4096 + kvh * 2048;
    uint4 q[8];
    W2PrefillState st;

    if constexpr (kNvfp4) {
        const bool half_path = w3_load_q_regs(q, sm + warp * 2048, src, lane);
        if (seg_end > 0) {
            const auto& f = p.paged_nvfp4_kv;
            const W3Nvfp4Pages pages{
                f.kv_base + static_cast<int64_t>(f.layer_idx) * f.layer_stride_bytes +
                    kvh * 144 + (tid >> 2) * 288,
                f.page_table + static_cast<int64_t>(slot) * f.max_pages_per_seq + first_page,
                f.page_stride_bytes, 288, 255, 8,
            };
            if (half_path) {
                w4_nvfp4_st64_loop<true>(st, q, sm, sm + 8192, pages, seg_end, hi, lane, scale_log2e);
            } else {
                w4_nvfp4_st64_loop<false>(st, q, sm, sm + 8192, pages, seg_end, hi, lane, scale_log2e);
            }
        }
    } else {
        w2_load_q_regs(q, sm + warp * 2048, src, lane);
        __syncthreads();
        if (seg_end > 0) {
            const auto& f = p.paged_bf16_kv;
            const int64_t bias = static_cast<int64_t>(f.layer_idx) * f.layer_stride_elems + kvh * 128;
            const W4Bf16Pages256 pages{
                static_cast<const BF16*>(f.k_base) + bias,
                static_cast<const BF16*>(f.v_base) + bias,
                f.page_table + static_cast<int64_t>(slot) * f.max_pages_per_seq + first_page,
                f.page_stride_elems,
            };
            w4_bf16_db64_loop(st, q, sm, sm + 16384, pages, seg_end, hi, lane, scale_log2e);
        }
    }

    gqa_detail::pdl_trigger_launch();
    if (qi >= len) return;

    W4PrefillSplitPartial& dst =
        static_cast<W4PrefillSplitPartial*>(p.workspace)[(static_cast<int64_t>(tok) * 2 + kvh) * nsplit + split];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        dst.o[lane >> 2][4 * i + (lane & 3)] = st.o[i];
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        st.l[j] = row4_sum(st.l[j]);
    }
    if ((lane & 3) == 0) {
        dst.ml[lane >> 2] = make_float4(st.m[0], st.m[1], st.l[0], st.l[1]);
    }
}

__global__ __launch_bounds__(128)
void gqa_prefill_tc_g16_d128_w4_split_merge_kernel(GqaPrefillParams p, int32_t nsplit) {
    gqa_detail::pdl_wait_primary();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int seq = static_cast<int>(blockIdx.z);
    const int start = __ldg(&p.cu_q_seqlens[seq]);
    const int end_q = __ldg(&p.cu_q_seqlens[seq + 1]);
    const int tok = start + (static_cast<int>(blockIdx.x) >> 2);
    if (tok >= end_q) {
        if (p.pdl_trigger) gqa_detail::pdl_trigger_launch();
        return;
    }

    const int kvh = (static_cast<int>(blockIdx.x) >> 1) & 1;
    const int pair = (static_cast<int>(blockIdx.x) & 1) * 4 + warp;
    const W4PrefillSplitPartial* src =
        static_cast<const W4PrefillSplitPartial*>(p.workspace) +
        (static_cast<int64_t>(tok) * 2 + kvh) * nsplit;

    const float4 ml = (lane < nsplit) ? src[lane].ml[pair]
                                      : make_float4(-INFINITY, -INFINITY, 0.0f, 0.0f);
    const float m0 = gqa_detail::warp_max(ml.x);
    const float m1 = gqa_detail::warp_max(ml.y);
    const float scale = p.attn_scale * gqa_detail::kLog2E;
    const float a0 = (ml.z > 0.0f && m0 != -INFINITY)
        ? gqa_detail::ex2_approx_ftz_f32((ml.x - m0) * scale) : 0.0f;
    const float a1 = (ml.w > 0.0f && m1 != -INFINITY)
        ? gqa_detail::ex2_approx_ftz_f32((ml.y - m1) * scale) : 0.0f;
    const float d0 = gqa_detail::warp_sum(a0 * ml.z);
    const float d1 = gqa_detail::warp_sum(a1 * ml.w);

    float4 o[2]{};
    #pragma unroll 2
    for (int s = 0; s < nsplit; ++s) {
        const float x = __shfl_sync(0xffffffffu, a0, s);
        const float y = __shfl_sync(0xffffffffu, a1, s);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 a = src[s].o[pair][j * 32 + lane];
            o[j].x = fmaf(x, a.x, o[j].x);
            o[j].y = fmaf(x, a.y, o[j].y);
            o[j].z = fmaf(y, a.z, o[j].z);
            o[j].w = fmaf(y, a.w, o[j].w);
        }
    }

    if (p.pdl_trigger) {
        gqa_detail::pdl_trigger_launch();
    }

    const bool has_gate = (p.gate != nullptr) && (p.gate_act != GqaGateActivation::None);
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float denom = r ? d1 : d0;
        const float inv = (denom > 0.0f) ? gqa_detail::fast_rcp_pos_f32(denom) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = (kvh * 16 + pair + 8 * r) * 128 + j * 64 + 2 * lane;
            float x = (r ? o[j].z : o[j].x) * inv;
            float y = (r ? o[j].w : o[j].y) * inv;
            if (has_gate) {
                const BF16* g = p.gate + static_cast<int64_t>(tok) * p.gate_row_stride + c;
                x *= gqa_detail::apply_gate_act_dev(__bfloat162float(g[0]), p.gate_act);
                y *= gqa_detail::apply_gate_act_dev(__bfloat162float(g[1]), p.gate_act);
            }
            *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<int64_t>(tok) * 4096 + c) =
                __floats2bfloat162_rn(x, y);
        }
    }
}

inline void ensure_w4_prefill_smem_attr() {
    static const bool configured = []() {
        Q4_CHECK(cudaFuncSetAttribute(
            gqa_prefill_tc_g16_d128_w4_8w_kernel<GqaKvMode::GlobalPagedBf16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        Q4_CHECK(cudaFuncSetAttribute(
            gqa_prefill_tc_g16_d128_w4_split_segment_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
        return true;
    }();
    (void)configured;
}

inline int plan_w4_prefill_splits(const GqaPrefillParams& params) noexcept {
    if (params.workspace == nullptr || params.workspace_bytes == 0 ||
        params.sliding_window != 0 || params.num_kv_heads != 2 ||
        params.max_kv_len_hint < 16384 || params.max_q_len <= 0 || params.num_seqs <= 0) {
        return 1;
    }
    int want = 1;
    if (params.max_q_len <= 512) {
        want = 16;
    } else if (params.max_q_len <= 2048 && params.max_kv_len_hint >= 32768) {
        want = 4;
    } else if (params.max_q_len <= 4096 && params.max_kv_len_hint >= 65536) {
        want = 2;
    }
    const int max_useful = std::max(1, params.max_kv_len_hint / 1024);
    int ns = std::min(want, std::min(32, max_useful));
    const int total_q_upper = params.num_seqs * params.max_q_len;
    while (ns > 1 &&
           gqa_prefill_splitk_workspace_bytes(total_q_upper, 2, ns) > params.workspace_bytes) {
        --ns;
    }
    return ns;
}

template <GqaKvMode kKvMode>
inline void dispatch_prefill_for_mode(const GqaPrefillParams& params, cudaStream_t stream) {
    const bool use_pdl = params.pdl_wait || params.pdl_trigger;
    const int32_t gqa_group = params.num_q_heads / params.num_kv_heads;
    // Preserve the original kernel and Split-KV reduction order even when
    // the longest sequence is below a dispatch threshold for the packed batch.
    const uint32_t grid_q = static_cast<uint32_t>(
        params.grid_max_q_len > 0 ? params.grid_max_q_len : params.max_q_len);
    const uint32_t num_q_tiles = (grid_q + 3u) / 4u;
    const uint32_t nt8 = (grid_q + 7u) / 8u;

    // High-throughput SM120 grouped FlashAttention fast path: D=64, GQA group=8 (BF16).
    if constexpr (kKvMode == GqaKvMode::LocalSwaBf16 || kKvMode == GqaKvMode::GlobalPagedBf16) {
        if (params.head_dim == 64 && gqa_group == 8 && params.gate == nullptr) {
            const bool ptrs_aligned16 =
                ((reinterpret_cast<uintptr_t>(params.q) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(params.out) & 15u) == 0u);
            bool kv_aligned16 = false;
            if constexpr (kKvMode == GqaKvMode::LocalSwaBf16) {
                const auto& v = params.swa_kv;
                const bool chunk_ok =
                    (params.k_chunk == nullptr || params.v_chunk == nullptr) ||
                    (((reinterpret_cast<uintptr_t>(params.k_chunk) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(params.v_chunk) & 15u) == 0u));
                kv_aligned16 = chunk_ok &&
                               ((reinterpret_cast<uintptr_t>(v.k_base) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(v.v_base) & 15u) == 0u) &&
                               ((v.head_stride_elems & 7) == 0) &&
                               ((v.token_stride_elems & 7) == 0) &&
                               ((v.layer_stride_elems & 7) == 0) &&
                               ((v.slot_stride_elems & 7) == 0);
            } else {
                const auto& v = params.paged_bf16_kv;
                kv_aligned16 = ((reinterpret_cast<uintptr_t>(v.k_base) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(v.v_base) & 15u) == 0u) &&
                               ((v.head_stride_elems & 7) == 0) &&
                               ((v.token_stride_elems & 7) == 0) &&
                               ((v.layer_stride_elems & 7) == 0) &&
                               ((v.page_stride_elems & 7) == 0);
            }

            if (ptrs_aligned16 && kv_aligned16 && grid_q >= 16u) {
                if constexpr (kKvMode == GqaKvMode::GlobalPagedBf16) {
                    const uint32_t num_q_tiles_32 = (grid_q + 31u) / 32u;
                    const uint64_t br32_groups =
                        static_cast<uint64_t>(params.num_seqs) *
                        static_cast<uint64_t>(params.num_kv_heads) *
                        static_cast<uint64_t>(num_q_tiles_32);
                    if (params.sliding_window == 0 && grid_q >= 32u && br32_groups >= 188u) {
                        const dim3 grid(static_cast<uint32_t>(br32_groups * 2u), 1u, 1u);
                        const dim3 block(128, 1, 1);
                        if (params.attn_sinks != nullptr) {
                            gqa_detail::launch_gqa_kernel(
                                gqa_prefill_g8_d64_tc_br32_kernel<true>,
                                grid, block, 0, stream, use_pdl, params);
                        } else {
                            gqa_detail::launch_gqa_kernel(
                                gqa_prefill_g8_d64_tc_br32_kernel<false>,
                                grid, block, 0, stream, use_pdl, params);
                        }
                        return;
                    }
                }

                const uint32_t num_q_tiles_16 = (grid_q + 15u) / 16u;
                const uint32_t br16_ctas =
                    num_q_tiles_16 *
                    static_cast<uint32_t>(params.num_seqs) *
                    static_cast<uint32_t>(params.num_kv_heads);
                const dim3 grid(br16_ctas, 1u, 1u);
                const dim3 block(256, 1, 1);
                constexpr int kBc = (kKvMode == GqaKvMode::LocalSwaBf16) ? 32 : 64;
                if (params.attn_sinks != nullptr) {
                    gqa_detail::launch_gqa_kernel(
                        gqa_prefill_g8_d64_tc_kernel<kKvMode, true, kBc>,
                        grid, block, 0, stream, use_pdl, params);
                } else {
                    gqa_detail::launch_gqa_kernel(
                        gqa_prefill_g8_d64_tc_kernel<kKvMode, false, kBc>,
                        grid, block, 0, stream, use_pdl, params);
                }
                return;
            }

            const dim3 grid(num_q_tiles,
                            static_cast<uint32_t>(params.num_seqs),
                            static_cast<uint32_t>(params.num_kv_heads));
            const dim3 block(256, 1, 1);
            if (params.attn_sinks != nullptr) {
                gqa_detail::launch_gqa_kernel(
                    gqa_prefill_g8_d64_kernel<kKvMode, true>,
                    grid, block, 0, stream, use_pdl, params);
            } else {
                gqa_detail::launch_gqa_kernel(
                    gqa_prefill_g8_d64_kernel<kKvMode, false>,
                    grid, block, 0, stream, use_pdl, params);
            }
            return;
        }
    }

    // High-throughput SM120a Tensor Core FlashAttention fast path: D=128, GQA group=16.
    if (params.head_dim == 128 && gqa_group == 16 &&
        params.attn_sinks == nullptr &&
        params.k_chunk == nullptr && params.v_chunk == nullptr) {
        if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
            const auto& f = params.paged_nvfp4_kv;
            const int32_t pt = f.page_tokens;
            const bool muse_nv_layout = (params.num_kv_heads == 2) && (pt == 256) &&
                                        (f.token_stride_bytes == 288) &&
                                        (f.head_stride_bytes == 144) &&
                                        (params.sliding_window == 0);
            if (muse_nv_layout) {
                const int nsplit = plan_w4_prefill_splits(params);
                if (nsplit > 1) {
                    const dim3 seg_grid(nt8 * 2u, 1u,
                                        static_cast<uint32_t>(params.num_seqs * nsplit));
                    gqa_detail::launch_gqa_kernel(
                        gqa_prefill_tc_g16_d128_w4_split_segment_kernel<true>,
                        seg_grid, dim3(256, 1, 1), 32768u, stream, true,
                        params, nsplit);
                    const dim3 mrg_grid(grid_q * 4u, 1u,
                                        static_cast<uint32_t>(params.num_seqs));
                    gqa_detail::launch_gqa_kernel(
                        gqa_prefill_tc_g16_d128_w4_split_merge_kernel,
                        mrg_grid, dim3(128, 1, 1), 0u, stream, true,
                        params, nsplit);
                    return;
                }
                // 8-warp st64 with 32 KiB shared memory.
                if (params.max_q_len >= 1024) {
                    const dim3 grid(nt8 * 2u, 1u, static_cast<uint32_t>(params.num_seqs));
                    gqa_detail::launch_gqa_kernel(
                        gqa_prefill_tc_g16_d128_w4_8w_kernel<GqaKvMode::GlobalPagedNvfp4>,
                        grid, dim3(256, 1, 1), 32768u, stream, use_pdl,
                        params);
                    return;
                }
            }
            // 4-warp NV64-fp16-ahead: optimal for small max_q_len (<1024) & arbitrary KV heads.
            if (params.sliding_window == 0 && pt >= 64 && (pt & (pt - 1)) == 0) {
                const bool pair2 = (params.num_kv_heads == 2);
                const PrefillSchedule sched =
                    pair2 ? PrefillSchedule::InterleavedReverse2 : PrefillSchedule::Reverse;
                const dim3 grid(pair2 ? (num_q_tiles * 2u) : num_q_tiles,
                                pair2 ? 1u : static_cast<uint32_t>(params.num_kv_heads),
                                static_cast<uint32_t>(params.num_seqs));
                gqa_detail::launch_gqa_kernel(
                    gqa_prefill_tc_g16_d128_w3_nvfp4_kernel,
                    grid, dim3(128, 1, 1), 0, stream, use_pdl,
                    params, sched);
                return;
            }
        } else {
            const int32_t span = (kKvMode == GqaKvMode::LocalSwaBf16)
                ? params.swa_kv.window_size
                : params.paged_bf16_kv.page_tokens;
            const int64_t tok_stride = (kKvMode == GqaKvMode::LocalSwaBf16)
                ? params.swa_kv.token_stride_elems
                : params.paged_bf16_kv.token_stride_elems;
            const int64_t head_stride = (kKvMode == GqaKvMode::LocalSwaBf16)
                ? params.swa_kv.head_stride_elems
                : params.paged_bf16_kv.head_stride_elems;

            // 8-warp db64-256 with 64 KiB dynamic shared memory.
            // Keep LocalSwaBf16 on 4w (better wave balance for 2048-window causal tiles).
            if constexpr (kKvMode == GqaKvMode::GlobalPagedBf16) {
                if (params.num_kv_heads == 2 && tok_stride == 256 && head_stride == 128 &&
                    span == 256 && params.sliding_window == 0) {
                    ensure_w4_prefill_smem_attr();
                    const int nsplit = plan_w4_prefill_splits(params);
                    if (nsplit > 1) {
                        const dim3 seg_grid(nt8 * 2u, 1u,
                                            static_cast<uint32_t>(params.num_seqs * nsplit));
                        gqa_detail::launch_gqa_kernel(
                            gqa_prefill_tc_g16_d128_w4_split_segment_kernel<false>,
                            seg_grid, dim3(256, 1, 1), 65536u, stream, true,
                            params, nsplit);
                        const dim3 mrg_grid(grid_q * 4u, 1u,
                                            static_cast<uint32_t>(params.num_seqs));
                        gqa_detail::launch_gqa_kernel(
                            gqa_prefill_tc_g16_d128_w4_split_merge_kernel,
                            mrg_grid, dim3(128, 1, 1), 0u, stream, true,
                            params, nsplit);
                        return;
                    }
                    if (params.max_q_len >= 512) {
                        const dim3 grid(nt8 * 2u, 1u, static_cast<uint32_t>(params.num_seqs));
                        gqa_detail::launch_gqa_kernel(
                            gqa_prefill_tc_g16_d128_w4_8w_kernel<GqaKvMode::GlobalPagedBf16>,
                            grid, dim3(256, 1, 1), 65536u, stream, use_pdl,
                            params);
                        return;
                    }
                }
            }

            if (span >= 64 && (span % 64) == 0 && (tok_stride & 7) == 0) {
                const bool pair2 = (params.num_kv_heads == 2);
                const PrefillSchedule sched =
                    pair2 ? PrefillSchedule::InterleavedReverse2 : PrefillSchedule::Reverse;
                const dim3 grid(pair2 ? (num_q_tiles * 2u) : num_q_tiles,
                                pair2 ? 1u : static_cast<uint32_t>(params.num_kv_heads),
                                static_cast<uint32_t>(params.num_seqs));
                gqa_detail::launch_gqa_kernel(
                    gqa_prefill_tc_g16_d128_w2_kernel<kKvMode, 64>,
                    grid, dim3(128, 1, 1), 0, stream, use_pdl,
                    params, sched);
                return;
            }
        }
        // Unaligned page_tokens / window_size falls through to gqa_prefill_general_d_kernel<kKvMode, 128>.
    }

    // General fallback kernels: grid = (num_q_tiles, num_q_heads, num_seqs).
    const dim3 grid(num_q_tiles,
                    static_cast<uint32_t>(params.num_q_heads),
                    static_cast<uint32_t>(params.num_seqs));
    const dim3 block(128, 1, 1);

    if constexpr (kKvMode == GqaKvMode::GlobalPagedNvfp4) {
        if (params.head_dim != kGqaNvfp4HeadDim) {
            throw std::invalid_argument("launch_gqa_prefill: GlobalPagedNvfp4 requires head_dim == 128");
        }
        gqa_detail::launch_gqa_kernel(
            gqa_prefill_general_d_kernel<kKvMode, 128>, grid, block, 0, stream, use_pdl, params);
    } else {
        if (params.head_dim == 64) {
            gqa_detail::launch_gqa_kernel(
                gqa_prefill_general_d_kernel<kKvMode, 64>, grid, block, 0, stream, use_pdl, params);
        } else if (params.head_dim == 128) {
            gqa_detail::launch_gqa_kernel(
                gqa_prefill_general_d_kernel<kKvMode, 128>, grid, block, 0, stream, use_pdl, params);
        } else if (params.head_dim == 256) {
            gqa_detail::launch_gqa_kernel(
                gqa_prefill_general_d_kernel<kKvMode, 256>, grid, block, 0, stream, use_pdl, params);
        } else {
            const size_t smem_bytes = static_cast<size_t>(4) *
                                      static_cast<size_t>(params.head_dim) * sizeof(float);
            gqa_detail::launch_gqa_kernel(
                gqa_prefill_dynamic_d_kernel<kKvMode>,
                grid,
                block,
                smem_bytes,
                stream,
                use_pdl,
                params);
        }
    }
}

} // namespace q4::engine::gqa_prefill_detail

namespace q4::engine {

void launch_gqa_prefill(const GqaPrefillParams& params, cudaStream_t stream) {
    if (params.num_seqs <= 0 || params.max_q_len <= 0 ||
        params.num_q_heads <= 0 || params.num_kv_heads <= 0 || params.head_dim <= 0) {
        return;
    }
    if ((params.num_q_heads % params.num_kv_heads) != 0) {
        throw std::invalid_argument(
            "launch_gqa_prefill: num_q_heads must be divisible by num_kv_heads");
    }

    switch (params.kv_mode) {
        case GqaKvMode::LocalSwaBf16:
            gqa_prefill_detail::dispatch_prefill_for_mode<GqaKvMode::LocalSwaBf16>(params, stream);
            break;
        case GqaKvMode::GlobalPagedBf16:
            gqa_prefill_detail::dispatch_prefill_for_mode<GqaKvMode::GlobalPagedBf16>(params, stream);
            break;
        case GqaKvMode::GlobalPagedNvfp4:
            gqa_prefill_detail::dispatch_prefill_for_mode<GqaKvMode::GlobalPagedNvfp4>(params, stream);
            break;
        default:
            throw std::invalid_argument("launch_gqa_prefill: unsupported GqaKvMode");
    }
}

} // namespace q4::engine
