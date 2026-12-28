#pragma once

#include "engine/core/arena.hpp"
#include "engine/core/scheduler.hpp"
#include "engine/models/qwen4/weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine {

// ============================================================================
// Qwen4-35B-A3B-FP8 MTP (1-layer looped 1..5-step speculative draft) constants
// Matches the Qwen4 MTP reference layer formulation (fused pre-FC RMSNorm + projection + single decoder layer).
// ============================================================================
inline constexpr size_t kMtpMaxDraftSteps = kMaxMtpDepth; // 5
inline constexpr size_t kMtpMaxBatchSize = 16;            // max batched MTP verify lanes
inline constexpr std::array<size_t, 4> kMtpGraphBuckets = {2u, 4u, 8u, 16u};
inline constexpr size_t kMtpDenseTensorCount = 29;
inline constexpr size_t kMtpExpertTensorCount = kExperts * 6; // 1536 (768 F8_E4M3 + 768 F32)
inline constexpr size_t kMtpTotalTensorCount = kMtpDenseTensorCount + kMtpExpertTensorCount; // 1565
inline constexpr float kMtpRmsNormEps = 1.0e-6f;
inline constexpr float kMtpQsaAttnScale = 0.0625f; // 256^-0.5
inline constexpr int kMtpQsaTopKWidth = 512;

// Draft-only symmetric W4A16 INT4 lm_head constants (G=128, pure FP32 scales, ZERO E8M0).
// Strictly used ONLY for MTP draft token proposals; target model ALWAYS uses BF16 lm_head.
inline constexpr size_t kMtpDraftLmHeadGroupSize = 128;
inline constexpr size_t kMtpDraftLmHeadInt4WordsPerRow = kHidden / 8u; // 256 uint32_t = 1024 B/row
inline constexpr size_t kMtpDraftLmHeadGroupsPerRow = kHidden / kMtpDraftLmHeadGroupSize; // 16
inline constexpr size_t kMtpDraftLmHeadInt4Bytes =
    kVocab * kMtpDraftLmHeadInt4WordsPerRow * sizeof(uint32_t); // 254,279,680 B
inline constexpr size_t kMtpDraftLmHeadScalesBytes =
    kVocab * kMtpDraftLmHeadGroupsPerRow * sizeof(float); // 15,892,480 B
inline constexpr size_t kMtpDraftLmHeadTotalBytes =
    kMtpDraftLmHeadInt4Bytes + kMtpDraftLmHeadScalesBytes; // 270,172,160 B

inline constexpr size_t mtp_clamped_depth(size_t mtp_depth) noexcept {
    return mtp_depth < kMtpMaxDraftSteps ? mtp_depth : kMtpMaxDraftSteps;
}

// Effective batched MTP verify lane cap for a given engine max_batch_size.
inline constexpr size_t mtp_max_verify_batch(size_t max_batch_size) noexcept {
    return max_batch_size < kMtpMaxBatchSize ? max_batch_size : kMtpMaxBatchSize;
}

// Total dedicated target-state snapshot slots reserved beyond max_resident_states:
// - B_max * d snapshots (t = 0..d-1 per lane; t = d lives in the lane's active slot),
//   where d = min(mtp_depth, kMtpMaxDraftSteps)
// - +1 dummy slot for CUDA Graph verify capture isolation
inline constexpr size_t mtp_verify_snapshot_slot_count(size_t max_batch_size,
                                                       size_t mtp_depth) noexcept {
    const size_t d = mtp_clamped_depth(mtp_depth);
    if (d == 0 || max_batch_size == 0) return 0u;
    return mtp_max_verify_batch(max_batch_size) * d + 1u;
}

inline constexpr size_t mtp_verify_snapshot_slot(size_t max_resident_states,
                                                 size_t lane,
                                                 size_t step,
                                                 size_t stride = kMtpMaxDraftSteps) noexcept {
    return max_resident_states + lane * stride + step;
}

inline constexpr size_t mtp_verify_dummy_slot(size_t max_resident_states,
                                              size_t max_batch_size,
                                              size_t stride = kMtpMaxDraftSteps) noexcept {
    return max_resident_states + mtp_max_verify_batch(max_batch_size) * stride;
}

// Selects CUDA Graph bucket for MTP verify/draft-tail:
// - B == 0 or B > max_batch => 0 (no graph)
// - B == 1                  => 1 (existing B=1 single-request graph path)
// - B in [2, max_batch]     => smallest bucket in {2, 4, 8, 16} that satisfies b >= B && b <= max_batch
inline constexpr size_t select_mtp_graph_bucket(size_t batch_size,
                                                size_t max_batch = kMtpMaxBatchSize) noexcept {
    const size_t cap = mtp_max_verify_batch(max_batch);
    if (batch_size == 0 || batch_size > cap) return 0u;
    if (batch_size == 1u) return 1u;
    for (size_t b : kMtpGraphBuckets) {
        if (b >= batch_size && b <= cap) {
            return b;
        }
    }
    return 0u;
}

inline constexpr int mtp_graph_bucket_index(size_t bucket_size) noexcept {
    for (size_t i = 0; i < kMtpGraphBuckets.size(); ++i) {
        if (kMtpGraphBuckets[i] == bucket_size) return static_cast<int>(i);
    }
    return -1;
}

// Exact device I/O buffer bytes allocated for a single batched MTP verify graph bucket.
inline constexpr size_t mtp_verify_batch_graph_io_bytes(
    size_t bucket_size,
    size_t max_pages = SessionGeometry::kMaxPagesPerSequence) noexcept {
    if (bucket_size < 2u || bucket_size > kMtpMaxBatchSize) return 0u;
    const size_t m = bucket_size * (kMtpMaxDraftSteps + 1u);
    return m * sizeof(int64_t) +            // token_ids
           m * sizeof(int64_t) +            // positions
           m * sizeof(int32_t) +            // positions_i32
           m * sizeof(int32_t) +            // seq_ids
           bucket_size * sizeof(int32_t) +  // state_indices
           (bucket_size + 1u) * sizeof(int32_t) + // cu_seqlens_q
           bucket_size * sizeof(int32_t) +  // seq_lens
           m * sizeof(int32_t) +            // visible_blocks
           bucket_size * max_pages * sizeof(int32_t) + // block_table
           bucket_size * sizeof(uint8_t) +  // has_initial_states
           bucket_size * kMtpMaxDraftSteps * sizeof(int32_t); // draft_tokens
}

// Exact device I/O buffer bytes allocated for a single batched MTP draft-tail graph bucket.
inline constexpr size_t mtp_draft_tail_batch_graph_io_bytes(
    size_t bucket_size,
    size_t max_pages = SessionGeometry::kMaxPagesPerSequence) noexcept {
    if (bucket_size < 2u || bucket_size > kMtpMaxBatchSize) return 0u;
    return bucket_size * max_pages * sizeof(int32_t) +      // block_table
           bucket_size * sizeof(int32_t) +                  // state_indices
           bucket_size * sizeof(int64_t) +                  // init_pos
           bucket_size * sizeof(int32_t) +                  // init_seq_len
           (bucket_size + 1u) * sizeof(int32_t) +           // cu_seqlens_q
           bucket_size * kMtpMaxDraftSteps * sizeof(int32_t); // draft_out
}

inline constexpr size_t mtp_total_batch_graph_io_bytes(
    size_t max_batch_size,
    size_t max_pages = SessionGeometry::kMaxPagesPerSequence) noexcept {
    const size_t cap = mtp_max_verify_batch(max_batch_size);
    size_t total = 0u;
    for (size_t b : kMtpGraphBuckets) {
        if (b <= cap) {
            total += mtp_verify_batch_graph_io_bytes(b, max_pages);
            total += mtp_draft_tail_batch_graph_io_bytes(b, max_pages);
        }
    }
    return total;
}

// ============================================================================
// Portable BF16 <-> FP32 helpers (mtp_-prefixed to avoid collisions with
// hc.hpp / qsa.hpp when included independently).
// ============================================================================
inline constexpr float mtp_bf16_bits_to_f32(uint16_t raw) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(raw) << 16);
}

inline uint16_t mtp_f32_to_bf16_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u); // RNE
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// ============================================================================
// Pure-CPU checkpoint specs, validation, pool layout, and VRAM budget
// ============================================================================
struct MtpBudget {
    // BF16 dense components (29 checkpoint tensors).
    size_t fc_embedding_bytes{};
    size_t fc_hidden_bytes{};
    size_t pre_fc_norms_bytes{};
    size_t final_mixer_bytes{};
    size_t layer_hc_bytes{};
    size_t qsa_dense_bytes{};
    size_t mlp_dense_bytes{};
    size_t hc_padding_bytes{};
    size_t dense_bf16_unaligned_bytes{};
    size_t dense_bf16_aligned_bytes{};

    // Native FP8 E4M3 128x128 block-scaled routed experts + FP32 scale_inv (ZERO E8M0).
    size_t fp8_expert_weights_bytes{};
    size_t fp8_expert_weights_aligned_bytes{};
    size_t fp32_expert_scales_bytes{};
    size_t fp32_expert_scales_aligned_bytes{};

    // Optional MTP draft KV/scratch overhead (if tracked separately from shared pool).
    size_t scratch_arena_bytes{};

    size_t total_vram_weights_bytes() const noexcept {
        return dense_bf16_aligned_bytes +
               fp8_expert_weights_aligned_bytes +
               fp32_expert_scales_aligned_bytes;
    }
    size_t total_vram_bytes() const noexcept {
        return total_vram_weights_bytes() + scratch_arena_bytes;
    }
};

struct MtpWeightPoolLayout {
    size_t dense_bf16_bytes{};
    size_t fp8_expert_bytes{};
    size_t fp32_scale_bytes{};

    size_t fc_embedding{};
    size_t fc_hidden{};
    size_t pre_fc_norm_embedding{};
    size_t pre_fc_norm_hidden{};
    FinalHcOffsets final_mixer{};
    HcOffsets attn_hc{};
    HcOffsets mlp_hc{};
    QsaOffsets qsa{};
    MlpOffsets mlp{};
};

// Returns exact checkpoint TensorSpecs for Qwen4-35B-A3B-FP8's mtp.* weights:
// - 29 BF16 dense tensors
// - 256 * 6 = 1536 native FP8 E4M3 experts + FP32 128x128 scale_inv (when include_experts=true)
std::vector<TensorSpec> expected_mtp_specs(bool include_experts = true);

// Validates all mtp.* tensor names, dtypes, shapes, and byte sizes against q4::Model.
// Rejects any E8M0/UE8M0 dtype, non-F32 scale_inv, or non-BF16 dense tensor.
ValidationReport validate_mtp_checkpoint_layout(const q4::Model& model,
                                                bool check_experts = true);

// Pure-CPU offset planner for the 3 contiguous 256B-aligned GPU pools used by MtpWeights.
MtpWeightPoolLayout plan_mtp_weight_pools(bool include_experts = true,
                                          size_t alignment = kArenaAlignment);

// Exact VRAM budget calculator for MTP weights (and optional scratch).
MtpBudget calculate_mtp_budget(const LoadOptions& opts = {});

// ============================================================================
// Pure-CPU reference helpers (fused pre-FC norms + projections & verification)
// ============================================================================

// Exact formula matching vllm/kernels/triton/fused_pre_fc_norms.py:fused_pre_fc_norms_split
// (GemmaRMSNorm with full-width reduction: H_EMB over embeds, H_HID=hc_count*H over hidden;
// FP32 accumulation, (x * rrms) * (w + 1.0f) in FP32, then RNE cast to BF16).
inline void mtp_pre_fc_norms_split_cpu(
    std::span<const uint16_t> inputs_embeds,    // [T, hidden_size]
    std::span<const uint16_t> hidden_states,    // [T, hc_count * hidden_size]
    std::span<const uint16_t> norm_embed_w,     // [hidden_size]
    std::span<const uint16_t> norm_hidden_w,    // [hc_count * hidden_size]
    std::span<uint16_t> out_normed_embed,       // [T, hidden_size]
    std::span<uint16_t> out_normed_hidden,      // [T, hc_count * hidden_size]
    size_t num_tokens,
    size_t hidden_size = kHidden,
    size_t hc_count = kHcStreams,
    float eps = kMtpRmsNormEps) {
    const size_t hc_dim = hc_count * hidden_size;
    if (hidden_size == 0 || hc_count == 0 ||
        inputs_embeds.size() < num_tokens * hidden_size ||
        hidden_states.size() < num_tokens * hc_dim ||
        norm_embed_w.size() != hidden_size ||
        norm_hidden_w.size() != hc_dim ||
        out_normed_embed.size() < num_tokens * hidden_size ||
        out_normed_hidden.size() < num_tokens * hc_dim) {
        throw std::invalid_argument("mtp_pre_fc_norms_split_cpu: invalid shapes");
    }
    for (size_t t = 0; t < num_tokens; ++t) {
        const size_t e_base = t * hidden_size;
        float e_sq = 0.0f;
        for (size_t i = 0; i < hidden_size; ++i) {
            const float v = mtp_bf16_bits_to_f32(inputs_embeds[e_base + i]);
            e_sq += v * v;
        }
        const float e_rrms = 1.0f / std::sqrt(e_sq / static_cast<float>(hidden_size) + eps);
        for (size_t i = 0; i < hidden_size; ++i) {
            const float v = mtp_bf16_bits_to_f32(inputs_embeds[e_base + i]);
            const float w = mtp_bf16_bits_to_f32(norm_embed_w[i]) + 1.0f;
            out_normed_embed[e_base + i] = mtp_f32_to_bf16_bits((v * e_rrms) * w);
        }

        const size_t h_base = t * hc_dim;
        float h_sq = 0.0f;
        for (size_t i = 0; i < hc_dim; ++i) {
            const float v = mtp_bf16_bits_to_f32(hidden_states[h_base + i]);
            h_sq += v * v;
        }
        const float h_rrms = 1.0f / std::sqrt(h_sq / static_cast<float>(hc_dim) + eps);
        for (size_t i = 0; i < hc_dim; ++i) {
            const float v = mtp_bf16_bits_to_f32(hidden_states[h_base + i]);
            const float w = mtp_bf16_bits_to_f32(norm_hidden_w[i]) + 1.0f;
            out_normed_hidden[h_base + i] = mtp_f32_to_bf16_bits((v * h_rrms) * w);
        }
    }
}

// Exact formula matching Qwen4ExpMultiTokenPredictor::forward pre-layer fusion:
//   1) (normed_e, normed_h) = fused_pre_fc_norms_split(embeds, hidden, w_e, w_h, eps)
//   2) out_prev_block_output [T, H]     = normed_e @ fc_embedding^T  (FP32 accum -> BF16)
//   3) out_hidden [T, hc_count * H]     = normed_h.view(T, hc_count, H) @ fc_hidden^T
//                                         flattened to [T, hc_count * H] (FP32 accum -> BF16)
inline void mtp_fuse_hidden_embed_cpu(
    std::span<const uint16_t> inputs_embeds,    // [T, hidden_size]
    std::span<const uint16_t> hidden_states,    // [T, hc_count * hidden_size]
    std::span<const uint16_t> norm_embed_w,     // [hidden_size]
    std::span<const uint16_t> norm_hidden_w,    // [hc_count * hidden_size]
    std::span<const uint16_t> fc_embedding_w,   // [hidden_size, hidden_size]
    std::span<const uint16_t> fc_hidden_w,      // [hidden_size, hidden_size]
    std::span<uint16_t> out_prev_block_output,  // [T, hidden_size]
    std::span<uint16_t> out_hidden,             // [T, hc_count * hidden_size]
    size_t num_tokens,
    size_t hidden_size = kHidden,
    size_t hc_count = kHcStreams,
    float eps = kMtpRmsNormEps) {
    const size_t hc_dim = hc_count * hidden_size;
    if (fc_embedding_w.size() != hidden_size * hidden_size ||
        fc_hidden_w.size() != hidden_size * hidden_size ||
        out_prev_block_output.size() < num_tokens * hidden_size ||
        out_hidden.size() < num_tokens * hc_dim) {
        throw std::invalid_argument("mtp_fuse_hidden_embed_cpu: invalid shapes");
    }
    std::vector<uint16_t> normed_e(num_tokens * hidden_size);
    std::vector<uint16_t> normed_h(num_tokens * hc_dim);
    mtp_pre_fc_norms_split_cpu(
        inputs_embeds, hidden_states, norm_embed_w, norm_hidden_w,
        normed_e, normed_h, num_tokens, hidden_size, hc_count, eps);

    // Embedding branch: [T, H] @ [H, H]^T -> [T, H].
    for (size_t t = 0; t < num_tokens; ++t) {
        const size_t row_off = t * hidden_size;
        for (size_t n = 0; n < hidden_size; ++n) {
            const size_t w_off = n * hidden_size;
            float acc = 0.0f;
            for (size_t k = 0; k < hidden_size; ++k) {
                acc += mtp_bf16_bits_to_f32(normed_e[row_off + k]) *
                       mtp_bf16_bits_to_f32(fc_embedding_w[w_off + k]);
            }
            out_prev_block_output[row_off + n] = mtp_f32_to_bf16_bits(acc);
        }
    }

    // Shared fc_hidden across all HC branches: [T, hc_count, H] @ [H, H]^T -> [T, hc_count * H].
    for (size_t t = 0; t < num_tokens; ++t) {
        for (size_t s = 0; s < hc_count; ++s) {
            const size_t row_off = (t * hc_count + s) * hidden_size;
            for (size_t n = 0; n < hidden_size; ++n) {
                const size_t w_off = n * hidden_size;
                float acc = 0.0f;
                for (size_t k = 0; k < hidden_size; ++k) {
                    acc += mtp_bf16_bits_to_f32(normed_h[row_off + k]) *
                           mtp_bf16_bits_to_f32(fc_hidden_w[w_off + k]);
                }
                out_hidden[row_off + n] = mtp_f32_to_bf16_bits(acc);
            }
        }
    }
}

// Residual distribution for exact stochastic speculative decoding:
//   r(v) = max(0, p_target(v) - q_draft(v)) / sum_u max(0, p_target(u) - q_draft(u))
// Returns the unnormalized residual mass Z = sum_u max(0, p_target(u) - q_draft(u)).
inline double mtp_residual_probs_cpu(std::span<const double> p_target,
                                     std::span<const double> q_draft,
                                     std::span<double> out_residual) {
    if (p_target.empty() || p_target.size() != q_draft.size() ||
        out_residual.size() != p_target.size()) {
        throw std::invalid_argument("mtp_residual_probs_cpu: invalid shapes");
    }
    double z = 0.0;
    for (size_t v = 0; v < p_target.size(); ++v) {
        const double diff = p_target[v] - q_draft[v];
        const double r = diff > 0.0 ? diff : 0.0;
        out_residual[v] = r;
        z += r;
    }
    if (z > 0.0) {
        for (size_t v = 0; v < out_residual.size(); ++v) {
            out_residual[v] /= z;
        }
    }
    return z;
}

inline int32_t mtp_draw_from_probs_cpu(std::span<const double> probs, double uniform_u) {
    if (probs.empty() || !std::isfinite(uniform_u) || uniform_u < 0.0 || uniform_u >= 1.0) {
        throw std::invalid_argument("mtp_draw_from_probs_cpu: invalid probs or uniform");
    }
    double total = 0.0;
    int32_t last_nonzero = -1;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            total += probs[i];
            last_nonzero = static_cast<int32_t>(i);
        }
    }
    if (last_nonzero < 0 || total <= 0.0) {
        throw std::invalid_argument("mtp_draw_from_probs_cpu: zero mass");
    }
    const double threshold = std::min(uniform_u * total, std::nextafter(total, 0.0));
    double running = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            running += probs[i];
            if (running > threshold) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return last_nonzero;
}

// Helper populating MtpVerifyResult with exact rollback & slot accounting invariants.
inline MtpVerifyResult mtp_build_verify_result(
    std::span<const int32_t> draft_tokens,
    size_t accepted_count,
    int32_t emitted_token,
    size_t committed_pos,
    std::span<const StateSlotId> draft_state_slots = {}) {
    const size_t drafted = draft_tokens.size();
    if (accepted_count > drafted) {
        throw std::invalid_argument("mtp_build_verify_result: accepted > drafted");
    }
    if (!draft_state_slots.empty() && draft_state_slots.size() != drafted) {
        throw std::invalid_argument("mtp_build_verify_result: draft_state_slots size mismatch");
    }
    MtpVerifyResult res{};
    res.drafted = drafted;
    res.accepted = accepted_count;
    res.rejected = drafted - accepted_count;
    res.needs_rollback = (res.rejected > 0);
    res.rollback_to_pos = committed_pos + accepted_count;
    res.new_committed_pos = committed_pos + accepted_count + 1;
    res.committed_tokens.reserve(accepted_count + 1);
    for (size_t i = 0; i < accepted_count; ++i) {
        res.committed_tokens.push_back(draft_tokens[i]);
        if (!draft_state_slots.empty() && draft_state_slots[i] != kInvalidStateSlot) {
            res.accepted_state_slots.push_back(draft_state_slots[i]);
        }
    }
    res.committed_tokens.push_back(emitted_token);
    for (size_t i = accepted_count; i < drafted; ++i) {
        if (!draft_state_slots.empty() && draft_state_slots[i] != kInvalidStateSlot) {
            res.discarded_state_slots.push_back(draft_state_slots[i]);
        }
    }
    res.phase = res.needs_rollback ? MtpPhase::RolledBack : MtpPhase::Committed;
    return res;
}

// Greedy speculative verification (exact match prefix + correction/bonus token).
inline MtpVerifyResult mtp_verify_drafts_cpu(
    std::span<const int32_t> draft_tokens,
    std::span<const int32_t> target_tokens,
    int32_t bonus_token,
    size_t committed_pos = 0,
    std::span<const StateSlotId> draft_state_slots = {}) {
    if (draft_tokens.size() != target_tokens.size()) {
        throw std::invalid_argument("mtp_verify_drafts_cpu: draft/target size mismatch");
    }
    size_t accepted = 0;
    while (accepted < draft_tokens.size() &&
           draft_tokens[accepted] == target_tokens[accepted]) {
        ++accepted;
    }
    const int32_t emitted =
        (accepted == draft_tokens.size()) ? bonus_token : target_tokens[accepted];
    return mtp_build_verify_result(draft_tokens, accepted, emitted,
                                   committed_pos, draft_state_slots);
}

// Exact stochastic rejection sampling verification (Leviathan et al., 2023):
//   - For each step i = 0..K-1, accept d_i = draft_tokens[i] iff
//     accept_uniforms[i] * q_draft[i, d_i] <= p_target[i, d_i]
//     (when q_draft[i, d_i] <= 0, accept iff p_target[i, d_i] > 0).
//   - On first rejection at i = accepted < K: sample corrected token from
//     normalized residual r(v) = max(0, p_target[i, v] - q_draft[i, v]) / Z
//     using resample_uniform (fallback to p_target if Z == 0).
//   - If all K drafts are accepted: sample bonus token from bonus_probs using
//     bonus_uniform.
// Guarantees exact target distribution preservation P(token_i == v) == p_target[i, v].
inline MtpVerifyResult mtp_verify_drafts_cpu(
    std::span<const int32_t> draft_tokens,
    std::span<const double> target_probs,       // [K, vocab_size]
    std::span<const double> draft_probs,        // [K, vocab_size]
    std::span<const double> bonus_probs,        // [vocab_size]
    size_t vocab_size,
    std::span<const double> accept_uniforms,    // [K] in [0, 1)
    double resample_uniform,                    // in [0, 1)
    double bonus_uniform,                       // in [0, 1)
    size_t committed_pos = 0,
    std::span<const StateSlotId> draft_state_slots = {}) {
    const size_t k = draft_tokens.size();
    if (vocab_size == 0 ||
        target_probs.size() != k * vocab_size ||
        draft_probs.size() != k * vocab_size ||
        bonus_probs.size() != vocab_size ||
        accept_uniforms.size() != k) {
        throw std::invalid_argument("mtp_verify_drafts_cpu (stochastic): invalid shapes");
    }
    if (!std::isfinite(resample_uniform) || resample_uniform < 0.0 || resample_uniform >= 1.0 ||
        !std::isfinite(bonus_uniform) || bonus_uniform < 0.0 || bonus_uniform >= 1.0) {
        throw std::invalid_argument("mtp_verify_drafts_cpu (stochastic): invalid uniforms");
    }

    size_t accepted = 0;
    while (accepted < k) {
        const int32_t d = draft_tokens[accepted];
        if (d < 0 || static_cast<size_t>(d) >= vocab_size) {
            throw std::out_of_range("mtp_verify_drafts_cpu: draft token out of range");
        }
        const double u = accept_uniforms[accepted];
        if (!std::isfinite(u) || u < 0.0 || u >= 1.0) {
            throw std::invalid_argument("mtp_verify_drafts_cpu: invalid accept uniform");
        }
        const size_t off = accepted * vocab_size;
        const double p = target_probs[off + static_cast<size_t>(d)];
        const double q = draft_probs[off + static_cast<size_t>(d)];
        const bool ok = (p > 0.0) && ((q <= 0.0) || (u * q <= p));
        if (!ok) {
            break;
        }
        ++accepted;
    }

    int32_t emitted = 0;
    if (accepted == k) {
        emitted = mtp_draw_from_probs_cpu(bonus_probs, bonus_uniform);
    } else {
        const size_t off = accepted * vocab_size;
        const auto p_row = target_probs.subspan(off, vocab_size);
        const auto q_row = draft_probs.subspan(off, vocab_size);
        std::vector<double> residual(vocab_size);
        const double z = mtp_residual_probs_cpu(p_row, q_row, residual);
        if (z > 0.0) {
            emitted = mtp_draw_from_probs_cpu(residual, resample_uniform);
        } else {
            emitted = mtp_draw_from_probs_cpu(p_row, resample_uniform);
        }
    }
    return mtp_build_verify_result(draft_tokens, accepted, emitted,
                                   committed_pos, draft_state_slots);
}

// Batched greedy speculative verification matching step-major [K+1, B] target output
// layout (or seq-major [B, K] target_tokens when target_stride == 0).
// Returns one MtpVerifyResult per lane with exact selective rollback metadata:
// only lanes with accepted < K set needs_rollback == true.
inline std::vector<MtpVerifyResult> mtp_verify_drafts_batch_cpu(
    size_t batch_size,
    size_t draft_len,
    std::span<const int32_t> draft_tokens,      // [B, K] seq-major
    std::span<const int32_t> target_tokens,     // [B, K] (target_stride==0) or [K, target_stride]
    std::span<const int32_t> bonus_tokens,      // [B]
    std::span<const size_t> committed_pos = {}, // [B] (0 if empty)
    size_t target_stride = 0,
    size_t max_resident_states = 0,
    bool assign_snapshot_slots = false) {
    if (batch_size > kMtpMaxBatchSize) {
        throw std::invalid_argument("mtp_verify_drafts_batch_cpu: batch_size exceeds kMtpMaxBatchSize");
    }
    if (draft_len > kMtpMaxDraftSteps) {
        throw std::invalid_argument("mtp_verify_drafts_batch_cpu: draft_len exceeds kMtpMaxDraftSteps");
    }
    if (draft_tokens.size() != batch_size * draft_len || bonus_tokens.size() != batch_size) {
        throw std::invalid_argument("mtp_verify_drafts_batch_cpu: draft/bonus shape mismatch");
    }
    if (target_stride == 0) {
        if (target_tokens.size() != batch_size * draft_len) {
            throw std::invalid_argument("mtp_verify_drafts_batch_cpu: seq-major target size mismatch");
        }
    } else if (draft_len > 0) {
        if (target_stride < batch_size ||
            target_tokens.size() < (draft_len - 1u) * target_stride + batch_size) {
            throw std::invalid_argument("mtp_verify_drafts_batch_cpu: step-major target size mismatch");
        }
    }
    if (!committed_pos.empty() && committed_pos.size() != batch_size) {
        throw std::invalid_argument("mtp_verify_drafts_batch_cpu: committed_pos size mismatch");
    }

    std::vector<MtpVerifyResult> results;
    results.reserve(batch_size);
    std::vector<int32_t> lane_target(draft_len);
    std::vector<StateSlotId> lane_slots;
    if (assign_snapshot_slots) {
        lane_slots.resize(draft_len);
    }
    for (size_t b = 0; b < batch_size; ++b) {
        const auto lane_draft = draft_tokens.subspan(b * draft_len, draft_len);
        for (size_t t = 0; t < draft_len; ++t) {
            lane_target[t] = (target_stride == 0)
                                 ? target_tokens[b * draft_len + t]
                                 : target_tokens[t * target_stride + b];
        }
        if (assign_snapshot_slots) {
            for (size_t t = 0; t < draft_len; ++t) {
                lane_slots[t] = static_cast<StateSlotId>(
                    mtp_verify_snapshot_slot(max_resident_states, b, t));
            }
        }
        const size_t pos = committed_pos.empty() ? 0u : committed_pos[b];
        results.push_back(mtp_verify_drafts_cpu(
            lane_draft, lane_target, bonus_tokens[b], pos,
            assign_snapshot_slots ? std::span<const StateSlotId>(lane_slots)
                                  : std::span<const StateSlotId>{}));
    }
    return results;
}

// Pure-CPU reference for draft-only symmetric INT4 W4A16 lm_head quantization:
//   - Group size G = 128 along K (K must be a multiple of 128)
//   - Pure FP32 scale = amax / 7.0f (ZERO E8M0/UE8M0)
//   - Symmetric signed q in [-7, +7], stored offset-by-8 in [1..15], 8 nibbles / uint32_t.
inline void mtp_quantize_lm_head_int4_cpu(
    std::span<const uint16_t> w_bf16,
    std::span<uint32_t> out_packed,
    std::span<float> out_scales,
    size_t n,
    size_t k) {
    if (n == 0 || k == 0 || (k % kMtpDraftLmHeadGroupSize) != 0 ||
        w_bf16.size() < n * k ||
        out_packed.size() < n * (k / 8u) ||
        out_scales.size() < n * (k / kMtpDraftLmHeadGroupSize)) {
        throw std::invalid_argument("mtp_quantize_lm_head_int4_cpu: invalid shapes");
    }
    const size_t groups_per_row = k / kMtpDraftLmHeadGroupSize;
    const size_t words_per_row = k / 8u;
    constexpr size_t kWordsPerGroup = kMtpDraftLmHeadGroupSize / 8u; // 16
    for (size_t r = 0; r < n; ++r) {
        const size_t w_base = r * k;
        const size_t p_base = r * words_per_row;
        const size_t s_base = r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            const size_t g_off = w_base + g * kMtpDraftLmHeadGroupSize;
            float amax = 0.0f;
            for (size_t j = 0; j < kMtpDraftLmHeadGroupSize; ++j) {
                const float v = std::fabs(mtp_bf16_bits_to_f32(w_bf16[g_off + j]));
                if (v > amax) amax = v;
            }
            const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            const float inv_scale = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            out_scales[s_base + g] = scale;
            for (size_t w = 0; w < kWordsPerGroup; ++w) {
                uint32_t packed = 0u;
                for (size_t nib = 0; nib < 8u; ++nib) {
                    const float v = mtp_bf16_bits_to_f32(w_bf16[g_off + w * 8u + nib]);
                    const float scaled = std::clamp(v * inv_scale, -7.0f, 7.0f);
                    const int q = static_cast<int>(std::lrintf(scaled));
                    const uint32_t u = static_cast<uint32_t>(std::clamp(q, -7, 7) + 8);
                    packed |= (u & 0xFu) << (nib * 4u);
                }
                out_packed[p_base + g * kWordsPerGroup + w] = packed;
            }
        }
    }
}

// Pure-CPU reference for draft-only W4A16 INT4 lm_head argmax (strict FP32 accumulation,
// lower token ID wins exact ties).
inline void mtp_draft_lm_head_int4_argmax_cpu(
    std::span<const uint16_t> x_bf16,
    std::span<const uint32_t> w_packed,
    std::span<const float> w_scales,
    std::span<int32_t> out_token_ids,
    size_t m,
    size_t n,
    size_t k) {
    if (m == 0 || n == 0 || k == 0 || (k % kMtpDraftLmHeadGroupSize) != 0 ||
        x_bf16.size() < m * k ||
        w_packed.size() < n * (k / 8u) ||
        w_scales.size() < n * (k / kMtpDraftLmHeadGroupSize) ||
        out_token_ids.size() < m) {
        throw std::invalid_argument("mtp_draft_lm_head_int4_argmax_cpu: invalid shapes");
    }
    const size_t groups_per_row = k / kMtpDraftLmHeadGroupSize;
    const size_t words_per_row = k / 8u;
    constexpr size_t kWordsPerGroup = kMtpDraftLmHeadGroupSize / 8u; // 16
    for (size_t b = 0; b < m; ++b) {
        const size_t x_base = b * k;
        float best_val = -std::numeric_limits<float>::infinity();
        int32_t best_id = static_cast<int32_t>(n);
        for (size_t r = 0; r < n; ++r) {
            const size_t p_base = r * words_per_row;
            const size_t s_base = r * groups_per_row;
            float logit = 0.0f;
            for (size_t g = 0; g < groups_per_row; ++g) {
                const float sc = w_scales[s_base + g];
                float g_acc = 0.0f;
                const size_t g_k = g * kMtpDraftLmHeadGroupSize;
                for (size_t w = 0; w < kWordsPerGroup; ++w) {
                    const uint32_t word = w_packed[p_base + g * kWordsPerGroup + w];
                    for (size_t nib = 0; nib < 8u; ++nib) {
                        const int q = static_cast<int>((word >> (nib * 4u)) & 0xFu) - 8;
                        const float xv = mtp_bf16_bits_to_f32(x_bf16[x_base + g_k + w * 8u + nib]);
                        g_acc = std::fma(static_cast<float>(q), xv, g_acc);
                    }
                }
                logit += g_acc * sc;
            }
            const int32_t rid = static_cast<int32_t>(r);
            if (logit > best_val || (logit == best_val && rid < best_id)) {
                best_val = logit;
                best_id = rid;
            }
        }
        out_token_ids[b] = best_id;
    }
}

// Flat POD device output emitted by mtp_verify_drafts CUDA kernel (zero host sync).
struct MtpVerifyDeviceOutput {
    int32_t drafted = 0;
    int32_t accepted = 0;
    int32_t rejected = 0;
    int32_t needs_rollback = 0;
    int32_t emitted_token = 0;
    int32_t committed_tokens[kMtpMaxDraftSteps + 1]{};
};
static_assert(sizeof(MtpVerifyDeviceOutput) == 44, "MtpVerifyDeviceOutput ABI size mismatch");

// ============================================================================
// Top-2 Branching Tree Draft & Exact Lossless 2-Branch Tree Verify (CPU ref & POD ABI)
// ============================================================================

inline constexpr int kMtpTreeMaxTopK = 64;

// Flat POD device output emitted by 2-branch tree verification kernels (zero host sync).
struct MtpTree2BranchVerifyDeviceOutput {
    int32_t winning_branch = 0;                      // 0 = Branch A (or both miss), 1 = Branch B
    int32_t drafted = 0;                             // K in [0..kMtpMaxDraftSteps]
    int32_t accepted_len = 0;                        // in [0..K]
    int32_t rejected = 0;                            // K - accepted_len
    int32_t needs_rollback = 0;                      // 1 if accepted_len < K, else 0
    int32_t bonus_or_corrected_token = 0;            // token at emitted_tokens[accepted_len]
    int32_t emitted_tokens[kMtpMaxDraftSteps + 1]{}; // [0..accepted_len] valid, rest 0
};
static_assert(sizeof(MtpTree2BranchVerifyDeviceOutput) == 48,
              "MtpTree2BranchVerifyDeviceOutput ABI size mismatch");

// Pure-CPU reference for draft-only W4A16 INT4 lm_head Top-2 (strict FP32 accumulation,
// exact lower-ID tie-breaking).
// out_token_ids: [m, 2] -> (id0, id1); id1 = -1 if n == 1.
// out_logits: empty or [m, 2] -> (logit0, logit1); logit1 = -inf if n == 1.
inline void mtp_draft_lm_head_int4_top2_cpu(
    std::span<const uint16_t> x_bf16,
    std::span<const uint32_t> w_packed,
    std::span<const float> w_scales,
    std::span<int32_t> out_token_ids,
    std::span<float> out_logits,
    size_t m,
    size_t n,
    size_t k) {
    if (m == 0 || n == 0 || k == 0 || (k % kMtpDraftLmHeadGroupSize) != 0 ||
        x_bf16.size() < m * k ||
        w_packed.size() < n * (k / 8u) ||
        w_scales.size() < n * (k / kMtpDraftLmHeadGroupSize) ||
        out_token_ids.size() < m * 2u ||
        (!out_logits.empty() && out_logits.size() < m * 2u)) {
        throw std::invalid_argument("mtp_draft_lm_head_int4_top2_cpu: invalid shapes");
    }
    const size_t groups_per_row = k / kMtpDraftLmHeadGroupSize;
    const size_t words_per_row = k / 8u;
    constexpr size_t kWordsPerGroup = kMtpDraftLmHeadGroupSize / 8u; // 16
    auto better = [](float av, int32_t ai, float bv, int32_t bi) noexcept {
        return (av > bv) || (av == bv && ai < bi);
    };
    for (size_t b = 0; b < m; ++b) {
        const size_t x_base = b * k;
        float v0 = -std::numeric_limits<float>::infinity();
        float v1 = -std::numeric_limits<float>::infinity();
        int32_t i0 = static_cast<int32_t>(n);
        int32_t i1 = static_cast<int32_t>(n);
        for (size_t r = 0; r < n; ++r) {
            const size_t p_base = r * words_per_row;
            const size_t s_base = r * groups_per_row;
            float logit = 0.0f;
            for (size_t g = 0; g < groups_per_row; ++g) {
                const float sc = w_scales[s_base + g];
                float g_acc = 0.0f;
                const size_t g_k = g * kMtpDraftLmHeadGroupSize;
                for (size_t w = 0; w < kWordsPerGroup; ++w) {
                    const uint32_t word = w_packed[p_base + g * kWordsPerGroup + w];
                    for (size_t nib = 0; nib < 8u; ++nib) {
                        const int q = static_cast<int>((word >> (nib * 4u)) & 0xFu) - 8;
                        const float xv = mtp_bf16_bits_to_f32(x_bf16[x_base + g_k + w * 8u + nib]);
                        g_acc = std::fma(static_cast<float>(q), xv, g_acc);
                    }
                }
                logit += g_acc * sc;
            }
            const int32_t rid = static_cast<int32_t>(r);
            if (better(logit, rid, v0, i0)) {
                v1 = v0;
                i1 = i0;
                v0 = logit;
                i0 = rid;
            } else if (rid != i0 && better(logit, rid, v1, i1)) {
                v1 = logit;
                i1 = rid;
            }
        }
        out_token_ids[b * 2u + 0u] = (i0 < static_cast<int32_t>(n)) ? i0 : 0;
        out_token_ids[b * 2u + 1u] = (i1 < static_cast<int32_t>(n)) ? i1 : -1;
        if (!out_logits.empty()) {
            out_logits[b * 2u + 0u] = (i0 < static_cast<int32_t>(n))
                                          ? v0
                                          : -std::numeric_limits<float>::infinity();
            out_logits[b * 2u + 1u] = (i1 < static_cast<int32_t>(n))
                                          ? v1
                                          : -std::numeric_limits<float>::infinity();
        }
    }
}

// Pure-CPU reference for exact 2-branch greedy tree verification.
// 100% bit-identical to non-speculative greedy decoding:
//   - y0 = target_a[0] (shared root prediction)
//   - If y0 == draft_a[0]: winning_branch=0, accept consecutive draft_a[t] == target_a[t],
//     emit bonus/corrected target_a[accepted_len].
//   - Else if y0 == draft_b[0]: winning_branch=1, accept consecutive draft_b[t] == target_b[t],
//     emit bonus/corrected target_b[accepted_len].
//   - Else: winning_branch=0, accepted_len=0, emit y0.
inline MtpTree2BranchVerifyDeviceOutput mtp_verify_tree_2branch_greedy_cpu(
    std::span<const int32_t> draft_a,
    std::span<const int32_t> draft_b,
    std::span<const int32_t> target_a,
    std::span<const int32_t> target_b) {
    const size_t k = draft_a.size();
    if (k > kMtpMaxDraftSteps ||
        draft_b.size() != k ||
        target_a.size() != k + 1u ||
        target_b.size() != k + 1u) {
        throw std::invalid_argument("mtp_verify_tree_2branch_greedy_cpu: invalid shapes");
    }
    MtpTree2BranchVerifyDeviceOutput res{};
    res.drafted = static_cast<int32_t>(k);
    const int32_t y0 = target_a[0];
    if (k == 0u) {
        res.winning_branch = 0;
        res.accepted_len = 0;
        res.rejected = 0;
        res.needs_rollback = 0;
        res.bonus_or_corrected_token = y0;
        res.emitted_tokens[0] = y0;
        return res;
    }

    int32_t win = 0;
    size_t acc = 0;
    int32_t emitted = y0;
    if (y0 == draft_a[0]) {
        win = 0;
        acc = 1;
        while (acc < k && draft_a[acc] == target_a[acc]) {
            ++acc;
        }
        emitted = target_a[acc];
    } else if (y0 == draft_b[0]) {
        win = 1;
        acc = 1;
        while (acc < k && draft_b[acc] == target_b[acc]) {
            ++acc;
        }
        emitted = target_b[acc];
    } else {
        win = 0;
        acc = 0;
        emitted = y0;
    }

    res.winning_branch = win;
    res.accepted_len = static_cast<int32_t>(acc);
    res.rejected = static_cast<int32_t>(k - acc);
    res.needs_rollback = (acc < k) ? 1 : 0;
    res.bonus_or_corrected_token = emitted;
    const auto win_draft = (win == 0) ? draft_a : draft_b;
    for (size_t i = 0; i < acc; ++i) {
        res.emitted_tokens[i] = win_draft[i];
    }
    res.emitted_tokens[acc] = emitted;
    return res;
}

// Pure-CPU reference for exact SpecInfer lossless 2-branch stochastic tree verification,
// matching sampler.cu FP64 softmax/top-p/ascending-ID CDF conventions (k_max <= 64).
// - Step 0 checks Branch A candidate draft_a[0] against p_target; if rejected, computes
//   exact residual p'(x) = norm(max(0, p_target(x) - q_A(x))) and checks draft_b[0];
//   if both rejected, draws from norm(max(0, p'(x) - q_B(x))) (which equals
//   norm(max(0, p_target(x) - q_A(x) - q_B(x))) for one-hot Top-2 drafts).
// - Steps 1..K-1 follow standard lossless rejection sampling along the winning branch.
// - draft_topk_probs_a / draft_topk_probs_b may be empty (deterministic one-hot drafts).
inline MtpTree2BranchVerifyDeviceOutput mtp_verify_tree_2branch_stochastic_cpu(
    std::span<const int32_t> draft_a,
    std::span<const int32_t> draft_b,
    std::span<const float> topk_vals_a,
    std::span<const int32_t> topk_ids_a,
    std::span<const float> topk_vals_b,
    std::span<const int32_t> topk_ids_b,
    std::span<const float> draft_topk_probs_a,
    std::span<const float> draft_topk_probs_b,
    float temperature,
    int32_t top_k,
    float top_p,
    std::span<const double> u_accept_a,
    std::span<const double> u_accept_b,
    std::span<const double> u_sample,
    int k_max,
    int vocab_size) {
    const size_t k = draft_a.size();
    if (k > kMtpMaxDraftSteps ||
        k_max <= 0 || k_max > kMtpTreeMaxTopK || vocab_size <= 0 ||
        draft_b.size() != k ||
        topk_vals_a.size() != (k + 1u) * static_cast<size_t>(k_max) ||
        topk_ids_a.size() != (k + 1u) * static_cast<size_t>(k_max) ||
        topk_vals_b.size() != (k + 1u) * static_cast<size_t>(k_max) ||
        topk_ids_b.size() != (k + 1u) * static_cast<size_t>(k_max) ||
        (!draft_topk_probs_a.empty() && draft_topk_probs_a.size() != k * static_cast<size_t>(k_max)) ||
        (!draft_topk_probs_b.empty() && draft_topk_probs_b.size() != k * static_cast<size_t>(k_max)) ||
        u_accept_a.size() != k ||
        u_accept_b.size() != k ||
        u_sample.size() != k + 1u) {
        throw std::invalid_argument("mtp_verify_tree_2branch_stochastic_cpu: invalid shapes");
    }

    auto sanitize_u01 = [](double u) noexcept {
        if (std::isnan(u) || u <= 0.0) return 0.0;
        if (u >= 1.0) return std::nextafter(1.0, 0.0);
        return u;
    };
    auto is_active_logit = [](float v) noexcept {
        return !std::isnan(v) && !(std::isinf(v) && v < 0.0f);
    };
    auto better_cand = [](float av, int32_t ai, float bv, int32_t bi) noexcept {
        return (av > bv) || (av == bv && ai < bi);
    };

    float temp = (std::isnan(temperature) || temperature <= 0.0f) ? 0.0f : temperature;
    int k_row = 1;
    if (temp <= 0.0f) {
        k_row = 1;
    } else if (top_k <= 0 || top_k > k_max) {
        k_row = k_max;
    } else {
        k_row = top_k;
    }
    if (k_row > vocab_size) k_row = vocab_size;
    if (k_row < 1) k_row = 1;
    const float eff_temp = (temp > 0.0f && temp < 0.01f) ? 0.01f : temp;
    const float eff_top_p = (std::isnan(top_p) || top_p >= 1.0f) ? 1.0f : (top_p <= 0.0f ? 0.0f : top_p);

    struct DistEntry {
        int32_t id = 0x7FFFFFFF;
        double p = 0.0;
        double qa = 0.0;
        double qb = 0.0;
    };

    auto prepare_dist = [&](const float* vals, const int32_t* ids,
                            const float* qa_ptr, const float* qb_ptr) {
        struct Cand {
            float v;
            int32_t id;
            double qa;
            double qb;
        };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(k_max));
        bool any_pinf = false;
        for (int i = 0; i < k_max; ++i) {
            float v = vals[i];
            if (v == 0.0f) v = 0.0f;
            const int32_t id = ids[i];
            const bool act = (id >= 0 && id < vocab_size) && is_active_logit(v);
            if (act) {
                if (std::isinf(v) && v > 0.0f) any_pinf = true;
                double qa = 0.0;
                double qb = 0.0;
                if (qa_ptr != nullptr) {
                    const double qv = static_cast<double>(qa_ptr[i]);
                    qa = (std::isfinite(qv) && qv > 0.0) ? qv : 0.0;
                }
                if (qb_ptr != nullptr) {
                    const double qv = static_cast<double>(qb_ptr[i]);
                    qb = (std::isfinite(qv) && qv > 0.0) ? qv : 0.0;
                }
                cands.push_back({v, id, qa, qb});
            }
        }
        std::vector<DistEntry> dist;
        if (cands.empty()) {
            dist.push_back({0, 1.0, 0.0, 0.0});
            return dist;
        }
        std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
            return better_cand(a.v, a.id, b.v, b.id);
        });
        if (static_cast<int>(cands.size()) > k_row) {
            cands.resize(static_cast<size_t>(k_row));
        }

        const float raw_max_v = cands[0].v;
        std::vector<double> ws(cands.size(), 0.0);
        double total_exp = 0.0;
        for (size_t i = 0; i < cands.size(); ++i) {
            double w = 0.0;
            if (temp <= 0.0f) {
                w = (i == 0u) ? 1.0 : 0.0;
            } else if (any_pinf) {
                w = (std::isinf(cands[i].v) && cands[i].v > 0.0f) ? 1.0 : 0.0;
            } else {
                const float max_scaled = (eff_temp != 1.0f) ? (raw_max_v / eff_temp) : raw_max_v;
                if (std::isfinite(max_scaled)) {
                    const float vs = (eff_temp != 1.0f) ? (cands[i].v / eff_temp) : cands[i].v;
                    w = std::exp(static_cast<double>(vs) - static_cast<double>(max_scaled));
                } else {
                    w = std::exp((static_cast<double>(cands[i].v) - static_cast<double>(raw_max_v)) *
                                 (1.0 / static_cast<double>(eff_temp)));
                }
            }
            ws[i] = w;
            total_exp += w;
        }
        if (!(total_exp > 0.0) || !std::isfinite(total_exp)) {
            dist.push_back({0, 1.0, 0.0, 0.0});
            return dist;
        }
        size_t keep = 0;
        for (size_t i = 0; i < ws.size(); ++i) {
            if (ws[i] > 0.0) keep = i + 1u;
        }
        if (keep == 0u) {
            dist.push_back({0, 1.0, 0.0, 0.0});
            return dist;
        }
        if (eff_top_p < 1.0f) {
            const double cutoff = static_cast<double>(eff_top_p) * total_exp;
            double inc = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                inc += ws[i];
                if (inc >= cutoff) {
                    keep = i + 1u;
                    break;
                }
            }
        }
        dist.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            if (ws[i] > 0.0) {
                dist.push_back({cands[i].id, ws[i], cands[i].qa, cands[i].qb});
            }
        }
        std::sort(dist.begin(), dist.end(), [](const DistEntry& a, const DistEntry& b) {
            return a.id < b.id;
        });
        double sum_keep = 0.0;
        for (const auto& e : dist) sum_keep += e.p;
        for (auto& e : dist) e.p /= sum_keep;
        return dist;
    };

    auto draw_cdf = [&](const std::vector<DistEntry>& dist,
                        const std::vector<double>& weights,
                        double u_raw) -> int32_t {
        double total = 0.0;
        int32_t last_nz = 0;
        for (size_t i = 0; i < dist.size(); ++i) {
            if (weights[i] > 0.0) {
                total += weights[i];
                last_nz = dist[i].id;
            }
        }
        if (!(total > 0.0)) return 0;
        const double u = sanitize_u01(u_raw);
        const double target = std::min(u * total, std::nextafter(total, 0.0));
        double cdf = 0.0;
        for (size_t i = 0; i < dist.size(); ++i) {
            if (weights[i] > 0.0) {
                cdf += weights[i];
                if (cdf > target) {
                    return dist[i].id;
                }
            }
        }
        return last_nz;
    };

    MtpTree2BranchVerifyDeviceOutput res{};
    res.drafted = static_cast<int32_t>(k);

    const bool has_qa = !draft_topk_probs_a.empty();
    const bool has_qb = !draft_topk_probs_b.empty();

    // Step 0: shared root target_a[0].
    auto dist0 = prepare_dist(
        topk_vals_a.data(), topk_ids_a.data(),
        (k > 0u && has_qa) ? draft_topk_probs_a.data() : nullptr,
        (k > 0u && has_qb) ? draft_topk_probs_b.data() : nullptr);

    if (k == 0u) {
        std::vector<double> w0(dist0.size());
        for (size_t i = 0; i < dist0.size(); ++i) w0[i] = dist0[i].p;
        const int32_t tok = draw_cdf(dist0, w0, u_sample[0]);
        res.winning_branch = 0;
        res.accepted_len = 0;
        res.rejected = 0;
        res.needs_rollback = 0;
        res.bonus_or_corrected_token = tok;
        res.emitted_tokens[0] = tok;
        return res;
    }

    int32_t win = 0;
    size_t acc = 0;
    int32_t emitted = 0;
    bool rejected_at_0 = false;

    // Step 0 Branch A check.
    const int32_t a0 = draft_a[0];
    const int32_t b0 = draft_b[0];
    double p_a = 0.0;
    double q_a = has_qa ? 0.0 : 1.0;
    std::vector<double> r1(dist0.size(), 0.0);
    double z1 = 0.0;
    for (size_t i = 0; i < dist0.size(); ++i) {
        if (dist0[i].id == a0) {
            p_a = dist0[i].p;
            if (has_qa) q_a = dist0[i].qa;
        }
        const double ri = has_qa ? std::max(0.0, dist0[i].p - dist0[i].qa)
                                 : ((dist0[i].id == a0) ? 0.0 : dist0[i].p);
        r1[i] = ri;
        z1 += ri;
    }
    const double alpha_a = (p_a > 0.0) ? ((q_a <= 0.0) ? 1.0 : std::min(1.0, p_a / q_a)) : 0.0;
    const double ua0 = sanitize_u01(u_accept_a[0]);
    if (p_a > 0.0 && (ua0 < alpha_a || z1 <= 1.0e-12)) {
        win = 0;
        acc = 1;
    } else {
        // Residual p'(x) = norm(max(0, p_target(x) - q_A(x))).
        if (z1 > 1.0e-12) {
            for (size_t i = 0; i < dist0.size(); ++i) dist0[i].p = r1[i] / z1;
        }
        // Step 0 Branch B check against p'(x).
        double p1_b = 0.0;
        double q_b = has_qb ? 0.0 : 1.0;
        std::vector<double> r2(dist0.size(), 0.0);
        double z2 = 0.0;
        for (size_t i = 0; i < dist0.size(); ++i) {
            if (dist0[i].id == b0) {
                p1_b = dist0[i].p;
                if (has_qb) q_b = dist0[i].qb;
            }
            const double ri = has_qb ? std::max(0.0, dist0[i].p - dist0[i].qb)
                                     : ((dist0[i].id == b0) ? 0.0 : dist0[i].p);
            r2[i] = ri;
            z2 += ri;
        }
        const double alpha_b =
            (p1_b > 0.0) ? ((q_b <= 0.0) ? 1.0 : std::min(1.0, p1_b / q_b)) : 0.0;
        const double ub0 = sanitize_u01(u_accept_b[0]);
        if (p1_b > 0.0 && (ub0 < alpha_b || z2 <= 1.0e-12)) {
            win = 1;
            acc = 1;
        } else {
            // Both rejected -> sample from residual norm(max(0, p'(x) - q_B(x))).
            if (z2 > 1.0e-12) {
                emitted = draw_cdf(dist0, r2, u_sample[0]);
            } else {
                std::vector<double> fp(dist0.size());
                for (size_t i = 0; i < dist0.size(); ++i) fp[i] = dist0[i].p;
                emitted = draw_cdf(dist0, fp, u_sample[0]);
            }
            win = 0;
            acc = 0;
            rejected_at_0 = true;
        }
    }

    // Steps 1..K-1 along the winning branch.
    if (!rejected_at_0) {
        const auto win_draft = (win == 0) ? draft_a : draft_b;
        const auto win_vals = (win == 0) ? topk_vals_a : topk_vals_b;
        const auto win_ids = (win == 0) ? topk_ids_a : topk_ids_b;
        const auto win_q = (win == 0) ? draft_topk_probs_a : draft_topk_probs_b;
        const auto win_ua = (win == 0) ? u_accept_a : u_accept_b;
        const bool has_wq = !win_q.empty();

        bool stopped = false;
        for (size_t t = 1; t < k; ++t) {
            const size_t row_off = t * static_cast<size_t>(k_max);
            auto dist_t = prepare_dist(
                win_vals.data() + row_off, win_ids.data() + row_off,
                has_wq ? (win_q.data() + row_off) : nullptr, nullptr);
            const int32_t dt = win_draft[t];
            double p_d = 0.0;
            double q_d = has_wq ? 0.0 : 1.0;
            std::vector<double> rt(dist_t.size(), 0.0);
            double zt = 0.0;
            for (size_t i = 0; i < dist_t.size(); ++i) {
                if (dist_t[i].id == dt) {
                    p_d = dist_t[i].p;
                    if (has_wq) q_d = dist_t[i].qa;
                }
                const double ri = has_wq ? std::max(0.0, dist_t[i].p - dist_t[i].qa)
                                         : ((dist_t[i].id == dt) ? 0.0 : dist_t[i].p);
                rt[i] = ri;
                zt += ri;
            }
            const double alpha =
                (p_d > 0.0) ? ((q_d <= 0.0) ? 1.0 : std::min(1.0, p_d / q_d)) : 0.0;
            const double uat = sanitize_u01(win_ua[t]);
            if (p_d > 0.0 && (uat < alpha || zt <= 1.0e-12)) {
                ++acc;
            } else {
                if (zt > 1.0e-12) {
                    emitted = draw_cdf(dist_t, rt, u_sample[t]);
                } else {
                    std::vector<double> fp(dist_t.size());
                    for (size_t i = 0; i < dist_t.size(); ++i) fp[i] = dist_t[i].p;
                    emitted = draw_cdf(dist_t, fp, u_sample[t]);
                }
                stopped = true;
                break;
            }
        }
        if (!stopped) {
            const size_t bonus_off = k * static_cast<size_t>(k_max);
            auto dist_b = prepare_dist(
                win_vals.data() + bonus_off, win_ids.data() + bonus_off, nullptr, nullptr);
            std::vector<double> wb(dist_b.size());
            for (size_t i = 0; i < dist_b.size(); ++i) wb[i] = dist_b[i].p;
            emitted = draw_cdf(dist_b, wb, u_sample[k]);
        }
    }

    res.winning_branch = win;
    res.accepted_len = static_cast<int32_t>(acc);
    res.rejected = static_cast<int32_t>(k - acc);
    res.needs_rollback = (acc < k) ? 1 : 0;
    res.bonus_or_corrected_token = emitted;
    const auto win_draft = (win == 0) ? draft_a : draft_b;
    for (size_t i = 0; i < acc; ++i) {
        res.emitted_tokens[i] = win_draft[i];
    }
    res.emitted_tokens[acc] = emitted;
    return res;
}

// ============================================================================
// CUDA / SM120 MtpWeights, kernels, 1-step draft runner, and verifier
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Owns all 29 BF16 dense MTP tensors + 256 native FP8 E4M3 routed experts with
// FP32 128x128 scale_inv (ZERO E8M0 mutation) in 3 contiguous 256B-aligned pools.
// 专家布局直接对应 EngineWeights::layer_experts() 的按字段连续描述符。
class MtpWeights {
public:
    MtpWeights(const q4::Model& model, const LoadOptions& opts = {});
    ~MtpWeights();
    MtpWeights(const MtpWeights&) = delete;
    MtpWeights& operator=(const MtpWeights&) = delete;

    static void enforce_fp32_accumulation(cublasHandle_t handle) {
        Q4_CHECK(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    }

    const q4::BF16* fc_embedding() const noexcept { return fc_embedding_; }
    const q4::BF16* fc_hidden() const noexcept { return fc_hidden_; }
    const q4::BF16* pre_fc_norm_embedding() const noexcept { return pre_fc_norm_embedding_; }
    const q4::BF16* pre_fc_norm_hidden() const noexcept { return pre_fc_norm_hidden_; }
    const FinalHcWeights& final_mixer() const noexcept { return final_mixer_; }
    const HcWeights& attn_hc() const noexcept { return attn_hc_; }
    const HcWeights& mlp_hc() const noexcept { return mlp_hc_; }
    const QsaLayerWeights& qsa() const noexcept { return qsa_; }
    const MlpWeights& mlp() const noexcept { return mlp_; }
    const ExpertGroupWeights& experts() const noexcept { return mlp_.experts; }

    const MtpBudget& budget() const noexcept { return budget_; }
    const MtpWeightPoolLayout& layout() const noexcept { return layout_; }
    const ValidationReport& validation() const noexcept { return validation_; }

private:
    ValidationReport validation_{};
    MtpBudget budget_{};
    MtpWeightPoolLayout layout_{};

    std::byte* dense_bf16_pool_{};
    std::byte* fp8_expert_pool_{};
    std::byte* fp32_scale_pool_{};

    q4::BF16* fc_embedding_{};
    q4::BF16* fc_hidden_{};
    q4::BF16* pre_fc_norm_embedding_{};
    q4::BF16* pre_fc_norm_hidden_{};
    FinalHcWeights final_mixer_{};
    HcWeights attn_hc_{};
    HcWeights mlp_hc_{};
    QsaLayerWeights qsa_{};
    MlpWeights mlp_{};
};

// Launches fused pre-FC GemmaRMSNorm split kernel (matching fused_pre_fc_norms_split):
//   out_normed_embed  [T, hidden_size]          = GemmaRMSNorm(embeds, norm_embed_w, eps)
//   out_normed_hidden [T, hc_count*hidden_size] = GemmaRMSNorm(hidden, norm_hidden_w, eps)
// Zero cudaMalloc, zero host sync, CUDA-Graph safe.
void launch_mtp_pre_fc_norms_split(
    const __nv_bfloat16* inputs_embeds,
    const __nv_bfloat16* hidden_states,
    const __nv_bfloat16* norm_embed_w,
    const __nv_bfloat16* norm_hidden_w,
    __nv_bfloat16* out_normed_embed,
    __nv_bfloat16* out_normed_hidden,
    int num_tokens,
    int hidden_size,
    int hc_count,
    float eps,
    cudaStream_t stream);

// Compacts step-0 top-k index rows (and optional positions) across batch compaction
// matching Qwen4ExpMultiTokenPredictor::compact_topk_indices.
void launch_mtp_compact_topk_indices(
    const int32_t* src_indices,      // [src_rows, 512]
    const int64_t* src_positions,    // [src_rows] nullable
    const int32_t* row_indices,      // [num_rows]
    int32_t* dst_indices,            // [dst_rows, 512]
    int64_t* dst_positions,          // [dst_rows] nullable
    int num_rows,
    int topk_width,
    cudaStream_t stream);

// Workspace size required by launch_mtp_draft_lm_head_int4_argmax.
inline constexpr size_t mtp_draft_lm_head_int4_workspace_bytes(int m, int num_sms = 188) noexcept {
    const int clamped_m = (m < 1) ? 1 : ((m > 8) ? 8 : m);
    const int max_blocks = (num_sms > 0 ? num_sms : 188) * 4;
    const int capped_blocks = (max_blocks > 752) ? 752 : max_blocks;
    return static_cast<size_t>(clamped_m) * static_cast<size_t>(capped_blocks) *
               (sizeof(float) + sizeof(int32_t)) +
           512u;
}

// Quantizes BF16 lm_head [n, k] (k multiple of 128) on GPU into draft-only symmetric
// signed INT4 weights (q in [-7, +7], stored offset-by-8 in [1..15], 8 nibbles/uint32_t)
// with pure FP32 per-group (G=128) scales (ZERO E8M0/UE8M0).
// Original BF16 w_bf16 is read-only and never modified.
void quantize_lm_head_int4(
    const __nv_bfloat16* w_bf16,
    uint32_t* out_packed,
    float* out_scales,
    int n,
    int k,
    cudaStream_t stream);

// 融合 256 位宽读取的 4 位整数草稿输出头与最大值筛选（并发 1..16，K=2048）。
// Strict FP32 accumulation, lower-ID tie-breaking, zero cudaMalloc, CUDA-Graph safe.
// Strictly for MTP draft token proposals (never used by target model).
void launch_mtp_draft_lm_head_int4_argmax(
    const __nv_bfloat16* x,
    const uint32_t* w_packed,
    const float* w_scales,
    int32_t* out_token_ids,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms = 0);

struct MtpDraftStepParams {
    // Draft step metadata.
    int spec_step_idx = 0;               // 0..kMtpMaxDraftSteps-1
    bool share_topk_index = true;        // true => select on step 0, reuse on steps 1..K-1
    bool skip_topk = false;              // caller override (automatically true if share_topk_index && spec_step_idx > 0)
    bool is_decode = true;
    bool greedy = true;
    bool is_2d_mrope = false;

    int num_seqs = 0;
    int total_tokens = 0;
    int max_pages = 0;
    int num_kv_pages = 0;
    int max_visible_blocks = 0;
    int num_sms = 0;                     // 0 = auto-query runtime SM count via q4_get_device_sm_count()
    float eps = kMtpRmsNormEps;
    float sm_scale = kMtpQsaAttnScale;

    // Input tensors (device pointers).
    const __nv_bfloat16* inputs_embeds = nullptr;    // [T, kHidden] (or looked up from embed_tokens if null)
    const int64_t* input_ids = nullptr;              // [T] used only if inputs_embeds == nullptr
    const __nv_bfloat16* shared_embed_tokens = nullptr; // [kVocab, kHidden]
    const __nv_bfloat16* multi_hidden_in = nullptr;  // [T, kHcDim] pre-final-mixer multi-stream
    const __nv_bfloat16* shared_lm_head = nullptr;   // [kVocab, kHidden] BF16 fallback (nullable if only hidden needed)
    // Optional draft-only symmetric INT4 W4A16 lm_head (G=128, FP32 scales, ZERO E8M0).
    // Used ONLY for greedy draft argmax when out_logits == nullptr; falls back to shared_lm_head if null.
    const uint32_t* draft_lm_head_int4 = nullptr;    // [kVocab, kHidden / 8]
    const float* draft_lm_head_scales = nullptr;     // [kVocab, kHidden / 128]

    const int64_t* positions = nullptr;              // [T] (or [3, T] if is_2d_mrope)
    const int32_t* positions_i32 = nullptr;          // [T]
    const int32_t* seq_ids = nullptr;                // [T]
    const int32_t* state_indices = nullptr;          // [B]
    const int32_t* cu_seqlens_q = nullptr;           // [B + 1]
    const int32_t* seq_lens = nullptr;               // [B]
    const int32_t* visible_blocks = nullptr;         // [T]
    const int32_t* block_table = nullptr;            // [B, max_pages]
    const __nv_bfloat16* rope_table = nullptr;       // [kMaxLength, 64]

    // Persistent MTP QSA KV cache & raw tail ring (owned by caller).
    uint8_t* kv_main_cache = nullptr;                // [num_kv_pages, 2112, 2, 288]
    uint8_t* kv_index_cache = nullptr;               // [num_kv_pages, 528, 1, 128]
    __nv_bfloat16* qsa_raw_tail_k = nullptr;         // [max_states, 4, 128]
    int64_t* qsa_raw_tail_pos = nullptr;             // [max_states, 4, 3] nullable

    // Shared top-k index buffer across draft steps 0..2.
    int32_t* shared_topk_indices = nullptr;          // [T, 512]
    int64_t* shared_topk_positions = nullptr;        // [T] nullable

    // Optional dual-stream MoE shared-expert overlap (CUDA-Graph safe).
    cudaStream_t aux_stream = nullptr;
    cublasHandle_t aux_blas = nullptr;
    cudaEvent_t moe_fork_event = nullptr;
    cudaEvent_t moe_join_event = nullptr;
};

struct MtpDraftStepOutputs {
    __nv_bfloat16* sample_hidden = nullptr;     // [T, kHidden] collapsed single-stream for LM head
    __nv_bfloat16* next_multi_hidden = nullptr; // [T, kHcDim] pre-final-mixer multi-stream for next step
    __nv_bfloat16* out_logits = nullptr;        // optional [T, kVocab]
    int32_t* out_token_ids = nullptr;           // optional [T] draft token predictions
};

// Executes one MTP draft step:
//   fuse_hidden_embed -> attn_hc -> QSA (shared top-k on steps 1..2) ->
//   mlp_hc -> MoE（FP8 按字段连续排布专家 + BF16 共享专家）-> hyper_connection_mixer ->
//   (sample_hidden, next_multi_hidden) -> optional shared lm_head (+ argmax).
// Zero runtime cudaMalloc, zero host sync, CUDA-Graph safe.
void mtp_draft_step(
    const MtpDraftStepParams& params,
    MtpDraftStepOutputs& outputs,
    const MtpWeights& weights,
    Arena& arena,
    cublasHandle_t blas,
    cudaStream_t stream);

struct MtpVerifyParams {
    int batch_size = 0;
    int draft_len = 0;                          // K in [0, 5]
    int vocab_size = static_cast<int>(kVocab);
    bool greedy = true;

    const int32_t* draft_tokens = nullptr;      // [B, K] seq-major
    // Greedy verification inputs (used when greedy == true).
    const int32_t* target_tokens = nullptr;     // [B, K] (target_stride==0) or [K, target_stride]
    const int32_t* bonus_tokens = nullptr;      // [B]
    int target_stride = 0;                      // 0 = seq-major [B, K]; >0 = step-major [K, stride]

    // Stochastic rejection sampling inputs (used when greedy == false).
    // Probabilities are normalized FP32 rows of length vocab_size.
    const float* target_probs = nullptr;        // [B, K, V]
    const float* draft_probs = nullptr;         // [B, K, V]
    const float* bonus_probs = nullptr;         // [B, V] (nullable if bonus_tokens provided)
    const double* accept_uniforms = nullptr;    // [B, K] in [0, 1)
    const double* resample_uniforms = nullptr;  // [B] in [0, 1)
    const double* bonus_uniforms = nullptr;     // [B] in [0, 1)

    MtpVerifyDeviceOutput* out_results = nullptr; // [B] device output
};

// Device-side speculative verification kernel launcher (greedy & exact stochastic
// rejection sampling with FP64 residual clamp/renormalization). Zero host sync.
void mtp_verify_drafts(const MtpVerifyParams& params, cudaStream_t stream);

// Workspace size required by launch_mtp_draft_lm_head_int4_top2 (B in [1, 4]).
inline constexpr size_t mtp_draft_lm_head_int4_top2_workspace_bytes(
    int m, int num_sms = 188) noexcept {
    const int clamped_m = (m < 1) ? 1 : ((m > 4) ? 4 : m);
    const int max_blocks = (num_sms > 0 ? num_sms : 188) * 4;
    const int capped_blocks = (max_blocks > 752) ? 752 : max_blocks;
    return static_cast<size_t>(clamped_m) * static_cast<size_t>(capped_blocks) *
               2u * (sizeof(float) + sizeof(int32_t)) +
           1024u;
}

// 单遍流式读取的 4 位整数草稿输出头前 2 名筛选（并发 1..4，K=2048）。
// Returns Top-2 (id0, id1) in out_token_ids [m, 2] and optional (logit0, logit1) in out_logits [m, 2].
// Zero extra weight reads vs argmax, strict FP32 accumulation, exact lower-ID tie-breaking,
// zero cudaMalloc, CUDA-Graph safe. Strictly draft-only (never touches target BF16 lm_head).
void launch_mtp_draft_lm_head_int4_top2(
    const __nv_bfloat16* x,
    const uint32_t* w_packed,
    const float* w_scales,
    int32_t* out_token_ids,
    float* out_logits,
    void* workspace,
    size_t workspace_bytes,
    int m,
    int n,
    int k,
    cudaStream_t stream,
    int num_sms = 0);

// Exact 2-branch greedy tree verification kernel launcher (100% bit-identical to
// non-speculative greedy decoding). Zero host sync, zero cudaMalloc, CUDA-Graph safe.
// - draft_tokens_a, draft_tokens_b: [B, K] seq-major.
// - target_tokens_a, target_tokens_b: [B, K+1] (target_stride == 0) or [K+1, target_stride].
// Step 0 uses y0 = target_tokens_a[0] as the shared root prediction.
void launch_mtp_verify_tree_2branch_greedy(
    const int32_t* draft_tokens_a,
    const int32_t* draft_tokens_b,
    const int32_t* target_tokens_a,
    const int32_t* target_tokens_b,
    MtpTree2BranchVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    cudaStream_t stream,
    int target_stride = 0);

// Exact SpecInfer lossless 2-branch stochastic tree verification kernel launcher.
// Strictly deterministic FP64 softmax/top-p/CDF matching sampler.cu conventions (k_max <= 64).
// - topk_vals_a, topk_ids_a, topk_vals_b, topk_ids_b:
//     [B, K+1, k_max] (batch_stride == 0) or [K+1, batch_stride, k_max] (batch_stride >= B).
//     Step 0 uses root target_A[0]; steps 1..K use target_A[1..K] or target_B[1..K].
// - draft_tokens_a, draft_tokens_b: [B, K] seq-major.
// - draft_topk_probs_a, draft_topk_probs_b: nullable; when nullptr uses exact deterministic
//     one-hot drafts (q_A = delta_{a_0}, q_B = delta_{b_0}). When non-null, aligned with
//     topk_ids_a (Branch A steps 0..K-1 and Branch B step 0) and topk_ids_b (Branch B steps 1..K-1).
// - temperatures, top_ks, top_ps: [B].
// - u_accept_a, u_accept_b: [B, K] in [0, 1); u_sample: [B, K+1] in [0, 1).
// Zero host sync, zero cudaMalloc, CUDA-Graph safe.
void launch_mtp_verify_tree_2branch_stochastic(
    const float* topk_vals_a,
    const int32_t* topk_ids_a,
    const float* topk_vals_b,
    const int32_t* topk_ids_b,
    const int32_t* draft_tokens_a,
    const int32_t* draft_tokens_b,
    const float* draft_topk_probs_a,
    const float* draft_topk_probs_b,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const double* u_accept_a,
    const double* u_accept_b,
    const double* u_sample,
    MtpTree2BranchVerifyDeviceOutput* out_results,
    int batch_size,
    int draft_len,
    int k_max,
    int vocab_size,
    cudaStream_t stream,
    int batch_stride = 0);

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
