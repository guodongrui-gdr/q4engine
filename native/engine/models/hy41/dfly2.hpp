#pragma once

#include "engine/core/dtype.hpp"
#include "engine/models/hy41/config.hpp"
#include "engine/models/hy41/fp8_linear.hpp"
#include "engine/models/hy41/ihc.hpp"
#include "engine/models/hy41/mla_attn.hpp"
#include "engine/models/hy41/moe.hpp"
#include "engine/models/hy41/weights.hpp"
#include "engine/ops/gemm.hpp"
#include "engine/ops/sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include "engine/core/cuda_raii.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace q4::engine::hy41 {

// ============================================================================
// Hy4.1-flash-INT4 DFly2.1 5-Layer Speculative Draft Model Constants & Types
// ============================================================================

inline constexpr size_t kDfly2MaxDraftSlots = Hy41Config::kDflyNumDraftSlots; // 7
inline constexpr size_t kDfly2BlockSize = Hy41Config::kDflyBlockSize;          // 8 (1 anchor + 7 draft)
inline constexpr size_t kDfly2MaxBatchSize = 8;
inline constexpr size_t kDfly2ConfidenceInputDim =
    Hy41Config::kHiddenSize + Hy41Config::kDflyLogitCorrectionRank;            // 3200
inline constexpr int kDfly2ArgmaxBlocks = 256;
inline constexpr int kDfly2Sm120ArgmaxBlocks = 188;
inline constexpr int kDfly2MlaMaxSplitK = 8;
inline constexpr int kDfly2VerifyStochBlocksPerRow = 16;

// Runtime control for DFly2.1 speculative drafting.
struct Dfly2RuntimeConfig {
    // Number of draft slots to propose in [1, 7] (default 7 for 8-token block).
    size_t num_draft_slots = Hy41Config::kDflyNumDraftSlots;
    // Adaptive early truncation threshold on confidence_head sigmoid output.
    // Values <= 0.0f disable early truncation and always propose all num_draft_slots.
    float confidence_threshold = 0.0f;
    // Minimum number of draft tokens guaranteed before confidence truncation may stop.
    size_t min_draft_tokens = 1;
    // Enable autoregressive INT4 rank-128 logit correction (true in official model).
    bool enable_logit_correction = true;
    // Evaluate confidence head at each slot (true in official model).
    bool enable_confidence_head = true;
    // Force fast greedy draft path even when dev_meta_slab != nullptr (so callers can still
    // supply want_drafts[] and streaming mapped_draft_tokens / mapped_draft_ready_slot).
    bool force_greedy_fast_path = false;
};

// Output of one DFly2.1 speculative draft pass.
struct Dfly2DraftOutput {
    // Active number of drafted tokens emitted (0..7).
    size_t count = 0;
    // Drafted token IDs d_0 .. d_{count-1}.
    std::array<int32_t, kDfly2MaxDraftSlots> tokens{};
    // Per-slot confidence score sigmoid(proj([H_k || r_k]) + b) in (0, 1).
    std::array<float, kDfly2MaxDraftSlots> confidences{};
    // Per-slot draft token probability q_k(d_k) (1.0f in greedy mode).
    std::array<float, kDfly2MaxDraftSlots> draft_token_probs{};
};

// Result of lossless speculative verification over 1 anchor + K draft tokens (K <= 7).
struct Dfly2VerifyResult {
    // Number of drafted tokens accepted verbatim (0..K).
    size_t accepted_drafts = 0;
    // Total tokens emitted this step: accepted_drafts + 1 (1..K+1, up to 8).
    size_t emitted_count = 0;
    // Emitted tokens: [0..accepted_drafts-1] accepted drafts, [accepted_drafts] replacement/bonus token.
    std::array<int32_t, kDfly2BlockSize> emitted_tokens{};
    // Convenience copy of emitted_tokens[accepted_drafts] (new anchor for next step).
    int32_t next_token = 0;
};

// Device-side compact verification record for zero-host-sync CUDA execution.
struct Dfly2VerifyDeviceOutput {
    int32_t accepted_drafts = 0;
    int32_t emitted_count = 0;
    int32_t next_token = 0;
    int32_t reserved = 0;
    int32_t emitted_tokens[kDfly2BlockSize]{};
};

// Persistent device metadata slab for single-sequence CUDA Graph capture (draft + verify).
struct Dfly2DraftMetaSlab {
    int32_t anchor_token_id = 0;
    int32_t hist_len = 0;
    int32_t draft_len = static_cast<int32_t>(kDfly2MaxDraftSlots);
    int32_t rope_delta = 0;
    int32_t pos_t[kDfly2BlockSize]{};
    int32_t pos_h[kDfly2BlockSize]{};
    int32_t pos_w[kDfly2BlockSize]{};
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    double draft_uniforms[kDfly2MaxDraftSlots]{};
    double verify_u_accept[kDfly2MaxDraftSlots]{};
    double verify_u_sample[kDfly2BlockSize]{};
    // Optional host-mapped (cudaHostAllocMapped) device pointers for streaming Draft -> Engram overlap.
    // When non-null, slot k writes the drafted token (or -1 if stopped) into mapped_draft_tokens[k],
    // executes __threadfence_system(), and publishes k + 1 to *mapped_draft_ready_slot.
    int32_t* mapped_draft_tokens = nullptr;
    int32_t* mapped_draft_ready_slot = nullptr;
};

// Persistent device metadata slab for batched DFly2.1 (B = 1..8) CUDA Graph capture.
struct Dfly2BatchedMetaSlab {
    int32_t batch_size = 1;
    int32_t num_slots = static_cast<int32_t>(kDfly2MaxDraftSlots);
    int32_t reserved0 = 0;
    int32_t reserved1 = 0;
    int32_t anchor_token_ids[kDfly2MaxBatchSize]{};
    int32_t hist_lens[kDfly2MaxBatchSize]{};
    int32_t rope_deltas[kDfly2MaxBatchSize]{};
    int32_t active_mask[kDfly2MaxBatchSize]{};
    int32_t pos_t[kDfly2MaxBatchSize * kDfly2BlockSize]{};
    int32_t pos_h[kDfly2MaxBatchSize * kDfly2BlockSize]{};
    int32_t pos_w[kDfly2MaxBatchSize * kDfly2BlockSize]{};
    float temperatures[kDfly2MaxBatchSize]{};
    int32_t top_ks[kDfly2MaxBatchSize]{};
    float top_ps[kDfly2MaxBatchSize]{};
    float min_ps[kDfly2MaxBatchSize]{};
    double draft_uniforms[kDfly2MaxBatchSize * kDfly2MaxDraftSlots]{};
    double verify_u_accept[kDfly2MaxBatchSize * kDfly2MaxDraftSlots]{};
    double verify_u_sample[kDfly2MaxBatchSize * kDfly2BlockSize]{};
    // Per-sequence desired draft count (0 means use max_draft_slots / num_slots).
    uint8_t want_drafts[kDfly2MaxBatchSize]{};
    // Optional host-mapped (cudaHostAllocMapped) device pointers for streaming Draft -> Engram overlap.
    // mapped_draft_tokens layout is [batch_size, num_slots]; after all sequences write slot k
    // (or -1 if stopped), GPU executes __threadfence_system() and publishes k + 1 to
    // *mapped_draft_ready_slot.
    int32_t* mapped_draft_tokens = nullptr;
    int32_t* mapped_draft_ready_slot = nullptr;
};

// Per-row device state for GPU lossless stochastic verification (zero host sync).
struct Dfly2StochRowState {
    float row_max = 0.0f;
    float row_sum = 0.0f;
    float min_p_thresh = -3.402823466e+38f;
    float draft_w = 0.0f;
    uint32_t thresh_key = 0u;
    uint32_t eq_keep = 0x7FFFFFFFu;
    uint32_t prefix_key = 0u;
    uint32_t remaining_k = 0u;
    float remaining_mass = 0.0f;
    float total_filtered_mass = 0.0f;
    int32_t argmax_id = 0;
    int32_t draft_eq_rank = 0;
};

// Per-sequence device decision record connecting decide -> draw in GPU stochastic verify.
struct Dfly2StochDrawPlan {
    int32_t selected_row = 0;
    int32_t winning_block = 0;
    int32_t is_residual = 0;
    int32_t excluded_token = -1;
    int32_t needs_draw = 0;
    int32_t needs_full_residual = 0;
    float target_cdf_in_block = 0.0f;
    float inv_row_sum = 0.0f;
    uint32_t eq_before_winning_block = 0u;
    uint32_t reserved = 0u;
};

// ============================================================================
// Pure-CPU Workspace Layout & Memory Budget Planners (Safe with Q4_CUDA=OFF)
// ============================================================================

inline constexpr size_t dfly2_align_up(size_t bytes, size_t alignment = 256u) noexcept {
    return (bytes + alignment - 1u) & ~(alignment - 1u);
}

// Flat 256B-aligned temporary device buffer layout for one DFly2.1 draft call.
// Allocates zero device memory during inference and is CUDA-Graph compatible.
struct Dfly2WorkspaceLayout {
    size_t x_slots_offset = 0;              // [7, 3072] BF16
    size_t h_norm_offset = 0;               // [7, 3072] BF16
    size_t fusion_concat_offset = 0;        // [6144] BF16
    size_t q_a_offset = 0;                  // [7, 1024] BF16
    size_t q_full_offset = 0;               // [7, 8192] BF16
    size_t gate_full_offset = 0;            // [7, 8192] BF16
    size_t kv_a_raw_offset = 0;             // [7, 576] BF16 (pre-norm / pre-RoPE)
    size_t extra_kv_offset = 0;             // [7, 576] BF16 (normed + M-RoPE compressed self-KV)
    size_t q_absorbed_offset = 0;           // [7, 32, 512] BF16 (absorbed q_nope * W_UK)
    size_t o_latent_offset = 0;             // [7, 32, 512] FP32 (absorbed attention output)
    size_t attn_out_offset = 0;             // [7, 8192] BF16
    size_t proj_out_offset = 0;             // [7, 3072] BF16
    size_t mlp_gate_offset = 0;             // [7, 9216] BF16
    size_t mlp_up_offset = 0;               // [7, 9216] BF16
    size_t mlp_act_offset = 0;              // [7, 9216] BF16
    size_t h_final_offset = 0;              // [7, 3072] BF16
    size_t l_base_offset = 0;               // [7, 120832] BF16
    size_t lc_in_offset = 0;                // [6144] BF16
    size_t lc_mid_offset = 0;               // [3072] BF16
    size_t lc_r_offset = 0;                 // [128] BF16
    size_t lc_logits_offset = 0;            // [120832] BF16 (stochastic / optional export)
    size_t argmax_partial_vals_offset = 0;  // [256] FP32
    size_t argmax_partial_ids_offset = 0;   // [256] INT32
    size_t dev_draft_tokens_offset = 0;     // [8] INT32
    size_t dev_confidences_offset = 0;      // [8] FP32
    size_t dev_draft_count_offset = 0;      // [1] INT32
    size_t dev_early_stop_offset = 0;       // [1] INT32
    size_t dev_pos_t_offset = 0;            // [8] INT32
    size_t dev_pos_h_offset = 0;            // [8] INT32
    size_t dev_pos_w_offset = 0;            // [8] INT32
    size_t verify_target_ids_offset = 0;    // [8] INT32 (argmax IDs for greedy verify)
    size_t verify_partial_vals_offset = 0;  // [8 * kSamplerBlocksPerRow] FP32
    size_t verify_partial_ids_offset = 0;   // [8 * kSamplerBlocksPerRow] INT32
    size_t verify_dev_out_offset = 0;       // [1] Dfly2VerifyDeviceOutput
    size_t gemm_scratch_offset = 0;         // BF16 GEMM FP32 split-K workspace
    size_t gemm_scratch_bytes = 0;
    size_t sampler_workspace_offset = 0;    // Single-row full-vocab sampler workspace
    size_t sampler_workspace_bytes = 0;
    // Algebraic H_k precomputation scratch for logit correction & confidence head.
    size_t lc_h_norm_all_offset = 0;        // [max_slots, hidden_size] BF16
    size_t lc_gate_h_offset = 0;            // [max_slots, lc_inter] FP32
    size_t lc_up_h_offset = 0;              // [max_slots, lc_inter] FP32
    size_t lc_conf_h_offset = 0;            // [max_slots] FP32
    size_t lc_embed_norm_offset = 0;        // [hidden_size] BF16
    // Split-K absorbed MLA scratch for multi-slot KV-Share + Index-Share.
    size_t mla_split_o_offset = 0;          // [max_slots, nH, kDfly2MlaMaxSplitK, kv_lora_rank] FP32
    size_t mla_split_m_offset = 0;          // [max_slots, nH, kDfly2MlaMaxSplitK] FP32
    size_t mla_split_l_offset = 0;          // [max_slots, nH, kDfly2MlaMaxSplitK] FP32
    // GPU lossless stochastic verification scratch (zero host sync, CUDA-Graph safe).
    size_t stoch_block_max_offset = 0;      // [kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] FP32
    size_t stoch_block_argmax_offset = 0;   // [kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] INT32
    size_t stoch_block_sum_offset = 0;      // [kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] FP32
    size_t stoch_block_eq_cnt_offset = 0;   // [kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] UINT32
    size_t stoch_hist_cnt_offset = 0;       // [kDfly2BlockSize, 256] UINT32
    size_t stoch_hist_mass_offset = 0;      // [kDfly2BlockSize, 256] FP32
    size_t stoch_row_state_offset = 0;      // [kDfly2BlockSize] Dfly2StochRowState
    size_t stoch_draw_plan_offset = 0;      // [1] Dfly2StochDrawPlan
    size_t meta_slab_offset = 0;            // [1] Dfly2DraftMetaSlab
    size_t total_bytes = 0;
};

inline Dfly2WorkspaceLayout plan_dfly2_workspace(
    size_t max_slots = Hy41Config::kDflyNumDraftSlots,
    size_t hidden_size = Hy41Config::kHiddenSize,
    size_t intermediate_size = Hy41Config::kDflyIntermediateSize,
    size_t num_heads = Hy41Config::kSparseNumHeads,
    size_t q_lora_rank = Hy41Config::kQLoraRank,
    size_t kv_compressed_dim = Hy41Config::kKvCompressedDim,
    size_t qk_head_dim = Hy41Config::kQkHeadDim,
    size_t v_head_dim = Hy41Config::kVHeadDim,
    size_t vocab_size = Hy41Config::kVocabSize,
    size_t lc_intermediate = Hy41Config::kDflyLogitCorrectionIntermediate,
    size_t lc_rank = Hy41Config::kDflyLogitCorrectionRank,
    size_t kv_lora_rank = Hy41Config::kKvLoraRank) noexcept {
    Dfly2WorkspaceLayout l{};
    const size_t s = (max_slots > 0u) ? max_slots : 1u;
    size_t off = 0u;

    auto alloc = [&](size_t bytes) noexcept -> size_t {
        const size_t cur = off;
        off += dfly2_align_up(bytes);
        return cur;
    };

    l.x_slots_offset = alloc(s * hidden_size * sizeof(uint16_t));
    l.h_norm_offset = alloc(s * hidden_size * sizeof(uint16_t));
    l.fusion_concat_offset = alloc(2u * hidden_size * sizeof(uint16_t));
    l.q_a_offset = alloc(s * q_lora_rank * sizeof(uint16_t));
    l.q_full_offset = alloc(s * num_heads * qk_head_dim * sizeof(uint16_t));
    l.gate_full_offset = alloc(s * num_heads * v_head_dim * sizeof(uint16_t));
    l.kv_a_raw_offset = alloc(s * kv_compressed_dim * sizeof(uint16_t));
    l.extra_kv_offset = alloc(s * kv_compressed_dim * sizeof(uint16_t));
    l.q_absorbed_offset = alloc(s * num_heads * kv_lora_rank * sizeof(uint16_t));
    l.o_latent_offset = alloc(s * num_heads * kv_lora_rank * sizeof(float));
    l.attn_out_offset = alloc(s * num_heads * v_head_dim * sizeof(uint16_t));
    l.proj_out_offset = alloc(s * hidden_size * sizeof(uint16_t));
    l.mlp_gate_offset = alloc(s * intermediate_size * sizeof(uint16_t));
    l.mlp_up_offset = alloc(s * intermediate_size * sizeof(uint16_t));
    l.mlp_act_offset = alloc(s * intermediate_size * sizeof(uint16_t));
    l.h_final_offset = alloc(s * hidden_size * sizeof(uint16_t));
    l.l_base_offset = alloc(s * vocab_size * sizeof(uint16_t));
    l.lc_in_offset = alloc(2u * hidden_size * sizeof(uint16_t));
    l.lc_mid_offset = alloc(lc_intermediate * sizeof(uint16_t));
    l.lc_r_offset = alloc(lc_rank * sizeof(uint16_t));
    l.lc_logits_offset = alloc(vocab_size * sizeof(uint16_t));
    l.argmax_partial_vals_offset = alloc(static_cast<size_t>(kDfly2ArgmaxBlocks) * sizeof(float));
    l.argmax_partial_ids_offset = alloc(static_cast<size_t>(kDfly2ArgmaxBlocks) * sizeof(int32_t));
    l.dev_draft_tokens_offset = alloc((s + 1u) * sizeof(int32_t));
    l.dev_confidences_offset = alloc((s + 1u) * sizeof(float));
    l.dev_draft_count_offset = alloc(sizeof(int32_t));
    l.dev_early_stop_offset = alloc(sizeof(int32_t));
    l.dev_pos_t_offset = alloc((s + 1u) * sizeof(int32_t));
    l.dev_pos_h_offset = alloc((s + 1u) * sizeof(int32_t));
    l.dev_pos_w_offset = alloc((s + 1u) * sizeof(int32_t));
    l.verify_target_ids_offset = alloc(kDfly2BlockSize * sizeof(int32_t));
    l.verify_partial_vals_offset =
        alloc(kDfly2BlockSize * static_cast<size_t>(kSamplerBlocksPerRow) * sizeof(float));
    l.verify_partial_ids_offset =
        alloc(kDfly2BlockSize * static_cast<size_t>(kSamplerBlocksPerRow) * sizeof(int32_t));
    l.verify_dev_out_offset = alloc(sizeof(Dfly2VerifyDeviceOutput));

    l.gemm_scratch_bytes = size_t{256} << 10; // 256 KiB for BF16 GEMM split-K partials
    l.gemm_scratch_offset = alloc(l.gemm_scratch_bytes);

    l.sampler_workspace_bytes =
        plan_sampler_workspace(static_cast<int>(vocab_size), kSamplerBlocksPerRow).total_bytes;
    l.sampler_workspace_offset = alloc(l.sampler_workspace_bytes);

    l.lc_h_norm_all_offset = alloc(s * hidden_size * sizeof(uint16_t));
    l.lc_gate_h_offset = alloc(s * lc_intermediate * sizeof(float));
    l.lc_up_h_offset = alloc(s * lc_intermediate * sizeof(float));
    l.lc_conf_h_offset = alloc(s * sizeof(float));
    l.lc_embed_norm_offset = alloc(hidden_size * sizeof(uint16_t));

    const size_t split_k = static_cast<size_t>(kDfly2MlaMaxSplitK);
    l.mla_split_o_offset = alloc(s * num_heads * split_k * kv_lora_rank * sizeof(float));
    l.mla_split_m_offset = alloc(s * num_heads * split_k * sizeof(float));
    l.mla_split_l_offset = alloc(s * num_heads * split_k * sizeof(float));

    const size_t stoch_blks = static_cast<size_t>(kDfly2VerifyStochBlocksPerRow);
    l.stoch_block_max_offset = alloc(kDfly2BlockSize * stoch_blks * sizeof(float));
    l.stoch_block_argmax_offset = alloc(kDfly2BlockSize * stoch_blks * sizeof(int32_t));
    l.stoch_block_sum_offset = alloc(kDfly2BlockSize * stoch_blks * sizeof(float));
    l.stoch_block_eq_cnt_offset = alloc(kDfly2BlockSize * stoch_blks * sizeof(uint32_t));
    l.stoch_hist_cnt_offset = alloc(kDfly2BlockSize * 256u * sizeof(uint32_t));
    l.stoch_hist_mass_offset = alloc(kDfly2BlockSize * 256u * sizeof(float));
    l.stoch_row_state_offset = alloc(kDfly2BlockSize * sizeof(Dfly2StochRowState));
    l.stoch_draw_plan_offset = alloc(sizeof(Dfly2StochDrawPlan));
    l.meta_slab_offset = alloc(sizeof(Dfly2DraftMetaSlab));

    l.total_bytes = off;
    return l;
}

// Flat 256B-aligned temporary device buffer layout for batched DFly2.1 (B = 1..8).
struct Dfly2BatchedWorkspaceLayout {
    size_t max_batch_size = 1;
    size_t max_slots = Hy41Config::kDflyNumDraftSlots;

    size_t x_slots_offset = 0;              // [B * S, 3072] BF16
    size_t h_norm_offset = 0;               // [B * S, 3072] BF16
    size_t fusion_concat_offset = 0;        // [B, 6144] BF16
    size_t q_a_offset = 0;                  // [B * S, 1024] BF16
    size_t q_full_offset = 0;               // [B * S, 8192] BF16
    size_t gate_full_offset = 0;            // [B * S, 8192] BF16
    size_t kv_a_raw_offset = 0;             // [B * S, 576] BF16
    size_t extra_kv_offset = 0;             // [B * S, 576] BF16
    size_t q_absorbed_offset = 0;           // [B * S, 32, 512] BF16
    size_t o_latent_offset = 0;             // [B * S, 32, 512] FP32
    size_t attn_out_offset = 0;             // [B * S, 8192] BF16
    size_t proj_out_offset = 0;             // [B * S, 3072] BF16
    size_t mlp_gate_offset = 0;             // [B * S, 9216] BF16
    size_t mlp_up_offset = 0;               // [B * S, 9216] BF16
    size_t mlp_act_offset = 0;              // [B * S, 9216] BF16
    size_t h_final_offset = 0;              // [B * S, 3072] BF16
    size_t l_base_offset = 0;               // [B * S, 120832] BF16
    size_t lc_h_norm_all_offset = 0;        // [B * S, 3072] BF16
    size_t lc_gate_h_offset = 0;            // [B * S, 3072] FP32
    size_t lc_up_h_offset = 0;              // [B * S, 3072] FP32
    size_t lc_conf_h_offset = 0;            // [B * S] FP32
    size_t lc_embed_norm_offset = 0;        // [B, 3072] BF16
    size_t lc_mid_offset = 0;               // [B, 3072] BF16
    size_t lc_r_offset = 0;                 // [B, 128] BF16
    size_t lc_logits_offset = 0;            // [B, 120832] BF16
    size_t argmax_partial_vals_offset = 0;  // [B, kDfly2ArgmaxBlocks] FP32
    size_t argmax_partial_ids_offset = 0;   // [B, kDfly2ArgmaxBlocks] INT32
    size_t dev_draft_tokens_offset = 0;     // [B, S + 1] INT32
    size_t dev_confidences_offset = 0;      // [B, S + 1] FP32
    size_t dev_draft_count_offset = 0;      // [B] INT32
    size_t dev_early_stop_offset = 0;       // [B] INT32
    size_t dev_pos_t_offset = 0;            // [B, S + 1] INT32
    size_t dev_pos_h_offset = 0;            // [B, S + 1] INT32
    size_t dev_pos_w_offset = 0;            // [B, S + 1] INT32
    size_t mla_split_o_offset = 0;          // [B * S, nH, kDfly2MlaMaxSplitK, kv_lora_rank] FP32
    size_t mla_split_m_offset = 0;          // [B * S, nH, kDfly2MlaMaxSplitK] FP32
    size_t mla_split_l_offset = 0;          // [B * S, nH, kDfly2MlaMaxSplitK] FP32
    size_t verify_target_ids_offset = 0;    // [B * kDfly2BlockSize] INT32
    size_t verify_partial_vals_offset = 0;  // [B * kDfly2BlockSize * kSamplerBlocksPerRow] FP32
    size_t verify_partial_ids_offset = 0;   // [B * kDfly2BlockSize * kSamplerBlocksPerRow] INT32
    size_t verify_dev_out_offset = 0;       // [B] Dfly2VerifyDeviceOutput
    size_t stoch_block_max_offset = 0;      // [B * kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] FP32
    size_t stoch_block_argmax_offset = 0;   // [B * kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] INT32
    size_t stoch_block_sum_offset = 0;      // [B * kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] FP32
    size_t stoch_block_eq_cnt_offset = 0;   // [B * kDfly2BlockSize, kDfly2VerifyStochBlocksPerRow] UINT32
    size_t stoch_hist_cnt_offset = 0;       // [B * kDfly2BlockSize, 256] UINT32
    size_t stoch_hist_mass_offset = 0;      // [B * kDfly2BlockSize, 256] FP32
    size_t stoch_row_state_offset = 0;      // [B * kDfly2BlockSize] Dfly2StochRowState
    size_t stoch_draw_plan_offset = 0;      // [B] Dfly2StochDrawPlan
    size_t meta_slab_offset = 0;            // [1] Dfly2BatchedMetaSlab
    size_t gemm_scratch_offset = 0;         // BF16 GEMM scratch
    size_t gemm_scratch_bytes = 0;
    size_t fp8_workspace_offset = 0;        // FP8 linear workspace when B * S > 16
    size_t fp8_workspace_bytes = 0;
    size_t total_bytes = 0;
};

inline Dfly2BatchedWorkspaceLayout plan_dfly2_batched_workspace(
    size_t max_batch_size = kDfly2MaxBatchSize,
    size_t max_slots = Hy41Config::kDflyNumDraftSlots,
    size_t hidden_size = Hy41Config::kHiddenSize,
    size_t intermediate_size = Hy41Config::kDflyIntermediateSize,
    size_t num_heads = Hy41Config::kSparseNumHeads,
    size_t q_lora_rank = Hy41Config::kQLoraRank,
    size_t kv_compressed_dim = Hy41Config::kKvCompressedDim,
    size_t qk_head_dim = Hy41Config::kQkHeadDim,
    size_t v_head_dim = Hy41Config::kVHeadDim,
    size_t vocab_size = Hy41Config::kVocabSize,
    size_t lc_intermediate = Hy41Config::kDflyLogitCorrectionIntermediate,
    size_t lc_rank = Hy41Config::kDflyLogitCorrectionRank,
    size_t kv_lora_rank = Hy41Config::kKvLoraRank) noexcept {
    Dfly2BatchedWorkspaceLayout l{};
    const size_t b = std::clamp<size_t>(max_batch_size, 1u, kDfly2MaxBatchSize);
    const size_t s = std::clamp<size_t>(max_slots, 1u, kDfly2MaxDraftSlots);
    const size_t m = b * s;
    const size_t total_verify_rows = b * kDfly2BlockSize;
    l.max_batch_size = b;
    l.max_slots = s;

    size_t off = 0u;
    auto alloc = [&](size_t bytes) noexcept -> size_t {
        const size_t cur = off;
        off += dfly2_align_up(bytes);
        return cur;
    };

    l.x_slots_offset = alloc(m * hidden_size * sizeof(uint16_t));
    l.h_norm_offset = alloc(m * hidden_size * sizeof(uint16_t));
    l.fusion_concat_offset = alloc(b * 2u * hidden_size * sizeof(uint16_t));
    l.q_a_offset = alloc(m * q_lora_rank * sizeof(uint16_t));
    l.q_full_offset = alloc(m * num_heads * qk_head_dim * sizeof(uint16_t));
    l.gate_full_offset = alloc(m * num_heads * v_head_dim * sizeof(uint16_t));
    l.kv_a_raw_offset = alloc(m * kv_compressed_dim * sizeof(uint16_t));
    l.extra_kv_offset = alloc(m * kv_compressed_dim * sizeof(uint16_t));
    l.q_absorbed_offset = alloc(m * num_heads * kv_lora_rank * sizeof(uint16_t));
    l.o_latent_offset = alloc(m * num_heads * kv_lora_rank * sizeof(float));
    l.attn_out_offset = alloc(m * num_heads * v_head_dim * sizeof(uint16_t));
    l.proj_out_offset = alloc(m * hidden_size * sizeof(uint16_t));
    l.mlp_gate_offset = alloc(m * intermediate_size * sizeof(uint16_t));
    l.mlp_up_offset = alloc(m * intermediate_size * sizeof(uint16_t));
    l.mlp_act_offset = alloc(m * intermediate_size * sizeof(uint16_t));
    l.h_final_offset = alloc(m * hidden_size * sizeof(uint16_t));
    l.l_base_offset = alloc(m * vocab_size * sizeof(uint16_t));
    l.lc_h_norm_all_offset = alloc(m * hidden_size * sizeof(uint16_t));
    l.lc_gate_h_offset = alloc(m * lc_intermediate * sizeof(float));
    l.lc_up_h_offset = alloc(m * lc_intermediate * sizeof(float));
    l.lc_conf_h_offset = alloc(m * sizeof(float));
    l.lc_embed_norm_offset = alloc(b * hidden_size * sizeof(uint16_t));
    l.lc_mid_offset = alloc(b * lc_intermediate * sizeof(uint16_t));
    l.lc_r_offset = alloc(b * lc_rank * sizeof(uint16_t));
    l.lc_logits_offset = alloc(b * vocab_size * sizeof(uint16_t));
    l.argmax_partial_vals_offset = alloc(b * static_cast<size_t>(kDfly2ArgmaxBlocks) * sizeof(float));
    l.argmax_partial_ids_offset = alloc(b * static_cast<size_t>(kDfly2ArgmaxBlocks) * sizeof(int32_t));
    l.dev_draft_tokens_offset = alloc(b * (s + 1u) * sizeof(int32_t));
    l.dev_confidences_offset = alloc(b * (s + 1u) * sizeof(float));
    l.dev_draft_count_offset = alloc(b * sizeof(int32_t));
    l.dev_early_stop_offset = alloc(b * sizeof(int32_t));
    l.dev_pos_t_offset = alloc(b * (s + 1u) * sizeof(int32_t));
    l.dev_pos_h_offset = alloc(b * (s + 1u) * sizeof(int32_t));
    l.dev_pos_w_offset = alloc(b * (s + 1u) * sizeof(int32_t));

    const size_t split_k = static_cast<size_t>(kDfly2MlaMaxSplitK);
    l.mla_split_o_offset = alloc(m * num_heads * split_k * kv_lora_rank * sizeof(float));
    l.mla_split_m_offset = alloc(m * num_heads * split_k * sizeof(float));
    l.mla_split_l_offset = alloc(m * num_heads * split_k * sizeof(float));

    l.verify_target_ids_offset = alloc(total_verify_rows * sizeof(int32_t));
    l.verify_partial_vals_offset =
        alloc(total_verify_rows * static_cast<size_t>(kSamplerBlocksPerRow) * sizeof(float));
    l.verify_partial_ids_offset =
        alloc(total_verify_rows * static_cast<size_t>(kSamplerBlocksPerRow) * sizeof(int32_t));
    l.verify_dev_out_offset = alloc(b * sizeof(Dfly2VerifyDeviceOutput));

    const size_t stoch_blks = static_cast<size_t>(kDfly2VerifyStochBlocksPerRow);
    l.stoch_block_max_offset = alloc(total_verify_rows * stoch_blks * sizeof(float));
    l.stoch_block_argmax_offset = alloc(total_verify_rows * stoch_blks * sizeof(int32_t));
    l.stoch_block_sum_offset = alloc(total_verify_rows * stoch_blks * sizeof(float));
    l.stoch_block_eq_cnt_offset = alloc(total_verify_rows * stoch_blks * sizeof(uint32_t));
    l.stoch_hist_cnt_offset = alloc(total_verify_rows * 256u * sizeof(uint32_t));
    l.stoch_hist_mass_offset = alloc(total_verify_rows * 256u * sizeof(float));
    l.stoch_row_state_offset = alloc(total_verify_rows * sizeof(Dfly2StochRowState));
    l.stoch_draw_plan_offset = alloc(b * sizeof(Dfly2StochDrawPlan));
    l.meta_slab_offset = alloc(sizeof(Dfly2BatchedMetaSlab));

    l.gemm_scratch_bytes = size_t{512} << 10; // 512 KiB for BF16 GEMM split-K partials
    l.gemm_scratch_offset = alloc(l.gemm_scratch_bytes);

    if (m > static_cast<size_t>(kHy41Fp8DirectMaxM)) {
        const size_t ws_down = hy41_fp8_linear_workspace_bytes(
            static_cast<int>(hidden_size), static_cast<int>(intermediate_size));
        const size_t ws_o = hy41_fp8_linear_workspace_bytes(
            static_cast<int>(hidden_size), static_cast<int>(num_heads * v_head_dim));
        const size_t ws_lm = hy41_fp8_linear_workspace_bytes(
            static_cast<int>(vocab_size), static_cast<int>(hidden_size));
        l.fp8_workspace_bytes = std::max({ws_down, ws_o, ws_lm});
        l.fp8_workspace_offset = alloc(l.fp8_workspace_bytes);
    }

    l.total_bytes = off;
    return l;
}

struct Dfly2Budget {
    size_t weights_bytes = 0;
    size_t workspace_bytes = 0;

    [[nodiscard]] size_t total_vram_bytes() const noexcept {
        return weights_bytes + workspace_bytes;
    }
};

// Exact VRAM budget calculation for the 131 DFly2.1 tensors + workspace.
inline Dfly2Budget calculate_dfly2_budget() noexcept {
    constexpr size_t H = Hy41Config::kHiddenSize;                         // 3072
    constexpr size_t I = Hy41Config::kDflyIntermediateSize;               // 9216
    constexpr size_t V = Hy41Config::kVocabSize;                          // 120832
    constexpr size_t L = Hy41Config::kDflyNumLayers;                      // 5
    constexpr size_t nH = Hy41Config::kSparseNumHeads;                    // 32
    constexpr size_t qL = Hy41Config::kQLoraRank;                         // 1024
    constexpr size_t kvL = Hy41Config::kKvLoraRank;                       // 512
    constexpr size_t qkR = Hy41Config::kQkRopeHeadDim;                    // 64
    constexpr size_t qkN = Hy41Config::kQkNopeHeadDim;                    // 192
    constexpr size_t qkD = Hy41Config::kQkHeadDim;                        // 256
    constexpr size_t vD = Hy41Config::kVHeadDim;                          // 256
    constexpr size_t B = Hy41Config::kFp8BlockSize;                       // 128
    constexpr size_t lcI = Hy41Config::kDflyLogitCorrectionIntermediate;  // 3072
    constexpr size_t lcR = Hy41Config::kDflyLogitCorrectionRank;          // 128
    constexpr size_t G = Hy41Config::kInt4GroupSize;                      // 128
    constexpr size_t S = Hy41Config::kDflyNumDraftSlots;                  // 7

    auto fp8_bytes = [](size_t rows, size_t cols) constexpr noexcept -> size_t {
        return rows * cols * sizeof(uint8_t) + (rows / B) * (cols / B) * sizeof(uint16_t);
    };
    auto bf16_bytes = [](size_t count) constexpr noexcept -> size_t {
        return count * sizeof(uint16_t);
    };
    auto int4_bytes = [](size_t rows, size_t cols) constexpr noexcept -> size_t {
        return rows * (cols / 8u) * sizeof(int32_t) + rows * (cols / G) * sizeof(uint16_t);
    };

    const size_t per_layer =
        bf16_bytes(H) +                                 // input_layernorm
        bf16_bytes(H) +                                 // post_attention_layernorm
        bf16_bytes(qL * H) +                            // q_a_proj
        bf16_bytes(qL) +                                // q_a_layernorm
        fp8_bytes(nH * qkD, qL) +                       // q_b_proj
        bf16_bytes((kvL + qkR) * H) +                   // kv_a_proj_with_mqa
        bf16_bytes(kvL) +                               // kv_a_layernorm
        bf16_bytes(nH * (qkN + vD) * kvL) +             // kv_b_proj
        bf16_bytes(nH) +                                // learnable_sink_param
        fp8_bytes(nH * vD, H) +                         // linear_gate
        fp8_bytes(H, nH * vD) +                         // o_proj
        bf16_bytes(H) +                                 // post_proj_norm
        fp8_bytes(I, H) +                               // mlp.gate_proj
        fp8_bytes(I, H) +                               // mlp.up_proj
        fp8_bytes(H, I);                                // mlp.down_proj

    const size_t mtp_fusion =
        bf16_bytes(H * (2u * H)) +                      // eh_proj
        bf16_bytes(5u * H);                             // enorm, hnorm, gate, gate1, gate2

    const size_t head =
        bf16_bytes(H) +                                 // final_norm
        fp8_bytes(V, H);                                // lm_head

    const size_t logit_corr =
        bf16_bytes(2u * H + S) +                        // hidden_norm, embed_norm, slot_scale
        int4_bytes(lcI, 2u * H) +                       // gate_proj
        int4_bytes(lcI, 2u * H) +                       // up_proj
        int4_bytes(lcR, lcI) +                          // down_proj
        int4_bytes(V, lcR);                             // out_proj

    const size_t conf_head = bf16_bytes((H + lcR) + 1u);

    Dfly2Budget b{};
    b.weights_bytes = L * per_layer + mtp_fusion + head + logit_corr + conf_head;
    b.workspace_bytes = plan_dfly2_workspace().total_bytes;
    return b;
}

// ============================================================================
// Pure-CPU Reference Data Structures (Small-Dim & Full-Scale Parity Testing)
// ============================================================================

struct Dfly2CpuFp8Matrix {
    size_t rows = 0;
    size_t cols = 0;
    size_t block_size = Hy41Config::kFp8BlockSize;
    std::vector<uint8_t> weight;        // [rows, cols] F8_E4M3FN
    std::vector<uint16_t> weight_scale; // [ceil(rows/B), ceil(cols/B)] BF16
};

struct Dfly2CpuInt4Matrix {
    size_t rows = 0;
    size_t cols = 0;
    size_t group_size = Hy41Config::kInt4GroupSize;
    std::vector<int32_t> weight_packed; // [rows, cols / 8] LSB-first nibbles, q = nibble - 8
    std::vector<uint16_t> weight_scale; // [rows, cols / group_size] BF16
};

struct Dfly2CpuMtpFusionWeights {
    std::vector<uint16_t> enorm;   // [H] BF16
    std::vector<uint16_t> hnorm;   // [H] BF16
    std::vector<uint16_t> eh_proj; // [H, 2*H] BF16
    std::vector<uint16_t> gate;    // [H] BF16 (slot 0)
    std::vector<uint16_t> gate1;   // [H] BF16 (slot 1)
    std::vector<uint16_t> gate2;   // [H] BF16 (slot 2)
};

struct Dfly2CpuLayerWeights {
    std::vector<uint16_t> input_layernorm;          // [H] BF16
    std::vector<uint16_t> post_attention_layernorm; // [H] BF16

    std::vector<uint16_t> q_a_proj;                 // [q_lora, H] BF16
    std::vector<uint16_t> q_a_layernorm;            // [q_lora] BF16
    Dfly2CpuFp8Matrix q_b_proj;                     // [num_heads * qk_head_dim, q_lora]
    std::vector<uint16_t> kv_a_proj_with_mqa;       // [kv_lora + qk_rope, H] BF16
    std::vector<uint16_t> kv_a_layernorm;           // [kv_lora] BF16
    std::vector<uint16_t> kv_b_proj;                // [num_heads * (qk_nope + v_head), kv_lora] BF16
    std::vector<uint16_t> learnable_sink_param;     // [num_heads] BF16
    Dfly2CpuFp8Matrix linear_gate;                  // [num_heads * v_head, H]
    Dfly2CpuFp8Matrix o_proj;                       // [H, num_heads * v_head]
    std::vector<uint16_t> post_proj_norm;           // [H] BF16

    Dfly2CpuFp8Matrix mlp_gate_proj;                // [I, H]
    Dfly2CpuFp8Matrix mlp_up_proj;                  // [I, H]
    Dfly2CpuFp8Matrix mlp_down_proj;                // [H, I]
};

struct Dfly2CpuLogitCorrectionWeights {
    std::vector<uint16_t> hidden_norm; // [H] BF16
    std::vector<uint16_t> embed_norm;  // [H] BF16
    std::vector<uint16_t> slot_scale;  // [num_slots] BF16
    Dfly2CpuInt4Matrix gate_proj;      // [lc_inter, 2*H]
    Dfly2CpuInt4Matrix up_proj;        // [lc_inter, 2*H]
    Dfly2CpuInt4Matrix down_proj;      // [lc_rank, lc_inter]
    Dfly2CpuInt4Matrix out_proj;       // [vocab, lc_rank]
};

struct Dfly2CpuConfidenceHeadWeights {
    std::vector<uint16_t> proj_weight; // [H + lc_rank] BF16
    uint16_t proj_bias = 0;            // [1] BF16
};

struct Dfly2CpuConfig {
    size_t num_layers = Hy41Config::kDflyNumLayers;
    size_t hidden_size = Hy41Config::kHiddenSize;
    size_t intermediate_size = Hy41Config::kDflyIntermediateSize;
    size_t num_heads = Hy41Config::kSparseNumHeads;
    size_t q_lora_rank = Hy41Config::kQLoraRank;
    size_t kv_lora_rank = Hy41Config::kKvLoraRank;
    size_t qk_nope_head_dim = Hy41Config::kQkNopeHeadDim;
    size_t qk_rope_head_dim = Hy41Config::kQkRopeHeadDim;
    size_t v_head_dim = Hy41Config::kVHeadDim;
    size_t vocab_size = Hy41Config::kVocabSize;
    size_t num_draft_slots = Hy41Config::kDflyNumDraftSlots;
    int32_t mask_token_id = Hy41Config::kDflyMaskTokenId;
    size_t lc_intermediate_size = Hy41Config::kDflyLogitCorrectionIntermediate;
    size_t lc_rank = Hy41Config::kDflyLogitCorrectionRank;
    size_t fp8_block_size = Hy41Config::kFp8BlockSize;
    size_t int4_group_size = Hy41Config::kInt4GroupSize;
    float rms_norm_eps = Hy41Config::kRmsNormEps;
    float rope_theta = Hy41Config::kRopeThetaSparse;
    std::array<size_t, 3> mrope_section = Hy41Config::kMropeSection;

    [[nodiscard]] constexpr size_t qk_head_dim() const noexcept {
        return qk_nope_head_dim + qk_rope_head_dim;
    }

    [[nodiscard]] constexpr size_t kv_compressed_dim() const noexcept {
        return kv_lora_rank + qk_rope_head_dim;
    }
};

struct Dfly2CpuWeights {
    Dfly2CpuConfig cfg{};
    Dfly2CpuMtpFusionWeights mtp_fusion{};
    std::vector<Dfly2CpuLayerWeights> layers{};
    std::vector<uint16_t> final_norm{};
    Dfly2CpuFp8Matrix lm_head{};
    Dfly2CpuLogitCorrectionWeights logit_correction{};
    Dfly2CpuConfidenceHeadWeights confidence_head{};
};

// Shared history KV cache + sparse index selection from a paired main sparse layer.
struct Dfly2CpuSharedLayerKv {
    // Compressed KV table [history_len, kv_lora_rank + qk_rope_head_dim] in BF16.
    std::span<const uint16_t> kv_compressed{};
    // Selected history positions (< history_len), up to 2048 entries; entries < 0 are ignored.
    std::span<const int32_t> sparse_indices{};
    size_t history_len = 0;
    // When false, attends to all positions [0..history_len-1] instead of sparse_indices.
    bool use_sparse_indices = true;
};

// ============================================================================
// Pure-CPU Reference Primitive Helpers (Strict FP32 Accumulation)
// ============================================================================

// Standard T5/Hy4.1 RMSNorm: out = bf16(weight * bf16(x * rsqrt(mean(x^2) + eps))).
inline void dfly2_rmsnorm_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> weight,
    std::span<uint16_t> out,
    size_t num_rows,
    size_t dim,
    float eps = Hy41Config::kRmsNormEps) {
    if (dim == 0u || x.size() < num_rows * dim ||
        weight.size() != dim || out.size() < num_rows * dim) {
        throw std::invalid_argument("dfly2_rmsnorm_cpu: invalid shapes");
    }
    for (size_t r = 0u; r < num_rows; ++r) {
        const size_t base = r * dim;
        float sum_sq = 0.0f;
        for (size_t i = 0u; i < dim; ++i) {
            const float v = bf16_bits_to_f32(x[base + i]);
            sum_sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        for (size_t i = 0u; i < dim; ++i) {
            const float normed = round_bf16_f32(bf16_bits_to_f32(x[base + i]) * rstd);
            const float w = bf16_bits_to_f32(weight[i]);
            out[base + i] = f32_to_bf16_bits(normed * w);
        }
    }
}

// BF16 linear projection Y[M, N] = X[M, K] @ W[N, K]^T (strict FP32 accumulation -> BF16).
inline void dfly2_bf16_linear_cpu(
    std::span<const uint16_t> x,
    std::span<const uint16_t> w,
    std::span<uint16_t> y,
    size_t m,
    size_t n,
    size_t k) {
    if (x.size() < m * k || w.size() < n * k || y.size() < m * n) {
        throw std::invalid_argument("dfly2_bf16_linear_cpu: invalid shapes");
    }
    for (size_t row = 0u; row < m; ++row) {
        const uint16_t* xr = x.data() + row * k;
        for (size_t col = 0u; col < n; ++col) {
            const uint16_t* wr = w.data() + col * k;
            float acc = 0.0f;
            for (size_t j = 0u; j < k; ++j) {
                acc = std::fmaf(bf16_bits_to_f32(xr[j]), bf16_bits_to_f32(wr[j]), acc);
            }
            y[row * n + col] = f32_to_bf16_bits(acc);
        }
    }
}

// FP8 E4M3FN block-quantized (128x128) + BF16 scale linear projection (strict FP32 accum -> BF16).
inline void dfly2_fp8_linear_cpu(
    std::span<const uint16_t> x,
    const Dfly2CpuFp8Matrix& w,
    std::span<uint16_t> y,
    size_t m) {
    const size_t n = w.rows;
    const size_t k = w.cols;
    const size_t bs = w.block_size;
    if (n == 0u || k == 0u || bs == 0u ||
        x.size() < m * k || y.size() < m * n ||
        w.weight.size() < n * k) {
        throw std::invalid_argument("dfly2_fp8_linear_cpu: invalid shapes");
    }
    const size_t nb_r = (n + bs - 1u) / bs;
    const size_t nb_c = (k + bs - 1u) / bs;
    if (w.weight_scale.size() < nb_r * nb_c) {
        throw std::invalid_argument("dfly2_fp8_linear_cpu: invalid weight_scale size");
    }
    for (size_t row = 0u; row < m; ++row) {
        const uint16_t* xr = x.data() + row * k;
        for (size_t col = 0u; col < n; ++col) {
            const uint8_t* wr = w.weight.data() + col * k;
            const size_t br = col / bs;
            float acc = 0.0f;
            for (size_t bc = 0u; bc < nb_c; ++bc) {
                const float scale = bf16_bits_to_f32(w.weight_scale[br * nb_c + bc]);
                const size_t j0 = bc * bs;
                const size_t j1 = std::min(j0 + bs, k);
                float block_dot = 0.0f;
                for (size_t j = j0; j < j1; ++j) {
                    block_dot = std::fmaf(bf16_bits_to_f32(xr[j]), fp8_e4m3fn_to_f32(wr[j]), block_dot);
                }
                acc = std::fmaf(block_dot, scale, acc);
            }
            y[row * n + col] = f32_to_bf16_bits(acc);
        }
    }
}

// Compressed-tensors symmetric pack-quantized INT4 linear projection:
//   q = ((word >> (4 * (j & 7))) & 0xF) - 8, w = q * bf16_to_f32(scale[r, j / group_size])
// Outputs FP32 when out_f32 is used, or BF16 via overload below.
inline void dfly2_int4_linear_f32_cpu(
    std::span<const uint16_t> x,
    const Dfly2CpuInt4Matrix& w,
    std::span<float> y_f32,
    size_t m) {
    const size_t n = w.rows;
    const size_t k = w.cols;
    const size_t gs = w.group_size;
    if (n == 0u || k == 0u || gs == 0u ||
        (k % Hy41Config::kInt4PackFactor) != 0u ||
        (k % gs) != 0u ||
        x.size() < m * k || y_f32.size() < m * n) {
        throw std::invalid_argument("dfly2_int4_linear_f32_cpu: invalid shapes");
    }
    const size_t k_packed = k / Hy41Config::kInt4PackFactor;
    const size_t num_groups = k / gs;
    if (w.weight_packed.size() < n * k_packed || w.weight_scale.size() < n * num_groups) {
        throw std::invalid_argument("dfly2_int4_linear_f32_cpu: weight buffer too small");
    }
    for (size_t row = 0u; row < m; ++row) {
        const uint16_t* xr = x.data() + row * k;
        for (size_t col = 0u; col < n; ++col) {
            const int32_t* pr = w.weight_packed.data() + col * k_packed;
            const uint16_t* sr = w.weight_scale.data() + col * num_groups;
            float acc = 0.0f;
            for (size_t g = 0u; g < num_groups; ++g) {
                const float scale = bf16_bits_to_f32(sr[g]);
                const size_t j0 = g * gs;
                float g_dot = 0.0f;
                for (size_t j = 0u; j < gs; ++j) {
                    const size_t c = j0 + j;
                    const uint32_t word = static_cast<uint32_t>(pr[c >> 3u]);
                    const int32_t nibble = static_cast<int32_t>((word >> ((c & 7u) * 4u)) & 0xFu);
                    const float q = static_cast<float>(nibble - 8);
                    g_dot = std::fmaf(bf16_bits_to_f32(xr[c]), q, g_dot);
                }
                acc = std::fmaf(g_dot, scale, acc);
            }
            y_f32[row * n + col] = acc;
        }
    }
}

inline void dfly2_int4_linear_bf16_cpu(
    std::span<const uint16_t> x,
    const Dfly2CpuInt4Matrix& w,
    std::span<uint16_t> y_bf16,
    size_t m) {
    if (y_bf16.size() < m * w.rows) {
        throw std::invalid_argument("dfly2_int4_linear_bf16_cpu: output too small");
    }
    std::vector<float> tmp(m * w.rows);
    dfly2_int4_linear_f32_cpu(x, w, tmp, m);
    for (size_t i = 0u; i < tmp.size(); ++i) {
        y_bf16[i] = f32_to_bf16_bits(tmp[i]);
    }
}

// ============================================================================
// Pure-CPU Reference DFly2.1 Core Algorithms
// ============================================================================

// Step 1: mtp_fusion (fuse012):
//   f = [RMSNorm(X[0], enorm) || RMSNorm(h_prev, hnorm)] @ eh_proj^T
//   X[0] += gate * f, X[1] += gate1 * f, X[2] += gate2 * f (slots 3..6 untouched, eps=1e-5).
inline void dfly2_mtp_fusion_fuse012_cpu(
    std::span<uint16_t> slots_x, // [num_slots, hidden_size] BF16, updated in place
    std::span<const uint16_t> h_prev,
    const Dfly2CpuMtpFusionWeights& w,
    size_t num_slots,
    size_t hidden_size,
    float eps = Hy41Config::kRmsNormEps) {
    if (num_slots == 0u || hidden_size == 0u ||
        slots_x.size() < num_slots * hidden_size ||
        h_prev.size() < hidden_size ||
        w.enorm.size() != hidden_size ||
        w.hnorm.size() != hidden_size ||
        w.eh_proj.size() != hidden_size * (2u * hidden_size) ||
        w.gate.size() != hidden_size ||
        w.gate1.size() != hidden_size ||
        w.gate2.size() != hidden_size) {
        throw std::invalid_argument("dfly2_mtp_fusion_fuse012_cpu: invalid shapes");
    }

    std::vector<uint16_t> concat(2u * hidden_size);
    dfly2_rmsnorm_cpu(slots_x.subspan(0u, hidden_size), w.enorm,
                      std::span<uint16_t>(concat.data(), hidden_size), 1u, hidden_size, eps);
    dfly2_rmsnorm_cpu(h_prev.subspan(0u, hidden_size), w.hnorm,
                      std::span<uint16_t>(concat.data() + hidden_size, hidden_size), 1u, hidden_size, eps);

    std::vector<uint16_t> f_bf16(hidden_size);
    dfly2_bf16_linear_cpu(concat, w.eh_proj, f_bf16, 1u, hidden_size, 2u * hidden_size);

    for (size_t d = 0u; d < hidden_size; ++d) {
        const float fv = bf16_bits_to_f32(f_bf16[d]);
        const float x0 = bf16_bits_to_f32(slots_x[d]);
        slots_x[d] = f32_to_bf16_bits(x0 + bf16_bits_to_f32(w.gate[d]) * fv);
        if (num_slots > 1u) {
            const float x1 = bf16_bits_to_f32(slots_x[hidden_size + d]);
            slots_x[hidden_size + d] = f32_to_bf16_bits(x1 + bf16_bits_to_f32(w.gate1[d]) * fv);
        }
        if (num_slots > 2u) {
            const float x2 = bf16_bits_to_f32(slots_x[2u * hidden_size + d]);
            slots_x[2u * hidden_size + d] =
                f32_to_bf16_bits(x2 + bf16_bits_to_f32(w.gate2[d]) * fv);
        }
    }
}

// Interleaved 3D M-RoPE on adjacent (even, odd) pairs in FP32 -> BF16.
// Axis assignment for frequency index j in [0, rope_dim/2):
//   H axis: j % 3 == 1 && j < 3 * mrope_section[1]
//   W axis: j % 3 == 2 && j < 3 * mrope_section[2]
//   T axis: all remaining j
inline void dfly2_mrope_interleaved_cpu(
    std::span<uint16_t> x, // [num_tokens, num_heads, rope_dim] BF16, updated in place
    std::span<const int32_t> pos_t,
    std::span<const int32_t> pos_h,
    std::span<const int32_t> pos_w,
    size_t num_tokens,
    size_t num_heads,
    size_t rope_dim,
    std::array<size_t, 3> mrope_section = Hy41Config::kMropeSection,
    float theta = Hy41Config::kRopeThetaSparse) {
    if ((rope_dim % 2u) != 0u ||
        x.size() < num_tokens * num_heads * rope_dim ||
        pos_t.size() < num_tokens || pos_h.size() < num_tokens || pos_w.size() < num_tokens) {
        throw std::invalid_argument("dfly2_mrope_interleaved_cpu: invalid shapes");
    }
    const size_t half = rope_dim / 2u;
    const size_t h_limit = std::min(mrope_section[1] * 3u, half);
    const size_t w_limit = std::min(mrope_section[2] * 3u, half);

    std::vector<float> inv_freq(half);
    for (size_t j = 0u; j < half; ++j) {
        const double exponent = static_cast<double>(2u * j) / static_cast<double>(rope_dim);
        inv_freq[j] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), exponent));
    }

    for (size_t t = 0u; t < num_tokens; ++t) {
        for (size_t j = 0u; j < half; ++j) {
            int32_t p = pos_t[t];
            if ((j % 3u) == 1u && j < h_limit) {
                p = pos_h[t];
            } else if ((j % 3u) == 2u && j < w_limit) {
                p = pos_w[t];
            }
            const float angle = static_cast<float>(p) * inv_freq[j];
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            for (size_t h = 0u; h < num_heads; ++h) {
                const size_t off = (t * num_heads + h) * rope_dim + 2u * j;
                const float x0 = bf16_bits_to_f32(x[off]);
                const float x1 = bf16_bits_to_f32(x[off + 1u]);
                x[off] = f32_to_bf16_bits(x0 * c - x1 * s);
                x[off + 1u] = f32_to_bf16_bits(x1 * c + x0 * s);
            }
        }
    }
}

// Step 2: Single DFly2.1 Transformer layer forward (standard single-stream residual, no iHC):
//   KV-Share + Index-Share with paired main sparse layer + causal self-KV over draft slots
//   + Gated MLA (learnable_sink_param, o_proj, post_proj_norm) + Dense SwiGLU MLP (no swiglu_limit).
inline void dfly2_layer_forward_cpu(
    std::span<uint16_t> x, // [num_slots, hidden_size] BF16, updated in place
    const Dfly2CpuLayerWeights& lw,
    const Dfly2CpuSharedLayerKv& shared_kv,
    std::span<const int32_t> pos_t,
    std::span<const int32_t> pos_h,
    std::span<const int32_t> pos_w,
    size_t num_slots,
    const Dfly2CpuConfig& cfg) {
    const size_t H = cfg.hidden_size;
    const size_t I = cfg.intermediate_size;
    const size_t nH = cfg.num_heads;
    const size_t qL = cfg.q_lora_rank;
    const size_t kvL = cfg.kv_lora_rank;
    const size_t qkN = cfg.qk_nope_head_dim;
    const size_t qkR = cfg.qk_rope_head_dim;
    const size_t qkD = cfg.qk_head_dim();
    const size_t vD = cfg.v_head_dim;
    const size_t kvC = cfg.kv_compressed_dim();
    const float eps = cfg.rms_norm_eps;

    if (num_slots == 0u || x.size() < num_slots * H) {
        throw std::invalid_argument("dfly2_layer_forward_cpu: invalid x shape");
    }

    // 1. Pre-attention RMSNorm
    std::vector<uint16_t> h_norm(num_slots * H);
    dfly2_rmsnorm_cpu(x, lw.input_layernorm, h_norm, num_slots, H, eps);

    // 2. Gated MLA projections
    std::vector<uint16_t> gate(num_slots * nH * vD);
    dfly2_fp8_linear_cpu(h_norm, lw.linear_gate, gate, num_slots);

    std::vector<uint16_t> q_a(num_slots * qL);
    dfly2_bf16_linear_cpu(h_norm, lw.q_a_proj, q_a, num_slots, qL, H);
    dfly2_rmsnorm_cpu(q_a, lw.q_a_layernorm, q_a, num_slots, qL, eps);

    std::vector<uint16_t> q_full(num_slots * nH * qkD);
    dfly2_fp8_linear_cpu(q_a, lw.q_b_proj, q_full, num_slots);

    // Apply 3D M-RoPE to q_rope slice [num_slots, nH, qkR]
    std::vector<uint16_t> q_rope(num_slots * nH * qkR);
    for (size_t s = 0u; s < num_slots; ++s) {
        for (size_t h = 0u; h < nH; ++h) {
            const size_t src = (s * nH + h) * qkD + qkN;
            const size_t dst = (s * nH + h) * qkR;
            std::copy_n(q_full.data() + src, qkR, q_rope.data() + dst);
        }
    }
    dfly2_mrope_interleaved_cpu(q_rope, pos_t, pos_h, pos_w, num_slots, nH, qkR,
                                cfg.mrope_section, cfg.rope_theta);
    for (size_t s = 0u; s < num_slots; ++s) {
        for (size_t h = 0u; h < nH; ++h) {
            const size_t dst = (s * nH + h) * qkD + qkN;
            const size_t src = (s * nH + h) * qkR;
            std::copy_n(q_rope.data() + src, qkR, q_full.data() + dst);
        }
    }

    // Project temporary compressed KV for the draft slots: [num_slots, kvL + qkR]
    std::vector<uint16_t> kv_a(num_slots * kvC);
    dfly2_bf16_linear_cpu(h_norm, lw.kv_a_proj_with_mqa, kv_a, num_slots, kvC, H);
    std::vector<uint16_t> self_kv_nope(num_slots * kvL);
    std::vector<uint16_t> self_k_rope(num_slots * qkR);
    for (size_t s = 0u; s < num_slots; ++s) {
        std::copy_n(kv_a.data() + s * kvC, kvL, self_kv_nope.data() + s * kvL);
        std::copy_n(kv_a.data() + s * kvC + kvL, qkR, self_k_rope.data() + s * qkR);
    }
    dfly2_rmsnorm_cpu(self_kv_nope, lw.kv_a_layernorm, self_kv_nope, num_slots, kvL, eps);
    dfly2_mrope_interleaved_cpu(self_k_rope, pos_t, pos_h, pos_w, num_slots, 1u, qkR,
                                cfg.mrope_section, cfg.rope_theta);

    // Gather shared history compressed KV (KV-Share + Index-Share) + self compressed KV
    std::vector<int32_t> valid_hist_positions;
    if (shared_kv.history_len > 0u) {
        if (shared_kv.kv_compressed.size() < shared_kv.history_len * kvC) {
            throw std::invalid_argument("dfly2_layer_forward_cpu: shared_kv buffer too small");
        }
        if (shared_kv.use_sparse_indices) {
            valid_hist_positions.reserve(shared_kv.sparse_indices.size());
            for (int32_t idx : shared_kv.sparse_indices) {
                if (idx >= 0 && static_cast<size_t>(idx) < shared_kv.history_len) {
                    valid_hist_positions.push_back(idx);
                }
            }
        } else {
            valid_hist_positions.reserve(shared_kv.history_len);
            for (size_t idx = 0u; idx < shared_kv.history_len; ++idx) {
                valid_hist_positions.push_back(static_cast<int32_t>(idx));
            }
        }
    }

    const size_t n_hist = valid_hist_positions.size();
    const size_t total_kv = n_hist + num_slots;
    std::vector<uint16_t> all_kv_nope(total_kv * kvL);
    std::vector<uint16_t> all_k_rope(total_kv * qkR);
    for (size_t i = 0u; i < n_hist; ++i) {
        const size_t pos = static_cast<size_t>(valid_hist_positions[i]);
        const uint16_t* src = shared_kv.kv_compressed.data() + pos * kvC;
        std::copy_n(src, kvL, all_kv_nope.data() + i * kvL);
        std::copy_n(src + kvL, qkR, all_k_rope.data() + i * qkR);
    }
    for (size_t s = 0u; s < num_slots; ++s) {
        std::copy_n(self_kv_nope.data() + s * kvL, kvL, all_kv_nope.data() + (n_hist + s) * kvL);
        std::copy_n(self_k_rope.data() + s * qkR, qkR, all_k_rope.data() + (n_hist + s) * qkR);
    }

    // Expand compressed KV via kv_b_proj: [total_kv, nH * (qkN + vD)]
    const size_t kv_head_stride = qkN + vD;
    std::vector<uint16_t> expanded_kv(total_kv * nH * kv_head_stride);
    dfly2_bf16_linear_cpu(all_kv_nope, lw.kv_b_proj, expanded_kv, total_kv, nH * kv_head_stride, kvL);

    // Causal Gated MLA with learnable attention sink (BF16 -> FP32)
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(qkD));
    std::vector<uint16_t> attn_out(num_slots * nH * vD);
    std::vector<float> scores(total_kv);

    for (size_t s = 0u; s < num_slots; ++s) {
        // Slot s attends to all shared history entries [0..n_hist-1] plus causal self slots [0..s].
        const size_t kv_end = n_hist + s + 1u;
        for (size_t h = 0u; h < nH; ++h) {
            const uint16_t* q_ptr = q_full.data() + (s * nH + h) * qkD;
            const float sink_logit = bf16_bits_to_f32(lw.learnable_sink_param[h]);
            float max_val = sink_logit;

            for (size_t j = 0u; j < kv_end; ++j) {
                const uint16_t* k_nope_ptr = expanded_kv.data() + (j * nH + h) * kv_head_stride;
                const uint16_t* k_rope_ptr = all_k_rope.data() + j * qkR;
                float dot = 0.0f;
                for (size_t d = 0u; d < qkN; ++d) {
                    dot = std::fmaf(bf16_bits_to_f32(q_ptr[d]), bf16_bits_to_f32(k_nope_ptr[d]), dot);
                }
                for (size_t d = 0u; d < qkR; ++d) {
                    dot = std::fmaf(bf16_bits_to_f32(q_ptr[qkN + d]), bf16_bits_to_f32(k_rope_ptr[d]), dot);
                }
                const float sc = dot * attn_scale;
                scores[j] = sc;
                max_val = std::fmax(max_val, sc);
            }

            // Include sink exp(sink_logit - max_val) in softmax denominator, then drop sink weight.
            float denom = std::exp(sink_logit - max_val);
            for (size_t j = 0u; j < kv_end; ++j) {
                scores[j] = std::exp(scores[j] - max_val);
                denom += scores[j];
            }
            const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

            const uint16_t* g_ptr = gate.data() + (s * nH + h) * vD;
            uint16_t* o_ptr = attn_out.data() + (s * nH + h) * vD;
            for (size_t d = 0u; d < vD; ++d) {
                float acc = 0.0f;
                for (size_t j = 0u; j < kv_end; ++j) {
                    const uint16_t* v_ptr =
                        expanded_kv.data() + (j * nH + h) * kv_head_stride + qkN;
                    acc = std::fmaf(scores[j] * inv_denom, bf16_bits_to_f32(v_ptr[d]), acc);
                }
                const float gated = acc * sigmoid_f32(bf16_bits_to_f32(g_ptr[d]));
                o_ptr[d] = f32_to_bf16_bits(gated);
            }
        }
    }

    // o_proj -> post_proj_norm -> residual add
    std::vector<uint16_t> proj_out(num_slots * H);
    dfly2_fp8_linear_cpu(attn_out, lw.o_proj, proj_out, num_slots);
    dfly2_rmsnorm_cpu(proj_out, lw.post_proj_norm, proj_out, num_slots, H, eps);
    for (size_t i = 0u; i < num_slots * H; ++i) {
        x[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) + bf16_bits_to_f32(proj_out[i]));
    }

    // 3. Dense SwiGLU MLP (no swiglu_limit) -> residual add
    dfly2_rmsnorm_cpu(x, lw.post_attention_layernorm, h_norm, num_slots, H, eps);
    std::vector<uint16_t> mlp_g(num_slots * I);
    std::vector<uint16_t> mlp_u(num_slots * I);
    dfly2_fp8_linear_cpu(h_norm, lw.mlp_gate_proj, mlp_g, num_slots);
    dfly2_fp8_linear_cpu(h_norm, lw.mlp_up_proj, mlp_u, num_slots);

    std::vector<uint16_t> mlp_act(num_slots * I);
    for (size_t i = 0u; i < num_slots * I; ++i) {
        const float gv = bf16_bits_to_f32(mlp_g[i]);
        const float uv = bf16_bits_to_f32(mlp_u[i]);
        mlp_act[i] = f32_to_bf16_bits((gv * sigmoid_f32(gv)) * uv);
    }

    dfly2_fp8_linear_cpu(mlp_act, lw.mlp_down_proj, proj_out, num_slots);
    for (size_t i = 0u; i < num_slots * H; ++i) {
        x[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) + bf16_bits_to_f32(proj_out[i]));
    }
}

// Step 4b: Confidence Head: sigmoid(proj([H_k || r_k]) + b).
inline float dfly2_confidence_head_cpu(
    std::span<const uint16_t> h_k,
    std::span<const uint16_t> r_k,
    const Dfly2CpuConfidenceHeadWeights& w) {
    const size_t total = h_k.size() + r_k.size();
    if (w.proj_weight.size() != total) {
        throw std::invalid_argument("dfly2_confidence_head_cpu: weight size mismatch");
    }
    float acc = bf16_bits_to_f32(w.proj_bias);
    for (size_t i = 0u; i < h_k.size(); ++i) {
        acc = std::fmaf(bf16_bits_to_f32(h_k[i]), bf16_bits_to_f32(w.proj_weight[i]), acc);
    }
    for (size_t i = 0u; i < r_k.size(); ++i) {
        acc = std::fmaf(bf16_bits_to_f32(r_k[i]),
                        bf16_bits_to_f32(w.proj_weight[h_k.size() + i]), acc);
    }
    return sigmoid_f32(acc);
}

// Step 4a: Single-slot INT4 rank-128 Logit Correction + Confidence Head:
//   in_k = [RMSNorm(H_k, hidden_norm) || RMSNorm(embed(prev_k), embed_norm)] (2*H)
//   mid_k = SwiGLU(gate_proj(in_k), up_proj(in_k)) (lc_inter)
//   r_k = down_proj(mid_k) * slot_scale[slot_idx] (lc_rank)
//   L_k = L_base[slot_idx] + r_k @ out_proj^T (vocab)
//   conf_k = sigmoid(proj([H_k || r_k]) + b)
inline void dfly2_logit_correction_step_cpu(
    std::span<const uint16_t> h_k,
    std::span<const uint16_t> embed_prev_k,
    std::span<const uint16_t> l_base_k,
    const Dfly2CpuLogitCorrectionWeights& lc_w,
    const Dfly2CpuConfidenceHeadWeights* conf_w,
    size_t slot_idx,
    std::span<uint16_t> out_r_k,
    std::span<float> out_logits_k,
    float* out_confidence = nullptr,
    float eps = Hy41Config::kRmsNormEps) {
    const size_t H = h_k.size();
    const size_t lc_inter = lc_w.gate_proj.rows;
    const size_t lc_rank = lc_w.down_proj.rows;
    const size_t vocab = lc_w.out_proj.rows;
    if (embed_prev_k.size() != H || l_base_k.size() < vocab ||
        slot_idx >= lc_w.slot_scale.size() ||
        out_r_k.size() < lc_rank || out_logits_k.size() < vocab) {
        throw std::invalid_argument("dfly2_logit_correction_step_cpu: invalid shapes");
    }

    std::vector<uint16_t> in_k(2u * H);
    dfly2_rmsnorm_cpu(h_k, lc_w.hidden_norm,
                      std::span<uint16_t>(in_k.data(), H), 1u, H, eps);
    dfly2_rmsnorm_cpu(embed_prev_k, lc_w.embed_norm,
                      std::span<uint16_t>(in_k.data() + H, H), 1u, H, eps);

    std::vector<float> g_f32(lc_inter);
    std::vector<float> u_f32(lc_inter);
    dfly2_int4_linear_f32_cpu(in_k, lc_w.gate_proj, g_f32, 1u);
    dfly2_int4_linear_f32_cpu(in_k, lc_w.up_proj, u_f32, 1u);

    std::vector<uint16_t> mid_bf16(lc_inter);
    for (size_t i = 0u; i < lc_inter; ++i) {
        mid_bf16[i] = f32_to_bf16_bits((g_f32[i] * sigmoid_f32(g_f32[i])) * u_f32[i]);
    }

    std::vector<float> r_f32(lc_rank);
    dfly2_int4_linear_f32_cpu(mid_bf16, lc_w.down_proj, r_f32, 1u);
    const float sc = bf16_bits_to_f32(lc_w.slot_scale[slot_idx]);
    for (size_t i = 0u; i < lc_rank; ++i) {
        out_r_k[i] = f32_to_bf16_bits(r_f32[i] * sc);
    }

    if (out_confidence != nullptr) {
        *out_confidence = (conf_w != nullptr)
                              ? dfly2_confidence_head_cpu(h_k, out_r_k.subspan(0u, lc_rank), *conf_w)
                              : 1.0f;
    }

    std::vector<float> delta_logits(vocab);
    dfly2_int4_linear_f32_cpu(out_r_k.subspan(0u, lc_rank), lc_w.out_proj, delta_logits, 1u);
    for (size_t v = 0u; v < vocab; ++v) {
        out_logits_k[v] = bf16_bits_to_f32(l_base_k[v]) + delta_logits[v];
    }
}

// Complete Pure-CPU End-to-End DFly2.1 Speculative Draft Pass.
// Optionally populates out_draft_probs ([count * vocab_size] FP64) for full-distribution verification.
inline Dfly2DraftOutput dfly2_draft_cpu(
    const Dfly2CpuWeights& weights,
    std::span<const uint16_t> embed_tokens, // [vocab_size, hidden_size] BF16 (main model)
    std::span<const Dfly2CpuSharedLayerKv> shared_kv_layers, // [num_layers]
    int32_t anchor_token_id,
    std::span<const uint16_t> h_prev,       // [hidden_size] BF16 (main model anchor hidden state)
    std::span<const int32_t> pos_t,         // [num_slots]
    std::span<const int32_t> pos_h,         // [num_slots]
    std::span<const int32_t> pos_w,         // [num_slots]
    const Dfly2RuntimeConfig& runtime_cfg = {},
    const SamplingConfig& raw_sampling_cfg = SamplingConfig{0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f},
    std::span<const double> uniforms = {},
    std::vector<double>* out_draft_probs = nullptr) {
    const Dfly2CpuConfig& cfg = weights.cfg;
    const size_t H = cfg.hidden_size;
    const size_t V = cfg.vocab_size;
    const size_t num_slots =
        std::clamp<size_t>(runtime_cfg.num_draft_slots, 1u,
                           std::min(cfg.num_draft_slots, kDfly2MaxDraftSlots));
    const size_t min_drafts = std::min(runtime_cfg.min_draft_tokens, num_slots);

    if (weights.layers.size() != cfg.num_layers ||
        shared_kv_layers.size() != cfg.num_layers ||
        embed_tokens.size() < V * H ||
        h_prev.size() < H ||
        anchor_token_id < 0 || static_cast<size_t>(anchor_token_id) >= V ||
        cfg.mask_token_id < 0 || static_cast<size_t>(cfg.mask_token_id) >= V) {
        throw std::invalid_argument("dfly2_draft_cpu: invalid inputs");
    }

    const SamplingConfig scfg = normalize_sampling_config(raw_sampling_cfg);
    const bool greedy = (scfg.temperature == 0.0f);
    if (!greedy && uniforms.size() < num_slots) {
        throw std::invalid_argument("dfly2_draft_cpu: uniforms required for stochastic drafting");
    }

    // Step 1: Embed [x_a, MASK x (num_slots-1)] + mtp_fusion (fuse012)
    std::vector<uint16_t> x(num_slots * H);
    std::copy_n(embed_tokens.data() + static_cast<size_t>(anchor_token_id) * H, H, x.data());
    const uint16_t* mask_emb = embed_tokens.data() + static_cast<size_t>(cfg.mask_token_id) * H;
    for (size_t s = 1u; s < num_slots; ++s) {
        std::copy_n(mask_emb, H, x.data() + s * H);
    }
    dfly2_mtp_fusion_fuse012_cpu(x, h_prev, weights.mtp_fusion, num_slots, H, cfg.rms_norm_eps);

    // Step 2: 5 standard single-stream residual Transformer layers (KV-Share + Index-Share)
    for (size_t l = 0u; l < cfg.num_layers; ++l) {
        dfly2_layer_forward_cpu(x, weights.layers[l], shared_kv_layers[l],
                                pos_t, pos_h, pos_w, num_slots, cfg);
    }

    // Step 3: final_norm -> private FP8 lm_head -> L_base [num_slots, vocab_size]
    std::vector<uint16_t> h_final(num_slots * H);
    dfly2_rmsnorm_cpu(x, weights.final_norm, h_final, num_slots, H, cfg.rms_norm_eps);

    std::vector<uint16_t> l_base(num_slots * V);
    dfly2_fp8_linear_cpu(h_final, weights.lm_head, l_base, num_slots);

    // Step 4: Autoregressive slot-by-slot Logit Correction + Confidence Head + argmax/sampling
    Dfly2DraftOutput out{};
    if (out_draft_probs != nullptr) {
        out_draft_probs->clear();
    }

    std::vector<uint16_t> r_k(cfg.lc_rank, 0u);
    std::vector<float> logits_k(V);
    int32_t prev_tok = anchor_token_id;

    for (size_t k = 0u; k < num_slots; ++k) {
        const std::span<const uint16_t> hk(h_final.data() + k * H, H);
        const std::span<const uint16_t> lbk(l_base.data() + k * V, V);
        float conf = 1.0f;

        if (runtime_cfg.enable_logit_correction) {
            const std::span<const uint16_t> eprev(
                embed_tokens.data() + static_cast<size_t>(prev_tok) * H, H);
            const Dfly2CpuConfidenceHeadWeights* conf_ptr =
                runtime_cfg.enable_confidence_head ? &weights.confidence_head : nullptr;
            dfly2_logit_correction_step_cpu(
                hk, eprev, lbk, weights.logit_correction, conf_ptr, k, r_k, logits_k, &conf,
                cfg.rms_norm_eps);
        } else {
            for (size_t v = 0u; v < V; ++v) {
                logits_k[v] = bf16_bits_to_f32(lbk[v]);
            }
            if (runtime_cfg.enable_confidence_head) {
                std::fill(r_k.begin(), r_k.end(), static_cast<uint16_t>(0u));
                conf = dfly2_confidence_head_cpu(hk, r_k, weights.confidence_head);
            }
        }

        out.confidences[k] = conf;

        // Adaptive early truncation based on confidence_head
        if (runtime_cfg.enable_confidence_head &&
            runtime_cfg.confidence_threshold > 0.0f &&
            conf < runtime_cfg.confidence_threshold &&
            k >= min_drafts) {
            break;
        }

        int32_t chosen = 0;
        float chosen_prob = 1.0f;
        if (greedy) {
            chosen = greedy_argmax_f32_cpu(logits_k);
            if (out_draft_probs != nullptr) {
                const size_t base = out_draft_probs->size();
                out_draft_probs->resize(base + V, 0.0);
                (*out_draft_probs)[base + static_cast<size_t>(chosen)] = 1.0;
            }
        } else {
            const std::vector<double> probs = probabilities_cpu(logits_k, scfg);
            chosen = draw_from_probs_cpu(probs, uniforms[k]);
            chosen_prob = static_cast<float>(probs[static_cast<size_t>(chosen)]);
            if (out_draft_probs != nullptr) {
                out_draft_probs->insert(out_draft_probs->end(), probs.begin(), probs.end());
            }
        }

        out.tokens[k] = chosen;
        out.draft_token_probs[k] = chosen_prob;
        out.count = k + 1u;
        prev_tok = chosen;
    }

    return out;
}

// ============================================================================
// Step 5: Pure-CPU Lossless Speculative Block Verification Helpers
// (Cooperate with main model BF16 lm_head for exact target distribution parity)
// ============================================================================

// Greedy lossless verification:
//   target_logits_bf16: [(K + 1) * vocab_size] from main model BF16 lm_head
//   draft_tokens:       [K] proposed tokens d_0..d_{K-1} (0 <= K <= 7)
// Guarantees 100% token-for-token identity with greedy autoregressive decoding.
inline Dfly2VerifyResult dfly2_verify_greedy_cpu(
    std::span<const uint16_t> target_logits_bf16,
    std::span<const int32_t> draft_tokens,
    size_t vocab_size) {
    const size_t k = draft_tokens.size();
    if (k > kDfly2MaxDraftSlots || vocab_size == 0u ||
        target_logits_bf16.size() < (k + 1u) * vocab_size) {
        throw std::invalid_argument("dfly2_verify_greedy_cpu: invalid shapes");
    }

    Dfly2VerifyResult res{};
    for (size_t i = 0u; i < k; ++i) {
        const int32_t target_tok = greedy_argmax_bf16_cpu(
            target_logits_bf16.subspan(i * vocab_size, vocab_size));
        if (target_tok == draft_tokens[i]) {
            res.emitted_tokens[i] = draft_tokens[i];
            res.accepted_drafts = i + 1u;
        } else {
            res.emitted_tokens[i] = target_tok;
            res.emitted_count = i + 1u;
            res.next_token = target_tok;
            return res;
        }
    }

    // All K drafts accepted: emit bonus token from position K.
    const int32_t bonus_tok = greedy_argmax_bf16_cpu(
        target_logits_bf16.subspan(k * vocab_size, vocab_size));
    res.emitted_tokens[k] = bonus_tok;
    res.emitted_count = k + 1u;
    res.next_token = bonus_tok;
    return res;
}

// Lossless stochastic block verification (delta-drafter q(d_i) = 1):
//   Accept d_i with prob p_i(d_i); on rejection sample from p_i with p_i(d_i) zeroed out;
//   if all K accepted, sample bonus token from p_K.
// Strictly preserves the exact target sampling distribution p_i at every position.
inline Dfly2VerifyResult dfly2_verify_stochastic_delta_cpu(
    std::span<const uint16_t> target_logits_bf16,
    std::span<const int32_t> draft_tokens,
    const SamplingConfig& raw_cfg,
    std::span<const double> u_accept, // [K] uniform in [0, 1)
    std::span<const double> u_sample, // [K + 1] uniform in [0, 1)
    size_t vocab_size,
    std::span<const int32_t> prompt_ids = {},
    std::span<const int32_t> output_ids = {}) {
    const size_t k = draft_tokens.size();
    if (k > kDfly2MaxDraftSlots || vocab_size == 0u ||
        target_logits_bf16.size() < (k + 1u) * vocab_size ||
        u_accept.size() < k || u_sample.size() < k + 1u) {
        throw std::invalid_argument("dfly2_verify_stochastic_delta_cpu: invalid shapes");
    }

    const SamplingConfig cfg = normalize_sampling_config(raw_cfg);
    if (cfg.temperature == 0.0f &&
        cfg.repetition_penalty == 1.0f &&
        cfg.frequency_penalty == 0.0f &&
        cfg.presence_penalty == 0.0f) {
        return dfly2_verify_greedy_cpu(target_logits_bf16, draft_tokens, vocab_size);
    }

    std::vector<int32_t> rolling_out(output_ids.begin(), output_ids.end());
    Dfly2VerifyResult res{};

    for (size_t i = 0u; i < k; ++i) {
        const int32_t d_i = draft_tokens[i];
        if (d_i < 0 || static_cast<size_t>(d_i) >= vocab_size) {
            throw std::out_of_range("dfly2_verify_stochastic_delta_cpu: draft token out of range");
        }
        std::vector<double> p_i = probabilities_bf16_cpu(
            target_logits_bf16.subspan(i * vocab_size, vocab_size),
            cfg, prompt_ids, rolling_out);
        const double p_draft = p_i[static_cast<size_t>(d_i)];
        if (u_accept[i] < p_draft) {
            res.emitted_tokens[i] = d_i;
            res.accepted_drafts = i + 1u;
            rolling_out.push_back(d_i);
        } else {
            // Residual distribution for delta drafter: zero out d_i and renormalize.
            p_i[static_cast<size_t>(d_i)] = 0.0;
            double rem = 0.0;
            for (double v : p_i) rem += v;
            int32_t replacement = d_i;
            if (rem > 0.0) {
                replacement = draw_from_probs_cpu(p_i, u_sample[i]);
            }
            res.emitted_tokens[i] = replacement;
            res.emitted_count = i + 1u;
            res.next_token = replacement;
            return res;
        }
    }

    // All K drafts accepted: sample bonus token from p_K.
    const std::vector<double> p_bonus = probabilities_bf16_cpu(
        target_logits_bf16.subspan(k * vocab_size, vocab_size),
        cfg, prompt_ids, rolling_out);
    const int32_t bonus_tok = draw_from_probs_cpu(p_bonus, u_sample[k]);
    res.emitted_tokens[k] = bonus_tok;
    res.emitted_count = k + 1u;
    res.next_token = bonus_tok;
    return res;
}

// Lossless stochastic block verification with full draft distributions q_0..q_{K-1}:
//   Accept d_i with prob min(1, p_i(d_i) / q_i(d_i));
//   On rejection sample from residual norm(max(0, p_i - q_i));
//   If all K accepted, sample bonus token from p_K.
// Strictly preserves the exact target sampling distribution p_i at every position.
inline Dfly2VerifyResult dfly2_verify_stochastic_full_cpu(
    std::span<const uint16_t> target_logits_bf16, // [(K + 1) * vocab_size]
    std::span<const double> draft_probs,          // [K * vocab_size]
    std::span<const int32_t> draft_tokens,        // [K]
    const SamplingConfig& raw_cfg,
    std::span<const double> u_accept,             // [K] uniform in [0, 1)
    std::span<const double> u_sample,             // [K + 1] uniform in [0, 1)
    size_t vocab_size,
    std::span<const int32_t> prompt_ids = {},
    std::span<const int32_t> output_ids = {}) {
    const size_t k = draft_tokens.size();
    if (k > kDfly2MaxDraftSlots || vocab_size == 0u ||
        target_logits_bf16.size() < (k + 1u) * vocab_size ||
        draft_probs.size() < k * vocab_size ||
        u_accept.size() < k || u_sample.size() < k + 1u) {
        throw std::invalid_argument("dfly2_verify_stochastic_full_cpu: invalid shapes");
    }

    const SamplingConfig cfg = normalize_sampling_config(raw_cfg);
    if (cfg.temperature == 0.0f &&
        cfg.repetition_penalty == 1.0f &&
        cfg.frequency_penalty == 0.0f &&
        cfg.presence_penalty == 0.0f) {
        return dfly2_verify_greedy_cpu(target_logits_bf16, draft_tokens, vocab_size);
    }

    std::vector<int32_t> rolling_out(output_ids.begin(), output_ids.end());
    std::vector<double> residual(vocab_size);
    Dfly2VerifyResult res{};

    for (size_t i = 0u; i < k; ++i) {
        const int32_t d_i = draft_tokens[i];
        if (d_i < 0 || static_cast<size_t>(d_i) >= vocab_size) {
            throw std::out_of_range("dfly2_verify_stochastic_full_cpu: draft token out of range");
        }
        const std::vector<double> p_i = probabilities_bf16_cpu(
            target_logits_bf16.subspan(i * vocab_size, vocab_size),
            cfg, prompt_ids, rolling_out);
        const std::span<const double> q_i = draft_probs.subspan(i * vocab_size, vocab_size);
        const double p_d = p_i[static_cast<size_t>(d_i)];
        const double q_d = q_i[static_cast<size_t>(d_i)];
        const double accept_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;

        if (u_accept[i] < accept_prob) {
            res.emitted_tokens[i] = d_i;
            res.accepted_drafts = i + 1u;
            rolling_out.push_back(d_i);
        } else {
            double z = 0.0;
            for (size_t v = 0u; v < vocab_size; ++v) {
                const double diff = p_i[v] - q_i[v];
                residual[v] = (diff > 0.0) ? diff : 0.0;
                z += residual[v];
            }
            const int32_t replacement = (z > 0.0)
                                            ? draw_from_probs_cpu(residual, u_sample[i])
                                            : draw_from_probs_cpu(p_i, u_sample[i]);
            res.emitted_tokens[i] = replacement;
            res.emitted_count = i + 1u;
            res.next_token = replacement;
            return res;
        }
    }

    const std::vector<double> p_bonus = probabilities_bf16_cpu(
        target_logits_bf16.subspan(k * vocab_size, vocab_size),
        cfg, prompt_ids, rolling_out);
    const int32_t bonus_tok = draw_from_probs_cpu(p_bonus, u_sample[k]);
    res.emitted_tokens[k] = bonus_tok;
    res.emitted_count = k + 1u;
    res.next_token = bonus_tok;
    return res;
}

// ============================================================================
// CUDA Standalone Kernel Launchers (All STACK:0 LOCAL:0 LDL/STL:0 STG.E.EF:0 TF32:0)
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Populate [num_slots, hidden_size] BF16 embeddings for [anchor_token_id, mask_token_id x (num_slots-1)].
void launch_dfly2_embed_slots(
    const __nv_bfloat16* embed_tokens, // [vocab_size, hidden_size]
    __nv_bfloat16* out_slots,          // [num_slots, hidden_size]
    int32_t anchor_token_id,
    int32_t mask_token_id,
    int num_slots,
    int hidden_size,
    int vocab_size,
    cudaStream_t stream);

// Step 1: mtp_fusion (fuse012) in 2 kernels (norm+concat, fused eh_proj+gated residual add).
//   f = [RMSNorm(X[0], enorm) || RMSNorm(h_prev, hnorm)] @ eh_proj^T
//   X[0] += gate*f, X[1] += gate1*f, X[2] += gate2*f (slots 3..6 untouched).
void launch_dfly2_mtp_fusion_fuse012(
    __nv_bfloat16* slots_x,            // [num_slots, hidden_size] updated in place
    const __nv_bfloat16* h_prev,       // [hidden_size]
    const __nv_bfloat16* enorm,        // [hidden_size]
    const __nv_bfloat16* hnorm,        // [hidden_size]
    const __nv_bfloat16* eh_proj,      // [hidden_size, 2 * hidden_size]
    const __nv_bfloat16* gate,         // [hidden_size]
    const __nv_bfloat16* gate1,        // [hidden_size]
    const __nv_bfloat16* gate2,        // [hidden_size]
    __nv_bfloat16* concat_scratch,     // [2 * hidden_size]
    int num_slots,
    int hidden_size,
    float eps,
    cudaStream_t stream);

// Standard BF16 residual addition: y[i] = bf16(f32(y[i]) + f32(delta[i])).
void launch_dfly2_residual_add(
    __nv_bfloat16* y,
    const __nv_bfloat16* delta,
    int count,
    cudaStream_t stream);

// Plain SwiGLU activation without clamping: out[i] = bf16(silu(gate[i]) * up[i]).
void launch_dfly2_swiglu_plain(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int count,
    cudaStream_t stream);

// Convert BF16 [count] vector to FP32 [count] (e.g. learnable_sink_param [32]).
void launch_dfly2_bf16_to_f32(
    const __nv_bfloat16* in,
    float* out,
    int count,
    cudaStream_t stream);

// Step 4: Single-slot INT4 rank-128 Logit Correction + Confidence Head (greedy fast path).
// Zero DRAM write for [vocab_size] logits; supports zero-host-sync device early_stop_flag.
void launch_dfly2_logit_correction_greedy_slot(
    const __nv_bfloat16* h_final,              // [num_slots, hidden_size]
    const __nv_bfloat16* embed_tokens,         // [vocab_size, hidden_size]
    const __nv_bfloat16* l_base_k,             // [vocab_size]
    const __nv_bfloat16* hidden_norm,          // [hidden_size]
    const __nv_bfloat16* embed_norm,           // [hidden_size]
    const __nv_bfloat16* slot_scale,           // [num_slots]
    const int32_t* gate_packed,                // [lc_inter, (2*hidden_size)/8]
    const __nv_bfloat16* gate_scale,           // [lc_inter, (2*hidden_size)/group_size]
    const int32_t* up_packed,                  // [lc_inter, (2*hidden_size)/8]
    const __nv_bfloat16* up_scale,             // [lc_inter, (2*hidden_size)/group_size]
    const int32_t* down_packed,                // [lc_rank, lc_inter/8]
    const __nv_bfloat16* down_scale,           // [lc_rank, lc_inter/group_size]
    const int32_t* out_packed,                 // [vocab_size, lc_rank/8]
    const __nv_bfloat16* out_scale,            // [vocab_size, lc_rank/group_size]
    const __nv_bfloat16* conf_weight,          // [hidden_size + lc_rank] (nullable if disabled)
    const __nv_bfloat16* conf_bias,            // [1] (nullable if disabled)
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
    __nv_bfloat16* lc_in_scratch,              // [2 * hidden_size]
    __nv_bfloat16* lc_mid_scratch,             // [lc_inter]
    __nv_bfloat16* lc_r_scratch,               // [lc_rank]
    float* argmax_partial_vals,                // [kDfly2ArgmaxBlocks]
    int32_t* argmax_partial_ids,               // [kDfly2ArgmaxBlocks]
    int32_t* dev_draft_tokens,                 // [num_slots]
    float* dev_confidences,                    // [num_slots]
    int32_t* dev_draft_count,                  // [1]
    int32_t* dev_early_stop,                   // [1] (nullable)
    cudaStream_t stream);

// Step 4: Single-slot INT4 rank-128 Logit Correction + Confidence Head writing full BF16 logits.
// Used for stochastic sampling (paired with launch_sample_bf16) or logit inspection tests.
void launch_dfly2_logit_correction_logits_slot(
    const __nv_bfloat16* h_final,              // [num_slots, hidden_size]
    const __nv_bfloat16* embed_tokens,         // [vocab_size, hidden_size]
    const __nv_bfloat16* l_base_k,             // [vocab_size]
    const __nv_bfloat16* hidden_norm,          // [hidden_size]
    const __nv_bfloat16* embed_norm,           // [hidden_size]
    const __nv_bfloat16* slot_scale,           // [num_slots]
    const int32_t* gate_packed,                // [lc_inter, (2*hidden_size)/8]
    const __nv_bfloat16* gate_scale,           // [lc_inter, (2*hidden_size)/group_size]
    const int32_t* up_packed,                  // [lc_inter, (2*hidden_size)/8]
    const __nv_bfloat16* up_scale,             // [lc_inter, (2*hidden_size)/group_size]
    const int32_t* down_packed,                // [lc_rank, lc_inter/8]
    const __nv_bfloat16* down_scale,           // [lc_rank, lc_inter/group_size]
    const int32_t* out_packed,                 // [vocab_size, lc_rank/8]
    const __nv_bfloat16* out_scale,            // [vocab_size, lc_rank/group_size]
    const __nv_bfloat16* conf_weight,          // [hidden_size + lc_rank] (nullable)
    const __nv_bfloat16* conf_bias,            // [1] (nullable)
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
    __nv_bfloat16* lc_in_scratch,              // [2 * hidden_size]
    __nv_bfloat16* lc_mid_scratch,             // [lc_inter]
    __nv_bfloat16* lc_r_scratch,               // [lc_rank]
    __nv_bfloat16* out_logits_bf16,            // [vocab_size]
    const int32_t* dev_draft_tokens,           // [num_slots] (reads prev slot k-1)
    float* dev_confidences,                    // [num_slots]
    int32_t* dev_early_stop,                   // [1] (nullable)
    cudaStream_t stream);

// Standalone Confidence Head launcher: out_conf[slot_idx] = sigmoid(proj([H_k || r_k]) + b).
void launch_dfly2_confidence_head(
    const __nv_bfloat16* h_k,                  // [hidden_size]
    const __nv_bfloat16* r_k,                  // [lc_rank]
    const __nv_bfloat16* proj_weight,          // [hidden_size + lc_rank]
    const __nv_bfloat16* proj_bias,            // [1]
    int hidden_size,
    int lc_rank,
    int slot_idx,
    float confidence_threshold,
    int min_draft_tokens,
    float* dev_confidences,                    // [num_slots]
    int32_t* dev_early_stop,                   // [1] (nullable)
    cudaStream_t stream);

// Step 5: Lossless Greedy Block Verification on device (zero host sync).
// Compares target_argmax_ids[0..draft_len-1] against draft_tokens[0..draft_len-1]
// and emits bonus token target_argmax_ids[draft_len] when all drafts match.
void launch_dfly2_verify_greedy(
    const int32_t* target_argmax_ids,          // [draft_len + 1] from main BF16 lm_head
    const int32_t* draft_tokens,               // [draft_len]
    int draft_len,
    Dfly2VerifyDeviceOutput* out_result,       // [1] device output
    cudaStream_t stream);

// Convenience GPU Greedy Block Verification directly from main BF16 lm_head logits [(K+1), vocab].
// Runs fused batched argmax + greedy prefix match with zero host sync.
void launch_dfly2_verify_greedy_from_logits(
    const __nv_bfloat16* target_logits_bf16,   // [(draft_len + 1) * vocab_size]
    const int32_t* draft_tokens,               // [draft_len] device pointer
    int draft_len,
    int vocab_size,
    float* partial_vals,                       // [(draft_len + 1) * kSamplerBlocksPerRow]
    int32_t* partial_ids,                      // [(draft_len + 1) * kSamplerBlocksPerRow]
    int32_t* target_argmax_ids_scratch,        // [draft_len + 1]
    Dfly2VerifyDeviceOutput* out_result,       // [1] device output
    cudaStream_t stream);

// ============================================================================
// Complete 5-Layer KV-Share / Index-Share GPU DFly2.1 Pipeline
// ============================================================================

// Shared history KV cache + sparse index selection from a paired main sparse layer
// ({25, 29, 33, 37, 41}) for one DFly2.1 layer (single sequence).
struct Dfly2SharedLayerKvDeviceView {
    // Shared compressed KV cache (BF16 or FP8, contiguous or paged); num_tokens == p_a.
    Hy41KvCacheDeviceView kv_cache{};
    // Selected history positions at p_a - 1 (<= 2048 entries, negative entries ignored).
    // When nullptr or num_sparse_indices == 0, attends to all history positions causally.
    const int32_t* sparse_indices = nullptr;
    int num_sparse_indices = 0;
};

// Shared history KV cache + sparse index selection for batched DFly2.1 (B = 1..8)
// across one paired main sparse layer ({25, 29, 33, 37, 41}).
struct Dfly2SharedLayerKvBatchedDeviceView {
    Hy41KvDtype dtype = Hy41KvDtype::Bf16;
    const __nv_bfloat16* kv_bf16 = nullptr;      // [num_physical_slots, 576]
    const uint8_t* latent_fp8 = nullptr;         // [num_physical_slots, 512]
    const float* latent_scales = nullptr;        // [num_physical_slots, 4]
    const __nv_bfloat16* k_rope_bf16 = nullptr;  // [num_physical_slots, 64]
    // Per-sequence page tables [batch_size, max_pages_per_seq] on device (nullable if contiguous).
    const int32_t* page_tables = nullptr;
    int max_pages_per_seq = 0;
    int page_size = 0;
    // Per-sequence sparse history indices [batch_size, sparse_indices_stride] on device (nullable).
    const int32_t* sparse_indices = nullptr;
    int sparse_indices_stride = 0;
    int num_sparse_indices = 0;
    // Optional host upper bound on history length for CUDA-Graph-safe split-K sizing
    // when sparse_indices == nullptr (0 means infer from host_hist_len or default split-K).
    int max_kv_len_bound = 0;
};

// Full 5-layer GPU DFly2.1 speculative draft pass (zero host sync on greedy path).
// Uses caller-provided flat workspace (>= plan_dfly2_workspace().total_bytes) with zero cudaMalloc.
void launch_dfly2_draft_gpu(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,         // main model embed_tokens [120832, 3072]
    const Dfly2SharedLayerKvDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    int32_t anchor_token_id,
    const __nv_bfloat16* h_prev,               // main model anchor hidden state [3072]
    const int32_t* dev_pos_t,                  // [num_slots] device 3D M-RoPE T positions
    const int32_t* dev_pos_h,                  // [num_slots] nullable (defaults to dev_pos_t)
    const int32_t* dev_pos_w,                  // [num_slots] nullable (defaults to dev_pos_t)
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& sampling_cfg,
    std::span<const double> uniforms,          // host [num_slots] when temperature > 0
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_dev_draft_tokens,             // [num_slots] device output
    float* out_dev_confidences,                // [num_slots] device output (nullable)
    int32_t* out_dev_draft_count,              // [1] device output (nullable)
    cudaStream_t stream);

// Device-pointer, 100% CUDA-Graph capture ready 5-layer GPU DFly2.1 draft pass.
// Reads anchor token ID, history length, positions, and optional stochastic uniforms strictly
// from device memory (zero host syncs, zero cudaMalloc).
void launch_dfly2_draft_gpu_dev(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,         // [120832, 3072]
    const Dfly2SharedLayerKvDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    const int32_t* dev_anchor_token_id,        // [1] device pointer
    const int32_t* dev_hist_len,               // [1] device pointer
    const __nv_bfloat16* h_prev,               // [3072] device pointer
    const int32_t* dev_pos_t,                  // [num_slots] nullable (falls back to dev_meta_slab or hist_len+s)
    const int32_t* dev_pos_h,                  // [num_slots] nullable
    const int32_t* dev_pos_w,                  // [num_slots] nullable
    const Dfly2DraftMetaSlab* dev_meta_slab,   // persistent device metadata slab (nullable for greedy)
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& sampling_cfg,
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_dev_draft_tokens,             // [num_slots] device output
    float* out_dev_confidences,                // [num_slots] nullable
    int32_t* out_dev_draft_count,              // [1] nullable
    cudaStream_t stream);

// Zero-host-sync GPU preparation of verify inputs [anchor, d_0..d_{K-1}] and 3D positions.
// Supports both B = 1 and batched B = 1..8, 100% CUDA-Graph capture ready.
void launch_dfly2_prepare_verify_gpu(
    const int32_t* dev_anchor_token_id,        // [batch_size]
    const int32_t* dev_draft_tokens,           // [batch_size, draft_stride]
    const int32_t* dev_draft_count,            // [batch_size] nullable (defaults to max_draft_slots)
    const int32_t* dev_start_pos,              // [batch_size]
    const int32_t* dev_rope_delta,             // [batch_size] nullable (defaults to 0)
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    int32_t* out_verify_tokens,                // [batch_size, max_draft_slots + 1]
    int32_t* out_verify_pos_t,                 // [batch_size, max_draft_slots + 1]
    int32_t* out_verify_pos_h,                 // [batch_size, max_draft_slots + 1] nullable
    int32_t* out_verify_pos_w,                 // [batch_size, max_draft_slots + 1] nullable
    cudaStream_t stream,
    const Dfly2BatchedMetaSlab* dev_meta_slab = nullptr);

// Zero-host-sync GPU lossless greedy verification for B = 1..8 with device draft counts.
void launch_dfly2_verify_greedy_gpu(
    const int32_t* target_argmax_ids,          // [batch_size, max_draft_slots + 1]
    const int32_t* draft_tokens,               // [batch_size, draft_stride]
    const int32_t* dev_draft_counts,           // [batch_size] nullable (defaults to max_draft_slots)
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    Dfly2VerifyDeviceOutput* out_results,      // [batch_size]
    int32_t* out_next_anchor_ids,              // [batch_size] nullable
    int32_t* out_accepted_counts,              // [batch_size] nullable
    cudaStream_t stream,
    const Dfly2BatchedMetaSlab* dev_meta_slab = nullptr);

// Zero-host-sync GPU lossless stochastic rejection verification over main BF16 lm_head logits.
// Strict FP32 log-sum-exp / softmax, exact min_p / top_k / top_p filtering, exact rejection,
// and exact residual resampling on GPU without copying logits to the host.
void launch_dfly2_verify_stochastic_gpu(
    const __nv_bfloat16* target_logits_bf16,   // [(max_draft_slots + 1) * vocab_size] on device
    const int32_t* dev_draft_tokens,           // [max_draft_slots] on device
    const int32_t* dev_draft_count,            // [1] nullable (defaults to max_draft_slots)
    const SamplingConfig& sampling_cfg,
    const double* dev_u_accept,                // [max_draft_slots] on device
    const double* dev_u_sample,                // [max_draft_slots + 1] on device
    int max_draft_slots,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    Dfly2VerifyDeviceOutput* out_result,       // [1] device output
    int32_t* out_next_anchor_id,               // [1] nullable
    int32_t* out_accepted_count,               // [1] nullable
    cudaStream_t stream,
    const float* dev_draft_probs = nullptr);   // optional [max_draft_slots, vocab_size] FP32 (null => delta drafter)

// Shift state with one kernel and no host synchronization.
// copies row `acc = verify_out[b].accepted_drafts` into row 0 for both the anchor hidden state
// [hidden_size] and all 5 target sparse layer index rows [5, index_topk] across B = 1..8 sequences.
void launch_dfly2_shift_state_gpu(
    __nv_bfloat16* slot_hidden_base,           // [num_slots_total, block_size, hidden_size]
    int32_t* slot_dfly_indices_base,           // [num_slots_total, num_dfly_layers, block_size, index_topk]
    const Dfly2VerifyDeviceOutput* verify_out, // [batch_size] device pointer
    const int32_t* dev_swa_slots,              // [batch_size] nullable (defaults to 0..batch_size-1)
    int batch_size,
    int block_size,
    int hidden_size,
    int num_dfly_layers,
    int index_topk,
    cudaStream_t stream);

// Batched 5-layer GPU DFly2.1 speculative draft pass for B = 1..8 (M = B * num_slots).
// Amortizes all 5-layer weights, FP8 lm_head, and INT4 logit correction weights across B requests.
// Zero host syncs, zero cudaMalloc, 100% CUDA-Graph capture ready.
void launch_dfly2_draft_gpu_batched(
    cublasHandle_t blas,
    const Hy41Dfly2Weights& weights,
    const __nv_bfloat16* embed_tokens,         // [120832, 3072]
    const Dfly2SharedLayerKvBatchedDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
    const int32_t* dev_anchor_token_ids,       // [batch_size]
    const int32_t* dev_hist_lens,              // [batch_size]
    const __nv_bfloat16* h_prev_batch,         // [batch_size, h_prev_row_stride]
    const int32_t* dev_pos_t,                  // [batch_size * num_slots] nullable
    const int32_t* dev_pos_h,                  // [batch_size * num_slots] nullable
    const int32_t* dev_pos_w,                  // [batch_size * num_slots] nullable
    const Dfly2BatchedMetaSlab* dev_meta_slab, // nullable for pure greedy
    const Dfly2RuntimeConfig& runtime_cfg,
    const SamplingConfig& sampling_cfg,
    int batch_size,
    void* workspace,
    size_t workspace_bytes,
    int32_t* out_dev_draft_tokens,             // [batch_size, num_slots]
    float* out_dev_confidences,                // [batch_size, num_slots] nullable
    int32_t* out_dev_draft_counts,             // [batch_size] nullable
    cudaStream_t stream,
    size_t h_prev_row_stride = Hy41Config::kHiddenSize);

// Batched GPU lossless speculative block verification for B = 1..8 (grid = (B)).
// Supports pure greedy (from precomputed argmax IDs or BF16 logits) and heterogeneous per-request
// stochastic rejection sampling from dev_meta_slab (zero host sync, CUDA-Graph safe).
void launch_dfly2_verify_batched(
    const __nv_bfloat16* target_logits_bf16,   // [batch_size, max_draft_slots + 1, vocab_size] (nullable if greedy+argmax_ids)
    const int32_t* target_argmax_ids,          // [batch_size, max_draft_slots + 1] (nullable if target_logits_bf16 != nullptr)
    const int32_t* dev_draft_tokens,           // [batch_size, draft_stride]
    const int32_t* dev_draft_counts,           // [batch_size] nullable
    const Dfly2BatchedMetaSlab* dev_meta_slab, // per-seq sampling params & uniforms (nullable => pure greedy)
    int batch_size,
    int max_draft_slots,
    int draft_stride,
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    Dfly2VerifyDeviceOutput* out_results,      // [batch_size]
    int32_t* out_next_anchor_ids,              // [batch_size] nullable
    int32_t* out_accepted_counts,              // [batch_size] nullable
    cudaStream_t stream);

// Convenience synchronous GPU DFly2.1 draft wrapper accepting host 3D positions and
// copying back the compact [7] token + [7] confidence result to host Dfly2DraftOutput.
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
    cudaStream_t stream);

// Unified lossless block verification wrapper over main model BF16 lm_head target logits
// [(K+1) * vocab_size] on device:
// - Greedy without penalties: executes fully on GPU and copies back Dfly2VerifyDeviceOutput.
// - Stochastic or with penalties: copies target logits to host and runs exact FP64 lossless
//   rejection sampling (full-distribution when draft_probs is non-empty, else delta-drafter).
Dfly2VerifyResult run_dfly2_verify_gpu(
    const __nv_bfloat16* target_logits_bf16,   // [(K + 1) * vocab_size] on device
    std::span<const int32_t> host_draft_tokens,// [K] (0 <= K <= 7)
    const SamplingConfig& sampling_cfg,
    std::span<const double> u_accept,          // [K] when stochastic
    std::span<const double> u_sample,          // [K + 1] when stochastic
    int vocab_size,
    void* workspace,
    size_t workspace_bytes,
    cudaStream_t stream,
    std::span<const int32_t> prompt_ids = {},
    std::span<const int32_t> output_ids = {},
    std::span<const double> draft_probs = {});

// RAII owner for pre-allocated DFly2.1 GPU workspace (zero per-step allocations).
class Hy41Dfly2Runner {
public:
    Hy41Dfly2Runner() = default;

    explicit Hy41Dfly2Runner(size_t max_slots) {
        init(max_slots);
    }

    void init(size_t max_slots = Hy41Config::kDflyNumDraftSlots) {
        layout_ = plan_dfly2_workspace(max_slots);
        workspace_.allocate(layout_.total_bytes);
    }

    void reset() noexcept {
        workspace_.reset();
        layout_ = Dfly2WorkspaceLayout{};
    }

    [[nodiscard]] bool initialized() const noexcept {
        return static_cast<bool>(workspace_) && layout_.total_bytes > 0u;
    }
    [[nodiscard]] void* workspace() noexcept { return workspace_.data(); }
    [[nodiscard]] size_t workspace_bytes() const noexcept { return workspace_.bytes(); }
    [[nodiscard]] const Dfly2WorkspaceLayout& layout() const noexcept { return layout_; }

    Dfly2DraftOutput draft(
        cublasHandle_t blas,
        const Hy41Dfly2Weights& weights,
        const __nv_bfloat16* embed_tokens,
        const Dfly2SharedLayerKvDeviceView (&shared_kv)[Hy41Config::kDflyNumLayers],
        int32_t anchor_token_id,
        const __nv_bfloat16* h_prev,
        std::span<const int32_t> host_pos_t,
        std::span<const int32_t> host_pos_h,
        std::span<const int32_t> host_pos_w,
        const Dfly2RuntimeConfig& runtime_cfg = {},
        const SamplingConfig& sampling_cfg = SamplingConfig{0.0f, 0, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        std::span<const double> uniforms = {},
        cudaStream_t stream = nullptr) {
        if (!initialized()) {
            init();
        }
        return run_dfly2_draft_gpu(
            blas, weights, embed_tokens, shared_kv, anchor_token_id, h_prev,
            host_pos_t, host_pos_h, host_pos_w, runtime_cfg, sampling_cfg, uniforms,
            workspace_.data(), workspace_.bytes(), stream);
    }

    Dfly2VerifyResult verify(
        const __nv_bfloat16* target_logits_bf16,
        std::span<const int32_t> host_draft_tokens,
        const SamplingConfig& sampling_cfg,
        std::span<const double> u_accept,
        std::span<const double> u_sample,
        int vocab_size = static_cast<int>(Hy41Config::kVocabSize),
        cudaStream_t stream = nullptr,
        std::span<const int32_t> prompt_ids = {},
        std::span<const int32_t> output_ids = {},
        std::span<const double> draft_probs = {}) {
        if (!initialized()) {
            init();
        }
        return run_dfly2_verify_gpu(
            target_logits_bf16, host_draft_tokens, sampling_cfg, u_accept, u_sample,
            vocab_size, workspace_.data(), workspace_.bytes(), stream,
            prompt_ids, output_ids, draft_probs);
    }

private:
    Dfly2WorkspaceLayout layout_{};
    CudaDeviceBuffer<std::byte> workspace_{};
};

// Pre-allocated device workspace owner for batched DFly2.1 speculative decoding (B = 1..8).
// Allocates zero device memory during inference and is CUDA-Graph capture ready.
class Hy41Dfly2BatchedWorkspace {
public:
    Hy41Dfly2BatchedWorkspace() = default;

    explicit Hy41Dfly2BatchedWorkspace(size_t max_batch_size,
                                       size_t max_slots = Hy41Config::kDflyNumDraftSlots) {
        init(max_batch_size, max_slots);
    }

    void init(size_t max_batch_size = kDfly2MaxBatchSize,
              size_t max_slots = Hy41Config::kDflyNumDraftSlots) {
        layout_ = plan_dfly2_batched_workspace(max_batch_size, max_slots);
        workspace_.allocate(layout_.total_bytes);
    }

    void reset() noexcept {
        workspace_.reset();
        layout_ = Dfly2BatchedWorkspaceLayout{};
    }

    [[nodiscard]] bool initialized() const noexcept {
        return static_cast<bool>(workspace_) && layout_.total_bytes > 0u;
    }
    [[nodiscard]] void* data() noexcept { return workspace_.data(); }
    [[nodiscard]] const void* data() const noexcept { return workspace_.data(); }
    [[nodiscard]] size_t bytes() const noexcept { return workspace_.bytes(); }
    [[nodiscard]] size_t max_batch_size() const noexcept { return layout_.max_batch_size; }
    [[nodiscard]] size_t max_slots() const noexcept { return layout_.max_slots; }
    [[nodiscard]] const Dfly2BatchedWorkspaceLayout& layout() const noexcept { return layout_; }

    [[nodiscard]] Dfly2BatchedMetaSlab* dev_meta_slab() noexcept {
        return initialized()
                   ? reinterpret_cast<Dfly2BatchedMetaSlab*>(
                         static_cast<std::byte*>(workspace_.data()) + layout_.meta_slab_offset)
                   : nullptr;
    }
    [[nodiscard]] int32_t* dev_draft_tokens() noexcept {
        return initialized()
                   ? reinterpret_cast<int32_t*>(
                         static_cast<std::byte*>(workspace_.data()) + layout_.dev_draft_tokens_offset)
                   : nullptr;
    }
    [[nodiscard]] float* dev_confidences() noexcept {
        return initialized()
                   ? reinterpret_cast<float*>(
                         static_cast<std::byte*>(workspace_.data()) + layout_.dev_confidences_offset)
                   : nullptr;
    }
    [[nodiscard]] int32_t* dev_draft_counts() noexcept {
        return initialized()
                   ? reinterpret_cast<int32_t*>(
                         static_cast<std::byte*>(workspace_.data()) + layout_.dev_draft_count_offset)
                   : nullptr;
    }
    [[nodiscard]] Dfly2VerifyDeviceOutput* dev_verify_out() noexcept {
        return initialized()
                   ? reinterpret_cast<Dfly2VerifyDeviceOutput*>(
                         static_cast<std::byte*>(workspace_.data()) + layout_.verify_dev_out_offset)
                   : nullptr;
    }

private:
    Dfly2BatchedWorkspaceLayout layout_{};
    CudaDeviceBuffer<std::byte> workspace_{};
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine::hy41
