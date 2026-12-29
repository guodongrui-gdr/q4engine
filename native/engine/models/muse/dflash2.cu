#include "engine/models/muse/dflash2.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/models/muse/dflash2_kernels.cuh"
#include "engine/ops/gemm.hpp"
#endif

namespace q4::engine {
namespace {

constexpr size_t muse_df_bf16_bytes(size_t elems) noexcept {
    return elems * sizeof(uint16_t);
}

// 40 MiB accommodates both W4A4 DynamicPerToken workspace for M=128, K=19968
// (~35.0 MiB incl. 32 MiB cublasLt) and fused lm_head_topk workspace.
constexpr size_t kMuseDFlash2GemmWorkspaceBytes = size_t{40} << 20;      // 40 MiB
// Match direct commit_context_kv W4A16 Split-K workspace so precompute+scatter
// uses identical reduction order and full split-K bandwidth.
constexpr size_t kMuseDFlash2PrecommitGemmWsBytes = size_t{32} << 20;    // 32 MiB dedicated pre-commit WS

inline size_t calculate_muse_dflash2_arena_bytes(size_t max_batch_size) {
    const size_t max_b = std::max<size_t>(1u, max_batch_size);
    const size_t kHuge = size_t{1} << 40;

    // Path 1: commit_context_kv (up to 2048 tokens)
    ArenaPlanner commit_p(kHuge, kArenaAlignment);
    (void)commit_p.allocate(muse_df_bf16_bytes(kMuseDFlash2SlidingWindow * kMuseDFlash2Hidden));
    (void)commit_p.allocate(muse_df_bf16_bytes(kMuseDFlash2SlidingWindow * kMuseDFlash2KvFusedRows));
    (void)commit_p.allocate(kMuseDFlash2GemmWorkspaceBytes);

    size_t peak = commit_p.used();

    // Path 2: draft_block across all runtime batch sizes 1 <= bi <= max_b
    for (size_t bi = 1u; bi <= max_b; ++bi) {
        const size_t m = bi * kMuseDFlash2BlockSize;
        const size_t g = bi * kMuseDFlash2MaxDraftLen;
        const size_t sk = static_cast<size_t>(muse_df_attn_split_k(static_cast<int>(bi)));

        ArenaPlanner draft_p(kHuge, kArenaAlignment);
        (void)draft_p.allocate(m * sizeof(int32_t));                                    // block_tok_ids
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2Hidden));             // x
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2Hidden));             // h
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2Hidden));             // h_in
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2ConvProjRows));       // conv_delta
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2QkvRows));            // qkv_raw
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2QRows));              // q_rot
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2KvRows));             // k_rot
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2KvRows));             // v_self
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2QRows));              // attn_out
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2Hidden));             // proj_out
        (void)draft_p.allocate(
            m * kMuseDFlash2QHeads * sk * kMuseDFlash2HeadDim * sizeof(float));         // partial_acc
        (void)draft_p.allocate(m * kMuseDFlash2QHeads * sk * sizeof(float));            // partial_m
        (void)draft_p.allocate(m * kMuseDFlash2QHeads * sk * sizeof(float));            // partial_l
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2GateUpRows));         // mlp_gate_up
        (void)draft_p.allocate(muse_df_bf16_bytes(m * kMuseDFlash2Intermediate));       // mlp_mid
        if (bi > 1u) {
            (void)draft_p.allocate(muse_df_bf16_bytes(g * kMuseDFlash2Hidden));         // pred_hidden
        }
        (void)draft_p.allocate(muse_df_bf16_bytes(g * kMuseDFlash2SelectorRank));       // hp
        (void)draft_p.allocate(g * kMuseDFlash2SelectorTopK * sizeof(float));           // unary_vals
        (void)draft_p.allocate(g * kMuseDFlash2SelectorTopK * sizeof(int32_t));         // cand_ids
        const size_t lm_ws = nvfp4_lm_head_workspace_bytes(
            std::min<size_t>(g, static_cast<size_t>(kNvfp4LmHeadMaxBatchM)),
            kMuseDFlash2Vocab,
            kMuseDFlash2SelectorTopK,
            kSm120DefaultSms);
        const size_t mlp_w4a4_ws = nvfp4_mlp_w4a4_workspace_bytes(
            m, kMuseDFlash2Hidden, kMuseDFlash2Intermediate, kNvfp4LtDefaultWorkspaceBytes);
        (void)draft_p.allocate(std::max({kMuseDFlash2GemmWorkspaceBytes, lm_ws, mlp_w4a4_ws})); // shared_ws
        (void)draft_p.allocate(size_t{256} << 10);                                      // aux_ws
        peak = std::max(peak, draft_p.used());
    }

    return round_up(peak + (size_t{2} << 20), kArenaAlignment); // +2 MiB headroom
}

inline float muse_df_silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

} // namespace

// ============================================================================
// Pure-CPU Budget & Workspace Planners
// ============================================================================
size_t calculate_muse_dflash2_precommit_bytes(size_t max_batch_size) {
    const size_t max_b = std::max<size_t>(1u, max_batch_size);
    const size_t max_tok = max_b * kMuseDFlash2BlockSize;
    ArenaPlanner p(size_t{1} << 40, kArenaAlignment);
    (void)p.allocate(muse_df_bf16_bytes(max_tok * kMuseDFlash2PrecommitKvPerTokenElems));
    (void)p.allocate(muse_df_bf16_bytes(max_tok * kMuseDFlash2Hidden));
    (void)p.allocate(muse_df_bf16_bytes(max_tok * kMuseDFlash2KvFusedRows));
    (void)p.allocate(kMuseDFlash2PrecommitGemmWsBytes);
    return round_up(p.used(), kArenaAlignment);
}

size_t calculate_muse_dflash2_workspace_bytes(size_t max_batch_size) {
    return calculate_muse_dflash2_arena_bytes(max_batch_size) +
           calculate_muse_dflash2_precommit_bytes(max_batch_size);
}

MuseDFlash2Budget calculate_muse_dflash2_budget(size_t max_kv_slots,
                                                size_t max_batch_size,
                                                const MuseLoadOptions& load_opts) {
    const auto wb = calculate_muse_dflash2_weight_budget(load_opts);
    MuseDFlash2Budget b{};
    b.weights_bytes = wb.total_vram_weights_bytes();
    b.kv_cache_bytes = round_up(max_kv_slots * kMuseDFlash2KvSlotBytes, kArenaAlignment);
    b.workspace_bytes = calculate_muse_dflash2_workspace_bytes(max_batch_size);
    return b;
}

// ============================================================================
// Pure-CPU Full Reference Forward Pass
// ============================================================================
void muse_dflash2_commit_context_cpu(
    const MuseDFlash2CpuWeights& weights,
    MuseDFlash2CpuKvCache& kv_cache,
    std::span<const uint16_t> target_aux,
    size_t num_tokens,
    int32_t start_pos,
    std::vector<uint16_t>* out_ctx_hidden) {
    const auto& cfg = weights.cfg;
    if (num_tokens == 0) return;
    if (target_aux.size() < num_tokens * cfg.target_feature_dim) {
        throw std::invalid_argument("muse_dflash2_commit_context_cpu: target_aux too small");
    }

    size_t skip = 0;
    if (num_tokens > cfg.sliding_window) {
        skip = num_tokens - cfg.sliding_window;
        num_tokens = cfg.sliding_window;
        start_pos += static_cast<int32_t>(skip);
    }
    const auto aux_slice = target_aux.subspan(
        skip * cfg.target_feature_dim, num_tokens * cfg.target_feature_dim);

    std::vector<uint16_t> ctx_fc(num_tokens * cfg.hidden_size);
    muse_dflash2_linear_nvfp4_cpu(aux_slice, weights.fc, ctx_fc, num_tokens);

    std::vector<uint16_t> ctx_hidden(num_tokens * cfg.hidden_size);
    muse_dflash2_rms_norm_cpu(
        ctx_fc, weights.hidden_norm, ctx_hidden, num_tokens, cfg.hidden_size, cfg.rms_eps);

    if (out_ctx_hidden != nullptr) {
        *out_ctx_hidden = ctx_hidden;
    }

    std::vector<int32_t> positions(num_tokens);
    for (size_t t = 0; t < num_tokens; ++t) {
        positions[t] = start_pos + static_cast<int32_t>(t);
    }

    const size_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    std::vector<uint16_t> k_raw(num_tokens * kv_dim);
    std::vector<uint16_t> k_normed(num_tokens * kv_dim);
    std::vector<uint16_t> k_rot(num_tokens * kv_dim);
    std::vector<uint16_t> v_raw(num_tokens * kv_dim);

    for (size_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];
        muse_dflash2_linear_nvfp4_cpu(ctx_hidden, lw.k_proj, k_raw, num_tokens);
        muse_dflash2_linear_nvfp4_cpu(ctx_hidden, lw.v_proj, v_raw, num_tokens);
        muse_dflash2_rms_norm_cpu(
            k_raw, lw.k_norm, k_normed, num_tokens * cfg.num_kv_heads, cfg.head_dim, cfg.rms_eps);
        muse_dflash2_rope_neox_cpu(
            k_normed, positions, k_rot, num_tokens, cfg.num_kv_heads, cfg.head_dim, cfg.rope_theta);

        for (size_t t = 0; t < num_tokens; ++t) {
            const size_t ring_idx = static_cast<size_t>(positions[t]) % cfg.sliding_window;
            for (size_t kvh = 0; kvh < cfg.num_kv_heads; ++kvh) {
                const size_t src_off = (t * cfg.num_kv_heads + kvh) * cfg.head_dim;
                const size_t dst_off =
                    ((l * cfg.num_kv_heads + kvh) * cfg.sliding_window + ring_idx) * cfg.head_dim;
                std::memcpy(kv_cache.k_ring.data() + dst_off,
                            k_rot.data() + src_off,
                            cfg.head_dim * sizeof(uint16_t));
                std::memcpy(kv_cache.v_ring.data() + dst_off,
                            v_raw.data() + src_off,
                            cfg.head_dim * sizeof(uint16_t));
            }
        }
    }
}

MuseDFlash2CpuPrecomputedKv muse_dflash2_precompute_context_cpu(
    const MuseDFlash2CpuWeights& weights,
    std::span<const uint16_t> step_major_target_aux,
    size_t batch_size,
    size_t block_size,
    std::span<const int32_t> start_positions) {
    const auto& cfg = weights.cfg;
    const size_t total_rows = batch_size * block_size;
    if (batch_size == 0 || block_size == 0 ||
        start_positions.size() < batch_size ||
        step_major_target_aux.size() < total_rows * cfg.target_feature_dim) {
        throw std::invalid_argument("muse_dflash2_precompute_context_cpu: invalid shapes");
    }

    std::vector<uint16_t> ctx_fc(total_rows * cfg.hidden_size);
    muse_dflash2_linear_nvfp4_cpu(step_major_target_aux, weights.fc, ctx_fc, total_rows);

    std::vector<uint16_t> ctx_hidden(total_rows * cfg.hidden_size);
    muse_dflash2_rms_norm_cpu(
        ctx_fc, weights.hidden_norm, ctx_hidden, total_rows, cfg.hidden_size, cfg.rms_eps);

    std::vector<int32_t> positions(total_rows, 0);
    for (size_t row = 0; row < total_rows; ++row) {
        const size_t t = row / batch_size;
        const size_t b = row % batch_size;
        positions[row] = (start_positions[b] >= 0)
                             ? (start_positions[b] + static_cast<int32_t>(t))
                             : 0;
    }

    const size_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const size_t per_layer_elems = 2u * kv_dim;
    const size_t per_tok_elems = cfg.num_layers * per_layer_elems;

    MuseDFlash2CpuPrecomputedKv out{};
    out.batch_size = batch_size;
    out.block_size = block_size;
    out.num_layers = cfg.num_layers;
    out.num_kv_heads = cfg.num_kv_heads;
    out.head_dim = cfg.head_dim;
    out.staging.assign(total_rows * per_tok_elems, 0u);

    std::vector<uint16_t> k_raw(total_rows * kv_dim);
    std::vector<uint16_t> k_normed(total_rows * kv_dim);
    std::vector<uint16_t> k_rot(total_rows * kv_dim);
    std::vector<uint16_t> v_raw(total_rows * kv_dim);

    for (size_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];
        muse_dflash2_linear_nvfp4_cpu(ctx_hidden, lw.k_proj, k_raw, total_rows);
        muse_dflash2_linear_nvfp4_cpu(ctx_hidden, lw.v_proj, v_raw, total_rows);
        muse_dflash2_rms_norm_cpu(
            k_raw, lw.k_norm, k_normed, total_rows * cfg.num_kv_heads, cfg.head_dim, cfg.rms_eps);
        muse_dflash2_rope_neox_cpu(
            k_normed, positions, k_rot, total_rows, cfg.num_kv_heads, cfg.head_dim, cfg.rope_theta);

        for (size_t row = 0; row < total_rows; ++row) {
            const size_t b = row % batch_size;
            if (start_positions[b] < 0) continue;
            const size_t dst_base = (row * cfg.num_layers + l) * per_layer_elems;
            std::memcpy(out.staging.data() + dst_base,
                        k_rot.data() + row * kv_dim,
                        kv_dim * sizeof(uint16_t));
            std::memcpy(out.staging.data() + dst_base + kv_dim,
                        v_raw.data() + row * kv_dim,
                        kv_dim * sizeof(uint16_t));
        }
    }
    return out;
}

void muse_dflash2_scatter_precomputed_kv_cpu(
    const MuseDFlash2CpuPrecomputedKv& precomputed,
    std::span<MuseDFlash2CpuKvCache> kv_caches,
    std::span<const int32_t> num_tokens,
    std::span<const int32_t> kv_slots,
    std::span<const int32_t> start_positions) {
    const size_t B = precomputed.batch_size;
    const size_t blk = precomputed.block_size;
    if (kv_slots.size() < B || start_positions.size() < B ||
        (!num_tokens.empty() && num_tokens.size() < B)) {
        throw std::invalid_argument("muse_dflash2_scatter_precomputed_kv_cpu: invalid shapes");
    }
    const size_t kv_dim = precomputed.num_kv_heads * precomputed.head_dim;
    const size_t per_layer_elems = 2u * kv_dim;
    for (size_t row = 0; row < B * blk; ++row) {
        const size_t t = row / B;
        const size_t b = row % B;
        const int32_t slot = kv_slots[b];
        const int32_t sp = start_positions[b];
        const int32_t lim = num_tokens.empty() ? static_cast<int32_t>(blk) : num_tokens[b];
        if (slot < 0 || static_cast<size_t>(slot) >= kv_caches.size() ||
            sp < 0 || static_cast<int32_t>(t) >= lim) {
            continue;
        }
        auto& dst_kv = kv_caches[static_cast<size_t>(slot)];
        const size_t ring_idx = static_cast<size_t>(sp + static_cast<int32_t>(t)) % dst_kv.sliding_window;
        for (size_t l = 0; l < precomputed.num_layers; ++l) {
            const size_t src_base = (row * precomputed.num_layers + l) * per_layer_elems;
            for (size_t kvh = 0; kvh < precomputed.num_kv_heads; ++kvh) {
                const size_t dst_off =
                    ((l * dst_kv.num_kv_heads + kvh) * dst_kv.sliding_window + ring_idx) *
                    dst_kv.head_dim;
                std::memcpy(dst_kv.k_ring.data() + dst_off,
                            precomputed.staging.data() + src_base + kvh * precomputed.head_dim,
                            precomputed.head_dim * sizeof(uint16_t));
                std::memcpy(dst_kv.v_ring.data() + dst_off,
                            precomputed.staging.data() + src_base + kv_dim + kvh * precomputed.head_dim,
                            precomputed.head_dim * sizeof(uint16_t));
            }
        }
    }
}

MuseDFlash2CpuDraftResult muse_dflash2_draft_block_cpu(
    const MuseDFlash2CpuWeights& weights,
    const MuseDFlash2CpuKvCache& kv_cache,
    const MuseDFlash2CpuNvfp4Weight& target_embed_tokens,
    const MuseDFlash2CpuNvfp4Weight* target_lm_head,
    int32_t anchor_token_id,
    int32_t prefix_len,
    size_t block_size,
    int32_t kv_valid_start,
    bool greedy,
    float temperature,
    std::span<const double> uniforms,
    float top_p) {
    const auto& cfg = weights.cfg;
    if (block_size < 2u || block_size > kMuseDFlash2BlockSize ||
        anchor_token_id < 0 || static_cast<size_t>(anchor_token_id) >= cfg.vocab_size ||
        cfg.mask_token_id < 0 || static_cast<size_t>(cfg.mask_token_id) >= cfg.vocab_size) {
        throw std::invalid_argument("muse_dflash2_draft_block_cpu: invalid args");
    }

    const size_t H = cfg.hidden_size;
    const size_t I = cfg.intermediate_size;
    const size_t Q_dim = cfg.num_q_heads * cfg.head_dim;
    const size_t KV_dim = cfg.num_kv_heads * cfg.head_dim;
    const size_t conv_groups = H / cfg.conv_group_size;
    const size_t conv_proj_rows = 2u * 2u * conv_groups;

    // 1. Raw target embed_tokens lookup (NO embed_norm!)
    std::vector<uint16_t> x(block_size * H);
    for (size_t m = 0; m < block_size; ++m) {
        const size_t tok = static_cast<size_t>((m == 0u) ? anchor_token_id : cfg.mask_token_id);
        muse_dflash2_dequant_nvfp4_row_cpu(
            target_embed_tokens,
            tok,
            std::span<uint16_t>(x.data() + m * H, H),
            cfg.embed_scale);
    }

    std::vector<int32_t> positions(block_size);
    for (size_t m = 0; m < block_size; ++m) {
        positions[m] = prefix_len + static_cast<int32_t>(m);
    }

    std::vector<uint16_t> h(block_size * H);
    std::vector<uint16_t> h_in(block_size * H);
    std::vector<uint16_t> conv_delta(block_size * conv_proj_rows);
    std::vector<uint16_t> q_raw(block_size * Q_dim);
    std::vector<uint16_t> k_raw(block_size * KV_dim);
    std::vector<uint16_t> v_self(block_size * KV_dim);
    std::vector<uint16_t> q_normed(block_size * Q_dim);
    std::vector<uint16_t> k_normed(block_size * KV_dim);
    std::vector<uint16_t> q_rot(block_size * Q_dim);
    std::vector<uint16_t> k_rot(block_size * KV_dim);
    std::vector<uint16_t> attn_out(block_size * Q_dim);
    std::vector<uint16_t> proj_out(block_size * H);
    std::vector<uint16_t> conv_out(block_size * H);
    std::vector<uint16_t> gate_out(block_size * I);
    std::vector<uint16_t> up_out(block_size * I);
    std::vector<uint16_t> mlp_mid(block_size * I);

    const size_t layer_ring_elems = cfg.num_kv_heads * cfg.sliding_window * cfg.head_dim;

    for (size_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights.layers[l];

        // Attention sublayer
        muse_dflash2_rms_norm_cpu(x, lw.input_layernorm, h, block_size, H, cfg.rms_eps);
        muse_dflash2_linear_bf16_cpu(h, lw.attn_conv_proj, conv_delta, block_size, conv_proj_rows, H);
        muse_dflash2_grouped_dynamic_conv_cpu(
            h, conv_delta, lw.attn_conv_base, h_in, block_size, block_size, /*side=*/0,
            H, cfg.conv_group_size);

        muse_dflash2_linear_nvfp4_cpu(h_in, lw.q_proj, q_raw, block_size);
        muse_dflash2_linear_nvfp4_cpu(h_in, lw.k_proj, k_raw, block_size);
        muse_dflash2_linear_nvfp4_cpu(h_in, lw.v_proj, v_self, block_size);

        muse_dflash2_rms_norm_cpu(
            q_raw, lw.q_norm, q_normed, block_size * cfg.num_q_heads, cfg.head_dim, cfg.rms_eps);
        muse_dflash2_rms_norm_cpu(
            k_raw, lw.k_norm, k_normed, block_size * cfg.num_kv_heads, cfg.head_dim, cfg.rms_eps);

        muse_dflash2_rope_neox_cpu(
            q_normed, positions, q_rot, block_size, cfg.num_q_heads, cfg.head_dim, cfg.rope_theta);
        muse_dflash2_rope_neox_cpu(
            k_normed, positions, k_rot, block_size, cfg.num_kv_heads, cfg.head_dim, cfg.rope_theta);

        const std::span<const uint16_t> k_ring_l(
            kv_cache.k_ring.data() + l * layer_ring_elems, layer_ring_elems);
        const std::span<const uint16_t> v_ring_l(
            kv_cache.v_ring.data() + l * layer_ring_elems, layer_ring_elems);
        muse_dflash2_sliding_gqa_cpu(
            q_rot, k_rot, v_self, k_ring_l, v_ring_l, attn_out,
            block_size, prefix_len, kv_valid_start, cfg.is_causal,
            cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.sliding_window);

        muse_dflash2_linear_nvfp4_cpu(attn_out, lw.o_proj, proj_out, block_size);
        muse_dflash2_grouped_dynamic_conv_cpu(
            proj_out, conv_delta, lw.attn_conv_base, conv_out, block_size, block_size, /*side=*/1,
            H, cfg.conv_group_size);
        for (size_t i = 0; i < block_size * H; ++i) {
            x[i] = muse_df_f32_to_bf16_bits(
                muse_df_bf16_bits_to_f32(x[i]) + muse_df_bf16_bits_to_f32(conv_out[i]));
        }

        // MLP sublayer
        muse_dflash2_rms_norm_cpu(x, lw.post_attention_layernorm, h, block_size, H, cfg.rms_eps);
        muse_dflash2_linear_bf16_cpu(h, lw.mlp_conv_proj, conv_delta, block_size, conv_proj_rows, H);
        muse_dflash2_grouped_dynamic_conv_cpu(
            h, conv_delta, lw.mlp_conv_base, h_in, block_size, block_size, /*side=*/0,
            H, cfg.conv_group_size);

        muse_dflash2_linear_nvfp4_cpu(h_in, lw.mlp_gate_proj, gate_out, block_size);
        muse_dflash2_linear_nvfp4_cpu(h_in, lw.mlp_up_proj, up_out, block_size);
        for (size_t i = 0; i < block_size * I; ++i) {
            const float gv = muse_df_bf16_bits_to_f32(gate_out[i]);
            const float uv = muse_df_bf16_bits_to_f32(up_out[i]);
            mlp_mid[i] = muse_df_f32_to_bf16_bits(muse_df_silu_f32(gv) * uv);
        }

        muse_dflash2_linear_nvfp4_cpu(mlp_mid, lw.mlp_down_proj, proj_out, block_size);
        muse_dflash2_grouped_dynamic_conv_cpu(
            proj_out, conv_delta, lw.mlp_conv_base, conv_out, block_size, block_size, /*side=*/1,
            H, cfg.conv_group_size);
        for (size_t i = 0; i < block_size * H; ++i) {
            x[i] = muse_df_f32_to_bf16_bits(
                muse_df_bf16_bits_to_f32(x[i]) + muse_df_bf16_bits_to_f32(conv_out[i]));
        }
    }

    MuseDFlash2CpuDraftResult res{};
    res.final_hidden.resize(block_size * H);
    muse_dflash2_rms_norm_cpu(x, weights.norm, res.final_hidden, block_size, H, cfg.rms_eps);

    if (target_lm_head != nullptr) {
        const size_t gamma = block_size - 1u;
        const auto pred_hidden =
            std::span<const uint16_t>(res.final_hidden).subspan(H, gamma * H);

        res.unary_vals.resize(gamma * cfg.selector_top_k);
        res.cand_ids.resize(gamma * cfg.selector_top_k);
        muse_dflash2_lm_head_nvfp4_topk_cpu(
            pred_hidden, *target_lm_head, res.unary_vals, res.cand_ids,
            gamma, cfg.selector_top_k, cfg.lm_head_epilogue);

        std::vector<uint16_t> hp(gamma * cfg.selector_rank);
        muse_dflash2_linear_bf16_cpu(
            pred_hidden, weights.selector_hidden_proj, hp, gamma, cfg.selector_rank, H);

        res.draft_tokens.resize(gamma);
        res.draft_probs.resize(gamma * cfg.selector_top_k);
        muse_dflash2_candidate_selector_cpu(
            hp, res.cand_ids, res.unary_vals,
            weights.selector_pred_codebook, weights.selector_succ_codebook,
            anchor_token_id, gamma, greedy, temperature, uniforms,
            res.draft_tokens, res.draft_probs,
            cfg.vocab_size, cfg.selector_rank, cfg.selector_top_k, top_p, nullptr);
    }

    return res;
}

// ============================================================================
// CUDA / SM120 MuseDFlash2Model Runtime Implementation
// ============================================================================
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

void launch_muse_dflash2_capture_layer(
    const __nv_bfloat16* hidden,
    __nv_bfloat16* target_aux,
    int num_tokens,
    int capture_slot_0_to_4,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (hidden == nullptr || target_aux == nullptr ||
        capture_slot_0_to_4 < 0 ||
        capture_slot_0_to_4 >= static_cast<int>(kMuseDFlash2TargetLayerCount)) {
        throw std::invalid_argument("launch_muse_dflash2_capture_layer: invalid args");
    }
    muse_df_detail::muse_df_capture_layer_kernel<<<
        dim3(static_cast<unsigned int>(num_tokens)), dim3(416u), 0, stream>>>(
        hidden, target_aux, num_tokens, capture_slot_0_to_4);
    Q4_CHECK_CUDA_LAUNCH();
}

MuseDFlash2Model::MuseDFlash2Model(const std::string& model_dir,
                                   size_t max_kv_slots,
                                   size_t max_batch_size,
                                   cudaStream_t stream,
                                   const MuseLoadOptions& load_opts)
    : max_kv_slots_(std::max<size_t>(1u, max_kv_slots)),
      max_batch_size_(std::max<size_t>(1u, max_batch_size)) {
    StartupTimer timer;
    weights_ = std::make_unique<MuseDFlash2Weights>(model_dir, load_opts);
    load_profile_ = weights_->cold_start_profile();

    // draft_mlp_dyn_tok: DynamicPerToken W4A4 NVFP4 on DFlash2 MLP
    // (gate_up + fused SwiGLU-quant + down) for M >= mlp_w4a4_min_m_ (default 32, i.e. B >= 2).
    // Verified zero pooled acceptance loss (Study 1C #127) and 15/15 live golden draft tokens.
    // Env override Q4_MUSE_DFLASH2_W4A4_MIN_M: 0 disables (pure W4A16), 16 enables on B=1 too.
    StartupTimer warm_timer;
    mlp_w4a4_min_m_ = 32;
    if (const char* env = std::getenv("Q4_MUSE_DFLASH2_W4A4_MIN_M"); env != nullptr && *env != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && parsed >= 0 && parsed <= 128) {
            mlp_w4a4_min_m_ = static_cast<int>(parsed);
        }
    }
    bool all_mlp_swizzled = (mlp_w4a4_min_m_ > 0);
    for (size_t l = 0; l < kMuseDFlash2Layers && all_mlp_swizzled; ++l) {
        const auto& lw = weights_->layer(l);
        if (lw.mlp_gate_up_proj.scale_swizzled == nullptr ||
            lw.mlp_down_proj.scale_swizzled == nullptr) {
            all_mlp_swizzled = false;
        }
    }
    if (all_mlp_swizzled) {
        for (const int b : {1, 2, 4, 8}) {
            if (static_cast<size_t>(b) > max_batch_size_) continue;
            const int rows = b * static_cast<int>(kMuseDFlash2BlockSize);
            if (rows < mlp_w4a4_min_m_) continue;
            const bool ok_gu = warmup_nvfp4_w4a4_lt(
                rows, static_cast<int>(kMuseDFlash2GateUpRows),
                static_cast<int>(kMuseDFlash2Hidden), kNvfp4LtDefaultWorkspaceBytes, stream);
            const bool ok_dn = warmup_nvfp4_w4a4_lt(
                rows, static_cast<int>(kMuseDFlash2Hidden),
                static_cast<int>(kMuseDFlash2Intermediate), kNvfp4LtDefaultWorkspaceBytes, stream);
            w4a4_mlp_ready_[static_cast<size_t>(b)] = (ok_gu && ok_dn);
        }
    }
    load_profile_.warmup_ms += warm_timer.elapsed_ms();

    budget_ = calculate_muse_dflash2_budget(max_kv_slots_, max_batch_size_, load_opts);
    const size_t arena_bytes = calculate_muse_dflash2_arena_bytes(max_batch_size_);
    const size_t precommit_bytes = calculate_muse_dflash2_precommit_bytes(max_batch_size_);

    StartupTimer pool_timer;
    resize_kv_slots(max_kv_slots_, stream);

    arena_ = std::make_unique<Arena>(arena_bytes);

    max_precommit_tokens_ = max_batch_size_ * kMuseDFlash2BlockSize;
    precommit_gemm_ws_bytes_ = kMuseDFlash2PrecommitGemmWsBytes;
    precommit_pool_.allocate(precommit_bytes);

    ArenaPlanner pc_plan(precommit_bytes, kArenaAlignment);
    const size_t off_staging =
        pc_plan.allocate(muse_df_bf16_bytes(max_precommit_tokens_ * kMuseDFlash2PrecommitKvPerTokenElems));
    const size_t off_ctx =
        pc_plan.allocate(muse_df_bf16_bytes(max_precommit_tokens_ * kMuseDFlash2Hidden));
    const size_t off_kv =
        pc_plan.allocate(muse_df_bf16_bytes(max_precommit_tokens_ * kMuseDFlash2KvFusedRows));
    const size_t off_ws = pc_plan.allocate(precommit_gemm_ws_bytes_);

    precomputed_kv_staging_ = reinterpret_cast<q4::BF16*>(precommit_pool_.data() + off_staging);
    precommit_ctx_hidden_ = reinterpret_cast<q4::BF16*>(precommit_pool_.data() + off_ctx);
    precommit_kv_proj_out_ = reinterpret_cast<q4::BF16*>(precommit_pool_.data() + off_kv);
    precommit_gemm_ws_ = static_cast<void*>(precommit_pool_.data() + off_ws);

    Q4_CHECK(cudaStreamSynchronize(stream));

    load_profile_.pool_alloc_ms += pool_timer.elapsed_ms();
    load_profile_.total_ms = timer.elapsed_ms();
}

MuseDFlash2Model::~MuseDFlash2Model() = default;

void MuseDFlash2Model::resize_kv_slots(size_t slots, cudaStream_t stream) {
    kv_cache_pool_.reset();
    k_cache_ = v_cache_ = nullptr;
    max_kv_slots_ = slots;
    budget_.kv_cache_bytes = 0;
    if (!slots) return;
    // Single contiguous RAII KV allocation holding K then V ([max_kv_slots, 5, 8, 2048, 128] each).
    const size_t kv_half_bytes =
        round_up(max_kv_slots_ * kMuseDFlash2KvHalfSlotElems * sizeof(q4::BF16), kArenaAlignment);
    const size_t kv_total_bytes = kv_half_bytes * 2u;
    kv_cache_pool_.allocate(kv_total_bytes);
    k_cache_ = reinterpret_cast<q4::BF16*>(kv_cache_pool_.data());
    v_cache_ = reinterpret_cast<q4::BF16*>(kv_cache_pool_.data() + kv_half_bytes);
    Q4_CHECK(cudaMemsetAsync(kv_cache_pool_.data(), 0, kv_total_bytes, stream));
    budget_.kv_cache_bytes = kv_total_bytes;
}

void MuseDFlash2Model::reset_kv_slot(int kv_slot, cudaStream_t stream) {
    if (kv_slot < 0 || static_cast<size_t>(kv_slot) >= max_kv_slots_) {
        throw std::out_of_range("MuseDFlash2Model::reset_kv_slot: slot out of range");
    }
    const size_t half_bytes = kMuseDFlash2KvHalfSlotElems * sizeof(q4::BF16);
    const size_t off = static_cast<size_t>(kv_slot) * kMuseDFlash2KvHalfSlotElems;
    Q4_CHECK(cudaMemsetAsync(k_cache_ + off, 0, half_bytes, stream));
    Q4_CHECK(cudaMemsetAsync(v_cache_ + off, 0, half_bytes, stream));
}

void MuseDFlash2Model::copy_kv_slot(int src_slot, int dst_slot, cudaStream_t stream) {
    if (src_slot < 0 || static_cast<size_t>(src_slot) >= max_kv_slots_ ||
        dst_slot < 0 || static_cast<size_t>(dst_slot) >= max_kv_slots_) {
        throw std::out_of_range("MuseDFlash2Model::copy_kv_slot: slot out of range");
    }
    if (src_slot == dst_slot) return;
    const size_t half_bytes = kMuseDFlash2KvHalfSlotElems * sizeof(q4::BF16);
    const size_t src_off = static_cast<size_t>(src_slot) * kMuseDFlash2KvHalfSlotElems;
    const size_t dst_off = static_cast<size_t>(dst_slot) * kMuseDFlash2KvHalfSlotElems;
    Q4_CHECK(cudaMemcpyAsync(k_cache_ + dst_off, k_cache_ + src_off,
                             half_bytes, cudaMemcpyDeviceToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(v_cache_ + dst_off, v_cache_ + src_off,
                             half_bytes, cudaMemcpyDeviceToDevice, stream));
}

namespace {

template <typename LayerFn>
void run_context_kv_pipeline(const MuseDFlash2Weights& weights,
                             const __nv_bfloat16* aux_in,
                             q4::BF16* ctx_hidden,
                             q4::BF16* kv_proj_out,
                             void* gemm_ws,
                             size_t gemm_ws_bytes,
                             int num_rows,
                             bool fc_pdl_wait,
                             cudaStream_t stream,
                             LayerFn&& launch_layer) {
    nvfp4_gemm_w4a16(aux_in, to_nvfp4_view(weights.fc()), ctx_hidden, num_rows,
                     gemm_ws, gemm_ws_bytes, stream,
                     /*pdl_wait=*/fc_pdl_wait, /*pdl_trigger=*/true);
    muse_df_detail::muse_df_launch_pdl(
        dim3(static_cast<unsigned int>(num_rows)), dim3(416u), stream,
        muse_df_detail::muse_df_rms_norm_6656_kernel,
        ctx_hidden, weights.hidden_norm(), ctx_hidden, num_rows, kMuseDFlash2RmsEps);

    for (int l = 0; l < static_cast<int>(kMuseDFlash2Layers); ++l) {
        const auto& lw = weights.layer(static_cast<size_t>(l));
        nvfp4_gemm_w4a16(ctx_hidden, to_nvfp4_view(lw.kv_proj), kv_proj_out, num_rows,
                         gemm_ws, gemm_ws_bytes, stream,
                         /*pdl_wait=*/true, /*pdl_trigger=*/true);
        launch_layer(l, lw, kv_proj_out);
    }
}

} // namespace

void MuseDFlash2Model::commit_context_kv(const __nv_bfloat16* target_aux,
                                         int num_tokens,
                                         int kv_slot,
                                         int start_pos,
                                         cublasHandle_t blas,
                                         cudaStream_t stream) {
    (void)blas;
    if (num_tokens <= 0) return;
    if (target_aux == nullptr || kv_slot < 0 ||
        static_cast<size_t>(kv_slot) >= max_kv_slots_ || start_pos < 0) {
        throw std::invalid_argument("MuseDFlash2Model::commit_context_kv: invalid args");
    }

    int eff_tokens = num_tokens;
    int eff_start = start_pos;
    const __nv_bfloat16* eff_aux = target_aux;
    if (eff_tokens > static_cast<int>(kMuseDFlash2SlidingWindow)) {
        const int skip = eff_tokens - static_cast<int>(kMuseDFlash2SlidingWindow);
        eff_aux += static_cast<size_t>(skip) * kMuseDFlash2FcInDim;
        eff_start += skip;
        eff_tokens = static_cast<int>(kMuseDFlash2SlidingWindow);
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden = arena_->alloc<q4::BF16>(static_cast<size_t>(eff_tokens) * kMuseDFlash2Hidden);
    q4::BF16* kv_proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(eff_tokens) * kMuseDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kMuseDFlash2GemmWorkspaceBytes);

    run_context_kv_pipeline(
        *weights_, eff_aux, ctx_hidden, kv_proj_out, gemm_ws, kMuseDFlash2GemmWorkspaceBytes,
        eff_tokens, /*fc_pdl_wait=*/false, stream,
        [&](int l, const MuseDFlash2LayerWeights& lw, q4::BF16* kv_out) {
            muse_df_detail::muse_df_launch_pdl(
                dim3(static_cast<unsigned int>(eff_tokens), static_cast<unsigned int>(kMuseDFlash2KvHeads)),
                dim3(64u), stream,
                muse_df_detail::muse_df_commit_kv_scatter_kernel,
                kv_out, lw.k_norm, k_cache_, v_cache_,
                l, static_cast<int>(max_kv_slots_),
                eff_tokens, kv_slot, eff_start,
                static_cast<const int32_t*>(nullptr),
                static_cast<const int32_t*>(nullptr),
                static_cast<const int32_t*>(nullptr),
                kMuseDFlash2RmsEps);
        });
}

void MuseDFlash2Model::commit_context_kv_device(const __nv_bfloat16* target_aux,
                                                int max_tokens,
                                                const int32_t* num_tokens_dev,
                                                const int32_t* kv_slot_dev,
                                                const int32_t* start_pos_dev,
                                                cublasHandle_t blas,
                                                cudaStream_t stream) {
    (void)blas;
    if (target_aux == nullptr || num_tokens_dev == nullptr ||
        kv_slot_dev == nullptr || start_pos_dev == nullptr ||
        max_tokens < 1 || max_tokens > static_cast<int>(kMuseDFlash2BlockSize)) {
        throw std::invalid_argument("MuseDFlash2Model::commit_context_kv_device: invalid args");
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden = arena_->alloc<q4::BF16>(static_cast<size_t>(max_tokens) * kMuseDFlash2Hidden);
    q4::BF16* kv_proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(max_tokens) * kMuseDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kMuseDFlash2GemmWorkspaceBytes);

    run_context_kv_pipeline(
        *weights_, target_aux, ctx_hidden, kv_proj_out, gemm_ws, kMuseDFlash2GemmWorkspaceBytes,
        max_tokens, /*fc_pdl_wait=*/true, stream,
        [&](int l, const MuseDFlash2LayerWeights& lw, q4::BF16* kv_out) {
            muse_df_detail::muse_df_launch_pdl(
                dim3(static_cast<unsigned int>(max_tokens), static_cast<unsigned int>(kMuseDFlash2KvHeads)),
                dim3(64u), stream,
                muse_df_detail::muse_df_commit_kv_scatter_kernel,
                kv_out, lw.k_norm, k_cache_, v_cache_,
                l, static_cast<int>(max_kv_slots_),
                0, 0, 0,
                num_tokens_dev, kv_slot_dev, start_pos_dev,
                kMuseDFlash2RmsEps);
        });
}

void MuseDFlash2Model::commit_context_kv_batch_device(const __nv_bfloat16* step_major_target_aux,
                                                      int batch_size,
                                                      int max_steps,
                                                      const int32_t* num_tokens_dev,
                                                      const int32_t* kv_slots_dev,
                                                      const int32_t* start_pos_dev,
                                                      cublasHandle_t blas,
                                                      cudaStream_t stream) {
    (void)blas;
    if (step_major_target_aux == nullptr || kv_slots_dev == nullptr || start_pos_dev == nullptr ||
        batch_size < 1 || max_steps < 1) {
        throw std::invalid_argument("MuseDFlash2Model::commit_context_kv_batch_device: invalid args");
    }
    const int total_rows = batch_size * max_steps;
    if (total_rows > static_cast<int>(kMuseDFlash2SlidingWindow)) {
        throw std::invalid_argument("MuseDFlash2Model::commit_context_kv_batch_device: total_rows > 2048");
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden = arena_->alloc<q4::BF16>(static_cast<size_t>(total_rows) * kMuseDFlash2Hidden);
    q4::BF16* kv_proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(total_rows) * kMuseDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kMuseDFlash2GemmWorkspaceBytes);

    run_context_kv_pipeline(
        *weights_, step_major_target_aux, ctx_hidden, kv_proj_out, gemm_ws,
        kMuseDFlash2GemmWorkspaceBytes, total_rows, /*fc_pdl_wait=*/true, stream,
        [&](int l, const MuseDFlash2LayerWeights& lw, q4::BF16* kv_out) {
            muse_df_detail::muse_df_launch_pdl(
                dim3(static_cast<unsigned int>(total_rows), static_cast<unsigned int>(kMuseDFlash2KvHeads)),
                dim3(64u), stream,
                muse_df_detail::muse_df_commit_kv_scatter_batch_kernel,
                kv_out, lw.k_norm, k_cache_, v_cache_,
                l, static_cast<int>(max_kv_slots_),
                batch_size, max_steps,
                num_tokens_dev, kv_slots_dev, start_pos_dev,
                kMuseDFlash2RmsEps);
        });
}

void MuseDFlash2Model::precompute_context_kv(const __nv_bfloat16* aux_hidden_step_major,
                                             int batch_size,
                                             int block_size,
                                             const int32_t* start_pos_dev,
                                             cublasHandle_t blas,
                                             cudaStream_t stream) {
    (void)blas;
    if (aux_hidden_step_major == nullptr || start_pos_dev == nullptr ||
        batch_size < 1 || block_size < 1 || block_size > static_cast<int>(kMuseDFlash2BlockSize)) {
        throw std::invalid_argument("MuseDFlash2Model::precompute_context_kv: invalid args");
    }
    const int total_rows = batch_size * block_size;
    if (static_cast<size_t>(total_rows) > max_precommit_tokens_) {
        throw std::invalid_argument("MuseDFlash2Model::precompute_context_kv: exceeds precommit capacity");
    }

    // Uses dedicated persistent precommit buffers exclusively (ZERO arena_ access!).
    run_context_kv_pipeline(
        *weights_, aux_hidden_step_major, precommit_ctx_hidden_, precommit_kv_proj_out_,
        precommit_gemm_ws_, precommit_gemm_ws_bytes_, total_rows, /*fc_pdl_wait=*/false, stream,
        [&](int l, const MuseDFlash2LayerWeights& lw, q4::BF16* kv_out) {
            muse_df_detail::muse_df_launch_pdl(
                dim3(static_cast<unsigned int>(total_rows), static_cast<unsigned int>(kMuseDFlash2KvHeads)),
                dim3(64u), stream,
                muse_df_detail::muse_df_precompute_kv_stage_kernel,
                kv_out, lw.k_norm, precomputed_kv_staging_,
                l, batch_size, block_size, start_pos_dev, kMuseDFlash2RmsEps);
        });
}

void MuseDFlash2Model::scatter_precomputed_kv_device(int batch_size,
                                                     int block_size,
                                                     const int32_t* num_tokens_dev,
                                                     const int32_t* kv_slots_dev,
                                                     const int32_t* start_pos_dev,
                                                     cudaStream_t stream) {
    if (kv_slots_dev == nullptr || start_pos_dev == nullptr ||
        batch_size < 1 || block_size < 1 || block_size > static_cast<int>(kMuseDFlash2BlockSize)) {
        throw std::invalid_argument("MuseDFlash2Model::scatter_precomputed_kv_device: invalid args");
    }
    const int total_rows = batch_size * block_size;
    if (static_cast<size_t>(total_rows) > max_precommit_tokens_) {
        throw std::invalid_argument("MuseDFlash2Model::scatter_precomputed_kv_device: exceeds capacity");
    }
    muse_df_detail::muse_df_launch_pdl(
        dim3(static_cast<unsigned int>(total_rows), static_cast<unsigned int>(kMuseDFlash2Layers)),
        dim3(256u), stream,
        muse_df_detail::muse_df_scatter_precomputed_kv_kernel,
        precomputed_kv_staging_, k_cache_, v_cache_,
        static_cast<int>(max_kv_slots_), batch_size, block_size,
        num_tokens_dev, kv_slots_dev, start_pos_dev);
}

void MuseDFlash2Model::precompute_context_kv_ragged(const __nv_bfloat16* aux_hidden_ragged,
                                                    int total_tokens,
                                                    int batch_size,
                                                    const int32_t* cu_seqlens_q_dev,
                                                    const int32_t* seq_ids_dev,
                                                    const int32_t* start_pos_dev,
                                                    cublasHandle_t blas,
                                                    cudaStream_t stream) {
    (void)blas;
    if (aux_hidden_ragged == nullptr || cu_seqlens_q_dev == nullptr ||
        seq_ids_dev == nullptr || start_pos_dev == nullptr ||
        total_tokens < 1 || batch_size < 1 ||
        static_cast<size_t>(total_tokens) > max_precommit_tokens_) {
        throw std::invalid_argument("MuseDFlash2Model::precompute_context_kv_ragged: invalid args");
    }

    run_context_kv_pipeline(
        *weights_, aux_hidden_ragged, precommit_ctx_hidden_, precommit_kv_proj_out_,
        precommit_gemm_ws_, precommit_gemm_ws_bytes_, total_tokens, /*fc_pdl_wait=*/false, stream,
        [&](int l, const MuseDFlash2LayerWeights& lw, q4::BF16* kv_out) {
            muse_df_detail::muse_df_launch_pdl(
                dim3(static_cast<unsigned int>(total_tokens), static_cast<unsigned int>(kMuseDFlash2KvHeads)),
                dim3(64u), stream,
                muse_df_detail::muse_df_precompute_kv_stage_ragged_kernel,
                kv_out, lw.k_norm, precomputed_kv_staging_,
                l, total_tokens, batch_size, cu_seqlens_q_dev, seq_ids_dev,
                start_pos_dev, kMuseDFlash2RmsEps);
        });
}

void MuseDFlash2Model::scatter_precomputed_kv_ragged_device(int total_tokens,
                                                            int batch_size,
                                                            const int32_t* cu_seqlens_q_dev,
                                                            const int32_t* seq_ids_dev,
                                                            const int32_t* num_tokens_dev,
                                                            const int32_t* kv_slots_dev,
                                                            const int32_t* start_pos_dev,
                                                            cudaStream_t stream) {
    if (cu_seqlens_q_dev == nullptr || seq_ids_dev == nullptr ||
        kv_slots_dev == nullptr || start_pos_dev == nullptr ||
        total_tokens < 1 || batch_size < 1 ||
        static_cast<size_t>(total_tokens) > max_precommit_tokens_) {
        throw std::invalid_argument("MuseDFlash2Model::scatter_precomputed_kv_ragged_device: invalid args");
    }
    muse_df_detail::muse_df_launch_pdl(
        dim3(static_cast<unsigned int>(total_tokens), static_cast<unsigned int>(kMuseDFlash2Layers)),
        dim3(256u), stream,
        muse_df_detail::muse_df_scatter_precomputed_kv_ragged_kernel,
        precomputed_kv_staging_, k_cache_, v_cache_,
        static_cast<int>(max_kv_slots_), total_tokens, batch_size,
        cu_seqlens_q_dev, seq_ids_dev, num_tokens_dev, kv_slots_dev, start_pos_dev);
}

void MuseDFlash2Model::commit_context_kv_ragged_device(const __nv_bfloat16* aux_hidden_ragged,
                                                       int total_tokens,
                                                       int batch_size,
                                                       const int32_t* cu_seqlens_q_dev,
                                                       const int32_t* seq_ids_dev,
                                                       const int32_t* num_tokens_dev,
                                                       const int32_t* kv_slots_dev,
                                                       const int32_t* start_pos_dev,
                                                       cublasHandle_t blas,
                                                       cudaStream_t stream) {
    (void)blas;
    if (aux_hidden_ragged == nullptr || cu_seqlens_q_dev == nullptr ||
        seq_ids_dev == nullptr || kv_slots_dev == nullptr || start_pos_dev == nullptr ||
        total_tokens < 1 || batch_size < 1 ||
        total_tokens > static_cast<int>(kMuseDFlash2SlidingWindow)) {
        throw std::invalid_argument("MuseDFlash2Model::commit_context_kv_ragged_device: invalid args");
    }

    auto scope = arena_->scope();
    q4::BF16* ctx_hidden = arena_->alloc<q4::BF16>(static_cast<size_t>(total_tokens) * kMuseDFlash2Hidden);
    q4::BF16* kv_proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(total_tokens) * kMuseDFlash2KvFusedRows);
    void* gemm_ws = arena_->alloc_bytes(kMuseDFlash2GemmWorkspaceBytes);

    run_context_kv_pipeline(
        *weights_, aux_hidden_ragged, ctx_hidden, kv_proj_out, gemm_ws,
        kMuseDFlash2GemmWorkspaceBytes, total_tokens, /*fc_pdl_wait=*/true, stream,
        [&](int l, const MuseDFlash2LayerWeights& lw, q4::BF16* kv_out) {
            muse_df_detail::muse_df_launch_pdl(
                dim3(static_cast<unsigned int>(total_tokens), static_cast<unsigned int>(kMuseDFlash2KvHeads)),
                dim3(64u), stream,
                muse_df_detail::muse_df_commit_kv_scatter_ragged_kernel,
                kv_out, lw.k_norm, k_cache_, v_cache_,
                l, static_cast<int>(max_kv_slots_), total_tokens, batch_size,
                cu_seqlens_q_dev, seq_ids_dev, num_tokens_dev, kv_slots_dev,
                start_pos_dev, kMuseDFlash2RmsEps);
        });
}

void MuseDFlash2Model::draft_block(const MuseDFlash2DraftParams& params,
                                   cublasHandle_t blas,
                                   cudaStream_t stream) {
    if (blas == nullptr ||
        params.target_embed_tokens.data == nullptr ||
        params.target_embed_tokens.scale == nullptr ||
        params.target_lm_head.data == nullptr ||
        params.target_lm_head.scale == nullptr ||
        params.anchor_token_ids == nullptr ||
        params.kv_slots == nullptr ||
        params.prefix_lens == nullptr ||
        params.out_draft_tokens == nullptr ||
        params.batch_size < 1 || static_cast<size_t>(params.batch_size) > max_batch_size_ ||
        params.block_size < 2 || params.block_size > static_cast<int>(kMuseDFlash2BlockSize)) {
        throw std::invalid_argument("MuseDFlash2Model::draft_block: invalid parameters");
    }

    const int B = params.batch_size;
    const int blk = params.block_size;
    const int M = B * blk;
    const int gamma = blk - 1;
    const int G_rows = B * gamma;
    const int split_k = muse_df_attn_split_k(B);
    const int num_sms = (params.num_sms > 0) ? params.num_sms : kSm120DefaultSms;

    auto scope = arena_->scope();
    int32_t* block_tok_ids = arena_->alloc<int32_t>(static_cast<size_t>(M));
    q4::BF16* x = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2Hidden);
    q4::BF16* h = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2Hidden);
    q4::BF16* h_in = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2Hidden);
    q4::BF16* conv_delta = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2ConvProjRows);
    q4::BF16* qkv_raw = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2QkvRows);
    q4::BF16* q_rot = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2QRows);
    q4::BF16* k_rot = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2KvRows);
    q4::BF16* v_self = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2KvRows);
    q4::BF16* attn_out = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2QRows);
    q4::BF16* proj_out = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2Hidden);

    float* partial_acc = arena_->alloc<float>(
        static_cast<size_t>(M) * kMuseDFlash2QHeads * static_cast<size_t>(split_k) * kMuseDFlash2HeadDim);
    float* partial_m = arena_->alloc<float>(
        static_cast<size_t>(M) * kMuseDFlash2QHeads * static_cast<size_t>(split_k));
    float* partial_l = arena_->alloc<float>(
        static_cast<size_t>(M) * kMuseDFlash2QHeads * static_cast<size_t>(split_k));

    q4::BF16* mlp_gate_up = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2GateUpRows);
    q4::BF16* mlp_mid = arena_->alloc<q4::BF16>(static_cast<size_t>(M) * kMuseDFlash2Intermediate);
    q4::BF16* pred_hidden_alloc =
        (B > 1) ? arena_->alloc<q4::BF16>(static_cast<size_t>(G_rows) * kMuseDFlash2Hidden) : nullptr;
    q4::BF16* hp = arena_->alloc<q4::BF16>(static_cast<size_t>(G_rows) * kMuseDFlash2SelectorRank);
    float* unary_vals = arena_->alloc<float>(static_cast<size_t>(G_rows) * kMuseDFlash2SelectorTopK);
    int32_t* cand_ids = params.out_cand_ids
                            ? params.out_cand_ids
                            : arena_->alloc<int32_t>(static_cast<size_t>(G_rows) * kMuseDFlash2SelectorTopK);

    const size_t lm_ws = nvfp4_lm_head_workspace_bytes(
        static_cast<size_t>(std::min(G_rows, kNvfp4LmHeadMaxBatchM)),
        kMuseDFlash2Vocab,
        kMuseDFlash2SelectorTopK,
        num_sms);
    const size_t mlp_w4a4_ws = nvfp4_mlp_w4a4_workspace_bytes(
        static_cast<size_t>(M),
        kMuseDFlash2Hidden,
        kMuseDFlash2Intermediate,
        kNvfp4LtDefaultWorkspaceBytes);
    const size_t shared_ws_bytes = std::max({kMuseDFlash2GemmWorkspaceBytes, lm_ws, mlp_w4a4_ws});
    void* shared_ws = arena_->alloc_bytes(shared_ws_bytes);
    void* aux_ws = arena_->alloc_bytes(size_t{256} << 10);

    // 1. Build [anchor_b, MASK, ..., MASK] IDs -> raw W4A16 NVFP4 embed_tokens lookup (NO embed_norm!)
    //    -> Layer 0 input_layernorm (PDL-chained).
    muse_df_detail::muse_df_launch_pdl(
        dim3(1u), dim3(256u), stream,
        muse_df_detail::muse_df_build_block_token_ids_kernel,
        params.anchor_token_ids, block_tok_ids, B, blk, kMuseDFlash2MaskTokenId);
    nvfp4_embed_tokens_gather(
        block_tok_ids, params.target_embed_tokens, x, M, params.embed_scale,
        stream, /*pdl_trigger=*/true);
    muse_df_detail::muse_df_launch_pdl(
        dim3(static_cast<unsigned int>(M)), dim3(416u), stream,
        muse_df_detail::muse_df_rms_norm_6656_kernel,
        x, weights_->layer(0).input_layernorm, h, M, kMuseDFlash2RmsEps);

    q4::BF16* final_hidden = params.out_final_hidden ? params.out_final_hidden : h;
    const bool use_mlp_w4a4 =
        (blk == static_cast<int>(kMuseDFlash2BlockSize)) && uses_mlp_w4a4(B);

    const auto conv_res_norm = (B == 1 && blk == 16)
        ? muse_df_detail::muse_df_grouped_conv_residual_rmsnorm_w4_kernel
        : muse_df_detail::muse_df_grouped_conv_residual_rmsnorm_kernel;

    // Reuse selector scratch for one FP32 sin/cos table across all five layers.
    // At most 128 rows * 64 pairs * 8 bytes, dead before the selector fork.
    const bool cache_rope = blk == 16 && (B == 4 || B == 8);
    const bool use_split_proj = use_mlp_w4a4 && (B == 4 || B == 8);
    if (cache_rope) {
        muse_df_detail::muse_df_prepare_rope_w4(params.prefix_lens, aux_ws, M, blk, stream);
    }

    // 2. 5x Muse DFlash2-16 Sliding-Window Decoder Layers
    //    Attention linears (qkv/o) stay W4A16; MLP uses draft_mlp_dyn_tok W4A4 when M >= min_m.
    for (int l = 0; l < static_cast<int>(kMuseDFlash2Layers); ++l) {
        const auto& lw = weights_->layer(static_cast<size_t>(l));

        // 2a. Attention Grouped Dynamic Conv (side=0, block-local causal)
        if (use_split_proj) {
            muse_df_detail::muse_df_w4_conv_proj(
                h, lw.attn_conv_proj, conv_delta, M, shared_ws, stream);
        } else {
            gemm_bf16_pdl(blas, h, lw.attn_conv_proj, conv_delta,
                          M, static_cast<int>(kMuseDFlash2ConvProjRows), static_cast<int>(kMuseDFlash2Hidden),
                          shared_ws, kMuseDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
        }
        muse_df_detail::muse_df_launch_pdl(
            dim3(13u, static_cast<unsigned int>(M)), dim3(64u), stream,
            muse_df_detail::muse_df_grouped_conv_in_sm120_kernel,
            h, conv_delta, lw.attn_conv_base, h_in, blk);

        // 2b. Fused QKV W4A16 NVFP4 projection [M, 6144] + QK-Norm + NeoX RoPE (theta=500000)
        nvfp4_gemm_w4a16(h_in, to_nvfp4_view(lw.qkv_proj), qkv_raw, M,
                         shared_ws, kMuseDFlash2GemmWorkspaceBytes, stream,
                         /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
        if (cache_rope) {
            muse_df_detail::muse_df_qkv_w4(
                qkv_raw, lw.q_norm, lw.k_norm, aux_ws, q_rot, k_rot, v_self,
                M, kMuseDFlash2RmsEps, stream);
        } else {
            muse_df_detail::muse_df_launch_pdl(
                dim3(static_cast<unsigned int>(M),
                     static_cast<unsigned int>(kMuseDFlash2QHeads + 2u * kMuseDFlash2KvHeads)),
                dim3(64u), stream,
                muse_df_detail::muse_df_qkv_norm_rope_kernel,
                qkv_raw, lw.q_norm, lw.k_norm, params.prefix_lens,
                q_rot, k_rot, v_self, M, blk, kMuseDFlash2RmsEps);
        }

        // 2c. SM120 Tensor-Core Sliding-Window GQA (Q=32, KV=8, GQA 4:1, D=128, W=2048, Split-K)
        muse_df_detail::muse_df_launch_gqa_w3(
            q_rot, k_rot, v_self, k_cache_, v_cache_,
            params.kv_slots, params.prefix_lens, params.kv_valid_starts,
            partial_acc, partial_m, partial_l, attn_out,
            l, B, blk, split_k, params.is_causal, stream);

        // 2d. o_proj W4A16 NVFP4 + Fused Attention Conv(side=1) + Residual + post_attention_layernorm
        nvfp4_gemm_w4a16(attn_out, to_nvfp4_view(lw.o_proj), proj_out, M,
                         shared_ws, kMuseDFlash2GemmWorkspaceBytes, stream,
                         /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
        muse_df_detail::muse_df_launch_pdl(
            dim3(static_cast<unsigned int>(M)), dim3(416u), stream,
            conv_res_norm,
            proj_out, conv_delta, lw.attn_conv_base, x,
            lw.post_attention_layernorm, h,
            M, blk, /*write_residual=*/true, kMuseDFlash2RmsEps);

        // 2e. MLP Grouped Dynamic Conv (side=0)
        if (use_split_proj) {
            muse_df_detail::muse_df_w4_conv_proj(
                h, lw.mlp_conv_proj, conv_delta, M, shared_ws, stream);
        } else {
            gemm_bf16_pdl(blas, h, lw.mlp_conv_proj, conv_delta,
                          M, static_cast<int>(kMuseDFlash2ConvProjRows), static_cast<int>(kMuseDFlash2Hidden),
                          shared_ws, kMuseDFlash2GemmWorkspaceBytes, stream,
                          /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
        }

        // 2f. Fused Gate+Up + SwiGLU + Down + Fused MLP Conv(side=1) + Res + Next/Final Norm
        const bool is_last = (l + 1 == static_cast<int>(kMuseDFlash2Layers));
        const q4::BF16* next_norm =
            is_last ? weights_->norm() : weights_->layer(static_cast<size_t>(l + 1)).input_layernorm;
        q4::BF16* next_h = is_last ? final_hidden : h;

        if (use_mlp_w4a4) {
            // The attention input is dead. Its 2*H bytes per token hold packed
            // activations, linear or padded swizzled SF, and FP32 row scales.
            constexpr size_t hidden = kMuseDFlash2Hidden;
            constexpr auto mode = Nvfp4ActScaleMode::DynamicPerToken;
            auto* fp4 = reinterpret_cast<uint8_t*>(h_in);
            auto* sf = fp4 + M * (hidden / 2);
            const bool swizzled = M > 32;
            const size_t sf_bytes = swizzled ? nvfp4_swizzled_sf_size(M, hidden)
                                              : M * kMuseDFlash2ConvGroups;
            auto* row_scale = reinterpret_cast<float*>(sf + sf_bytes);
            muse_df_detail::muse_df_launch_conv_in_to_nvfp4(
                h, conv_delta, lw.mlp_conv_base, fp4, sf, row_scale, M, blk, stream);
            nvfp4_mlp_w4a4_fused_prequant(
                fp4, sf, swizzled, row_scale, 0.0f, mode, mode,
                to_nvfp4_view(lw.mlp_gate_up_proj), to_nvfp4_view(lw.mlp_down_proj),
                proj_out, M, shared_ws, shared_ws_bytes, stream,
                /*bf16_round_before_swiglu=*/true, /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
        } else {
            muse_df_detail::muse_df_launch_pdl(
                dim3(13u, static_cast<unsigned int>(M)), dim3(64u), stream,
                muse_df_detail::muse_df_grouped_conv_in_sm120_kernel,
                h, conv_delta, lw.mlp_conv_base, h_in, blk);
            nvfp4_gemm_w4a16(h_in, to_nvfp4_view(lw.mlp_gate_up_proj), mlp_gate_up, M,
                             shared_ws, kMuseDFlash2GemmWorkspaceBytes, stream,
                             /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
            fused_swiglu_bf16(mlp_gate_up, mlp_mid, M, static_cast<int>(kMuseDFlash2Intermediate),
                              stream, /*pdl_wait=*/true, /*pdl_trigger=*/true);
            nvfp4_gemm_w4a16(mlp_mid, to_nvfp4_view(lw.mlp_down_proj), proj_out, M,
                             shared_ws, kMuseDFlash2GemmWorkspaceBytes, stream,
                             /*pdl_wait=*/true, /*pdl_trigger=*/true, num_sms);
        }
        muse_df_detail::muse_df_launch_pdl(
            dim3(static_cast<unsigned int>(M)), dim3(416u), stream,
            conv_res_norm,
            proj_out, conv_delta, lw.mlp_conv_base, x,
            next_norm, next_h,
            M, blk, /*write_residual=*/!is_last, kMuseDFlash2RmsEps);
    }

    // 3. Prediction row extraction (slots 1..block_size-1; zero-copy when B == 1)
    const q4::BF16* pred_hidden = nullptr;
    if (B == 1) {
        pred_hidden = final_hidden + kMuseDFlash2Hidden;
    } else {
        muse_df_detail::muse_df_launch_pdl(
            dim3(static_cast<unsigned int>(G_rows)), dim3(416u), stream,
            muse_df_detail::muse_df_extract_pred_hidden_kernel,
            final_hidden, pred_hidden_alloc, B, blk);
        pred_hidden = pred_hidden_alloc;
    }

    // 4. Optional dual-stream overlap: fork selector_hidden_proj on aux_stream concurrently with lm_head
    // Serialize B=2 to avoid head contention and B=8 to use the faster 2x60 projection.
    const bool use_aux_overlap = (!(blk == 16 && (B == 2 || B == 8)) &&
                                  params.aux_stream != nullptr &&
                                  params.aux_blas != nullptr &&
                                  params.fork_event != nullptr &&
                                  params.join_event != nullptr);
    if (use_aux_overlap) {
        Q4_CHECK(cudaEventRecord(params.fork_event, stream));
        Q4_CHECK(cudaStreamWaitEvent(params.aux_stream, params.fork_event, 0));
        gemm_bf16(params.aux_blas, pred_hidden, weights_->selector_hidden_proj(), hp,
                  G_rows, static_cast<int>(kMuseDFlash2SelectorRank), static_cast<int>(kMuseDFlash2Hidden),
                  aux_ws, size_t{256} << 10, params.aux_stream, num_sms);
        Q4_CHECK(cudaEventRecord(params.join_event, params.aux_stream));
    }

    // 5. Fused W4A16 NVFP4 LM Head Top-16 (RAW target lm_head: output_multiplier=1.0, softcap=0.0!)
    for (int off = 0; off < G_rows; off += kNvfp4LmHeadMaxBatchM) {
        const int chunk_m = std::min(kNvfp4LmHeadMaxBatchM, G_rows - off);
        nvfp4_lm_head_topk(
            pred_hidden + static_cast<size_t>(off) * kMuseDFlash2Hidden,
            params.target_lm_head,
            unary_vals + static_cast<size_t>(off) * kMuseDFlash2SelectorTopK,
            cand_ids + static_cast<size_t>(off) * kMuseDFlash2SelectorTopK,
            chunk_m,
            static_cast<int>(kMuseDFlash2SelectorTopK),
            params.lm_head_epilogue,
            shared_ws,
            shared_ws_bytes,
            stream,
            /*pdl_wait=*/(off == 0),
            num_sms);
    }

    // 6. Low-Rank Candidate Path Selector (R = 256, K = 16, gamma <= 15)
    if (use_aux_overlap) {
        Q4_CHECK(cudaStreamWaitEvent(stream, params.join_event, 0));
    } else if (B == 8 && blk == 16) {
        // Keep both 60-row halves on the small-M tensor-core path.
        for (int row : {0, 60}) {
            gemm_bf16_pdl(blas, pred_hidden + row * kMuseDFlash2Hidden,
                          weights_->selector_hidden_proj(), hp + row * kMuseDFlash2SelectorRank,
                          60, static_cast<int>(kMuseDFlash2SelectorRank), static_cast<int>(kMuseDFlash2Hidden),
                          aux_ws, size_t{256} << 10, stream,
                          /*pdl_wait=*/false, /*pdl_trigger=*/row == 60, num_sms);
        }
    } else {
        gemm_bf16_pdl(blas, pred_hidden, weights_->selector_hidden_proj(), hp,
                      G_rows, static_cast<int>(kMuseDFlash2SelectorRank), static_cast<int>(kMuseDFlash2Hidden),
                      aux_ws, size_t{256} << 10, stream,
                      /*pdl_wait=*/false, /*pdl_trigger=*/true, num_sms);
    }

    muse_df_detail::muse_df_launch_pdl(
        dim3(static_cast<unsigned int>(B)), dim3(256u), stream,
        muse_df_detail::muse_df_candidate_selector_kernel,
        hp, cand_ids, unary_vals,
        weights_->selector_pred_codebook(), weights_->selector_succ_codebook(),
        params.anchor_token_ids,
        params.greedy, params.temperatures, params.top_ps, params.selector_uniforms,
        params.out_draft_tokens, params.out_draft_probs, params.out_expected_accept,
        B, gamma);
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
