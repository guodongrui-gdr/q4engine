#include "engine/models/qwen4/cuda_backend_internal.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

#include <cuda_runtime.h>
#include "engine/ops/gemm.hpp"
#include "engine/ops/sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace q4::engine {

namespace {

inline int clamp_ragged_dflash_blk(int blk, size_t max_fit) noexcept {
    if (blk <= 1 || max_fit <= 1u) return 1;
    const int c = std::min(
        blk, static_cast<int>(std::min<size_t>(max_fit, kEngineDFlash2MaxBlockSize)));
    if (c >= 8) return 8;
    if (c >= 4) return 4;
    if (c >= 2) return 2;
    return 1;
}

} // namespace

RaggedBatchPlan Q4EngineBackend::worker_plan_ragged_dflash(
    const WorkerContext& ctx,
    int block_size,
    std::span<const DFlashAdaptiveController* const> lanes,
    bool stochastic) const {
    const int max_m = stochastic ? std::min<int>(32, kLmHeadMaxBatchM) : 32;
    if (DFlashAdaptiveController::should_trigger_stoch_batch_fallback(
            block_size, lanes, ctx.gate_stoch_batch, stochastic, ctx.df_adaptive_cfg)) {
        RaggedBatchPlan bypass{};
        bypass.all_bypass = true;
        return bypass;
    }
    return DFlashAdaptiveController::select_ragged_lane_block_sizes(block_size, lanes, max_m);
}

bool Q4EngineBackend::worker_try_hybrid_spec_dflash_draft(
    const WorkerContext& ctx,
    const std::shared_ptr<RequestState>& rs,
    int target_blk,
    bool allow_downsize_to_4,
    int& out_blk) {
    out_blk = 0;
    // A deterministic suffix proposal has no per-slot neural q distribution.
    if (!ctx.df_hybrid_spec_active || !rs || !rs->use_greedy || !rs->spec_drafter || target_blk < 2) {
        return false;
    }
    const size_t max_k = std::min<size_t>(static_cast<size_t>(target_blk - 1),
                                          kSpecExtMaxDraftLen);
    if (max_k == 0u) return false;
    const DraftProposalExt prop = rs->spec_drafter->propose_ext(max_k);
    if (prop.source == DraftSource::None || prop.count == 0u) {
        return false;
    }
    const int chosen_blk =
        select_dflash_hybrid_spec_block_size(target_blk, prop.count, allow_downsize_to_4);
    if (chosen_blk < 2) {
        return false;
    }
    const int chosen_k = chosen_blk - 1;
    std::copy_n(prop.tokens.data(), static_cast<size_t>(chosen_k), rs->dflash_drafts.data());
    rs->has_dflash_drafts = true;
    rs->has_dflash_tree_drafts = false;
    rs->dflash_num_drafts = chosen_k;
    rs->draft_from_ngram = true;
    rs->draft_source = prop.source;
    rs->dflash_last_expected_accept = static_cast<float>(chosen_k);
    out_blk = chosen_blk;
    {
        if (prop.source == DraftSource::ToolTemplate) {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.spec_tool_hits_total;
        }
    }
    return true;
}

bool Q4EngineBackend::worker_try_tree_mtp_draft_b1(
    WorkerContext& ctx,
    const std::shared_ptr<RequestState>& rs,
    std::span<const int64_t> shifted_toks,
    size_t start_pos,
    const q4::BF16* multi_hidden_in,
    int draft_steps,
    int32_t max_vis) {
    if (!cfg_.enable_tree_mtp || !engine_->mtp_enabled() ||
        ctx.active_map.size() != 1u || rs->penalties_active) {
        return false;
    }
    const int configured_k = static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
    // 双分支贪心树必须能装进 8 行单并发普通逐词生成校验器。
    if (draft_steps < 1 || draft_steps > configured_k || shifted_toks.empty() ||
        (rs->use_greedy && draft_steps > 3)) {
        return false;
    }
    if (2u * static_cast<size_t>(draft_steps) > engine_->mtp_allocated_snapshot_slot_count()) {
        return false;
    }
    if (!rs->use_greedy && rs->base_sampling.temperature > 0.0f &&
        (rs->base_sampling.top_k <= 0 || rs->base_sampling.top_k > kMtpTreeMaxTopK)) {
        return false;
    }
    const size_t T = shifted_toks.size();
    const size_t seq_len_after = start_pos + T;
    const size_t max_p = std::max<size_t>(rs->pages.size(), 1u);
    if (max_p > step_buf_.max_pages || T > step_buf_.max_tokens) {
        return false;
    }
    const size_t tail_idx = seq_len_after / SessionGeometry::kPageTokens;
    if (draft_steps >= 2) {
        if (pad_state_slot_ == kInvalidStateSlot || pad_page_id_ == kInvalidPage ||
            rs->state_slot == pad_state_slot_) {
            return false;
        }
        const size_t end_idx =
            (seq_len_after + static_cast<size_t>(draft_steps)) / SessionGeometry::kPageTokens;
        if (tail_idx != end_idx || tail_idx >= rs->pages.size()) {
            return false;
        }
    }

    cudaStream_t s = engine_->primary_stream();

    for (size_t i = 0; i < T; ++i) {
        const size_t pos = start_pos + i;
        host_buf_.mtp_draft_token_ids.get()[i] = shifted_toks[i];
        host_buf_.positions.get()[i] = static_cast<int64_t>(pos);
        host_buf_.positions_i32.get()[i] = static_cast<int32_t>(pos);
        host_buf_.seq_ids.get()[i] = 0;
        host_buf_.visible_blocks.get()[i] = static_cast<int32_t>((pos + 1u) / 4u);
    }
    host_buf_.cu_seqlens_q.get()[0] = 0;
    host_buf_.cu_seqlens_q.get()[1] = static_cast<int32_t>(T);
    host_buf_.seq_lens.get()[0] = static_cast<int32_t>(seq_len_after);

    std::fill_n(host_buf_.block_table.get(), 2u * max_p, 0);
    if (!rs->pages.empty()) {
        std::copy_n(rs->pages.data(), rs->pages.size(), host_buf_.block_table.get());
        std::copy_n(rs->pages.data(), rs->pages.size(), host_buf_.block_table.get() + max_p);
        if (draft_steps >= 2) {
            host_buf_.block_table.get()[max_p + tail_idx] = static_cast<int32_t>(pad_page_id_);
        }
    }

    Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(), host_buf_.mtp_draft_token_ids.get(),
                             T * sizeof(int64_t), cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                             T * sizeof(int64_t), cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(), host_buf_.positions_i32.get(),
                             T * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                             T * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(), host_buf_.visible_blocks.get(),
                             T * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(), host_buf_.cu_seqlens_q.get(),
                             2u * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
    Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                             2u * max_p * sizeof(int32_t), cudaMemcpyHostToDevice, s));

    Q4Engine::MtpTreeDraftInputs tdin{};
    tdin.shifted_token_ids = step_buf_.mtp_draft_token_ids.get();
    tdin.positions = step_buf_.positions.get();
    tdin.positions_i32 = step_buf_.positions_i32.get();
    tdin.seq_ids = step_buf_.seq_ids.get();
    tdin.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
    tdin.seq_lens = step_buf_.seq_lens.get();
    tdin.visible_blocks = step_buf_.visible_blocks.get();
    tdin.block_table_a = step_buf_.block_table.get();
    tdin.block_table_b = step_buf_.block_table.get() + max_p;
    tdin.multi_hidden_in = multi_hidden_in;
    tdin.slot_main = rs->state_slot;
    tdin.slot_scratch = (draft_steps >= 2) ? pad_state_slot_ : kInvalidStateSlot;
    tdin.total_tokens = static_cast<int>(T);
    tdin.max_pages = static_cast<int>(max_p);
    tdin.max_visible_blocks = std::max(1, max_vis);
    tdin.draft_steps = draft_steps;
    tdin.is_2d_mrope = false;

    Q4Engine::MtpTreeDraftOutputs tdout{};
    tdout.draft_tokens_a = step_buf_.mtp_draft_out.get();
    tdout.draft_tokens_b = step_buf_.mtp_draft_out.get() + static_cast<size_t>(draft_steps);
    engine_->mtp_sync_and_draft_tree_b1(tdin, tdout);
    mtp_b1_draft_bt_key_ = BlockTableLaneKey{};

    Q4_CHECK(cudaMemcpyAsync(host_buf_.mtp_draft_out.get(), step_buf_.mtp_draft_out.get(),
                             2u * static_cast<size_t>(draft_steps) * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, s));
    worker_sync_stream_profiled(s);
    std::copy_n(host_buf_.mtp_draft_out.get(), static_cast<size_t>(draft_steps),
                rs->mtp_drafts.data());
    std::copy_n(host_buf_.mtp_draft_out.get() + static_cast<size_t>(draft_steps),
                static_cast<size_t>(draft_steps), rs->mtp_tree_drafts_b.data());
    rs->num_drafts = draft_steps;
    rs->has_mtp_drafts = true;
    rs->has_tree_drafts = true;
    rs->draft_from_ngram = false;
    rs->draft_source = DraftSource::None;
    return true;
}

bool Q4EngineBackend::worker_run_mixed_mtp_step(
    WorkerContext& ctx,
    const MixedMtpPolicyInput& mix_mtp_policy,
    size_t min_ready_k) {
    if (!should_use_mixed_mtp(mix_mtp_policy)) {
        return false;
    }
    SessionPool& pool = engine_->sessions();
    const size_t B_d = ctx.mix_dec_reqs.size();
    const size_t B_p = ctx.mix_pf_reqs.size();
    const size_t B_all = B_d + B_p;
    const size_t K = min_ready_k;
    try {
        worker_flush_all_pending_mtp_drafts(ctx);
        ctx.mix_mtp_dec_descs.resize(B_d);
        ctx.mix_pf_descs.resize(B_p);
        ctx.ple_priors.resize(B_all);
        ctx.next_ple_priors.resize(B_all);
        for (size_t d = 0; d < B_d; ++d) {
            const auto& rs = ctx.mix_dec_reqs[d];
            ++rs->summary.scheduler_steps;
            ctx.mix_mtp_dec_descs[d] = MtpVerifyLaneDesc{
                *rs->pending_tok,
                std::span<const int32_t>(rs->mtp_drafts.data(), K),
                rs->next_decode_pos,
                rs->state_slot,
                rs->pages,
                rs->ple_prior};
            ctx.ple_priors[d] = rs->ple_prior;
            ctx.next_ple_priors[d] = rs->ple_prior;
        }
        for (size_t p = 0; p < B_p; ++p) {
            const auto& item = ctx.mix_pf_items[p];
            const auto& rs = ctx.mix_pf_reqs[p];
            ++rs->summary.scheduler_steps;
            ctx.mix_pf_descs[p] = MixedPrefillSeqDesc{
                rs->req.prompt_ids,
                item.start_pos,
                item.num_tokens,
                item.is_last_prefill_chunk,
                rs->state_slot,
                rs->pages,
                rs->has_valid_state};
            ctx.ple_priors[B_d + p] = rs->ple_prior;
            ctx.next_ple_priors[B_d + p] = rs->ple_prior;
        }

        pack_mixed_mtp_batch_inputs(
            ctx.mix_mtp_dec_descs, K, ctx.mix_pf_descs, step_buf_.max_pages, ctx.mix_mtp_pack,
            step_buf_.max_batch, step_buf_.max_tokens);

        const size_t M_d = static_cast<size_t>(ctx.mix_mtp_pack.decode_tokens);
        const size_t M_p = static_cast<size_t>(ctx.mix_mtp_pack.prefill_tokens);
        const size_t M_all = static_cast<size_t>(ctx.mix_mtp_pack.total_tokens);
        const size_t E_emit = static_cast<size_t>(ctx.mix_mtp_pack.num_emit_seqs);
        const size_t E_pf = static_cast<size_t>(ctx.mix_mtp_pack.num_prefill_emit);
        const size_t steps_d = K + 1u;
        cudaStream_t s = engine_->primary_stream();

        // 混合投机验证时的查表准备：解码段按步排布在 [0, M_d)，
        // 预填充段按序列排布在 [M_d, M_all)。
        {
            const q4::PleTable& ple_tbl = engine_->weights().ple_table();
            ctx.mix_mtp_ple_ids.resize(M_all * kPleHeads);
            std::array<int64_t, kMtpMaxDraftSteps + 1u> dec_seq_toks{};
            std::array<int64_t, (kMtpMaxDraftSteps + 1u) * kPleHeads> dec_seq_ids{};
            for (size_t b = 0; b < B_d; ++b) {
                for (size_t t = 0; t < steps_d; ++t) {
                    dec_seq_toks[t] = ctx.mix_mtp_pack.token_ids[t * B_d + b];
                }
                (void)ple_tbl.ids(
                    std::span<const int64_t>(dec_seq_toks.data(), steps_d),
                    std::span<int64_t>(dec_seq_ids.data(), steps_d * kPleHeads),
                    ctx.ple_priors[b]);
                for (size_t t = 0; t < steps_d; ++t) {
                    std::copy_n(dec_seq_ids.data() + t * kPleHeads, kPleHeads,
                                ctx.mix_mtp_ple_ids.data() + (t * B_d + b) * kPleHeads);
                }
            }
            for (size_t p = 0; p < B_p; ++p) {
                const size_t pf_off =
                    static_cast<size_t>(ctx.mix_mtp_pack.prefill_cu_seqlens_q[p]);
                const size_t pf_n =
                    static_cast<size_t>(ctx.mix_mtp_pack.prefill_cu_seqlens_q[p + 1u]) -
                    pf_off;
                ctx.next_ple_priors[B_d + p] = ple_tbl.ids(
                    std::span<const int64_t>(
                        ctx.mix_mtp_pack.token_ids.data() + M_d + pf_off, pf_n),
                    std::span<int64_t>(
                        ctx.mix_mtp_ple_ids.data() + (M_d + pf_off) * kPleHeads,
                        pf_n * kPleHeads),
                    ctx.ple_priors[B_d + p]);
            }
            const auto all_ple_ids =
                std::span<const int64_t>(ctx.mix_mtp_ple_ids.data(), M_all * kPleHeads);
            if (engine_->weights().ple_table_on_gpu()) {
                engine_->weights().stage_ple_ids_gpu_async(all_ple_ids, s);
            } else {
                PleStagingBuffer& staging = engine_->weights().ple_staging();
                const size_t raw_bytes = M_all * kPleEmbedDim;
                (void)ple_tbl.lookup(
                    all_ple_ids, std::span<std::uint8_t>(staging.host_raw(), raw_bytes));
                Q4_CHECK(cudaMemcpyAsync(staging.device_raw(), staging.host_raw(),
                                         raw_bytes, cudaMemcpyHostToDevice, s));
            }
        }

        // 将全部 15 个混合批主机到设备元数据数组合并为 1 次锁页连续缓冲区 DMA 拷贝。
        detail::MixedH2DSlabWriter slab3a{
            host_buf_.mixed_h2d_slab_host.get(),
            step_buf_.mixed_h2d_slab_dev.get(),
            host_buf_.mixed_h2d_slab_bytes,
            0u};
        int64_t* dev3a_token_ids = slab3a.push(ctx.mix_mtp_pack.token_ids.data(), M_all);
        int64_t* dev3a_positions = slab3a.push(ctx.mix_mtp_pack.positions.data(), M_all);
        int32_t* dev3a_positions_i32 =
            slab3a.push(ctx.mix_mtp_pack.positions_i32.data(), M_all);
        int32_t* dev3a_seq_ids = slab3a.push(ctx.mix_mtp_pack.seq_ids.data(), M_all);
        int32_t* dev3a_state_indices =
            slab3a.push(ctx.mix_mtp_pack.state_indices.data(), B_all);
        int32_t* dev3a_cu_seqlens_q =
            slab3a.push(ctx.mix_mtp_pack.cu_seqlens_q.data(), B_all + 1u);
        int32_t* dev3a_chunk_offsets =
            ctx.mix_mtp_pack.use_chunked_cp_prefill
                ? slab3a.push(ctx.mix_mtp_pack.prefill_chunk_offsets.data(), B_p + 1u)
                : nullptr;
        int32_t* dev3a_prefill_cu_seqlens_q =
            slab3a.push(ctx.mix_mtp_pack.prefill_cu_seqlens_q.data(), B_p + 1u);
        int32_t* dev3a_prefill_seq_ids =
            slab3a.push(ctx.mix_mtp_pack.prefill_seq_ids.data(), M_p);
        int32_t* dev3a_emit_token_indices =
            slab3a.push(ctx.mix_mtp_pack.emit_token_indices.data(), E_emit);
        int32_t* dev3a_seq_lens = slab3a.push(ctx.mix_mtp_pack.seq_lens.data(), B_all);
        int32_t* dev3a_visible_blocks =
            slab3a.push(ctx.mix_mtp_pack.visible_blocks.data(), M_all);
        int32_t* dev3a_block_table =
            slab3a.push(ctx.mix_mtp_pack.block_table.data(),
                        ctx.mix_mtp_pack.block_table.size());
        uint8_t* dev3a_has_initial_states =
            slab3a.push(ctx.mix_mtp_pack.has_initial_states.data(), B_all);
        int32_t* dev3a_mtp_verify_drafts =
            slab3a.push(ctx.mix_mtp_pack.draft_tokens.data(),
                        ctx.mix_mtp_pack.draft_tokens.size());
        if (slab3a.cursor > 0u) {
            Q4_CHECK(cudaMemcpyAsync(step_buf_.mixed_h2d_slab_dev.get(),
                                     host_buf_.mixed_h2d_slab_host.get(),
                                     slab3a.cursor,
                                     cudaMemcpyHostToDevice, s));
        }

        bool any_stochastic_mix_mtp = false;
        for (size_t d = 0; d < B_d; ++d) {
            if (!ctx.mix_dec_reqs[d]->use_greedy) {
                any_stochastic_mix_mtp = true;
                break;
            }
        }
        for (size_t e = 0; !any_stochastic_mix_mtp && e < E_pf; ++e) {
            const size_t p_idx =
                static_cast<size_t>(ctx.mix_mtp_pack.prefill_emit_to_lane[e]);
            if (!ctx.mix_pf_reqs[p_idx]->use_greedy) {
                any_stochastic_mix_mtp = true;
                break;
            }
        }

        Q4Engine::MixedMtpStepInputs mmin{};
        EngineForwardInputs& fin = mmin.forward;
        fin.token_ids = dev3a_token_ids;
        fin.positions = dev3a_positions;
        fin.positions_i32 = dev3a_positions_i32;
        fin.seq_ids = dev3a_seq_ids;
        fin.state_indices = dev3a_state_indices;
        fin.cu_seqlens_q = dev3a_cu_seqlens_q;
        if (ctx.mix_mtp_pack.use_chunked_cp_prefill) {
            fin.chunk_offsets = dev3a_chunk_offsets;
            fin.total_chunks = ctx.mix_mtp_pack.prefill_total_chunks;
        }
        fin.seq_lens = dev3a_seq_lens;
        fin.visible_blocks = dev3a_visible_blocks;
        fin.block_table = dev3a_block_table;
        fin.has_initial_states = dev3a_has_initial_states;
        fin.host_tokens_for_ple = {}; // already staged above!
        fin.num_seqs = ctx.mix_mtp_pack.num_seqs;
        fin.total_tokens = ctx.mix_mtp_pack.total_tokens;
        fin.max_pages = ctx.mix_mtp_pack.max_pages_used;
        fin.max_visible_blocks = std::max(ctx.mix_mtp_pack.max_visible_blocks_decode,
                                          ctx.mix_mtp_pack.max_visible_blocks_prefill);
        fin.num_decode_seqs = ctx.mix_mtp_pack.num_decode_seqs;
        fin.num_prefill_seqs = ctx.mix_mtp_pack.num_prefill_seqs;
        fin.decode_mtp_tokens_per_seq = ctx.mix_mtp_pack.decode_steps;
        fin.max_prefill_seq_len = ctx.mix_mtp_pack.max_prefill_seq_len;
        fin.max_visible_blocks_decode = ctx.mix_mtp_pack.max_visible_blocks_decode;
        fin.max_visible_blocks_prefill = ctx.mix_mtp_pack.max_visible_blocks_prefill;
        fin.prefill_cu_seqlens_q = dev3a_prefill_cu_seqlens_q;
        fin.prefill_seq_ids = dev3a_prefill_seq_ids;
        fin.emit_token_indices = dev3a_emit_token_indices;
        fin.num_emit_seqs = ctx.mix_mtp_pack.num_emit_seqs;
        fin.sampling.greedy = !any_stochastic_mix_mtp;
        fin.sampling.temperature = any_stochastic_mix_mtp ? 1.0f : 0.0f;

        mmin.draft_len = static_cast<int>(K);
        mmin.draft_tokens = dev3a_mtp_verify_drafts;

        if (any_stochastic_mix_mtp) {
            ctx.stoch_temps.resize(B_d);
            ctx.stoch_top_ks.resize(B_d);
            ctx.stoch_top_ps.resize(B_d);
            ctx.stoch_u_accept.resize(B_d * K);
            ctx.stoch_u_sample.resize(B_d * steps_d);
            for (size_t d = 0; d < B_d; ++d) {
                const auto& rs = ctx.mix_dec_reqs[d];
                if (!rs->use_greedy) {
                    ctx.stoch_temps[d] = rs->base_sampling.temperature;
                    ctx.stoch_top_ks[d] = rs->base_sampling.top_k;
                    ctx.stoch_top_ps[d] = rs->base_sampling.top_p;
                    for (size_t j = 0; j < K; ++j) {
                        ctx.stoch_u_accept[d * K + j] = rs->rng.next_uniform();
                    }
                    for (size_t t = 0; t < steps_d; ++t) {
                        ctx.stoch_u_sample[d * steps_d + t] = rs->rng.next_uniform();
                    }
                } else {
                    ctx.stoch_temps[d] = 0.0f;
                    ctx.stoch_top_ks[d] = 0;
                    ctx.stoch_top_ps[d] = 1.0f;
                    for (size_t j = 0; j < K; ++j) {
                        ctx.stoch_u_accept[d * K + j] = 0.0;
                    }
                    for (size_t t = 0; t < steps_d; ++t) {
                        ctx.stoch_u_sample[d * steps_d + t] = 0.0;
                    }
                }
            }
            mmin.host_decode_temperatures = ctx.stoch_temps.data();
            mmin.host_decode_top_ks = ctx.stoch_top_ks.data();
            mmin.host_decode_top_ps = ctx.stoch_top_ps.data();
            mmin.host_decode_u_accept = ctx.stoch_u_accept.data();
            mmin.host_decode_u_sample = ctx.stoch_u_sample.data();

            if (E_pf > 0) {
                ctx.mix_pf_temps.resize(E_pf);
                ctx.mix_pf_top_ks.resize(E_pf);
                ctx.mix_pf_top_ps.resize(E_pf);
                ctx.mix_pf_u_sample.resize(E_pf);
                for (size_t e = 0; e < E_pf; ++e) {
                    const size_t p_idx =
                        static_cast<size_t>(ctx.mix_mtp_pack.prefill_emit_to_lane[e]);
                    const auto& rs = ctx.mix_pf_reqs[p_idx];
                    if (!rs->use_greedy) {
                        ctx.mix_pf_temps[e] = rs->base_sampling.temperature;
                        ctx.mix_pf_top_ks[e] = rs->base_sampling.top_k;
                        ctx.mix_pf_top_ps[e] = rs->base_sampling.top_p;
                        ctx.mix_pf_u_sample[e] = rs->rng.next_uniform();
                    } else {
                        ctx.mix_pf_temps[e] = 0.0f;
                        ctx.mix_pf_top_ks[e] = 0;
                        ctx.mix_pf_top_ps[e] = 1.0f;
                        ctx.mix_pf_u_sample[e] = 0.0;
                    }
                }
                mmin.host_prefill_temperatures = ctx.mix_pf_temps.data();
                mmin.host_prefill_top_ks = ctx.mix_pf_top_ks.data();
                mmin.host_prefill_top_ps = ctx.mix_pf_top_ps.data();
                mmin.host_prefill_u_sample = ctx.mix_pf_u_sample.data();
            }
        }

        const Q4Engine::MixedMtpStepResult mres = engine_->forward_mixed_mtp(
            mmin, E_pf > 0 ? step_buf_.out_token_ids.get() : nullptr);

        ctx.mix_pf_emitted.assign(B_p, 0);
        if (E_pf > 0) {
            Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), step_buf_.out_token_ids.get(),
                                     E_pf * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, s));
            worker_sync_stream_profiled(s);
            for (size_t e = 0; e < E_pf; ++e) {
                const size_t p_idx =
                    static_cast<size_t>(ctx.mix_mtp_pack.prefill_emit_to_lane[e]);
                ctx.mix_pf_emitted[p_idx] = host_buf_.out_token_ids.get()[e];
            }
        }

        // 1) 趁 step_buf_ 仍保存着混合批预填充元数据，赶在任何写时复制快照分叉状态槽之前，
        // 先同步并生成预填充片段 [B_d, B_d + B_p) 的草稿！
        int mix_pf_draft_steps = 0;
        const int max_cfg_k =
            static_cast<int>(std::min<size_t>(cfg_.mtp_depth, kMaxMtpDepth));
        {
            bool any_pf_continuing = false;
            for (size_t p = 0; p < B_p; ++p) {
                const auto& item = ctx.mix_pf_items[p];
                const auto& rs = ctx.mix_pf_reqs[p];
                if (item.is_last_prefill_chunk && rs->req.max_tokens > 1u &&
                    !worker_is_stop_token(rs, ctx.mix_pf_emitted[p])) {
                    any_pf_continuing = true;
                    break;
                }
            }
            if (any_pf_continuing && max_cfg_k > 0) {
                bool all_pf_page_safe = true;
                for (size_t p = 0; p < B_p; ++p) {
                    const auto& item = ctx.mix_pf_items[p];
                    const size_t last_pos = item.start_pos + item.num_tokens - 1u;
                    const size_t cap_toks =
                        ctx.mix_pf_reqs[p]->pages.size() * SessionGeometry::kPageTokens;
                    if (last_pos + static_cast<size_t>(max_cfg_k - 1) >= cap_toks) {
                        all_pf_page_safe = false;
                        break;
                    }
                }
                mix_pf_draft_steps = all_pf_page_safe ? max_cfg_k : 1;
            }
            for (size_t p = 0; p < B_p; ++p) {
                const auto& item = ctx.mix_pf_items[p];
                const auto& rs = ctx.mix_pf_reqs[p];
                const size_t base =
                    static_cast<size_t>(ctx.mix_mtp_pack.prefill_cu_seqlens_q[p]);
                const size_t n = item.num_tokens;
                for (size_t i = 0; i + 1u < n; ++i) {
                    host_buf_.mtp_draft_token_ids.get()[base + i] = static_cast<int64_t>(
                        rs->req.prompt_ids[item.start_pos + i + 1u]);
                }
                host_buf_.mtp_draft_token_ids.get()[base + n - 1u] =
                    item.is_last_prefill_chunk
                        ? static_cast<int64_t>(ctx.mix_pf_emitted[p])
                        : static_cast<int64_t>(
                              rs->req.prompt_ids[item.start_pos + n]);
            }
            Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(),
                                     host_buf_.mtp_draft_token_ids.get(),
                                     M_p * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, s));

            Q4Engine::MtpSyncInputs ms_pf{};
            ms_pf.draft_token_ids = step_buf_.mtp_draft_token_ids.get();
            ms_pf.positions = step_buf_.positions.get() + M_d;
            ms_pf.positions_i32 = step_buf_.positions_i32.get() + M_d;
            ms_pf.seq_ids = step_buf_.prefill_seq_ids.get();
            ms_pf.state_indices = step_buf_.state_indices.get() + B_d;
            ms_pf.cu_seqlens_q = step_buf_.prefill_cu_seqlens_q.get();
            ms_pf.seq_lens = step_buf_.seq_lens.get() + B_d;
            ms_pf.visible_blocks = step_buf_.visible_blocks.get() + M_d;
            ms_pf.block_table =
                step_buf_.block_table.get() +
                B_d * static_cast<size_t>(ctx.mix_mtp_pack.max_pages_used);
            ms_pf.multi_hidden_in =
                engine_->mtp_last_multi_hidden_buf() + M_d * kHcDim;
            ms_pf.num_seqs = ctx.mix_mtp_pack.num_prefill_seqs;
            ms_pf.total_tokens = ctx.mix_mtp_pack.prefill_tokens;
            ms_pf.max_pages = ctx.mix_mtp_pack.max_pages_used;
            ms_pf.max_visible_blocks = ctx.mix_mtp_pack.max_visible_blocks_prefill;
            ms_pf.draft_steps = mix_pf_draft_steps;
            ms_pf.is_2d_mrope = false;
            ms_pf.pad_state_slot = pad_state_slot_;
            ms_pf.pad_page_id = pad_page_id_;

            Q4Engine::MtpDraftBatchOutputs mout_pf{};
            mout_pf.draft_tokens =
                mix_pf_draft_steps > 0 ? step_buf_.mtp_draft_out.get() : nullptr;
            engine_->mtp_sync_and_draft(ms_pf, mout_pf);
            mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
            if (mix_pf_draft_steps > 0) {
                const size_t total_pf_drafts =
                    B_p * static_cast<size_t>(mix_pf_draft_steps);
                Q4_CHECK(cudaMemcpyAsync(host_buf_.mtp_draft_out.get(),
                                         step_buf_.mtp_draft_out.get(),
                                         total_pf_drafts * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, s));
                worker_sync_stream_profiled(s);
                ctx.host_mtp_drafts.assign(host_buf_.mtp_draft_out.get(),
                                       host_buf_.mtp_draft_out.get() + total_pf_drafts);
            } else {
                // Ensure async H2D from pinned host_buf_.mtp_draft_token_ids completes
                // before Step 3 (or the next step) overwrites it.
                worker_sync_stream_profiled(s);
                ctx.host_mtp_drafts.clear();
            }
        }

        // 2) Commit decode verify emissions/rollbacks and prepare decode MTP re-draft.
        size_t dec_drafted_sum = 0;
        size_t dec_accepted_sum = 0;
        size_t dec_rejected_sum = 0;
        size_t dec_emitted_sum = 0;
        std::string pool_err;
        ctx.mtp_sync_descs.resize(B_d);

        for (size_t d = 0; d < B_d; ++d) {
            const auto& rs = ctx.mix_dec_reqs[d];
            const auto& res = mres.decode_verify.lanes[d];
            const size_t n_accepted = static_cast<size_t>(
                std::max(0, std::min<int>(res.accepted, static_cast<int>(K))));
            const size_t n_verify_commit = n_accepted + 1u;
            const auto limit = verified_output_limit(
                rs->req, rs->emitted, {res.committed_tokens.data(), n_verify_commit});
            const bool exact_tail = limit.count == n_verify_commit;

            rs->ple_prior = advance_ple_prior_for_accepted(
                rs->ple_prior, ctx.mix_mtp_pack.token_ids, B_d, d, n_accepted);
            ple_histories_[rs->sid] = rs->ple_prior;

            std::array<int32_t, kMaxMtpDepth + 1u> computed_i32{};
            for (size_t i = 0; i < n_verify_commit; ++i) {
                computed_i32[i] =
                    static_cast<int32_t>(ctx.mix_mtp_pack.token_ids[i * B_d + d]);
            }
            rs->pending_tok = res.emitted_token;
            if (exact_tail &&
                !pool.commit_tokens(rs->sid, {computed_i32.data(), n_verify_commit},
                                    rs->pending_tok, &pool_err)) {
                throw std::runtime_error(
                    "Q4EngineBackend: commit mixed MTP decode tokens failed: " +
                    pool_err);
            }

            rs->summary.mtp_drafted_tokens +=
                static_cast<size_t>(std::max(0, res.drafted));
            rs->summary.mtp_accepted_tokens += n_accepted;
            rs->summary.mtp_rejected_tokens +=
                static_cast<size_t>(std::max(0, res.rejected));
            trace_verification(rs->req, rs->summary);
            rs->summary.last_cuda_graph_bucket = 0;
            dec_drafted_sum += static_cast<size_t>(std::max(0, res.drafted));
            dec_accepted_sum += n_accepted;
            dec_rejected_sum += static_cast<size_t>(std::max(0, res.rejected));

            bool alive = true;
            const bool hit_eos = limit.hit_stop;
            size_t emitted_this_step = 0;
            for (size_t i = 0; i < limit.count; ++i) {
                const int32_t tok_id = res.committed_tokens[i];
                const bool from_draft = (i < n_accepted);
                const size_t tok_pos = rs->next_decode_pos + 1u + i;
                alive = worker_push_token(rs, tok_id, tok_pos, from_draft);
                ++emitted_this_step;
                if (!alive) break;
            }
            if (alive && hit_eos) rs->summary.finish_reason = "stop";
            dec_emitted_sum += emitted_this_step;
            rs->next_decode_pos += n_verify_commit;
            const DraftSource prev_src = rs->draft_source;
            rs->has_mtp_drafts = false;
            rs->num_drafts = 0;
            rs->has_tree_drafts = false;
            rs->draft_from_ngram = false;
            rs->draft_source = DraftSource::None;
            rs->adaptive_depth.on_verify(static_cast<int>(n_accepted),
                                         static_cast<int>(K));
            rs->ngram_index.append(
                std::span<const int32_t>(res.committed_tokens.data(), emitted_this_step));
            if (rs->spec_drafter) {
                rs->spec_drafter->append_tokens(
                    std::span<const int32_t>(res.committed_tokens.data(), emitted_this_step));
                rs->spec_drafter->on_verify(n_accepted, K, prev_src);
            }

            const bool finished =
                !alive || hit_eos || rs->emitted >= rs->req.max_tokens;
            const size_t rem_after =
                rs->emitted < rs->req.max_tokens ? rs->req.max_tokens - rs->emitted : 0;

            ctx.mtp_sync_descs[d] = MtpSyncLaneInput{
                d,
                static_cast<int32_t>(n_accepted),
                res.emitted_token,
                finished,
                rs->next_decode_pos,
                rem_after,
                rs->state_slot,
                rs->pages,
                std::span<const int32_t>(rs->mtp_drafts.data(), n_accepted)};

            ctx.sched.on_step_complete(rs->request_id, n_verify_commit, emitted_this_step,
                                   finished);
            if (finished) {
                ctx.active_map.erase(rs->request_id);
                worker_finalize_request(ctx, rs, !alive || worker_is_cancelled(rs), nullptr, exact_tail);
            }
        }

        // 3) Sync+draft continuing decode lanes from step-major multi-hidden [0, M_d).
        pack_mtp_sync_from_verify(ctx.mtp_sync_descs, B_d, cfg_.mtp_depth,
                                  step_buf_.max_pages, ctx.mtp_sync_pack);
        if (ctx.mtp_sync_pack.num_seqs > 0 && ctx.mtp_sync_pack.draft_steps > 0) {
            const size_t B_s = static_cast<size_t>(ctx.mtp_sync_pack.num_seqs);
            const size_t T_s = static_cast<size_t>(ctx.mtp_sync_pack.total_tokens);
            const int sync_k = ctx.mtp_sync_pack.draft_steps;

            std::copy_n(ctx.mtp_sync_pack.draft_token_ids.data(), T_s,
                        host_buf_.mtp_draft_token_ids.get());
            std::copy_n(ctx.mtp_sync_pack.positions.data(), T_s, host_buf_.positions.get());
            std::copy_n(ctx.mtp_sync_pack.positions_i32.data(), T_s,
                        host_buf_.positions_i32.get());
            std::copy_n(ctx.mtp_sync_pack.seq_ids.data(), T_s, host_buf_.seq_ids.get());
            std::copy_n(ctx.mtp_sync_pack.visible_blocks.data(), T_s,
                        host_buf_.visible_blocks.get());
            std::copy_n(ctx.mtp_sync_pack.src_row_indices.data(), T_s,
                        host_buf_.mtp_sync_src_rows.get());
            std::copy_n(ctx.mtp_sync_pack.state_indices.data(), B_s,
                        host_buf_.state_indices.get());
            std::copy_n(ctx.mtp_sync_pack.cu_seqlens_q.data(), B_s + 1u,
                        host_buf_.cu_seqlens_q.get());
            std::copy_n(ctx.mtp_sync_pack.seq_lens.data(), B_s, host_buf_.seq_lens.get());
            std::copy_n(ctx.mtp_sync_pack.block_table.data(),
                        ctx.mtp_sync_pack.block_table.size(), host_buf_.block_table.get());

            Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(),
                                     host_buf_.mtp_draft_token_ids.get(),
                                     T_s * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                     T_s * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(), host_buf_.positions_i32.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(), host_buf_.visible_blocks.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_sync_src_rows.get(),
                                     host_buf_.mtp_sync_src_rows.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.state_indices.get(), host_buf_.state_indices.get(),
                                     B_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(), host_buf_.cu_seqlens_q.get(),
                                     (B_s + 1u) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                     B_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                                     ctx.mtp_sync_pack.block_table.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));

            q4::BF16* packed_dec_mh = engine_->mtp_gather_multi_hidden(
                step_buf_.mtp_sync_src_rows.get(), static_cast<int>(T_s));

            Q4Engine::MtpSyncInputs ms_dec{};
            ms_dec.draft_token_ids = step_buf_.mtp_draft_token_ids.get();
            ms_dec.positions = step_buf_.positions.get();
            ms_dec.positions_i32 = step_buf_.positions_i32.get();
            ms_dec.seq_ids = step_buf_.seq_ids.get();
            ms_dec.state_indices = step_buf_.state_indices.get();
            ms_dec.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
            ms_dec.seq_lens = step_buf_.seq_lens.get();
            ms_dec.visible_blocks = step_buf_.visible_blocks.get();
            ms_dec.block_table = step_buf_.block_table.get();
            ms_dec.multi_hidden_in = packed_dec_mh;
            ms_dec.num_seqs = static_cast<int>(B_s);
            ms_dec.total_tokens = static_cast<int>(T_s);
            ms_dec.max_pages = ctx.mtp_sync_pack.max_pages_used;
            ms_dec.max_visible_blocks = ctx.mtp_sync_pack.max_visible_blocks;
            ms_dec.draft_steps = sync_k;
            ms_dec.is_2d_mrope = false;
            ms_dec.pad_state_slot = pad_state_slot_;
            ms_dec.pad_page_id = pad_page_id_;

            Q4Engine::MtpDraftBatchOutputs mout_dec{};
            mout_dec.draft_tokens = step_buf_.mtp_draft_out.get();
            engine_->mtp_sync_and_draft(ms_dec, mout_dec);
            mtp_b1_draft_bt_key_ = BlockTableLaneKey{};

            const size_t total_dec_drafts = B_s * static_cast<size_t>(sync_k);
            Q4_CHECK(cudaMemcpyAsync(host_buf_.mtp_draft_out.get(), step_buf_.mtp_draft_out.get(),
                                     total_dec_drafts * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, s));
            worker_sync_stream_profiled(s);

            for (size_t s_idx = 0; s_idx < B_s; ++s_idx) {
                const size_t orig_d = ctx.mtp_sync_pack.orig_lanes[s_idx];
                const auto& rs = ctx.mix_dec_reqs[orig_d];
                const int nk = ctx.mtp_sync_pack.lane_next_k[s_idx];
                std::copy_n(host_buf_.mtp_draft_out.get() +
                                s_idx * static_cast<size_t>(sync_k),
                            static_cast<size_t>(nk), rs->mtp_drafts.data());
                rs->num_drafts = nk;
                rs->has_mtp_drafts = true;
            }
        }

        // 4) Commit prefill lanes + maybe_snapshot_prompt_tail + prefill drafts.
        for (size_t p = 0; p < B_p; ++p) {
            const auto& item = ctx.mix_pf_items[p];
            const auto& rs = ctx.mix_pf_reqs[p];
            try {
                const size_t n = item.num_tokens;
                rs->ple_prior = ctx.next_ple_priors[B_d + p];
                ple_histories_[rs->sid] = rs->ple_prior;
                rs->has_valid_state = true;
                rs->summary.last_cuda_graph_bucket = 0;
                if (engine_->dflash_enabled()) {
                    rs->has_dflash_drafts = false;
                    rs->dflash_num_drafts = 0;
                    rs->dflash_kv_valid_start = item.start_pos + n;
                    rs->dflash_kv_len = item.start_pos + n;
                    dflash_slot_kv_meta_[rs->state_slot] = {
                        rs->dflash_kv_len, rs->dflash_kv_valid_start};
                }

                const std::span<const int32_t> prompt_chunk(
                    rs->req.prompt_ids.data() + item.start_pos, n);
                if (item.is_last_prefill_chunk) {
                    rs->prefill_done = true;
                    const int32_t first_tok = ctx.mix_pf_emitted[p];
                    rs->pending_tok = first_tok;
                    if (!pool.commit_tokens(rs->sid, prompt_chunk, rs->pending_tok,
                                            &pool_err)) {
                        throw std::runtime_error(
                            "Q4EngineBackend: commit mixed MTP prompt failed: " +
                            pool_err);
                    }
                    bool alive = true;
                    if (rs->req.max_tokens > 0) {
                        alive = worker_push_token(rs, first_tok,
                                           rs->req.prompt_ids.size(), false);
                    }
                    const bool is_eos =
                        (rs->req.max_tokens > 0 && worker_is_stop_token(rs, first_tok));
                    const bool finished =
                        !alive || rs->emitted >= rs->req.max_tokens || is_eos;
                    rs->draft_from_ngram = false;
                    rs->draft_source = DraftSource::None;
                    rs->has_tree_drafts = false;
                    if (!finished && mix_pf_draft_steps > 0) {
                        const size_t rem_after = rs->req.max_tokens - rs->emitted;
                        const int lane_k =
                            rem_after > 1u
                                ? std::min<int>(mix_pf_draft_steps,
                                                static_cast<int>(rem_after - 1u))
                                : 0;
                        if (lane_k > 0) {
                            std::copy_n(
                                ctx.host_mtp_drafts.data() +
                                    p * static_cast<size_t>(mix_pf_draft_steps),
                                static_cast<size_t>(lane_k), rs->mtp_drafts.data());
                            rs->num_drafts = lane_k;
                            rs->has_mtp_drafts = true;
                            rs->adaptive_depth.reset_for_mode(
                                max_cfg_k, /*is_stochastic=*/!rs->use_greedy);
                            rs->ngram_index.reset(rs->req.prompt_ids);
                            rs->ngram_index.append(first_tok);
                            worker_ensure_spec_drafter(ctx, rs, rs->req.prompt_ids, first_tok);
                        } else {
                            rs->num_drafts = 0;
                            rs->has_mtp_drafts = false;
                        }
                    } else {
                        rs->num_drafts = 0;
                        rs->has_mtp_drafts = false;
                    }
                    if (is_eos && alive) {
                        rs->summary.finish_reason = "stop";
                    }
                    worker_maybe_snapshot_prompt_tail(pool, rs, finished);
                    ctx.sched.on_step_complete(rs->request_id, n,
                                           rs->req.max_tokens > 0 ? 1 : 0, finished);
                    if (finished) {
                        ctx.active_map.erase(rs->request_id);
                        worker_finalize_request(ctx, rs, !alive);
                    }
                } else {
                    if (!pool.commit_tokens(rs->sid, prompt_chunk, std::nullopt,
                                            &pool_err)) {
                        throw std::runtime_error(
                            "Q4EngineBackend: commit mixed MTP prefill chunk failed: " +
                            pool_err);
                    }
                    rs->has_mtp_drafts = false;
                    rs->num_drafts = 0;
                    ctx.sched.on_step_complete(rs->request_id, n, 0, false);
                }
            } catch (...) {
                ctx.active_map.erase(rs->request_id);
                ctx.sched.cancel(rs->request_id);
                worker_finalize_request(ctx, rs, false, std::current_exception());
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.mixed_mtp_steps_total;
            ++metrics_.mixed_batch_steps_total;
            metrics_.mixed_batch_decode_tokens_total += dec_emitted_sum;
            metrics_.mixed_batch_prefill_tokens_total += M_p;
            metrics_.mtp_drafted_tokens_total += dec_drafted_sum;
            metrics_.mtp_accepted_tokens_total += dec_accepted_sum;
            metrics_.mtp_rejected_tokens_total += dec_rejected_sum;
            metrics_.decode_tokens_total += dec_emitted_sum;
            metrics_.prefill_tokens_total += M_p;
            record_graph_bucket_locked(0);
        }
    } catch (...) {
        const auto err = std::current_exception();
        for (const auto& rs : ctx.mix_dec_reqs) {
            if (ctx.active_map.erase(rs->request_id) > 0) {
                ctx.sched.cancel(rs->request_id);
                worker_finalize_request(ctx, rs, false, err);
            }
        }
        for (const auto& rs : ctx.mix_pf_reqs) {
            if (ctx.active_map.erase(rs->request_id) > 0) {
                ctx.sched.cancel(rs->request_id);
                worker_finalize_request(ctx, rs, false, err);
            }
        }
    }

    ctx.prefill_items.swap(ctx.rem_pf_items);
    ctx.decode_items.swap(ctx.rem_dec_items);
    worker_sync_scheduler_stats(ctx);
    return true;
}

void Q4EngineBackend::worker_prepare_dflash_group(
    WorkerContext& ctx,
    bool sync_greedy,
    size_t df_live_count,
    int df_cfg_blk,
    const std::vector<std::shared_ptr<RequestState>>& cand_reqs,
    const std::vector<ScheduledItem>& cand_items,
    bool is_stochastic,
    std::vector<std::shared_ptr<RequestState>>& out_reqs,
    int& out_blk,
    bool& out_is_ragged,
    std::array<int, kEngineDFlash2MaxVerifyBatch>& out_lane_blk,
    std::vector<ScheduledItem>& df_fallback_items) {
    out_reqs.clear();
    out_blk = 0;
    out_is_ragged = false;
    out_lane_blk.fill(0);
    if (cand_reqs.empty()) return;

    std::array<const DFlashAdaptiveController*, kEngineDFlash2MaxVerifyBatch>
        ctrl_ptrs{};
    const size_t G = cand_reqs.size();
    for (size_t i = 0; i < G; ++i) {
        ctrl_ptrs[i] = &cand_reqs[i]->dflash_adaptive;
    }
    const size_t stoch_min_b =
        DFlashAdaptiveController::effective_stoch_gate_min_batch(ctx.df_adaptive_cfg);
    const bool stoch_gated_batch = ctx.gate_stoch_batch && is_stochastic && G >= stoch_min_b;
    auto record_stoch_batch_fallback = [&]() noexcept {
        if (stoch_gated_batch) {
            ++ctx.dflash_batch_fallbacks_total;
            dflash_batch_fallbacks_total_.fetch_add(1u, std::memory_order_relaxed);
        }
    };
    int target_blk = 0;
    const int df_tree_mode =
        engine_->dflash_tree_b1_supported() ? dflash_tree_mode(is_stochastic) : 0;
    const bool solitary_b1_tree_eligible =
        (df_tree_mode > 0) && (G == 1u) && (df_live_count == 1u) &&
        !cand_reqs[0]->penalties_active;

    if (ctx.dflash_ragged_kb_env && G >= 2u) {
        RaggedBatchPlan plan = worker_plan_ragged_dflash(ctx,
            df_cfg_blk, {ctrl_ptrs.data(), G}, is_stochastic);
        if (sync_greedy && !is_stochastic) {
            // K_b == 0 强制退回单步生成，直接走普通逐词生成。
            for (size_t i = 0; i < G; ++i) {
                if (plan.lane_blk[i] <= 1) plan.all_bypass = true;
            }
        }
        if (plan.all_bypass) {
            record_stoch_batch_fallback();
            worker_flush_pending_dflash_draft(ctx);
            for (size_t i = 0; i < G; ++i) {
                cand_reqs[i]->dflash_adaptive.on_bypass_step();
                cand_reqs[i]->has_dflash_drafts = false;
                cand_reqs[i]->has_dflash_tree_drafts = false;
                cand_reqs[i]->dflash_num_drafts = 0;
                df_fallback_items.push_back(cand_items[i]);
            }
            return;
        }

        // Clamp each lane's block_size if close to cfg_.max_seq_len.
        bool any_spec = false;
        for (size_t i = 0; i < G; ++i) {
            if (plan.lane_blk[i] >= 2 &&
                cand_reqs[i]->next_decode_pos +
                        static_cast<size_t>(plan.lane_blk[i]) >
                    cfg_.max_seq_len) {
                const size_t max_fit =
                    (cand_reqs[i]->next_decode_pos < cfg_.max_seq_len)
                        ? (cfg_.max_seq_len - cand_reqs[i]->next_decode_pos)
                        : 1u;
                plan.lane_blk[i] =
                    clamp_ragged_dflash_blk(plan.lane_blk[i], max_fit);
            }
            if (plan.lane_blk[i] >= 2) {
                any_spec = true;
            }
        }
        if (!any_spec) {
            worker_flush_pending_dflash_draft(ctx);
            for (size_t i = 0; i < G; ++i) {
                cand_reqs[i]->has_dflash_drafts = false;
                cand_reqs[i]->has_dflash_tree_drafts = false;
                cand_reqs[i]->dflash_num_drafts = 0;
                df_fallback_items.push_back(cand_items[i]);
            }
            return;
        }

        // Recompute uniformity after max_seq_len clamping.
        const int first_blk = plan.lane_blk[0];
        bool is_uniform = (first_blk >= 2);
        for (size_t i = 1; i < G && is_uniform; ++i) {
            if (plan.lane_blk[i] != first_blk) {
                is_uniform = false;
            }
        }
        int max_top_k = 0;
        if (is_stochastic) {
            for (size_t i = 0; i < G; ++i) {
                const auto& rs = cand_reqs[i];
                if (rs->base_sampling.temperature > 0.0f) {
                    max_top_k = std::max(max_top_k, rs->base_sampling.top_k);
                } else {
                    max_top_k = std::max(max_top_k, 1);
                }
            }
        }
        if (is_uniform &&
            engine_->dflash_can_use_batch_graph(
                G, first_blk, is_stochastic, max_top_k)) {
            // Use a uniform batch graph when all lanes share a block size.
            target_blk = first_blk;
        } else {
            // RAGGED PATH: prepare per-lane drafts (lane_blk[i] in {1,2,4,8}).
            std::array<std::array<std::shared_ptr<RequestState>,
                                  kEngineDFlash2MaxVerifyBatch>,
                       kEngineDFlash2MaxBlockSize + 1u>
                rearm_buckets{};
            std::array<size_t, kEngineDFlash2MaxBlockSize + 1u>
                rearm_counts{};
            bool any_rearm = false;

            for (size_t i = 0; i < G; ++i) {
                const auto& rs = cand_reqs[i];
                const int blk_i = plan.lane_blk[i];
                if (blk_i <= 1) {
                    rs->has_dflash_drafts = false;
                    rs->dflash_num_drafts = 0;
                    continue;
                }
                const int k_i = blk_i - 1;
                const int32_t pending_lane =
                    worker_find_pending_dflash_lane(ctx, rs.get());
                if (pending_lane >= 0) {
                    if (ctx.pending_dflash.draft_k >= k_i) {
                        // Ready on GPU (causal prefix trim works on GPU!).
                        continue;
                    }
                    // pending_dflash.draft_k < k_i (e.g. 4->8 step-up):
                    // flush immediately before touching rs->dflash_drafts.
                    worker_flush_pending_dflash_draft(ctx);
                }
                if (rs->has_dflash_drafts && rs->dflash_num_drafts >= k_i) {
                    rs->dflash_num_drafts = k_i;
                } else if (rs->dflash_kv_len == rs->next_decode_pos &&
                           rs->dflash_kv_len > rs->dflash_kv_valid_start) {
                    int spec_blk = 0;
                    if (worker_try_hybrid_spec_dflash_draft(ctx,
                            rs, blk_i, /*allow_downsize_to_4=*/false,
                            spec_blk)) {
                        continue;
                    }
                    const size_t bi = static_cast<size_t>(blk_i);
                    rearm_buckets[bi][rearm_counts[bi]++] = rs;
                    any_rearm = true;
                } else {
                    // 草稿 KV 尚未预热：在同一个不规则批次内执行 1 词元普通逐词生成
                    // （通过第 36 层提前准备顺带预热草稿 KV，不增加额外轮次）。
                    plan.lane_blk[i] = 1;
                    rs->has_dflash_drafts = false;
                    rs->dflash_num_drafts = 0;
                }
            }

            int max_lane_blk = 1;
            for (size_t i = 0; i < G; ++i) {
                max_lane_blk = std::max(max_lane_blk, plan.lane_blk[i]);
            }
            if (max_lane_blk < 2) {
                worker_flush_pending_dflash_draft(ctx);
                for (size_t i = 0; i < G; ++i) {
                    cand_reqs[i]->has_dflash_drafts = false;
                    cand_reqs[i]->dflash_num_drafts = 0;
                    df_fallback_items.push_back(cand_items[i]);
                }
                return;
            }

            if (any_rearm) {
                worker_flush_pending_dflash_draft(ctx);
                for (int r_blk = 2;
                     r_blk <= static_cast<int>(kEngineDFlash2MaxBlockSize);
                     ++r_blk) {
                    const size_t bi = static_cast<size_t>(r_blk);
                    const size_t R = rearm_counts[bi];
                    if (R == 0u) continue;
                    const int r_k = r_blk - 1;
                    if (R == 1u) {
                        auto& rrs = rearm_buckets[bi][0];
                        std::array<double, kEngineDFlash2MaxDraftLen> sel_u{};
                        if (is_stochastic) {
                            for (int d = 0; d < r_k; ++d) {
                                sel_u[static_cast<size_t>(d)] =
                                    rrs->rng.next_uniform();
                            }
                        }
                        float exp_acc = -1.0f;
                        engine_->dflash_draft_initial(
                            static_cast<int>(rrs->state_slot),
                            static_cast<int>(rrs->dflash_kv_len),
                            static_cast<int>(rrs->dflash_kv_valid_start),
                            *rrs->pending_tok, r_blk, !is_stochastic,
                            is_stochastic ? rrs->base_sampling.temperature
                                          : 0.0f,
                            is_stochastic ? sel_u.data() : nullptr,
                            rrs->dflash_drafts.data(),
                            is_stochastic ? rrs->base_sampling.top_p : 1.0f,
                            &exp_acc);
                        rrs->dflash_last_expected_accept = exp_acc;
                        rrs->has_dflash_drafts = true;
                        rrs->dflash_num_drafts = r_k;
                        rrs->draft_from_ngram = false;
                        rrs->draft_source = DraftSource::None;
                    } else {
                        std::array<int32_t, kEngineDFlash2MaxVerifyBatch>
                            r_slots{};
                        std::array<int32_t, kEngineDFlash2MaxVerifyBatch>
                            r_lens{};
                        std::array<int32_t, kEngineDFlash2MaxVerifyBatch>
                            r_starts{};
                        std::array<int32_t, kEngineDFlash2MaxVerifyBatch>
                            r_anchors{};
                        std::array<float, kEngineDFlash2MaxVerifyBatch>
                            r_temps{};
                        std::array<float, kEngineDFlash2MaxVerifyBatch>
                            r_top_ps{};
                        std::array<double,
                                   kEngineDFlash2MaxVerifyBatch *
                                       kEngineDFlash2MaxDraftLen>
                            r_uniforms{};
                        for (size_t ri = 0; ri < R; ++ri) {
                            const auto& rrs = rearm_buckets[bi][ri];
                            r_slots[ri] = static_cast<int32_t>(rrs->state_slot);
                            r_lens[ri] = static_cast<int32_t>(rrs->dflash_kv_len);
                            r_starts[ri] =
                                static_cast<int32_t>(rrs->dflash_kv_valid_start);
                            r_anchors[ri] = *rrs->pending_tok;
                            if (is_stochastic) {
                                r_temps[ri] = rrs->base_sampling.temperature;
                                r_top_ps[ri] = rrs->base_sampling.top_p;
                                for (int d = 0; d < r_k; ++d) {
                                    r_uniforms[ri * static_cast<size_t>(r_k) +
                                               static_cast<size_t>(d)] =
                                        rrs->rng.next_uniform();
                                }
                            }
                        }
                        std::array<int32_t,
                                   kEngineDFlash2MaxVerifyBatch *
                                       kEngineDFlash2MaxDraftLen>
                            batch_drafts{};
                        std::array<float, kEngineDFlash2MaxVerifyBatch>
                            r_exp_acc{};
                        r_exp_acc.fill(-1.0f);
                        engine_->dflash_draft_batch(
                            std::span<const int32_t>(r_slots.data(), R),
                            std::span<const int32_t>(r_lens.data(), R),
                            std::span<const int32_t>(r_starts.data(), R),
                            std::span<const int32_t>(r_anchors.data(), R),
                            r_blk, !is_stochastic,
                            is_stochastic ? r_temps.data() : nullptr,
                            is_stochastic ? r_uniforms.data() : nullptr,
                            batch_drafts.data(),
                            is_stochastic ? r_top_ps.data() : nullptr,
                            r_exp_acc.data());
                        for (size_t ri = 0; ri < R; ++ri) {
                            auto& rrs = rearm_buckets[bi][ri];
                            std::copy_n(batch_drafts.data() +
                                            ri * static_cast<size_t>(r_k),
                                        static_cast<size_t>(r_k),
                                        rrs->dflash_drafts.data());
                            rrs->dflash_last_expected_accept = r_exp_acc[ri];
                            rrs->has_dflash_drafts = true;
                            rrs->dflash_num_drafts = r_k;
                            rrs->draft_from_ngram = false;
                            rrs->draft_source = DraftSource::None;
                        }
                    }
                }
            }

            out_reqs = cand_reqs;
            out_blk = max_lane_blk;
            out_is_ragged = true;
            out_lane_blk = plan.lane_blk;
            return;
        }
    } else {
        target_blk = DFlashAdaptiveController::select_batch_block_size(
            df_cfg_blk,
            std::span<const DFlashAdaptiveController* const>(
                ctrl_ptrs.data(), G),
            ctx.df_adaptive_cfg);
        if (ctx.dflash_b2_blk8_env && G == 2u && target_blk >= 2 &&
            df_cfg_blk > target_blk) {
            float mean_al = 0.0f;
            for (size_t i = 0; i < G; ++i) {
                mean_al += 1.0f + ctrl_ptrs[i]->ewma_accepted();
            }
            mean_al *= 0.5f;
            if (mean_al >= 3.0f) {
                target_blk = df_cfg_blk;
            }
        }
        if (df_tree_mode == 2 && solitary_b1_tree_eligible && target_blk > 4) {
            target_blk = 4;
        }

        if (target_blk < 2) {
            record_stoch_batch_fallback();
            worker_flush_pending_dflash_draft(ctx);
            for (size_t i = 0; i < G; ++i) {
                cand_reqs[i]->dflash_adaptive.on_bypass_step();
                cand_reqs[i]->has_dflash_drafts = false;
                cand_reqs[i]->has_dflash_tree_drafts = false;
                cand_reqs[i]->dflash_num_drafts = 0;
                df_fallback_items.push_back(cand_items[i]);
            }
            return;
        }

        // Clamp target_blk if any lane is close to cfg_.max_seq_len.
        for (size_t i = 0; i < G; ++i) {
            if (cand_reqs[i]->next_decode_pos +
                    static_cast<size_t>(target_blk) >
                cfg_.max_seq_len) {
                const size_t max_fit =
                    cfg_.max_seq_len - cand_reqs[i]->next_decode_pos;
                target_blk = std::min(target_blk, static_cast<int>(max_fit));
            }
        }
        if (target_blk < 2) {
            worker_flush_pending_dflash_draft(ctx);
            for (size_t i = 0; i < G; ++i) {
                cand_reqs[i]->has_dflash_drafts = false;
                cand_reqs[i]->dflash_num_drafts = 0;
                df_fallback_items.push_back(cand_items[i]);
            }
            return;
        }
    }

    // Q4_DFLASH_TREE=3: Zero-dilution 3-way routing!
    // - target_blk == 8 uses linear verification.
    // - target_blk == 4: drafts blk=4 2-branch tree + {E_lin4, E_tree} with zero
    //   7-MASK bidirectional dilution, then routes per-step between Lin4 (M=4)
    //   and Tree 2x4 (M=8) via argmax((1 + cal * E_mode) / T_mode).
    const bool router3_active =
        (df_tree_mode == 3) && solitary_b1_tree_eligible &&
        (target_blk == 4) && !cand_reqs[0]->draft_from_ngram;
    if (router3_active) {
        auto& rs = cand_reqs[0];
        rs->dflash_router3_want_tree = false;
        rs->dflash_router3_chosen_exp_acc = -1.0f;
        const bool have_tree4_pending =
            ctx.pending_dflash.active && ctx.pending_dflash.is_tree &&
            ctx.pending_dflash.draft_k == 3 && ctx.pending_dflash.count == 1u &&
            ctx.pending_dflash.reqs[0].get() == rs.get();
        const bool have_tree4_host =
            !ctx.pending_dflash.active && rs->has_dflash_drafts &&
            rs->has_dflash_tree_drafts && rs->dflash_num_drafts == 3 &&
            rs->dflash_router3_metrics_valid;
        std::array<float, 3> rm{0.0f, 0.0f, 0.0f};
        bool have_metrics = false;
        if (have_tree4_pending) {
            rm = engine_->dflash_sync_router3_metrics();
            have_metrics = true;
        } else if (have_tree4_host) {
            rm = rs->dflash_router3_metrics;
            have_metrics = true;
        } else if (rs->dflash_kv_len == rs->next_decode_pos &&
                   rs->dflash_kv_len > rs->dflash_kv_valid_start) {
            worker_flush_pending_dflash_draft(ctx);
            std::array<double, 3> sel_u_a{};
            std::array<double, 3> sel_u_b{};
            if (is_stochastic) {
                for (int d = 0; d < 3; ++d) {
                    sel_u_a[static_cast<size_t>(d)] = rs->rng.next_uniform();
                    sel_u_b[static_cast<size_t>(d)] = rs->rng.next_uniform();
                }
            }
            float exp_acc = -1.0f;
            engine_->dflash_draft_initial_tree_b1(
                static_cast<int>(rs->state_slot),
                static_cast<int>(rs->dflash_kv_len),
                static_cast<int>(rs->dflash_kv_valid_start),
                *rs->pending_tok, 4, !is_stochastic,
                is_stochastic ? rs->base_sampling.temperature : 0.0f,
                is_stochastic ? sel_u_a.data() : nullptr,
                is_stochastic ? sel_u_b.data() : nullptr,
                rs->dflash_drafts.data(),
                rs->dflash_tree_drafts_b.data(),
                is_stochastic ? rs->base_sampling.top_p : 1.0f,
                &exp_acc, &rm);
            rs->has_dflash_drafts = true;
            rs->has_dflash_tree_drafts = true;
            rs->dflash_num_drafts = 3;
            rs->draft_from_ngram = false;
            rs->draft_source = DraftSource::None;
            rs->dflash_last_expected_accept = exp_acc;
            rs->dflash_router3_metrics = rm;
            rs->dflash_router3_metrics_valid = true;
            have_metrics = true;
        }
        if (have_metrics) {
            // Clamp calibration ratio to [0.45, 1.25] for Lin4 vs Tree2x4:
            // respects low online calibration while preventing post-bypass
            // cal_min_ratio=0.15 from starving genuine 2-way splits.
            const float cal_ratio =
                (rs->dflash_adaptive.verify_steps() >= 2)
                    ? std::clamp(rs->dflash_adaptive.exp_cal_ratio(),
                                 0.45f, 1.25f)
                    : 1.0f;
            const DFlashRouter3Mode rmode =
                select_dflash_router3_mode(rm[0], rm[1], -1.0f, cal_ratio);
            rs->dflash_router3_want_tree =
                (rmode == DFlashRouter3Mode::Tree2x4);
            // Keep E_lin4 (Branch A) scale consistent with T0/T1 adaptive controller.
            rs->dflash_router3_chosen_exp_acc = rm[0];
        }
    }

    const int target_k = target_blk - 1;
    const bool want_b1_tree =
        router3_active
            ? (target_blk == 4 && cand_reqs[0]->dflash_router3_want_tree)
            : (solitary_b1_tree_eligible && (target_blk == 4));
    std::array<std::shared_ptr<RequestState>, kEngineDFlash2MaxVerifyBatch>
        rearm_reqs{};
    size_t rearm_count = 0;
    for (size_t i = 0; i < G; ++i) {
        const auto& rs = cand_reqs[i];
        const int32_t pending_lane = worker_find_pending_dflash_lane(ctx, rs.get());
        if (pending_lane >= 0) {
            if (ctx.pending_dflash.draft_k >= target_k &&
                (ctx.pending_dflash.is_router3 ||
                 ctx.pending_dflash.is_tree == want_b1_tree)) {
                // Drafts already live on GPU (causal prefix trim 0..target_k-1
                // or unified router3 draft works directly without flushing!).
                out_reqs.push_back(rs);
                continue;
            }
            // Mode/size mismatch (e.g. 4->8 or linear<->tree): flush & rearm.
            worker_flush_pending_dflash_draft(ctx);
        }
        if (want_b1_tree) {
            if (rs->has_dflash_drafts && rs->has_dflash_tree_drafts &&
                rs->dflash_num_drafts == target_k) {
                out_reqs.push_back(rs);
            } else if (rs->dflash_kv_len == rs->next_decode_pos &&
                       rs->dflash_kv_len > rs->dflash_kv_valid_start) {
                rearm_reqs[rearm_count++] = rs;
                out_reqs.push_back(rs);
            } else {
                rs->has_dflash_drafts = false;
                rs->has_dflash_tree_drafts = false;
                rs->dflash_num_drafts = 0;
                df_fallback_items.push_back(cand_items[i]);
            }
        } else if (rs->has_dflash_drafts && rs->dflash_num_drafts == target_k) {
            out_reqs.push_back(rs);
        } else if (rs->has_dflash_drafts && rs->dflash_num_drafts > target_k) {
            // DFlash2 drafts are strictly causal: trim prefix 0..target_k-1!
            rs->dflash_num_drafts = target_k;
            rs->has_dflash_tree_drafts = false;
            out_reqs.push_back(rs);
        } else if (rs->dflash_kv_len == rs->next_decode_pos &&
                   rs->dflash_kv_len > rs->dflash_kv_valid_start) {
            // Warm Draft KV available (after warm fallback, probe, or 4->8 step-up).
            rearm_reqs[rearm_count++] = rs;
            out_reqs.push_back(rs);
        } else {
            // 草稿 KV 尚未预热（例如从无缓存的 B > 8 并发批降下来）：执行 1 步预热回退解码
            // 以填充草稿 KV，下一步再重新启用草稿。
            rs->has_dflash_drafts = false;
            rs->has_dflash_tree_drafts = false;
            rs->dflash_num_drafts = 0;
            df_fallback_items.push_back(cand_items[i]);
        }
    }

    if (rearm_count > 0u) {
        worker_flush_pending_dflash_draft(ctx);
        std::array<std::shared_ptr<RequestState>, kEngineDFlash2MaxVerifyBatch>
            neural_rearm_reqs{};
        size_t neural_rearm_count = 0u;
        for (size_t ri = 0; ri < rearm_count; ++ri) {
            auto& rrs = rearm_reqs[ri];
            int spec_blk = 0;
            if (worker_try_hybrid_spec_dflash_draft(ctx,
                    rrs, target_blk, /*allow_downsize_to_4=*/false, spec_blk)) {
                // Exact suffix or tool matches bypass neural drafting.
                continue;
            }
            neural_rearm_reqs[neural_rearm_count++] = rrs;
        }
        if (neural_rearm_count == 1u) {
            auto& rrs = neural_rearm_reqs[0];
            std::array<double, kEngineDFlash2MaxDraftLen> sel_u{};
            std::array<double, kEngineDFlash2MaxDraftLen> sel_u_b{};
            if (is_stochastic) {
                for (int d = 0; d < target_k; ++d) {
                    sel_u[static_cast<size_t>(d)] = rrs->rng.next_uniform();
                    if (want_b1_tree) {
                        sel_u_b[static_cast<size_t>(d)] = rrs->rng.next_uniform();
                    }
                }
            }
            float exp_acc = -1.0f;
            if (want_b1_tree) {
                engine_->dflash_draft_initial_tree_b1(
                    static_cast<int>(rrs->state_slot),
                    static_cast<int>(rrs->dflash_kv_len),
                    static_cast<int>(rrs->dflash_kv_valid_start),
                    *rrs->pending_tok, target_blk, !is_stochastic,
                    is_stochastic ? rrs->base_sampling.temperature : 0.0f,
                    is_stochastic ? sel_u.data() : nullptr,
                    is_stochastic ? sel_u_b.data() : nullptr,
                    rrs->dflash_drafts.data(),
                    rrs->dflash_tree_drafts_b.data(),
                    is_stochastic ? rrs->base_sampling.top_p : 1.0f,
                    &exp_acc);
                rrs->has_dflash_tree_drafts = true;
            } else {
                engine_->dflash_draft_initial(
                    static_cast<int>(rrs->state_slot),
                    static_cast<int>(rrs->dflash_kv_len),
                    static_cast<int>(rrs->dflash_kv_valid_start),
                    *rrs->pending_tok, target_blk, !is_stochastic,
                    is_stochastic ? rrs->base_sampling.temperature : 0.0f,
                    is_stochastic ? sel_u.data() : nullptr,
                    rrs->dflash_drafts.data(),
                    is_stochastic ? rrs->base_sampling.top_p : 1.0f,
                    &exp_acc);
                rrs->has_dflash_tree_drafts = false;
            }
            rrs->dflash_last_expected_accept = exp_acc;
            rrs->has_dflash_drafts = true;
            rrs->dflash_num_drafts = target_k;
            rrs->draft_from_ngram = false;
            rrs->draft_source = DraftSource::None;
        } else if (neural_rearm_count > 1u) {
            const size_t R = neural_rearm_count;
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> r_slots{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> r_lens{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> r_starts{};
            std::array<int32_t, kEngineDFlash2MaxVerifyBatch> r_anchors{};
            std::array<float, kEngineDFlash2MaxVerifyBatch> r_temps{};
            std::array<float, kEngineDFlash2MaxVerifyBatch> r_top_ps{};
            std::array<double,
                       kEngineDFlash2MaxVerifyBatch *
                           kEngineDFlash2MaxDraftLen>
                r_uniforms{};
            for (size_t ri = 0; ri < R; ++ri) {
                const auto& rrs = neural_rearm_reqs[ri];
                r_slots[ri] = static_cast<int32_t>(rrs->state_slot);
                r_lens[ri] = static_cast<int32_t>(rrs->dflash_kv_len);
                r_starts[ri] = static_cast<int32_t>(rrs->dflash_kv_valid_start);
                r_anchors[ri] = *rrs->pending_tok;
                if (is_stochastic) {
                    r_temps[ri] = rrs->base_sampling.temperature;
                    r_top_ps[ri] = rrs->base_sampling.top_p;
                    for (int d = 0; d < target_k; ++d) {
                        r_uniforms[ri * static_cast<size_t>(target_k) +
                                   static_cast<size_t>(d)] =
                            rrs->rng.next_uniform();
                    }
                }
            }
            std::array<int32_t,
                       kEngineDFlash2MaxVerifyBatch *
                           kEngineDFlash2MaxDraftLen>
                batch_drafts{};
            std::array<float, kEngineDFlash2MaxVerifyBatch> r_exp_acc{};
            r_exp_acc.fill(-1.0f);
            engine_->dflash_draft_batch(
                std::span<const int32_t>(r_slots.data(), R),
                std::span<const int32_t>(r_lens.data(), R),
                std::span<const int32_t>(r_starts.data(), R),
                std::span<const int32_t>(r_anchors.data(), R),
                target_blk, !is_stochastic,
                is_stochastic ? r_temps.data() : nullptr,
                is_stochastic ? r_uniforms.data() : nullptr,
                batch_drafts.data(),
                is_stochastic ? r_top_ps.data() : nullptr,
                r_exp_acc.data());
            for (size_t ri = 0; ri < R; ++ri) {
                std::copy_n(batch_drafts.data() +
                                ri * static_cast<size_t>(target_k),
                            static_cast<size_t>(target_k),
                            neural_rearm_reqs[ri]->dflash_drafts.data());
                neural_rearm_reqs[ri]->dflash_last_expected_accept = r_exp_acc[ri];
                neural_rearm_reqs[ri]->has_dflash_drafts = true;
                neural_rearm_reqs[ri]->dflash_num_drafts = target_k;
                neural_rearm_reqs[ri]->draft_from_ngram = false;
                neural_rearm_reqs[ri]->draft_source = DraftSource::None;
            }
        }
    }

    out_blk = out_reqs.empty() ? 0 : target_blk;
}

bool Q4EngineBackend::worker_commit_dflash_lane_result(
    WorkerContext& ctx,
    bool sync_greedy,
    const std::shared_ptr<RequestState>& rs,
    const Q4Engine::DFlash2VerifyStepResult& res,
    int32_t prev_anchor,
    std::span<const int32_t> verified_drafts,
    int group_k,
    bool next_draft_is_async,
    int* out_next_blk) {
    SessionPool& pool = engine_->sessions();
    const size_t n_acc =
        static_cast<size_t>(std::clamp<int>(res.accepted, 0, group_k));
    const size_t n_commit = n_acc + 1u;
    const size_t start_pos_pre = rs->next_decode_pos;
    const DraftSource prev_src = rs->draft_source;
    rs->draft_from_ngram = false;
    rs->draft_source = DraftSource::None;

    // Advance PLE prior strictly over the committed verify inputs: [prev_anchor, d_0..d_{n_acc-1}].
    if (n_acc == 0u) {
        rs->ple_prior = {rs->ple_prior[1], static_cast<int64_t>(prev_anchor)};
    } else if (n_acc == 1u) {
        rs->ple_prior = {static_cast<int64_t>(prev_anchor),
                         static_cast<int64_t>(verified_drafts[0])};
    } else {
        rs->ple_prior = {static_cast<int64_t>(verified_drafts[n_acc - 2u]),
                         static_cast<int64_t>(verified_drafts[n_acc - 1u])};
    }
    ple_histories_[rs->sid] = rs->ple_prior;
    rs->dflash_kv_len = start_pos_pre + n_commit;
    dflash_slot_kv_meta_[rs->state_slot] = {
        rs->dflash_kv_len, rs->dflash_kv_valid_start};

    // A preceding ragged lane may already have flushed the next draft.
    // Only the verify result still owns this proposal's confidence.
    const float eff_exp_acc =
        prev_src == DraftSource::None ? res.expected_accept : -1.0f;
    const int next_blk =
        rs->dflash_adaptive.on_verify(static_cast<int>(n_acc), group_k, eff_exp_acc);
    if (sync_greedy && ctx.gate_greedy_batch && rs->use_greedy &&
        (next_blk == 0 || rs->dflash_adaptive.slow_synchronized_start(
                              rs->summary.dflash_accepted_tokens + n_acc))) {
        rs->dflash_greedy_probe_after = rs->emitted + n_commit +
            rs->dflash_adaptive.synchronized_probe_delay();
    }
    if (out_next_blk != nullptr) {
        *out_next_blk = next_blk;
    }
    if (rs->spec_drafter) {
        rs->spec_drafter->append_tokens(
            std::span<const int32_t>(res.committed_tokens.data(), n_commit));
        rs->spec_drafter->on_verify(
            n_acc, static_cast<size_t>(group_k), prev_src);
    }

    rs->summary.dflash_drafted_tokens += static_cast<size_t>(res.drafted);
    rs->summary.dflash_accepted_tokens += n_acc;
    rs->summary.dflash_verify_steps += 1u;
    rs->summary.mtp_drafted_tokens += static_cast<size_t>(res.drafted);
    rs->summary.mtp_accepted_tokens += n_acc;
    rs->summary.mtp_rejected_tokens += static_cast<size_t>(res.rejected);
    trace_verification(rs->req, rs->summary);
    {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.dflash_drafted_tokens_total += static_cast<uint64_t>(res.drafted);
        metrics_.dflash_accepted_tokens_total += static_cast<uint64_t>(n_acc);
        metrics_.dflash_verify_steps_total += 1u;
        metrics_.mtp_drafted_tokens_total += static_cast<uint64_t>(res.drafted);
        metrics_.mtp_accepted_tokens_total += static_cast<uint64_t>(n_acc);
        metrics_.mtp_rejected_tokens_total += static_cast<uint64_t>(res.rejected);
        metrics_.decode_tokens_total += static_cast<uint64_t>(n_commit);
    }

    // GPU rollback has already selected the entire verified state. A shorter
    // host prefix cannot describe it. Skip even the page-cache registration
    // for a truncated block and discard only this writable session below.
    const auto limit = verified_output_limit(
        rs->req, rs->emitted, {res.committed_tokens.data(), n_commit});
    const bool exact_tail = limit.count == n_commit;
    std::array<int32_t, kEngineDFlash2MaxBlockSize> verify_inputs{};
    verify_inputs[0] = prev_anchor;
    for (size_t i = 0; i < n_acc; ++i) verify_inputs[1u + i] = verified_drafts[i];
    std::string pool_err;
    if (exact_tail &&
        !pool.commit_tokens(rs->sid, {verify_inputs.data(), n_commit},
                            res.emitted_token, &pool_err)) {
        throw std::runtime_error(
            "Q4EngineBackend(DFlash2): commit_tokens failed: " + pool_err);
    }
    rs->next_decode_pos = start_pos_pre + n_commit;
    rs->pending_tok = res.emitted_token;

    bool alive = true;
    size_t pushed = 0;
    for (size_t i = 0; i < limit.count; ++i) {
        const int32_t tok_id = res.committed_tokens[i];
        const bool from_draft = (i < n_acc);
        alive = worker_push_token(rs, tok_id, start_pos_pre + 1u + i, from_draft);
        ++pushed;
        if (!alive) break;
    }
    if (alive && limit.hit_stop) rs->summary.finish_reason = "stop";
    const bool finished = !alive || limit.hit_stop || rs->emitted >= rs->req.max_tokens;
    ctx.sched.on_step_complete(rs->request_id, pushed, pushed, finished);
    if (finished) {
        if (next_draft_is_async) {
            worker_flush_pending_dflash_draft(ctx);
        } else {
            // Order deferred rollback before slot reuse. Fixed batches
            // register surviving device lanes after this commit loop.
            engine_->dflash_wait_precommit_if_needed();
        }
        ctx.active_map.erase(rs->request_id);
        worker_finalize_request(ctx, rs, !alive || worker_is_cancelled(rs), nullptr, exact_tail);
    }
    return finished;
}

void Q4EngineBackend::worker_abort_dflash_verify(WorkerContext& ctx) {
    // A failed launch may leave asynchronous transfers in flight.
    // Drain them before reusing pinned inputs or releasing slots.
    ctx.pending_dflash.reset();
    dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
    dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
    engine_->synchronize();
}

void Q4EngineBackend::worker_run_dflash2_ragged_step(
    WorkerContext& ctx,
    bool sync_greedy,
    int df_cfg_blk,
    std::vector<std::shared_ptr<RequestState>>& group_reqs,
    bool is_stochastic,
    const std::array<int, kEngineDFlash2MaxVerifyBatch>& group_lane_blk,
    bool use_limits,
    const Q4Engine::DFlash2GreedyLimits& limits) {
    SessionPool& pool = engine_->sessions();
    // Per-lane variable K_b ragged verify (lane_blk[b] in {1, 2, 4, 8}) +
    // CPU commit + zero-sync async next-step drafting!
    dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
    const size_t B = group_reqs.size();
    try {
        std::array<Q4Engine::DFlash2BatchLaneInput,
                   kEngineDFlash2MaxVerifyBatch>
            lanes{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> prev_anchors{};
        std::array<double,
                   kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen>
            u_acc{};
        std::array<double,
                   kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize>
            u_samp{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> lane_dev_idx{};
        lane_dev_idx.fill(-1);

        bool use_pending_dev = false;
        int32_t dev_draft_stride = 0;
        if (ctx.pending_dflash.active) {
            size_t consumed_pending = 0;
            size_t accounted_pending = 0;
            bool compatible = true;
            for (size_t b = 0; b < B; ++b) {
                const int32_t dl =
                    worker_find_pending_dflash_lane(ctx, group_reqs[b].get());
                if (dl >= 0) {
                    const int k_b = group_lane_blk[b] - 1;
                    if (k_b >= 1) {
                        if (ctx.pending_dflash.draft_k >= k_b) {
                            lane_dev_idx[b] = dl;
                            ++consumed_pending;
                            ++accounted_pending;
                        } else {
                            compatible = false;
                        }
                    } else {
                        // 单步普通逐词生成通道会丢弃任何过期的待校验草稿。
                        ++accounted_pending;
                    }
                }
            }
            if (compatible && consumed_pending > 0u &&
                accounted_pending == ctx.pending_dflash.count) {
                use_pending_dev = true;
                dev_draft_stride = ctx.pending_dflash.draft_k;
            } else {
                worker_flush_pending_dflash_draft(ctx);
                lane_dev_idx.fill(-1);
            }
        }

        const bool use_ragged_bt_cache =
            cfg_.enable_cuda_graphs && !engine_->stage_profile_enabled();
        int max_lane_blk = 1;
        bool all_have_room_for_next = true;
        for (size_t b = 0; b < B; ++b) {
            const auto& rs = group_reqs[b];
            const int blk_b = group_lane_blk[b];
            max_lane_blk = std::max(max_lane_blk, blk_b);
            const size_t rem = rs->emitted < rs->req.max_tokens
                                   ? rs->req.max_tokens - rs->emitted
                                   : 0u;
            if (rem <= static_cast<size_t>(blk_b) ||
                rs->next_decode_pos + static_cast<size_t>(blk_b) + 2u >
                    cfg_.max_seq_len) {
                all_have_room_for_next = false;
            }
        }
        const int pipe_draft_blk =
            (B <= 4u) ? max_lane_blk : std::min(max_lane_blk, 4);
        const bool can_pipeline_next_draft =
            all_have_room_for_next && pipe_draft_blk >= 2 &&
            static_cast<int>(B) * pipe_draft_blk <= 32;
        const int pipe_draft_k =
            can_pipeline_next_draft ? (pipe_draft_blk - 1) : 0;
        std::array<double,
                   kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen>
            next_sel_u{};

        for (size_t b = 0; b < B; ++b) {
            const auto& rs = group_reqs[b];
            const int blk_b = group_lane_blk[b];
            const int k_b = blk_b - 1;
            rs->invalidate_dflash_branch_b();
            ++rs->summary.scheduler_steps;
            prev_anchors[b] = *rs->pending_tok;
            const BlockTableLaneKey bt_key{rs->sid, rs->pages.size()};
            auto& l = lanes[b];
            l.anchor_tok = static_cast<int64_t>(prev_anchors[b]);
            l.ple_prior = rs->ple_prior;
            l.start_pos = rs->next_decode_pos;
            l.kv_valid_start = rs->dflash_kv_valid_start;
            l.state_slot = rs->state_slot;
            l.pages = rs->pages;
            l.block_table_dirty =
                !use_ragged_bt_cache ||
                !(dflash_batch_verify_bt_keys_[b] == bt_key);
            l.block_size = blk_b;
            if (k_b >= 1) {
                l.host_inline_expected_accept = rs->dflash_last_expected_accept;
                if (use_pending_dev && lane_dev_idx[b] >= 0) {
                    l.device_draft_lane = lane_dev_idx[b];
                    l.drafts = {};
                } else {
                    l.device_draft_lane = -1;
                    l.drafts = std::span<const int32_t>(
                        rs->dflash_drafts.data(), static_cast<size_t>(k_b));
                }
            } else {
                l.device_draft_lane = -1;
                l.drafts = {};
            }
            l.temperature =
                is_stochastic ? rs->base_sampling.temperature : 0.0f;
            l.top_k = is_stochastic ? rs->base_sampling.top_k : -1;
            l.top_p = is_stochastic ? rs->base_sampling.top_p : 1.0f;
            if (is_stochastic) {
                for (int d = 0; d < k_b; ++d) {
                    u_acc[b * kEngineDFlash2MaxDraftLen +
                          static_cast<size_t>(d)] = rs->rng.next_uniform();
                }
                for (int t = 0; t < blk_b; ++t) {
                    u_samp[b * kEngineDFlash2MaxBlockSize +
                           static_cast<size_t>(t)] = rs->rng.next_uniform();
                }
                if (can_pipeline_next_draft) {
                    for (int d = 0; d < pipe_draft_k; ++d) {
                        next_sel_u[b * static_cast<size_t>(pipe_draft_k) +
                                   static_cast<size_t>(d)] =
                            rs->rng.next_uniform();
                    }
                }
            }
        }

        Q4Engine::DFlash2BatchVerifyInputs bvin{};
        bvin.lanes = std::span<const Q4Engine::DFlash2BatchLaneInput>(
            lanes.data(), B);
        bvin.greedy_limits = use_limits ? &limits : nullptr;
        bvin.block_size =
            can_pipeline_next_draft ? pipe_draft_blk : max_lane_blk;
        bvin.is_stochastic = is_stochastic;
        bvin.launch_next_draft = can_pipeline_next_draft;
        bvin.device_draft_stride = use_pending_dev ? dev_draft_stride : 0;
        bvin.host_u_accept = is_stochastic ? u_acc.data() : nullptr;
        bvin.host_u_sample = is_stochastic ? u_samp.data() : nullptr;
        bvin.host_next_selector_uniforms =
            (is_stochastic && can_pipeline_next_draft) ? next_sel_u.data()
                                                       : nullptr;

        ctx.pending_dflash.reset();

        const Q4Engine::DFlash2VerifyBatchResult bres =
            engine_->forward_decode_dflash_verify_ragged(bvin);
        const bool pipelined_draft_launched =
            can_pipeline_next_draft && B > 0u &&
            bres.lanes[0].next_draft_launched;
        if (pipelined_draft_launched) {
            ctx.pending_dflash.active = true;
            ctx.pending_dflash.draft_k = pipe_draft_k;
            ctx.pending_dflash.bucket_b = static_cast<int>(B);
            ctx.pending_dflash.count = B;
            for (size_t b = 0; b < B; ++b) {
                ctx.pending_dflash.reqs[b] = group_reqs[b];
                ctx.pending_dflash.device_lanes[b] = static_cast<int32_t>(b);
            }
        }
        if (use_ragged_bt_cache) {
            for (size_t b = 0; b < B; ++b) {
                dflash_batch_verify_bt_keys_[b] = BlockTableLaneKey{
                    group_reqs[b]->sid, group_reqs[b]->pages.size()};
            }
            for (size_t b = B; b < kEngineDFlash2MaxVerifyBatch; ++b) {
                dflash_batch_verify_bt_keys_[b] = BlockTableLaneKey{};
            }
        } else {
            dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
        }

        // Commit all B lanes on CPU and gather surviving lanes for next step.
        std::array<std::shared_ptr<RequestState>, kEngineDFlash2MaxVerifyBatch>
            live_surv{};
        std::array<const DFlashAdaptiveController*,
                   kEngineDFlash2MaxVerifyBatch>
            live_surv_ctrls{};
        size_t live_surv_count = 0u;

        for (size_t b = 0; b < B; ++b) {
            const auto& rs = group_reqs[b];
            const int blk_b = group_lane_blk[b];
            const int k_b = blk_b - 1;
            bool fin = false;
            if (k_b <= 0) {
                // 不规则批次内的纯单步普通逐词生成通道（K_b == 0）。
                const size_t start_pos_pre = rs->next_decode_pos;
                const int32_t emitted = bres.lanes[b].emitted_token;
                rs->draft_from_ngram = false;
                rs->draft_source = DraftSource::None;
                rs->dflash_last_expected_accept = -1.0f;
                rs->ple_prior = {rs->ple_prior[1],
                                 static_cast<int64_t>(prev_anchors[b])};
                ple_histories_[rs->sid] = rs->ple_prior;
                if (rs->dflash_kv_len != start_pos_pre) {
                    rs->dflash_kv_valid_start = start_pos_pre;
                }
                rs->dflash_kv_len = start_pos_pre + 1u;
                dflash_slot_kv_meta_[rs->state_slot] = {
                    rs->dflash_kv_len, rs->dflash_kv_valid_start};
                if (rs->dflash_adaptive.in_bypass()) {
                    rs->dflash_adaptive.on_bypass_step();
                }
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    metrics_.decode_tokens_total += 1u;
                }
                std::string pool_err;
                const std::span<const int32_t> computed_tok(
                    &prev_anchors[b], 1u);
                if (!pool.commit_tokens(rs->sid, computed_tok, emitted,
                                        &pool_err)) {
                    throw std::runtime_error(
                        "Q4EngineBackend(DFlash2-ragged): commit_tokens "
                        "failed: " +
                        pool_err);
                }
                rs->next_decode_pos = start_pos_pre + 1u;
                rs->pending_tok = emitted;

                bool alive = true;
                bool hit_eos = false;
                size_t pushed = 0u;
                if (rs->emitted < rs->req.max_tokens) {
                    alive = worker_push_token(rs, emitted, start_pos_pre + 1u,
                                       /*from_draft=*/false);
                    pushed = 1u;
                    if (alive && worker_is_stop_token(rs, emitted)) {
                        hit_eos = true;
                        rs->summary.finish_reason = "stop";
                    }
                }
                fin = !alive || hit_eos || rs->emitted >= rs->req.max_tokens;
                if (rs->spec_drafter && !fin) {
                    rs->spec_drafter->append_token(emitted);
                }
                ctx.sched.on_step_complete(rs->request_id, pushed, pushed, fin);
                if (fin) {
                    if (pipelined_draft_launched) {
                        worker_flush_pending_dflash_draft(ctx);
                    }
                    ctx.active_map.erase(rs->request_id);
                    worker_finalize_request(ctx, rs, !alive);
                }
            } else {
                std::array<int32_t, kEngineDFlash2MaxDraftLen>
                    verified_drafts{};
                for (int i = 0; i < bres.lanes[b].accepted && i < k_b; ++i) {
                    verified_drafts[static_cast<size_t>(i)] =
                        bres.lanes[b].committed_tokens[static_cast<size_t>(i)];
                }
                fin = worker_commit_dflash_lane_result(ctx, sync_greedy,
                    rs, bres.lanes[b], prev_anchors[b],
                    std::span<const int32_t>(verified_drafts.data(),
                                             static_cast<size_t>(k_b)),
                    k_b, /*next_draft_is_async=*/pipelined_draft_launched);
            }
            if (!fin) {
                if (!ctx.pending_dflash.active) {
                    rs->has_dflash_drafts = false;
                    rs->dflash_num_drafts = 0;
                } else {
                    rs->has_dflash_drafts = true;
                    rs->dflash_num_drafts = pipe_draft_k;
                    rs->draft_from_ngram = false;
                    rs->draft_source = DraftSource::None;
                    rs->dflash_last_expected_accept = -1.0f;
                }
                const size_t rem = rs->emitted < rs->req.max_tokens
                                       ? rs->req.max_tokens - rs->emitted
                                       : 0u;
                if (rem >= 2u && rs->pending_tok.has_value() &&
                    (rs->next_decode_pos + 2u) <= cfg_.max_seq_len) {
                    live_surv[live_surv_count] = rs;
                    live_surv_ctrls[live_surv_count] = &rs->dflash_adaptive;
                    ++live_surv_count;
                }
            }
        }

        // Zero-sync async next-step drafting for surviving lanes ONLY when
        // pipelined GPU draft was NOT already launched (or was flushed on EOS).
        if (!ctx.pending_dflash.active && live_surv_count > 0u) {
            const RaggedBatchPlan next_plan = worker_plan_ragged_dflash(ctx,
                df_cfg_blk, {live_surv_ctrls.data(), live_surv_count},
                is_stochastic);
            if (!next_plan.all_bypass) {
                // Merge all surviving neural-draft lanes into ONE single-pass
                // causal async draft when Bn * max_d_blk <= 32!
                std::array<std::shared_ptr<RequestState>,
                           kEngineDFlash2MaxVerifyBatch>
                    all_draft_reqs{};
                size_t all_draft_n = 0u;
                int max_d_blk = 0;
                for (size_t s_i = 0; s_i < live_surv_count; ++s_i) {
                    const auto& rs = live_surv[s_i];
                    int nb = next_plan.lane_blk[s_i];
                    if (nb >= 2 &&
                        rs->next_decode_pos + static_cast<size_t>(nb) >
                            cfg_.max_seq_len) {
                        const size_t max_fit =
                            cfg_.max_seq_len - rs->next_decode_pos;
                        nb = clamp_ragged_dflash_blk(nb, max_fit);
                    }
                    if (nb < 2) {
                        rs->has_dflash_drafts = false;
                        rs->dflash_num_drafts = 0;
                        continue;
                    }
                    int spec_blk = 0;
                    if (worker_try_hybrid_spec_dflash_draft(ctx,
                            rs, nb, /*allow_downsize_to_4=*/false, spec_blk)) {
                        continue;
                    }
                    all_draft_reqs[all_draft_n++] = rs;
                    max_d_blk = std::max(max_d_blk, nb);
                }
                if (all_draft_n > 0u && max_d_blk >= 2) {
                    const int d_blk =
                        (static_cast<int>(all_draft_n) * max_d_blk <= 32)
                            ? max_d_blk
                            : std::min(max_d_blk, 4);
                    const int d_k = d_blk - 1;
                    std::array<int32_t, kEngineDFlash2MaxVerifyBatch> b_slots{};
                    std::array<int32_t, kEngineDFlash2MaxVerifyBatch> b_lens{};
                    std::array<int32_t, kEngineDFlash2MaxVerifyBatch> b_starts{};
                    std::array<int32_t, kEngineDFlash2MaxVerifyBatch> b_anchors{};
                    std::array<float, kEngineDFlash2MaxVerifyBatch> b_temps{};
                    std::array<float, kEngineDFlash2MaxVerifyBatch> b_top_ps{};
                    std::array<double,
                               kEngineDFlash2MaxVerifyBatch *
                                   kEngineDFlash2MaxDraftLen>
                        b_uniforms{};
                    for (size_t j = 0; j < all_draft_n; ++j) {
                        const auto& drs = all_draft_reqs[j];
                        b_slots[j] = static_cast<int32_t>(drs->state_slot);
                        b_lens[j] = static_cast<int32_t>(drs->dflash_kv_len);
                        b_starts[j] =
                            static_cast<int32_t>(drs->dflash_kv_valid_start);
                        b_anchors[j] = *drs->pending_tok;
                        if (is_stochastic) {
                            b_temps[j] = drs->base_sampling.temperature;
                            b_top_ps[j] = drs->base_sampling.top_p;
                            for (int d = 0; d < d_k; ++d) {
                                b_uniforms[j * static_cast<size_t>(d_k) +
                                           static_cast<size_t>(d)] =
                                    drs->rng.next_uniform();
                            }
                        }
                    }
                    const int draft_bucket_b =
                        engine_->dflash_draft_batch_async(
                            std::span<const int32_t>(b_slots.data(),
                                                     all_draft_n),
                            std::span<const int32_t>(b_lens.data(),
                                                     all_draft_n),
                            std::span<const int32_t>(b_starts.data(),
                                                     all_draft_n),
                            std::span<const int32_t>(b_anchors.data(),
                                                     all_draft_n),
                            d_blk, !is_stochastic,
                            is_stochastic ? b_temps.data() : nullptr,
                            is_stochastic ? b_uniforms.data() : nullptr,
                            is_stochastic ? b_top_ps.data() : nullptr);
                    ctx.pending_dflash.reset();
                    ctx.pending_dflash.active = true;
                    ctx.pending_dflash.draft_k = d_k;
                    ctx.pending_dflash.bucket_b = std::max(
                        draft_bucket_b, static_cast<int>(all_draft_n));
                    ctx.pending_dflash.count = all_draft_n;
                    for (size_t j = 0; j < all_draft_n; ++j) {
                        auto& drs = all_draft_reqs[j];
                        ctx.pending_dflash.reqs[j] = drs;
                        ctx.pending_dflash.device_lanes[j] =
                            static_cast<int32_t>(j);
                        drs->has_dflash_drafts = true;
                        drs->dflash_num_drafts = d_k;
                        drs->draft_from_ngram = false;
                        drs->draft_source = DraftSource::None;
                        drs->dflash_last_expected_accept = -1.0f;
                    }
                }
            }
        }
    } catch (...) {
        worker_abort_dflash_verify(ctx);
        const auto ep = std::current_exception();
        for (const auto& rs : group_reqs) {
            if (ctx.active_map.erase(rs->request_id) > 0) {
                ctx.sched.cancel(rs->request_id);
                worker_finalize_request(ctx, rs, false, ep);
            }
        }
    }
}

void Q4EngineBackend::worker_run_dflash2_b1_step(
    WorkerContext& ctx,
    bool sync_greedy,
    std::shared_ptr<RequestState> rs,
    int group_blk,
    bool is_stochastic) {
    SessionPool& pool = engine_->sessions();
    const int group_k = group_blk - 1;
    ++rs->summary.scheduler_steps;
    try {
        const int32_t anchor = *rs->pending_tok;
        // B=1 2-Branch DFlash2 Tree / Dynamic Router gated by Q4_DFLASH_TREE=1|2|3!
        const int df_tree_mode =
            engine_->dflash_tree_b1_supported() ? dflash_tree_mode(is_stochastic) : 0;
        const bool use_router3_blk4 =
            (df_tree_mode == 3) && (group_blk == 4) && !rs->penalties_active;
        const int r3_req_k =
            !is_stochastic
                ? 0
                : ((rs->base_sampling.temperature <= 0.0f)
                       ? 1
                       : rs->base_sampling.top_k);
        const int r3_vis_tier =
            ((rs->next_decode_pos + static_cast<size_t>(group_blk)) / 4u <= 512u)
                ? 0
                : 1;
        // 当 3 路动态路由器在两份 blk=4 校验固化执行图都录制完成前切换 Lin4<->Tree2x4 时，
        // 保护设备端草稿消费（防止按需录制时的占位数据覆盖 dflash_draft_tokens_dev_）。
        const bool r3_graphs_ready =
            !use_router3_blk4 || !cfg_.enable_cuda_graphs ||
            engine_->stage_profile_enabled() ||
            engine_->dflash_router3_b1_graphs_ready(
                is_stochastic, r3_req_k, r3_vis_tier);
        // Check if solitary B=1 pipelined draft is live on device (tree / linear).
        const bool use_device_tree_drafts =
            r3_graphs_ready &&
            ctx.pending_dflash.active &&
            ctx.pending_dflash.is_tree &&
            ctx.pending_dflash.count == 1u &&
            ctx.pending_dflash.reqs[0].get() == rs.get() &&
            ctx.pending_dflash.draft_k == group_k;
        const bool use_device_drafts =
            r3_graphs_ready &&
            ctx.pending_dflash.active &&
            (!ctx.pending_dflash.is_tree || ctx.pending_dflash.is_router3) &&
            ctx.pending_dflash.count == 1u &&
            ctx.pending_dflash.reqs[0].get() == rs.get() &&
            ctx.pending_dflash.device_lanes[0] == 0 &&
            ctx.pending_dflash.draft_k == group_k;
        const size_t rem =
            rs->emitted < rs->req.max_tokens
                ? rs->req.max_tokens - rs->emitted
                : 0;
        const bool likely_finishes_now =
            (rem >= 2u) &&
            (rem <= static_cast<size_t>(group_blk)) &&
            (rs->dflash_adaptive.verify_steps() > 0) &&
            (rs->dflash_adaptive.ewma_accepted() >=
             static_cast<float>(rem - 1u) * 0.90f);
        // Skip neural drafting in these cases.
        // (a) lane is on a probe or near a block-size transition boundary,
        // (b) lane is currently in a zero-cost HybridSpecDrafter exact-match chain.
        const bool defer_for_transition =
            ctx.df_smart_next_env && rs->dflash_adaptive.may_transition_block_size();
        const bool in_hybrid_spec_chain =
            ctx.df_hybrid_spec_active && rs->draft_from_ngram;
        const bool launch_next = (rem >= 2u) && !likely_finishes_now &&
                                 !defer_for_transition && !in_hybrid_spec_chain;

        // Symmetric post-commit async re-arm for solitary B=1 when launch_next
        // was deferred (near 8->4->0 / 4->8 / probe boundary): decides exact
        // next_blk & tree-vs-linear mode BEFORE launching draft (zero wasted
        // draft on 8->4, zero sync stall on deferred prose tree steps!).
        auto rearm_b1_post_commit = [&](int next_blk) {
            if (next_blk < 2 || !rs->pending_tok.has_value()) return;
            const size_t rem_after =
                rs->emitted < rs->req.max_tokens
                    ? rs->req.max_tokens - rs->emitted
                    : 0u;
            if (rem_after < 2u || (rs->next_decode_pos + 2u) > cfg_.max_seq_len) {
                return;
            }
            int clamped_next_blk = next_blk;
            if (df_tree_mode == 2 && !rs->penalties_active && clamped_next_blk > 4) {
                clamped_next_blk = 4;
            }
            if (rs->next_decode_pos + static_cast<size_t>(clamped_next_blk) >
                cfg_.max_seq_len) {
                clamped_next_blk = static_cast<int>(
                    cfg_.max_seq_len - rs->next_decode_pos);
            }
            if (clamped_next_blk < 2) return;
            int spec_blk = 0;
            if (worker_try_hybrid_spec_dflash_draft(ctx,
                    rs, clamped_next_blk,
                    /*allow_downsize_to_4=*/true, spec_blk)) {
                // Zero-cost exact suffix/tool match ready for next verify!
                rs->dflash_router3_metrics_valid = false;
                return;
            }
            const int next_k = clamped_next_blk - 1;
            const bool want_next_tree =
                (df_tree_mode > 0) && (clamped_next_blk == 4) &&
                !rs->penalties_active;
            const int req_k =
                !is_stochastic
                    ? 0
                    : ((rs->base_sampling.temperature <= 0.0f)
                           ? 1
                           : rs->base_sampling.top_k);
            const int vis_tier =
                ((rs->dflash_kv_len +
                  static_cast<size_t>(clamped_next_blk)) /
                     4u <=
                 512u)
                    ? 0
                    : 1;
            if (want_next_tree) {
                std::array<double, kEngineDFlash2MaxDraftLen> next_u_a{};
                std::array<double, kEngineDFlash2MaxDraftLen> next_u_b{};
                if (is_stochastic) {
                    for (int d = 0; d < next_k; ++d) {
                        next_u_a[static_cast<size_t>(d)] = rs->rng.next_uniform();
                        next_u_b[static_cast<size_t>(d)] = rs->rng.next_uniform();
                    }
                }
                const bool can_async_tree =
                    cfg_.enable_cuda_graphs &&
                    !engine_->stage_profile_enabled() &&
                    ((df_tree_mode == 3)
                         ? engine_->dflash_router3_b1_graphs_ready(
                               is_stochastic, req_k, vis_tier)
                         : engine_->dflash_tree_b1_graphs_ready(
                               clamped_next_blk, is_stochastic, req_k, vis_tier));
                if (can_async_tree) {
                    engine_->dflash_draft_initial_tree_b1(
                        static_cast<int>(rs->state_slot),
                        static_cast<int>(rs->dflash_kv_len),
                        static_cast<int>(rs->dflash_kv_valid_start),
                        *rs->pending_tok, clamped_next_blk, !is_stochastic,
                        is_stochastic ? rs->base_sampling.temperature : 0.0f,
                        is_stochastic ? next_u_a.data() : nullptr,
                        is_stochastic ? next_u_b.data() : nullptr,
                        /*host_out_drafts_a=*/nullptr,
                        /*host_out_drafts_b=*/nullptr,
                        is_stochastic ? rs->base_sampling.top_p : 1.0f,
                        /*host_out_expected_accept=*/nullptr);
                    ctx.pending_dflash.reset();
                    ctx.pending_dflash.active = true;
                    ctx.pending_dflash.is_tree = true;
                    ctx.pending_dflash.is_router3 = (df_tree_mode == 3);
                    ctx.pending_dflash.draft_k = next_k;
                    ctx.pending_dflash.bucket_b = 1;
                    ctx.pending_dflash.count = 1u;
                    ctx.pending_dflash.reqs[0] = rs;
                    ctx.pending_dflash.device_lanes[0] = 0;
                    rs->dflash_last_expected_accept = -1.0f;
                    rs->dflash_router3_metrics_valid = false;
                } else {
                    float exp_acc = -1.0f;
                    engine_->dflash_draft_initial_tree_b1(
                        static_cast<int>(rs->state_slot),
                        static_cast<int>(rs->dflash_kv_len),
                        static_cast<int>(rs->dflash_kv_valid_start),
                        *rs->pending_tok, clamped_next_blk, !is_stochastic,
                        is_stochastic ? rs->base_sampling.temperature : 0.0f,
                        is_stochastic ? next_u_a.data() : nullptr,
                        is_stochastic ? next_u_b.data() : nullptr,
                        rs->dflash_drafts.data(),
                        rs->dflash_tree_drafts_b.data(),
                        is_stochastic ? rs->base_sampling.top_p : 1.0f,
                        &exp_acc,
                        &rs->dflash_router3_metrics);
                    rs->dflash_last_expected_accept = exp_acc;
                    rs->dflash_router3_metrics_valid = true;
                }
                rs->has_dflash_drafts = true;
                rs->has_dflash_tree_drafts = true;
                rs->dflash_num_drafts = next_k;
                rs->draft_from_ngram = false;
                rs->draft_source = DraftSource::None;
                return;
            }

            std::array<double, kEngineDFlash2MaxDraftLen> next_u{};
            if (is_stochastic) {
                for (int d = 0; d < next_k; ++d) {
                    next_u[static_cast<size_t>(d)] = rs->rng.next_uniform();
                }
            }
            const bool can_async_rearm =
                (clamped_next_blk == 4 || clamped_next_blk == 8) &&
                cfg_.enable_cuda_graphs &&
                !engine_->stage_profile_enabled() &&
                engine_->dflash_b1_graphs_ready(
                    clamped_next_blk, is_stochastic, req_k, vis_tier);
            if (can_async_rearm) {
                engine_->dflash_draft_initial(
                    static_cast<int>(rs->state_slot),
                    static_cast<int>(rs->dflash_kv_len),
                    static_cast<int>(rs->dflash_kv_valid_start),
                    *rs->pending_tok, clamped_next_blk, !is_stochastic,
                    is_stochastic ? rs->base_sampling.temperature : 0.0f,
                    is_stochastic ? next_u.data() : nullptr,
                    /*host_out_drafts=*/nullptr,
                    is_stochastic ? rs->base_sampling.top_p : 1.0f,
                    /*host_out_expected_accept=*/nullptr);
                ctx.pending_dflash.reset();
                ctx.pending_dflash.active = true;
                ctx.pending_dflash.is_tree = false;
                ctx.pending_dflash.draft_k = next_k;
                ctx.pending_dflash.bucket_b = 1;
                ctx.pending_dflash.count = 1u;
                ctx.pending_dflash.reqs[0] = rs;
                ctx.pending_dflash.device_lanes[0] = 0;
                rs->dflash_last_expected_accept = -1.0f;
            } else {
                float exp_acc = -1.0f;
                engine_->dflash_draft_initial(
                    static_cast<int>(rs->state_slot),
                    static_cast<int>(rs->dflash_kv_len),
                    static_cast<int>(rs->dflash_kv_valid_start),
                    *rs->pending_tok, clamped_next_blk, !is_stochastic,
                    is_stochastic ? rs->base_sampling.temperature : 0.0f,
                    is_stochastic ? next_u.data() : nullptr,
                    rs->dflash_drafts.data(),
                    is_stochastic ? rs->base_sampling.top_p : 1.0f,
                    &exp_acc);
                rs->dflash_last_expected_accept = exp_acc;
            }
            rs->has_dflash_drafts = true;
            rs->has_dflash_tree_drafts = false;
            rs->dflash_num_drafts = next_k;
            rs->draft_from_ngram = false;
            rs->draft_source = DraftSource::None;
        };

        const bool try_dflash_tree =
            (df_tree_mode > 0) && (group_blk == 4) && !rs->penalties_active &&
            (df_tree_mode != 3 || rs->dflash_router3_want_tree) &&
            (use_device_tree_drafts ||
             (rs->has_dflash_drafts && rs->has_dflash_tree_drafts &&
              rs->dflash_num_drafts >= group_k));
        if (try_dflash_tree) {
            const size_t start_pos_pre = rs->next_decode_pos;
            const SessionStats st = pool.stats();
            const size_t need_pages = prompt_tail_snapshot_required_free_pages(
                start_pos_pre, start_pos_pre + static_cast<size_t>(group_blk),
                rs->pages.size(), pool.config().page_tokens);
            if (st.free_state_slots >= 2u && st.free_pages >= need_pages) {
                std::string tree_err;
                SessionId scratch_sid =
                    pool.fork_session(rs->sid, kInvalidSession, &tree_err);
                detail::SessionGuard scratch_guard{pool, scratch_sid};

                if (scratch_sid != kInvalidSession) {
                    auto scratch_wp = pool.prepare_write(
                        scratch_sid,
                        start_pos_pre + static_cast<size_t>(group_blk),
                        &tree_err);
                    if (scratch_wp.has_value() &&
                        scratch_wp->target_state_slot != kInvalidStateSlot &&
                        scratch_wp->target_state_slot != rs->state_slot) {
                        if (!use_device_tree_drafts) {
                            worker_flush_pending_dflash_draft(ctx);
                        } else {
                            ctx.pending_dflash.reset();
                        }
                        dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
                        // Copy ONLY QSA tail KV page(s) (ZERO 61.4 MiB GDN SSM copy &
                        // ZERO 10 MiB DFlash2 KV copy — OOP alias handles GDN SSM!).
                        engine_->execute_page_copies(scratch_wp->page_copies);

                        std::array<double, 3> u_acc_a{};
                        std::array<double, 3> u_acc_b{};
                        std::array<double, 4> u_samp{};
                        std::array<double, 3> next_sel_u_a{};
                        std::array<double, 3> next_sel_u_b{};
                        if (is_stochastic) {
                            for (int d = 0; d < group_k; ++d) {
                                u_acc_a[static_cast<size_t>(d)] = rs->rng.next_uniform();
                                u_acc_b[static_cast<size_t>(d)] = rs->rng.next_uniform();
                                next_sel_u_a[static_cast<size_t>(d)] = rs->rng.next_uniform();
                                next_sel_u_b[static_cast<size_t>(d)] = rs->rng.next_uniform();
                            }
                            for (int t = 0; t < group_blk; ++t) {
                                u_samp[static_cast<size_t>(t)] = rs->rng.next_uniform();
                            }
                        }

                        Q4Engine::DFlash2TreeB1VerifyInputs tvin{};
                        tvin.anchor_tok = static_cast<int64_t>(anchor);
                        tvin.ple_prior = rs->ple_prior;
                        tvin.start_pos = start_pos_pre;
                        tvin.kv_valid_start = rs->dflash_kv_valid_start;
                        tvin.slot_main = rs->state_slot;
                        tvin.slot_scratch = scratch_wp->target_state_slot;
                        tvin.pages_a = rs->pages;
                        tvin.pages_b = scratch_wp->target_pages;
                        tvin.block_size = group_blk;
                        tvin.is_stochastic = is_stochastic;
                        tvin.launch_next_draft = launch_next;
                        tvin.host_inline_expected_accept = rs->dflash_last_expected_accept;
                        tvin.host_inline_drafts_a =
                            use_device_tree_drafts ? nullptr : rs->dflash_drafts.data();
                        tvin.host_inline_drafts_b =
                            use_device_tree_drafts ? nullptr : rs->dflash_tree_drafts_b.data();
                        if (is_stochastic) {
                            tvin.temperature = rs->base_sampling.temperature;
                            tvin.top_k = rs->base_sampling.top_k;
                            tvin.top_p = rs->base_sampling.top_p;
                            tvin.host_u_accept_a = u_acc_a.data();
                            tvin.host_u_accept_b = u_acc_b.data();
                            tvin.host_u_sample = u_samp.data();
                            tvin.host_next_selector_uniforms_a = next_sel_u_a.data();
                            tvin.host_next_selector_uniforms_b = next_sel_u_b.data();
                        }

                        const Q4Engine::DFlash2TreeVerifyStepResult tres =
                            engine_->forward_decode_dflash_verify_tree_b1(tvin);
                        dflash_b1_verify_bt_key_ = BlockTableLaneKey{};

                        if (tres.winning_branch == 1) {
                            // Branch B won: queue 10 MiB DFlash2 KV copy (FIFO after
                            // pipelined next draft) + O(1) SessionPool handoff!
                            const StateSlotId old_slot = rs->state_slot;
                            const StateSlotId new_slot = scratch_wp->target_state_slot;
                            engine_->dflash_copy_kv_slot(
                                static_cast<int>(old_slot),
                                static_cast<int>(new_slot));
                            if (auto it_m = dflash_slot_kv_meta_.find(old_slot);
                                it_m != dflash_slot_kv_meta_.end()) {
                                dflash_slot_kv_meta_[new_slot] = it_m->second;
                            }
                            const SessionId old_sid = rs->sid;
                            pool.set_active(scratch_sid, true);
                            worker_transfer_tree_ancestry(old_sid, scratch_sid);
                            ple_histories_.erase(old_sid);
                            pool.destroy_session(old_sid);
                            rs->sid = scratch_sid;
                            rs->summary.session_id = scratch_sid;
                            rs->state_slot = new_slot;
                            rs->pages = std::move(scratch_wp->target_pages);
                            scratch_guard.sid = kInvalidSession;
                        } else {
                            pool.destroy_session(scratch_sid);
                            scratch_guard.sid = kInvalidSession;
                        }

                        Q4Engine::DFlash2VerifyStepResult res{};
                        res.drafted = tres.drafted;
                        res.accepted = tres.accepted;
                        res.rejected = tres.rejected;
                        res.emitted_token = tres.emitted_token;
                        res.committed_tokens = tres.committed_tokens;
                        res.next_draft_launched = tres.next_draft_launched;
                        res.expected_accept =
                            (use_router3_blk4 && rs->dflash_router3_chosen_exp_acc >= 0.0f)
                                ? rs->dflash_router3_chosen_exp_acc
                                : tres.expected_accept;

                        std::array<int32_t, kEngineDFlash2MaxDraftLen> verified_drafts{};
                        for (int i = 0; i < res.accepted && i < group_k; ++i) {
                            verified_drafts[static_cast<size_t>(i)] =
                                res.committed_tokens[static_cast<size_t>(i)];
                        }
                        rs->dflash_router3_metrics_valid = false;
                        if (res.next_draft_launched) {
                            ctx.pending_dflash.reset();
                            ctx.pending_dflash.active = true;
                            ctx.pending_dflash.is_tree = true;
                            ctx.pending_dflash.is_router3 = use_router3_blk4;
                            ctx.pending_dflash.draft_k = group_k;
                            ctx.pending_dflash.bucket_b = 1;
                            ctx.pending_dflash.count = 1u;
                            ctx.pending_dflash.reqs[0] = rs;
                            ctx.pending_dflash.device_lanes[0] = 0;
                            rs->has_dflash_drafts = true;
                            rs->has_dflash_tree_drafts = true;
                            rs->dflash_num_drafts = group_k;
                        } else {
                            ctx.pending_dflash.reset();
                            rs->has_dflash_drafts = false;
                            rs->has_dflash_tree_drafts = false;
                            rs->dflash_num_drafts = 0;
                        }
                        int next_blk = 0;
                        const bool fin = worker_commit_dflash_lane_result(ctx, sync_greedy,
                            rs, res, anchor,
                            std::span<const int32_t>(verified_drafts.data(),
                                                     static_cast<size_t>(group_k)),
                            group_k, res.next_draft_launched, &next_blk);
                        if (!fin && !res.next_draft_launched) {
                            rearm_b1_post_commit(next_blk);
                        }
                        return;
                    }
                }
            }
        }

        if (!use_device_drafts) {
            worker_flush_pending_dflash_draft(ctx);
        } else {
            ctx.pending_dflash.reset();
        }
        dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
        const BlockTableLaneKey bt_key{rs->sid, rs->pages.size()};
        const bool bt_dirty = !(dflash_b1_verify_bt_key_ == bt_key);

        std::array<double, kEngineDFlash2MaxDraftLen> u_acc{};
        std::array<double, kEngineDFlash2MaxBlockSize> u_samp{};
        std::array<double, kEngineDFlash2MaxDraftLen> next_sel_u{};
        std::array<double, 3> next_sel_u_b{};
        if (is_stochastic) {
            for (int d = 0; d < group_k; ++d) {
                u_acc[static_cast<size_t>(d)] = rs->rng.next_uniform();
                next_sel_u[static_cast<size_t>(d)] = rs->rng.next_uniform();
            }
            if (use_router3_blk4) {
                for (int d = 0; d < 3; ++d) {
                    next_sel_u_b[static_cast<size_t>(d)] = rs->rng.next_uniform();
                }
            }
            for (int t = 0; t < group_blk; ++t) {
                u_samp[static_cast<size_t>(t)] = rs->rng.next_uniform();
            }
        }

        Q4Engine::DFlash2B1VerifyInputs vin{};
        vin.anchor_tok = static_cast<int64_t>(anchor);
        vin.ple_prior = rs->ple_prior;
        vin.start_pos = rs->next_decode_pos;
        vin.kv_valid_start = rs->dflash_kv_valid_start;
        vin.state_slot = rs->state_slot;
        vin.pages = rs->pages;
        vin.block_table_dirty = bt_dirty;
        vin.block_size = group_blk;
        vin.is_stochastic = is_stochastic;
        vin.launch_next_draft = launch_next;
        vin.use_router3_next_draft = use_router3_blk4;
        vin.host_inline_expected_accept = rs->dflash_last_expected_accept;
        vin.host_inline_draft_tokens =
            use_device_drafts ? nullptr : rs->dflash_drafts.data();
        if (is_stochastic) {
            vin.temperature = rs->base_sampling.temperature;
            vin.top_k = rs->base_sampling.top_k;
            vin.top_p = rs->base_sampling.top_p;
            vin.host_u_accept = u_acc.data();
            vin.host_u_sample = u_samp.data();
            vin.host_next_selector_uniforms = next_sel_u.data();
            vin.host_next_selector_uniforms_b =
                use_router3_blk4 ? next_sel_u_b.data() : nullptr;
        }

        Q4Engine::DFlash2VerifyStepResult res =
            engine_->forward_decode_dflash_verify_b1(vin);
        if (use_router3_blk4 && rs->dflash_router3_chosen_exp_acc >= 0.0f) {
            res.expected_accept = rs->dflash_router3_chosen_exp_acc;
        }
        if (bt_dirty) {
            dflash_b1_verify_bt_key_ = bt_key;
        }
        // Snapshot the exact verified drafts (committed_tokens[0..accepted-1] holds them!).
        std::array<int32_t, kEngineDFlash2MaxDraftLen> verified_drafts{};
        for (int i = 0; i < res.accepted && i < group_k; ++i) {
            verified_drafts[static_cast<size_t>(i)] =
                res.committed_tokens[static_cast<size_t>(i)];
        }
        rs->dflash_router3_metrics_valid = false;
        if (res.next_draft_launched) {
            ctx.pending_dflash.reset();
            ctx.pending_dflash.active = true;
            ctx.pending_dflash.is_tree = use_router3_blk4;
            ctx.pending_dflash.is_router3 = use_router3_blk4;
            ctx.pending_dflash.draft_k = group_k;
            ctx.pending_dflash.bucket_b = 1;
            ctx.pending_dflash.count = 1u;
            ctx.pending_dflash.reqs[0] = rs;
            ctx.pending_dflash.device_lanes[0] = 0;
            rs->has_dflash_drafts = true;
            rs->has_dflash_tree_drafts = use_router3_blk4;
            rs->dflash_num_drafts = group_k;
        } else {
            ctx.pending_dflash.reset();
            rs->has_dflash_drafts = false;
            rs->has_dflash_tree_drafts = false;
            rs->dflash_num_drafts = 0;
        }
        int next_blk = 0;
        const bool fin = worker_commit_dflash_lane_result(ctx, sync_greedy,
            rs, res, anchor,
            std::span<const int32_t>(verified_drafts.data(),
                                     static_cast<size_t>(group_k)),
            group_k, res.next_draft_launched, &next_blk);
        if (!fin && !res.next_draft_launched) {
            rearm_b1_post_commit(next_blk);
        }
    } catch (...) {
        worker_abort_dflash_verify(ctx);
        ctx.active_map.erase(rs->request_id);
        ctx.sched.cancel(rs->request_id);
        worker_finalize_request(ctx, rs, false, std::current_exception());
    }
}

void Q4EngineBackend::worker_run_dflash2_batch_step(
    WorkerContext& ctx,
    bool sync_greedy,
    std::vector<std::shared_ptr<RequestState>>& group_reqs,
    int group_blk,
    bool is_stochastic,
    bool use_limits,
    const Q4Engine::DFlash2GreedyLimits& limits) {
    const int group_k = group_blk - 1;
    // Multi-lane (B=1..8) zero-sync pipelined batched DFlash2 verify + commit +
    // async graphed re-draft (B=2/4/8 buckets, blk=2/4/8).
    dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
    const size_t B = group_reqs.size();
    try {
        std::array<Q4Engine::DFlash2BatchLaneInput, kEngineDFlash2MaxVerifyBatch>
            lanes{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> prev_anchors{};
        std::array<double,
                   kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen>
            u_acc{};
        std::array<double,
                   kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxBlockSize>
            u_samp{};
        std::array<double,
                   kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen>
            next_sel_u{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> lane_dev_idx{};
        lane_dev_idx.fill(-1);

        bool use_pending_dev = false;
        int32_t dev_draft_stride = 0;
        if (ctx.pending_dflash.active) {
            size_t consumed_pending = 0;
            if (ctx.pending_dflash.draft_k >= group_k) {
                for (size_t b = 0; b < B; ++b) {
                    const int32_t dl =
                        worker_find_pending_dflash_lane(ctx, group_reqs[b].get());
                    if (dl >= 0) {
                        lane_dev_idx[b] = dl;
                        ++consumed_pending;
                    }
                }
            }
            if (consumed_pending > 0u &&
                consumed_pending == ctx.pending_dflash.count) {
                use_pending_dev = true;
                dev_draft_stride = ctx.pending_dflash.draft_k;
            } else {
                // Preserve any unconsumed or incompatible pending lanes on host
                // before overwriting dflash_draft_tokens_dev_.
                worker_flush_pending_dflash_draft(ctx);
                lane_dev_idx.fill(-1);
            }
        }

        int max_top_k = 0;
        if (is_stochastic) {
            for (size_t b = 0; b < B; ++b) {
                const auto& rs = group_reqs[b];
                if (rs->base_sampling.temperature > 0.0f) {
                    max_top_k = std::max(max_top_k, rs->base_sampling.top_k);
                } else {
                    max_top_k = std::max(max_top_k, 1);
                }
            }
        }
        const bool use_batch_graph_draft =
            (B >= 2u) &&
            engine_->dflash_can_use_batch_graph(
                B, group_blk, is_stochastic, max_top_k);
        const bool use_batch_bt_cache =
            use_batch_graph_draft && !engine_->stage_profile_enabled();

        for (size_t b = 0; b < B; ++b) {
            const auto& rs = group_reqs[b];
            rs->invalidate_dflash_branch_b();
            ++rs->summary.scheduler_steps;
            prev_anchors[b] = *rs->pending_tok;
            const BlockTableLaneKey bt_key{rs->sid, rs->pages.size()};
            auto& l = lanes[b];
            l.anchor_tok = static_cast<int64_t>(prev_anchors[b]);
            l.ple_prior = rs->ple_prior;
            l.start_pos = rs->next_decode_pos;
            l.kv_valid_start = rs->dflash_kv_valid_start;
            l.state_slot = rs->state_slot;
            l.pages = rs->pages;
            l.block_table_dirty =
                !use_batch_bt_cache ||
                !(dflash_batch_verify_bt_keys_[b] == bt_key);
            l.host_inline_expected_accept = rs->dflash_last_expected_accept;
            if (use_pending_dev && lane_dev_idx[b] >= 0) {
                l.device_draft_lane = lane_dev_idx[b];
                l.drafts = {};
            } else {
                l.device_draft_lane = -1;
                l.drafts = std::span<const int32_t>(
                    rs->dflash_drafts.data(), static_cast<size_t>(group_k));
            }
            l.temperature = is_stochastic ? rs->base_sampling.temperature : 0.0f;
            l.top_k = is_stochastic ? rs->base_sampling.top_k : -1;
            l.top_p = is_stochastic ? rs->base_sampling.top_p : 1.0f;
            if (is_stochastic) {
                for (int d = 0; d < group_k; ++d) {
                    u_acc[b * static_cast<size_t>(group_k) +
                          static_cast<size_t>(d)] = rs->rng.next_uniform();
                }
                for (int t = 0; t < group_blk; ++t) {
                    u_samp[b * static_cast<size_t>(group_blk) +
                           static_cast<size_t>(t)] = rs->rng.next_uniform();
                }
            }
        }

        if (use_batch_graph_draft && is_stochastic) {
            for (size_t b = 0; b < B; ++b) {
                for (int d = 0; d < group_k; ++d) {
                    next_sel_u[b * static_cast<size_t>(group_k) +
                               static_cast<size_t>(d)] =
                        group_reqs[b]->rng.next_uniform();
                }
            }
        }

        Q4Engine::DFlash2BatchVerifyInputs bvin{};
        bvin.lanes = std::span<const Q4Engine::DFlash2BatchLaneInput>(
            lanes.data(), B);
        bvin.greedy_limits = use_limits ? &limits : nullptr;
        bvin.block_size = group_blk;
        bvin.is_stochastic = is_stochastic;
        bvin.launch_next_draft = use_batch_graph_draft;
        bvin.device_draft_stride = use_pending_dev ? dev_draft_stride : 0;
        bvin.host_u_accept = is_stochastic ? u_acc.data() : nullptr;
        bvin.host_u_sample = is_stochastic ? u_samp.data() : nullptr;
        bvin.host_next_selector_uniforms =
            (use_batch_graph_draft && is_stochastic) ? next_sel_u.data() : nullptr;

        // GPU is consuming dflash_draft_tokens_dev_ and launching the next draft.
        ctx.pending_dflash.reset();

        const Q4Engine::DFlash2VerifyBatchResult bres =
            engine_->forward_decode_dflash_verify_batch(bvin);
        const bool batch_next_draft_launched =
            (B > 0u && bres.lanes[0].next_draft_launched);
        if (use_batch_bt_cache && batch_next_draft_launched) {
            for (size_t b = 0; b < B; ++b) {
                dflash_batch_verify_bt_keys_[b] = BlockTableLaneKey{
                    group_reqs[b]->sid, group_reqs[b]->pages.size()};
            }
            for (size_t b = B; b < kEngineDFlash2MaxVerifyBatch; ++b) {
                dflash_batch_verify_bt_keys_[b] = BlockTableLaneKey{};
            }
        } else {
            dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
        }

        // Overlap CPU token commit, SSE streaming, SessionPool commit, scheduler update,
        // and adaptive controller work with the in-flight async B=2..8 next-draft GPU graph!
        std::array<std::shared_ptr<RequestState>, kEngineDFlash2MaxVerifyBatch>
            async_survivors{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> async_survivor_lanes{};
        size_t async_survivor_count = 0;

        std::array<std::shared_ptr<RequestState>, kEngineDFlash2MaxVerifyBatch>
            survivors{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> surv_slots{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> surv_lens{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> surv_starts{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> surv_anchors{};
        std::array<float, kEngineDFlash2MaxVerifyBatch> surv_temps{};
        std::array<float, kEngineDFlash2MaxVerifyBatch> surv_top_ps{};
        std::array<double,
                   kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen>
            surv_uniforms{};
        size_t survivor_count = 0;

        for (size_t b = 0; b < B; ++b) {
            const auto& rs = group_reqs[b];
            // Extract exact verified drafts from GPU verify output so CPU never
            // relies on stale rs->dflash_drafts when drafts lived on GPU.
            std::array<int32_t, kEngineDFlash2MaxDraftLen> verified_drafts{};
            for (int i = 0; i < bres.lanes[b].accepted && i < group_k; ++i) {
                verified_drafts[static_cast<size_t>(i)] =
                    bres.lanes[b].committed_tokens[static_cast<size_t>(i)];
            }
            const bool fin = worker_commit_dflash_lane_result(ctx, sync_greedy,
                rs, bres.lanes[b], prev_anchors[b],
                std::span<const int32_t>(verified_drafts.data(),
                                         static_cast<size_t>(group_k)),
                group_k, /*next_draft_is_async=*/false);
            if (!fin) {
                const size_t rem = rs->emitted < rs->req.max_tokens
                                       ? rs->req.max_tokens - rs->emitted
                                       : 0;
                if (rem >= 2u && rs->pending_tok.has_value()) {
                    if (batch_next_draft_launched) {
                        async_survivors[async_survivor_count] = rs;
                        async_survivor_lanes[async_survivor_count] =
                            static_cast<int32_t>(b);
                        ++async_survivor_count;
                    } else {
                        int spec_blk = 0;
                        if (worker_try_hybrid_spec_dflash_draft(ctx,
                                rs, group_blk, /*allow_downsize_to_4=*/false,
                                spec_blk)) {
                            // Exact suffix/tool match skips neural draft for this lane!
                            continue;
                        }
                        const size_t si = survivor_count++;
                        survivors[si] = rs;
                        surv_slots[si] = static_cast<int32_t>(rs->state_slot);
                        surv_lens[si] = static_cast<int32_t>(rs->dflash_kv_len);
                        surv_starts[si] =
                            static_cast<int32_t>(rs->dflash_kv_valid_start);
                        surv_anchors[si] = *rs->pending_tok;
                        if (is_stochastic) {
                            surv_temps[si] = rs->base_sampling.temperature;
                            surv_top_ps[si] = rs->base_sampling.top_p;
                            for (int d = 0; d < group_k; ++d) {
                                surv_uniforms[si * static_cast<size_t>(group_k) +
                                              static_cast<size_t>(d)] =
                                    rs->rng.next_uniform();
                            }
                        }
                    }
                } else {
                    rs->has_dflash_drafts = false;
                    rs->dflash_num_drafts = 0;
                }
            }
        }

        if (batch_next_draft_launched && async_survivor_count > 0u) {
            // Zero-sync pipelining: keep next-step drafts resident on GPU in
            // dflash_draft_tokens_dev_ for direct consumption on the next step!
            ctx.pending_dflash.reset();
            ctx.pending_dflash.active = true;
            ctx.pending_dflash.draft_k = group_k;
            ctx.pending_dflash.bucket_b = (bres.bucket_batch_size > 0)
                                          ? bres.bucket_batch_size
                                          : static_cast<int>(B);
            ctx.pending_dflash.count = async_survivor_count;
            for (size_t s_i = 0; s_i < async_survivor_count; ++s_i) {
                const auto& rs = async_survivors[s_i];
                ctx.pending_dflash.reqs[s_i] = rs;
                ctx.pending_dflash.device_lanes[s_i] = async_survivor_lanes[s_i];
                rs->has_dflash_drafts = true;
                rs->dflash_num_drafts = group_k;
            }
        }

        if (survivor_count > 0u) {
            std::array<int32_t,
                       kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen>
                batch_drafts{};
            std::array<float, kEngineDFlash2MaxVerifyBatch> surv_exp_acc{};
            surv_exp_acc.fill(-1.0f);
            engine_->dflash_draft_batch(
                std::span<const int32_t>(surv_slots.data(), survivor_count),
                std::span<const int32_t>(surv_lens.data(), survivor_count),
                std::span<const int32_t>(surv_starts.data(), survivor_count),
                std::span<const int32_t>(surv_anchors.data(), survivor_count),
                group_blk, !is_stochastic,
                is_stochastic ? surv_temps.data() : nullptr,
                is_stochastic ? surv_uniforms.data() : nullptr,
                batch_drafts.data(),
                is_stochastic ? surv_top_ps.data() : nullptr,
                surv_exp_acc.data());
            for (size_t s_i = 0; s_i < survivor_count; ++s_i) {
                std::copy_n(batch_drafts.data() +
                                s_i * static_cast<size_t>(group_k),
                            static_cast<size_t>(group_k),
                            survivors[s_i]->dflash_drafts.data());
                survivors[s_i]->dflash_last_expected_accept = surv_exp_acc[s_i];
                survivors[s_i]->has_dflash_drafts = true;
                survivors[s_i]->dflash_num_drafts = group_k;
            }
        }
    } catch (...) {
        worker_abort_dflash_verify(ctx);
        const auto ep = std::current_exception();
        for (const auto& rs : group_reqs) {
            if (ctx.active_map.erase(rs->request_id) > 0) {
                ctx.sched.cancel(rs->request_id);
                worker_finalize_request(ctx, rs, false, ep);
            }
        }
    }
}

bool Q4EngineBackend::worker_run_dflash2_step(WorkerContext& ctx, size_t& df_total_live_b) {
    const int df_cfg_blk = static_cast<int>(engine_->dflash_block_size());
    const size_t df_max_b = engine_->dflash_max_batch_size();

    // Reap cancelled decode items first so batch-size gating sees exact live B.
    auto& df_live_items = ctx.decode_items;
    bool has_greedy = false;
    bool has_stochastic = false;
    size_t greedy_live = 0;
    bool greedy_needs_ar = !cfg_.enable_cuda_graphs || engine_->stage_profile_enabled();
    std::erase_if(df_live_items, [&](const ScheduledItem& item) {
        auto it = ctx.active_map.find(item.request_id);
        if (it == ctx.active_map.end()) return true;
        const auto& rs = it->second;
        if (worker_is_cancelled(rs)) {
            worker_flush_pending_dflash_draft(ctx);
            worker_reap_cancelled_request(ctx, it);
            return true;
        }
        if (!rs->penalties_active) {
            has_greedy |= rs->use_greedy;
            has_stochastic |= !rs->use_greedy;
            if (engine_cfg_.dflash_sync_greedy && rs->use_greedy) {
                ++greedy_live;
                // 不要为了尚未预热或即将结束的通道拆分普通逐词生成批。
                // 任意长度的自定义停止词列表保留在普通逐词生成路径。
                const size_t rem = rs->emitted < rs->req.max_tokens
                    ? rs->req.max_tokens - rs->emitted : 0u;
                greedy_needs_ar |= rs->emitted < rs->dflash_greedy_probe_after ||
                    !rs->pending_tok || rem < 2u ||
                    rs->next_decode_pos + 2u > cfg_.max_seq_len ||
                    rs->dflash_kv_len != rs->next_decode_pos ||
                    rs->dflash_kv_len <= rs->dflash_kv_valid_start ||
                    rs->req.stop_token_ids.size() > Q4Engine::kDFlashMaxSyncStops;
            }
        }
        return false;
    });
    df_total_live_b = df_live_items.size();
    if (df_live_items.empty()) {
        worker_sync_scheduler_stats(ctx);
        return true;
    }

    // When active decode batch exceeds df_max_b (up to 8), do NOT split into df_max_b
    // DFlash2 lanes + remaining regular lanes (which would run two forward passes/step).
    // Fall back cleanly as ONE full batched CUDA-Graph decode step; Path B1/B2/C below
    // handles warm Draft KV commits for B<=8 / commit_to_cache / rem==1 and 0-overhead
    // 跳过无缓存的纯 B > 8 并发批。
    // 分开执行贪心与随机校验会重复读取两次权重；混合普通逐词生成图可让贪心通道
    // 继续使用正常的 BF16 目标模型。
    const bool sync_greedy = greedy_live >= 2u;
    if (sync_greedy) {
        const size_t ar_bucket = select_decode_graph_bucket(greedy_live, engine_cfg_.cuda_graph_buckets);
        greedy_needs_ar |= ar_bucket == 0 || ar_bucket > kEngineDFlash2MaxVerifyBatch;
    }
    if (df_live_items.size() > df_max_b || (sync_greedy && greedy_needs_ar) ||
        (ctx.mixed_ar_enabled && has_greedy && has_stochastic)) {
        worker_flush_pending_dflash_draft(ctx);
        for (const auto& fitem : df_live_items) {
            auto fit = ctx.active_map.find(fitem.request_id);
            if (fit != ctx.active_map.end()) {
                fit->second->discard_dflash_proposal();
            }
        }
    } else {
        auto step = ctx.df_groups.begin_step();
        auto& greedy = ctx.df_groups.greedy;
        auto& stochastic = ctx.df_groups.stochastic;
        auto& df_fallback_items = ctx.df_groups.fallback;
        for (const auto& item : df_live_items) {
            auto it = ctx.active_map.find(item.request_id);
            if (it != ctx.active_map.end()) {
                step.add(item, it->second, cfg_.max_seq_len);
            }
        }

        int df_greedy_blk = 0;
        bool df_greedy_is_ragged = false;
        std::array<int, kEngineDFlash2MaxVerifyBatch> df_greedy_lane_blk{};
        int df_stoch_blk = 0;
        bool df_stoch_is_ragged = false;
        std::array<int, kEngineDFlash2MaxVerifyBatch> df_stoch_lane_blk{};

        worker_prepare_dflash_group(ctx, sync_greedy, df_live_items.size(), df_cfg_blk,
                                    greedy.candidates, greedy.items,
                                    /*is_stochastic=*/false, greedy.ready, df_greedy_blk,
                                    df_greedy_is_ragged, df_greedy_lane_blk, df_fallback_items);
        // Inspect the actual synchronized group, including late arrivals and
        // warm re-arms. Never pull an asynchronous draft back just to gate it.
        if (sync_greedy && ctx.gate_greedy_batch && greedy.ready.size() == df_live_items.size()) {
            bool defer = false;
            for (const auto& rs : greedy.ready) {
                if (rs->dflash_greedy_probe_after != 0u || !rs->has_dflash_drafts ||
                    rs->draft_from_ngram || worker_find_pending_dflash_lane(ctx, rs.get()) >= 0) continue;
                const size_t delay = rs->dflash_adaptive.initial_synchronized_delay(
                    greedy_live, rs->dflash_num_drafts, rs->dflash_last_expected_accept);
                // Mark confident peers as examined too. They can resume immediately
                // if the deferring lane leaves, without delaying the same group twice.
                rs->dflash_greedy_probe_after = rs->emitted + delay;
                defer |= delay != 0;
            }
            if (defer) {
                df_fallback_items.swap(greedy.items);
                greedy.ready.clear();
            }
        }
        worker_prepare_dflash_group(ctx, sync_greedy, df_live_items.size(), df_cfg_blk,
                                    stochastic.candidates, stochastic.items,
                                    /*is_stochastic=*/true, stochastic.ready, df_stoch_blk,
                                    df_stoch_is_ragged, df_stoch_lane_blk, df_fallback_items);
        if (!greedy.ready.empty() && !stochastic.ready.empty()) {
            worker_flush_pending_dflash_draft(ctx);
        }

        auto run_dflash_group =
            [&](std::vector<std::shared_ptr<RequestState>>& group_reqs,
                int group_blk,
                bool is_stochastic,
                bool group_is_ragged,
                const std::array<int, kEngineDFlash2MaxVerifyBatch>& group_lane_blk) {
            if (group_reqs.empty() || group_blk < 2) return;
            Q4Engine::DFlash2GreedyLimits limits{};
            const bool use_limits = sync_greedy && !is_stochastic && group_reqs.size() >= 2u;
            if (use_limits) {
                constexpr int32_t defaults[] = {
                    static_cast<int32_t>(q4::PleTable::eos), kImEndTokenId};
                for (size_t b = 0; b < group_reqs.size(); ++b) {
                    const auto& rs = group_reqs[b];
                    const size_t rem = rs->req.max_tokens - rs->emitted;
                    limits.max_accepted[b] = static_cast<int32_t>(
                        std::min(rem - 1u, kEngineDFlash2MaxDraftLen));
                    std::span<const int32_t> stops(rs->req.stop_token_ids);
                    if (stops.empty()) stops = defaults;
                    limits.stop_count[b] = static_cast<int32_t>(stops.size());
                    std::copy(stops.begin(), stops.end(), limits.stop_ids[b]);
                }
            }
            if (group_is_ragged) {
                worker_run_dflash2_ragged_step(
                    ctx, sync_greedy, df_cfg_blk, group_reqs, is_stochastic,
                    group_lane_blk, use_limits, limits);
                return;
            }
            if (group_reqs.size() == 1u &&
                greedy.ready.size() + stochastic.ready.size() == 1u &&
                df_fallback_items.empty()) {
                worker_run_dflash2_b1_step(
                    ctx, sync_greedy, group_reqs[0], group_blk, is_stochastic);
                return;
            }
            worker_run_dflash2_batch_step(
                ctx, sync_greedy, group_reqs, group_blk, is_stochastic,
                use_limits, limits);
        };

        run_dflash_group(greedy.ready, df_greedy_blk, /*is_stochastic=*/false,
                         df_greedy_is_ragged, df_greedy_lane_blk);
        run_dflash_group(stochastic.ready, df_stoch_blk, /*is_stochastic=*/true,
                         df_stoch_is_ragged, df_stoch_lane_blk);

        if (df_fallback_items.empty()) {
            worker_sync_scheduler_stats(ctx);
            return true;
        }
        worker_flush_pending_dflash_draft(ctx);
        for (const auto& fitem : df_fallback_items) {
            auto fit = ctx.active_map.find(fitem.request_id);
            if (fit != ctx.active_map.end()) {
                fit->second->discard_dflash_proposal();
            }
        }
        ctx.decode_items.swap(df_fallback_items);
    }
    return false;
}

void Q4EngineBackend::worker_run_mtp_verify_group(
    WorkerContext& ctx,
    const std::vector<size_t>& verify_indices,
    int K,
    bool is_stochastic) {
    SessionPool& pool = engine_->sessions();
    if (verify_indices.empty() || K <= 0) {
        return;
    }
    if (verify_indices.size() == 1u) {
        // 单并发 MTP 校验优先级：
        // 1) 当启用 cfg_.enable_tree_mtp 且有空闲状态槽与尾页时，使用双分支树状 MTP
        //    （forward_decode_mtp_tree_b1，绝不挤出活跃或空闲会话）。
        // 2) 单并发无空等流水线投机校验固化执行图（forward_decode_mtp_verify_b1_pipelined）。
        // 3) 线性单并发即时校验回退路径（forward_decode_mtp_verify）。
        std::shared_ptr<RequestState> rs = ctx.mtp_decode_reqs[verify_indices[0]];
        ++rs->summary.scheduler_steps;
        try {
            const int M = K + 1;
            const int configured_k =
                static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth));
            const int req_k = is_stochastic
                                  ? ((rs->base_sampling.temperature <= 0.0f)
                                         ? 1
                                         : rs->base_sampling.top_k)
                                  : 0;
            const size_t start_pos_pre = rs->next_decode_pos;
            const int32_t prev_pending_tok = *rs->pending_tok;

            std::array<double, kMaxMtpDepth> stoch_u_accept_b{};
            if (is_stochastic) {
                ctx.stoch_temps.assign(1, rs->base_sampling.temperature);
                ctx.stoch_top_ks.assign(1, rs->base_sampling.top_k);
                ctx.stoch_top_ps.assign(1, rs->base_sampling.top_p);
                ctx.stoch_u_accept.resize(static_cast<size_t>(K));
                ctx.stoch_u_sample.resize(static_cast<size_t>(M));
                for (int d = 0; d < K; ++d) {
                    ctx.stoch_u_accept[static_cast<size_t>(d)] = rs->rng.next_uniform();
                    stoch_u_accept_b[static_cast<size_t>(d)] = rs->rng.next_uniform();
                }
                for (int t = 0; t < M; ++t) {
                    ctx.stoch_u_sample[static_cast<size_t>(t)] = rs->rng.next_uniform();
                }
            }

            std::array<int32_t, kMaxMtpDepth> prev_drafts{};
            Q4Engine::MtpVerifyStepResult res{};
            bool used_tree_mtp = false;
            int tree_winning_branch = 0;

            const bool tree_stoch_ok =
                !is_stochastic || rs->base_sampling.temperature <= 0.0f ||
                (rs->base_sampling.top_k >= 1 &&
                 rs->base_sampling.top_k <= kMtpTreeMaxTopK);
            const bool try_tree_verify =
                cfg_.enable_tree_mtp && rs->has_tree_drafts &&
                rs->num_drafts == K && !rs->penalties_active &&
                K >= 1 && K <= configured_k && tree_stoch_ok &&
                (2u * static_cast<size_t>(K) <=
                 engine_->mtp_allocated_snapshot_slot_count());

            if (try_tree_verify) {
                const SessionStats st = pool.stats();
                const size_t need_pages = prompt_tail_snapshot_required_free_pages(
                    start_pos_pre, start_pos_pre + static_cast<size_t>(M),
                    rs->pages.size(), pool.config().page_tokens);
                if (st.free_state_slots >= 2u && st.free_pages >= need_pages) {
                    std::string tree_err;
                    SessionId scratch_sid =
                        pool.fork_session(rs->sid, kInvalidSession, &tree_err);
                    detail::SessionGuard scratch_guard{pool, scratch_sid};

                    if (scratch_sid != kInvalidSession) {
                        auto scratch_wp = pool.prepare_write(
                            scratch_sid, start_pos_pre + static_cast<size_t>(M),
                            &tree_err);
                        if (scratch_wp.has_value() &&
                            scratch_wp->target_state_slot != kInvalidStateSlot &&
                            scratch_wp->target_state_slot != rs->state_slot) {
                            worker_flush_all_pending_mtp_drafts(ctx);
                            engine_->execute_write_plan(*scratch_wp);
                            worker_propagate_write_plan_dflash_meta(*scratch_wp);

                            const std::array<MtpVerifyLaneDesc, 2> tree_lanes = {{
                                {prev_pending_tok,
                                 std::span<const int32_t>(rs->mtp_drafts.data(),
                                                          static_cast<size_t>(K)),
                                 start_pos_pre,
                                 rs->state_slot,
                                 rs->pages,
                                 rs->ple_prior},
                                {prev_pending_tok,
                                 std::span<const int32_t>(rs->mtp_tree_drafts_b.data(),
                                                          static_cast<size_t>(K)),
                                 start_pos_pre,
                                 scratch_wp->target_state_slot,
                                 scratch_wp->target_pages,
                                 rs->ple_prior},
                            }};
                            pack_mtp_verify_step_major(
                                tree_lanes, static_cast<size_t>(K),
                                step_buf_.max_pages, ctx.mtp_verify_pack);

                            const size_t M_tree =
                                static_cast<size_t>(ctx.mtp_verify_pack.total_tokens);
                            cudaStream_t s = engine_->primary_stream();
                            std::copy_n(ctx.mtp_verify_pack.token_ids.data(), M_tree,
                                        host_buf_.token_ids.get());
                            std::copy_n(ctx.mtp_verify_pack.positions.data(), M_tree,
                                        host_buf_.positions.get());
                            std::copy_n(ctx.mtp_verify_pack.positions_i32.data(), M_tree,
                                        host_buf_.positions_i32.get());
                            std::copy_n(ctx.mtp_verify_pack.seq_ids.data(), M_tree,
                                        host_buf_.seq_ids.get());
                            std::copy_n(ctx.mtp_verify_pack.state_indices.data(), 2u,
                                        host_buf_.state_indices.get());
                            std::copy_n(ctx.mtp_verify_pack.cu_seqlens_q.data(), 3u,
                                        host_buf_.cu_seqlens_q.get());
                            std::copy_n(ctx.mtp_verify_pack.seq_lens.data(), 2u,
                                        host_buf_.seq_lens.get());
                            std::copy_n(ctx.mtp_verify_pack.visible_blocks.data(), M_tree,
                                        host_buf_.visible_blocks.get());
                            std::copy_n(ctx.mtp_verify_pack.block_table.data(),
                                        ctx.mtp_verify_pack.block_table.size(),
                                        host_buf_.block_table.get());
                            std::copy_n(ctx.mtp_verify_pack.has_initial_states.data(), 2u,
                                        host_buf_.has_initial_states.get());
                            std::copy_n(ctx.mtp_verify_pack.draft_tokens.data(),
                                        ctx.mtp_verify_pack.draft_tokens.size(),
                                        host_buf_.mtp_verify_drafts.get());

                            Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(),
                                                     host_buf_.token_ids.get(),
                                                     M_tree * sizeof(int64_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(),
                                                     host_buf_.positions.get(),
                                                     M_tree * sizeof(int64_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(),
                                                     host_buf_.positions_i32.get(),
                                                     M_tree * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(),
                                                     host_buf_.seq_ids.get(),
                                                     M_tree * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.state_indices.get(),
                                                     host_buf_.state_indices.get(),
                                                     2u * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(),
                                                     host_buf_.cu_seqlens_q.get(),
                                                     3u * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(),
                                                     host_buf_.seq_lens.get(),
                                                     2u * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(),
                                                     host_buf_.visible_blocks.get(),
                                                     M_tree * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(
                                step_buf_.block_table.get(), host_buf_.block_table.get(),
                                ctx.mtp_verify_pack.block_table.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(step_buf_.has_initial_states.get(),
                                                     host_buf_.has_initial_states.get(),
                                                     2u * sizeof(uint8_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(
                                step_buf_.mtp_verify_drafts.get(),
                                host_buf_.mtp_verify_drafts.get(),
                                ctx.mtp_verify_pack.draft_tokens.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice, s));

                            Q4Engine::MtpTreeVerifyStepInputs tvin{};
                            EngineForwardInputs& tfin = tvin.forward;
                            tfin.token_ids = step_buf_.token_ids.get();
                            tfin.positions = step_buf_.positions.get();
                            tfin.positions_i32 = step_buf_.positions_i32.get();
                            tfin.seq_ids = step_buf_.seq_ids.get();
                            tfin.state_indices = step_buf_.state_indices.get();
                            tfin.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
                            tfin.seq_lens = step_buf_.seq_lens.get();
                            tfin.visible_blocks = step_buf_.visible_blocks.get();
                            tfin.block_table = step_buf_.block_table.get();
                            tfin.has_initial_states = step_buf_.has_initial_states.get();
                            tfin.ple_prior = rs->ple_prior;
                            tfin.ple_priors = ctx.mtp_verify_pack.ple_priors;
                            tfin.num_seqs = 2;
                            tfin.total_tokens = static_cast<int>(M_tree);
                            tfin.max_pages = ctx.mtp_verify_pack.max_pages_used;
                            tfin.max_visible_blocks =
                                ctx.mtp_verify_pack.max_visible_blocks;
                            tfin.sampling = rs->base_sampling;
                            tfin.sampling.greedy = !is_stochastic;

                            tvin.draft_len = K;
                            tvin.slot_main = rs->state_slot;
                            tvin.slot_scratch = scratch_wp->target_state_slot;
                            tvin.copy_root_state_to_scratch =
                                !scratch_wp->state_copy.has_value();
                            tvin.draft_tokens_a = step_buf_.mtp_verify_drafts.get();
                            tvin.draft_tokens_b =
                                step_buf_.mtp_verify_drafts.get() + static_cast<size_t>(K);
                            tvin.host_verify_tokens = ctx.mtp_verify_pack.token_ids.data();
                            if (is_stochastic) {
                                tvin.host_temperature = ctx.stoch_temps.data();
                                tvin.host_top_k = ctx.stoch_top_ks.data();
                                tvin.host_top_p = ctx.stoch_top_ps.data();
                                tvin.host_u_accept_a = ctx.stoch_u_accept.data();
                                tvin.host_u_accept_b = stoch_u_accept_b.data();
                                tvin.host_u_sample = ctx.stoch_u_sample.data();
                            }

                            const Q4Engine::MtpTreeVerifyStepResult tres =
                                engine_->forward_decode_mtp_tree_b1(tvin);
                            // forward_decode_mtp_tree_b1 may reuse B=2 topk verify
                            // graph buffers and overwrite bucket 2's block_table.
                            mtp_batch_verify_staged_lanes_.erase(2u);
                            tree_winning_branch = tres.verify.winning_branch;

                            if (tree_winning_branch == 1) {
                                // Branch B won: O(1) ownership handoff from scratch_sid
                                // -> rs->sid so SessionPool invariants remain 100% exact.
                                const SessionId old_sid = rs->sid;
                                pool.set_active(scratch_sid, true);
                                worker_transfer_tree_ancestry(old_sid, scratch_sid);
                                ple_histories_.erase(old_sid);
                                pool.destroy_session(old_sid);
                                rs->sid = scratch_sid;
                                rs->summary.session_id = scratch_sid;
                                rs->state_slot = scratch_wp->target_state_slot;
                                rs->pages = std::move(scratch_wp->target_pages);
                                scratch_guard.sid = kInvalidSession;
                                mtp_b1_verify_bt_key_ = BlockTableLaneKey{};
                                mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                                std::copy_n(rs->mtp_tree_drafts_b.data(),
                                            static_cast<size_t>(K), prev_drafts.data());
                            } else {
                                pool.destroy_session(scratch_sid);
                                scratch_guard.sid = kInvalidSession;
                                std::copy_n(rs->mtp_drafts.data(),
                                            static_cast<size_t>(K), prev_drafts.data());
                            }

                            res.drafted = tres.verify.drafted;
                            res.accepted = tres.verify.accepted_len;
                            res.rejected = tres.verify.rejected;
                            res.emitted_token = tres.verify.bonus_or_corrected_token;
                            for (size_t i = 0; i < kMtpMaxDraftSteps + 1u; ++i) {
                                res.committed_tokens[i] =
                                    tres.verify.emitted_tokens[i];
                            }
                            res.accepted_multi_hidden = tres.accepted_multi_hidden;

                            ctx.host_tokens.resize(static_cast<size_t>(M));
                            ctx.host_tokens[0] = static_cast<int64_t>(prev_pending_tok);
                            for (int d = 0; d < K; ++d) {
                                ctx.host_tokens[static_cast<size_t>(1 + d)] =
                                    static_cast<int64_t>(
                                        prev_drafts[static_cast<size_t>(d)]);
                            }

                            {
                                std::lock_guard<std::mutex> lock(mu_);
                                ++metrics_.tree_mtp_steps_total;
                                if (tree_winning_branch == 1) {
                                    ++metrics_.tree_mtp_branch_b_wins_total;
                                }
                            }
                            used_tree_mtp = true;
                        }
                    }
                }
            }

            if (!used_tree_mtp) {
                rs->has_tree_drafts = false;
                const bool use_pipelined =
                    (ctx.pending_b1_draft_rs.get() == rs.get() &&
                     ctx.pending_b1_draft_k == K &&
                     engine_->can_pipeline_b1_mtp_verify(K, is_stochastic, req_k));

                if (use_pipelined) {
                    const bool is_ngram_pending = ctx.pending_b1_draft_is_ngram;
                    const BlockTableLaneKey bt_key{rs->sid, rs->pages.size()};
                    const bool bt_dirty = !(mtp_b1_verify_bt_key_ == bt_key);
                    Q4Engine::MtpB1PipelinedVerifyInputs pvin{};
                    pvin.pending_tok = static_cast<int64_t>(prev_pending_tok);
                    pvin.ple_prior = rs->ple_prior;
                    pvin.start_pos = start_pos_pre;
                    pvin.state_slot = rs->state_slot;
                    pvin.pages = rs->pages;
                    pvin.block_table_dirty = bt_dirty;
                    pvin.draft_len = K;
                    pvin.is_stochastic = is_stochastic;
                    pvin.src_draft_tokens_dev = nullptr; // reads mtp_draft_full_buf_.draft_out
                    pvin.host_inline_draft_tokens =
                        is_ngram_pending ? rs->mtp_drafts.data() : nullptr;
                    if (is_stochastic) {
                        pvin.host_temperatures = ctx.stoch_temps.data();
                        pvin.host_top_ks = ctx.stoch_top_ks.data();
                        pvin.host_top_ps = ctx.stoch_top_ps.data();
                        pvin.host_u_accept = ctx.stoch_u_accept.data();
                        pvin.host_u_sample = ctx.stoch_u_sample.data();
                    }

                    res = engine_->forward_decode_mtp_verify_b1_pipelined(pvin);
                    if (bt_dirty) {
                        mtp_b1_verify_bt_key_ = bt_key;
                    }
                    // primary_stream_ is now synchronized: read the exact K drafts verified.
                    if (is_ngram_pending) {
                        std::copy_n(rs->mtp_drafts.data(), static_cast<size_t>(K),
                                    prev_drafts.data());
                    } else {
                        std::copy_n(host_buf_.mtp_draft_out.get(), static_cast<size_t>(K),
                                    prev_drafts.data());
                    }
                    ctx.pending_b1_draft_rs.reset();
                    ctx.pending_b1_draft_k = 0;
                    ctx.pending_b1_draft_is_ngram = false;

                    ctx.host_tokens.resize(static_cast<size_t>(M));
                    ctx.host_tokens[0] = static_cast<int64_t>(prev_pending_tok);
                    for (int d = 0; d < K; ++d) {
                        ctx.host_tokens[static_cast<size_t>(1 + d)] =
                            static_cast<int64_t>(prev_drafts[static_cast<size_t>(d)]);
                    }
                } else {
                    worker_flush_all_pending_mtp_drafts(ctx);
                    std::copy_n(rs->mtp_drafts.data(), static_cast<size_t>(K),
                                prev_drafts.data());
                    ctx.host_tokens.resize(static_cast<size_t>(M));
                    ctx.host_positions.resize(static_cast<size_t>(M));
                    ctx.host_positions_i32.resize(static_cast<size_t>(M));
                    ctx.host_seq_ids.assign(static_cast<size_t>(M), 0);
                    ctx.host_visible_blocks.resize(static_cast<size_t>(M));
                    ctx.host_tokens[0] = static_cast<int64_t>(prev_pending_tok);
                    for (int d = 0; d < K; ++d) {
                        ctx.host_tokens[static_cast<size_t>(1 + d)] =
                            static_cast<int64_t>(prev_drafts[static_cast<size_t>(d)]);
                    }
                    int32_t max_vis = 1;
                    for (int t = 0; t < M; ++t) {
                        const size_t pos = start_pos_pre + static_cast<size_t>(t);
                        ctx.host_positions[static_cast<size_t>(t)] =
                            static_cast<int64_t>(pos);
                        ctx.host_positions_i32[static_cast<size_t>(t)] =
                            static_cast<int32_t>(pos);
                        const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
                        ctx.host_visible_blocks[static_cast<size_t>(t)] = vis;
                        max_vis = std::max(max_vis, vis);
                    }
                    const int32_t seq_len =
                        static_cast<int32_t>(start_pos_pre + static_cast<size_t>(M));
                    stage_step_metadata(ctx.host_tokens, ctx.host_positions, ctx.host_positions_i32,
                                        ctx.host_seq_ids, rs->state_slot, seq_len,
                                        ctx.host_visible_blocks, rs->pages,
                                        /*has_initial_state=*/true,
                                        /*use_graph_bucket_1=*/false);
                    cudaStream_t s = engine_->primary_stream();
                    std::copy_n(prev_drafts.data(), static_cast<size_t>(K),
                                host_buf_.mtp_verify_drafts.get());
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_verify_drafts.get(),
                                             host_buf_.mtp_verify_drafts.get(),
                                             static_cast<size_t>(K) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));

                    q4::PleTable::History ignored_next_prior = rs->ple_prior;
                    Q4Engine::MtpVerifyStepInputs vin{};
                    EngineForwardInputs& fin = vin.forward;
                    fin.token_ids = step_buf_.token_ids.get();
                    fin.positions = step_buf_.positions.get();
                    fin.positions_i32 = step_buf_.positions_i32.get();
                    fin.seq_ids = step_buf_.seq_ids.get();
                    fin.state_indices = step_buf_.state_indices.get();
                    fin.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
                    fin.seq_lens = step_buf_.seq_lens.get();
                    fin.visible_blocks = step_buf_.visible_blocks.get();
                    fin.block_table = step_buf_.block_table.get();
                    fin.has_initial_states = step_buf_.has_initial_states.get();
                    fin.host_tokens_for_ple = ctx.host_tokens;
                    fin.ple_prior = rs->ple_prior;
                    fin.ple_next_prior = &ignored_next_prior;
                    fin.num_seqs = 1;
                    fin.total_tokens = M;
                    fin.max_pages =
                        static_cast<int>(std::max<size_t>(rs->pages.size(), 1u));
                    fin.max_visible_blocks = max_vis;
                    fin.sampling = rs->base_sampling;
                    fin.sampling.greedy = !is_stochastic;

                    vin.draft_len = K;
                    vin.draft_tokens = step_buf_.mtp_verify_drafts.get();
                    vin.host_verify_tokens = ctx.host_tokens.data();
                    if (is_stochastic) {
                        vin.host_temperatures = ctx.stoch_temps.data();
                        vin.host_top_ks = ctx.stoch_top_ks.data();
                        vin.host_top_ps = ctx.stoch_top_ps.data();
                        vin.host_u_accept = ctx.stoch_u_accept.data();
                        vin.host_u_sample = ctx.stoch_u_sample.data();
                    }

                    res = engine_->forward_decode_mtp_verify(vin);
                    mtp_b1_verify_bt_key_ = BlockTableLaneKey{};
                }
            }

            const size_t n_accepted = static_cast<size_t>(
                std::max(0, std::min<int>(res.accepted, K)));
            const size_t n_verify_commit = n_accepted + 1u;
            const auto limit = verified_output_limit(
                rs->req, rs->emitted, {res.committed_tokens.data(), n_verify_commit});
            const bool exact_tail = limit.count == n_verify_commit;

            // Pre-compute stop/remaining cheaply BEFORE any mutex/bookkeeping so linear
            // mtp_sync_and_draft_b1_fast overlaps 100% with CPU bookkeeping!
            const size_t emitted_after_pre = rs->emitted + limit.count;
            const bool will_finish_pre =
                limit.hit_stop || emitted_after_pre >= rs->req.max_tokens;
            const size_t rem_after_pre =
                emitted_after_pre < rs->req.max_tokens
                    ? rs->req.max_tokens - emitted_after_pre
                    : 0;

            // Update HybridSpecDrafter (AdaptiveDepthControllerV2 + SuffixDraftIndex +
            // ToolTemplateDrafter) and fallback trackers.
            const size_t history_commit = limit.count;
            const DraftSource prev_draft_source = rs->draft_source;
            const bool prev_from_ngram = rs->draft_from_ngram;
            rs->ngram_index.append(
                std::span<const int32_t>(res.committed_tokens.data(), history_commit));
            if (prev_from_ngram) {
                rs->ngram_index.on_verify_result(static_cast<int>(n_accepted));
            } else {
                rs->adaptive_depth.on_verify(static_cast<int>(n_accepted), K);
                rs->ngram_index.tick_cooldown();
            }
            if (rs->spec_drafter) {
                worker_sync_drafter_tool_config(*rs);
                rs->spec_drafter->append_tokens(std::span<const int32_t>(
                    res.committed_tokens.data(), history_commit));
                rs->spec_drafter->on_verify(n_accepted, static_cast<size_t>(K),
                                            prev_draft_source);
            }

            bool launched_async_draft = false;
            int sync_fallback_k = 0;
            bool defer_tree_or_sync_draft = false;
            DraftProposal spec_prop{};
            std::array<int64_t, kMaxMtpDepth + 1u> shifted{};
            for (size_t i = 0; i + 1u < n_verify_commit; ++i) {
                shifted[i] = static_cast<int64_t>(prev_drafts[i]);
            }
            shifted[n_verify_commit - 1u] = static_cast<int64_t>(res.emitted_token);

            if (!will_finish_pre && rem_after_pre > 1u) {
                // 1) HybridSpecDrafter proposal: ToolTemplate -> Suffix -> None.
                size_t local_tool_hit = 0;
                if (rs->spec_drafter) {
                    spec_prop = propose_spec_draft_for_step(
                        *rs->spec_drafter, rem_after_pre,
                        engine_->mtp_b1_max_verify_depth(), &local_tool_hit);
                    // Confidence gate for Suffix matches when neural MTP acceptance is
                    // already high (ToolTemplate hits always take priority).
                    if (spec_prop.source == DraftSource::Suffix &&
                        spec_prop.count < 3u) {
                        spec_prop = DraftProposal{};
                    }
                }
                if (local_tool_hit > 0) {
                    std::lock_guard<std::mutex> lock(mu_);
                    metrics_.spec_tool_hits_total += local_tool_hit;
                }

                const bool has_spec_inline =
                    (spec_prop.source != DraftSource::None && spec_prop.count > 0u);
                if (has_spec_inline && !used_tree_mtp &&
                    engine_->has_captured_mtp_draft_full_graph(
                        static_cast<int>(n_verify_commit), /*draft_steps=*/0)) {
                    const BlockTableLaneKey bt_key{rs->sid, rs->pages.size()};
                    const bool bt_dirty = !(mtp_b1_draft_bt_key_ == bt_key);

                    Q4Engine::MtpB1DraftInputs din{};
                    din.shifted_tokens =
                        std::span<const int64_t>(shifted.data(), n_verify_commit);
                    din.start_pos = start_pos_pre;
                    din.state_slot = rs->state_slot;
                    din.pages = rs->pages;
                    din.block_table_dirty = bt_dirty;
                    din.draft_steps = 0; // mtp_sync_only!

                    engine_->mtp_sync_and_draft_b1_fast(
                        din, /*pinned_draft_out_host=*/nullptr, mtp_draft_done_evt_.get());
                    if (bt_dirty) {
                        mtp_b1_draft_bt_key_ = bt_key;
                    }
                    std::copy_n(spec_prop.tokens.data(), spec_prop.count,
                                rs->mtp_drafts.data());
                    ctx.pending_b1_draft_rs = rs;
                    ctx.pending_b1_draft_k = static_cast<int>(spec_prop.count);
                    ctx.pending_b1_draft_is_ngram = true;
                    rs->num_drafts = static_cast<int>(spec_prop.count);
                    rs->has_mtp_drafts = true;
                    rs->has_tree_drafts = false;
                    rs->draft_from_ngram = true;
                    rs->draft_source = spec_prop.source;
                    launched_async_draft = true;
                } else if (has_spec_inline) {
                    // Sync MTP KV after tree verify or uncaptured graph, keep inline drafts.
                    defer_tree_or_sync_draft = true;
                } else {
                    // Neural MTP draft depth via AdaptiveDepthControllerV2 (capped by
                    // effective_adaptive_mtp_depth <= cfg_.mtp_depth).
                    int next_k = 0;
                    if (rs->spec_drafter && rs->spec_drafter->depth().enabled()) {
                        next_k = static_cast<int>(
                            rs->spec_drafter->depth().next_draft_k(rem_after_pre));
                    } else if (rs->adaptive_depth.configured_k() > 0) {
                        next_k = rs->adaptive_depth.next_draft_k(rem_after_pre);
                    } else {
                        next_k = static_cast<int>(std::min<size_t>({
                            static_cast<size_t>(configured_k),
                            kMaxMtpDepth,
                            rem_after_pre - 1u}));
                    }
                    const bool want_tree_draft =
                        cfg_.enable_tree_mtp && ctx.active_map.size() == 1u &&
                        next_k >= 1 && next_k <= configured_k && tree_stoch_ok &&
                        (is_stochastic || next_k <= 3) &&
                        (2u * static_cast<size_t>(next_k) <=
                         engine_->mtp_allocated_snapshot_slot_count());

                    if (want_tree_draft || used_tree_mtp) {
                        sync_fallback_k = next_k;
                        defer_tree_or_sync_draft = true;
                        rs->draft_from_ngram = false;
                        rs->draft_source = DraftSource::None;
                    } else if (next_k >= 1 &&
                               engine_->has_captured_mtp_draft_full_graph(
                                   static_cast<int>(n_verify_commit), next_k)) {
                        const BlockTableLaneKey bt_key{rs->sid, rs->pages.size()};
                        const bool bt_dirty = !(mtp_b1_draft_bt_key_ == bt_key);

                        Q4Engine::MtpB1DraftInputs din{};
                        din.shifted_tokens =
                            std::span<const int64_t>(shifted.data(), n_verify_commit);
                        din.start_pos = start_pos_pre;
                        din.state_slot = rs->state_slot;
                        din.pages = rs->pages;
                        din.block_table_dirty = bt_dirty;
                        din.draft_steps = next_k;

                        engine_->mtp_sync_and_draft_b1_fast(
                            din, host_buf_.mtp_draft_out.get(), mtp_draft_done_evt_.get());
                        if (bt_dirty) {
                            mtp_b1_draft_bt_key_ = bt_key;
                        }
                        ctx.pending_b1_draft_rs = rs;
                        ctx.pending_b1_draft_k = next_k;
                        ctx.pending_b1_draft_is_ngram = false;
                        rs->num_drafts = next_k;
                        rs->has_mtp_drafts = true;
                        rs->has_tree_drafts = false;
                        rs->draft_from_ngram = false;
                        rs->draft_source = DraftSource::None;
                        launched_async_draft = true;
                    } else {
                        sync_fallback_k = next_k;
                        rs->draft_from_ngram = false;
                        rs->draft_source = DraftSource::None;
                    }
                }
            } else {
                rs->has_mtp_drafts = false;
                rs->num_drafts = 0;
                rs->has_tree_drafts = false;
                rs->draft_from_ngram = false;
                rs->draft_source = DraftSource::None;
            }

            // CPU bookkeeping runs IN PARALLEL while GPU executes mtp_draft_full_graph!
            // Advance PLE history over ONLY the actually committed input tokens
            // [pending_tok, d_0..d_{n_accepted-1}], never rejected drafts!
            rs->ple_prior = advance_ple_prior_for_accepted(
                rs->ple_prior, ctx.host_tokens, /*verify_batch_size=*/1u,
                /*lane=*/0u, n_accepted);
            ple_histories_[rs->sid] = rs->ple_prior;

            std::array<int32_t, kMaxMtpDepth + 1> computed_i32{};
            for (size_t i = 0; i < n_verify_commit; ++i) {
                computed_i32[i] = static_cast<int32_t>(ctx.host_tokens[i]);
            }
            std::string pool_err;
            rs->pending_tok = res.emitted_token;
            if (exact_tail &&
                !pool.commit_tokens(rs->sid, {computed_i32.data(), n_verify_commit},
                                    rs->pending_tok, &pool_err)) {
                throw std::runtime_error(
                    "Q4EngineBackend: commit MTP verify tokens failed: " + pool_err);
            }

            rs->summary.mtp_drafted_tokens +=
                static_cast<size_t>(std::max(0, res.drafted));
            rs->summary.mtp_accepted_tokens += n_accepted;
            rs->summary.mtp_rejected_tokens +=
                static_cast<size_t>(std::max(0, res.rejected));
            trace_verification(rs->req, rs->summary);
            rs->summary.last_cuda_graph_bucket = 0;

            bool alive = true;
            const bool hit_eos = limit.hit_stop;
            size_t emitted_this_step = 0;
            for (size_t i = 0; i < limit.count; ++i) {
                const int32_t tok_id = res.committed_tokens[i];
                const bool from_draft = (i < n_accepted);
                const size_t tok_pos = start_pos_pre + 1u + i;
                alive = worker_push_token(rs, tok_id, tok_pos, from_draft);
                ++emitted_this_step;
                if (!alive) break;
            }
            if (alive && hit_eos) rs->summary.finish_reason = "stop";
            rs->next_decode_pos = start_pos_pre + n_verify_commit;
            {
                std::lock_guard<std::mutex> lock(mu_);
                metrics_.mtp_drafted_tokens_total +=
                    static_cast<size_t>(std::max(0, res.drafted));
                metrics_.mtp_accepted_tokens_total += n_accepted;
                metrics_.mtp_rejected_tokens_total +=
                    static_cast<size_t>(std::max(0, res.rejected));
                metrics_.decode_tokens_total += emitted_this_step;
                record_graph_bucket_locked(0);
            }

            const bool finished =
                !alive || hit_eos || rs->emitted >= rs->req.max_tokens;
            if (finished) {
                if (launched_async_draft) {
                    worker_flush_pending_b1_mtp_drafts(ctx);
                }
                rs->has_mtp_drafts = false;
                rs->num_drafts = 0;
                rs->has_tree_drafts = false;
            } else if (!launched_async_draft &&
                       (defer_tree_or_sync_draft || sync_fallback_k > 0)) {
                cudaStream_t s = engine_->primary_stream();
                const q4::BF16* accepted_mh = res.accepted_multi_hidden;
                if (used_tree_mtp) {
                    // Gather winning branch rows [t * 2 + tree_winning_branch] from
                    // step-major [K+1, 2, kHcDim] into contiguous [n_verify_commit, kHcDim].
                    for (size_t i = 0; i < n_verify_commit; ++i) {
                        host_buf_.mtp_sync_src_rows.get()[i] =
                            static_cast<int32_t>(i * 2u +
                                                 static_cast<size_t>(tree_winning_branch));
                    }
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_sync_src_rows.get(),
                                             host_buf_.mtp_sync_src_rows.get(),
                                             n_verify_commit * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    accepted_mh = engine_->mtp_gather_multi_hidden(
                        step_buf_.mtp_sync_src_rows.get(),
                        static_cast<int>(n_verify_commit));
                }

                int32_t sync_max_vis = 1;
                for (size_t i = 0; i < n_verify_commit; ++i) {
                    const size_t pos = start_pos_pre + i;
                    sync_max_vis =
                        std::max(sync_max_vis, static_cast<int32_t>((pos + 1u) / 4u));
                }

                const bool has_spec_inline =
                    (spec_prop.source != DraftSource::None && spec_prop.count > 0u);
                bool drafted_tree = false;
                if (!has_spec_inline && sync_fallback_k > 0) {
                    drafted_tree = worker_try_tree_mtp_draft_b1(ctx,
                        rs,
                        std::span<const int64_t>(shifted.data(), n_verify_commit),
                        start_pos_pre,
                        accepted_mh,
                        sync_fallback_k,
                        sync_max_vis);
                }

                if (!drafted_tree) {
                    const int run_draft_steps =
                        has_spec_inline ? 0 : sync_fallback_k;
                    for (size_t i = 0; i < n_verify_commit; ++i) {
                        const size_t pos = start_pos_pre + i;
                        host_buf_.mtp_draft_token_ids.get()[i] = shifted[i];
                        host_buf_.positions.get()[i] = static_cast<int64_t>(pos);
                        host_buf_.positions_i32.get()[i] = static_cast<int32_t>(pos);
                        host_buf_.seq_ids.get()[i] = 0;
                        host_buf_.visible_blocks.get()[i] =
                            static_cast<int32_t>((pos + 1u) / 4u);
                    }
                    host_buf_.state_indices.get()[0] = static_cast<int32_t>(rs->state_slot);
                    host_buf_.cu_seqlens_q.get()[0] = 0;
                    host_buf_.cu_seqlens_q.get()[1] = static_cast<int32_t>(n_verify_commit);
                    host_buf_.seq_lens.get()[0] = static_cast<int32_t>(rs->next_decode_pos);
                    const size_t copy_pages =
                        std::min(rs->pages.size(), step_buf_.max_pages);
                    if (copy_pages > 0) {
                        std::copy_n(rs->pages.data(), copy_pages,
                                    host_buf_.block_table.get());
                    }

                    Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(),
                                             host_buf_.mtp_draft_token_ids.get(),
                                             n_verify_commit * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                             n_verify_commit * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(),
                                             host_buf_.positions_i32.get(),
                                             n_verify_commit * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                             n_verify_commit * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(),
                                             host_buf_.visible_blocks.get(),
                                             n_verify_commit * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.state_indices.get(),
                                             host_buf_.state_indices.get(), sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(),
                                             host_buf_.cu_seqlens_q.get(),
                                             2u * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                             sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    if (copy_pages > 0) {
                        Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(),
                                                 host_buf_.block_table.get(),
                                                 copy_pages * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, s));
                    }

                    Q4Engine::MtpSyncInputs ms{};
                    ms.draft_token_ids = step_buf_.mtp_draft_token_ids.get();
                    ms.positions = step_buf_.positions.get();
                    ms.positions_i32 = step_buf_.positions_i32.get();
                    ms.seq_ids = step_buf_.seq_ids.get();
                    ms.state_indices = step_buf_.state_indices.get();
                    ms.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
                    ms.seq_lens = step_buf_.seq_lens.get();
                    ms.visible_blocks = step_buf_.visible_blocks.get();
                    ms.block_table = step_buf_.block_table.get();
                    ms.multi_hidden_in = accepted_mh;
                    ms.num_seqs = 1;
                    ms.total_tokens = static_cast<int>(n_verify_commit);
                    ms.max_pages =
                        static_cast<int>(std::max<size_t>(rs->pages.size(), 1u));
                    ms.max_visible_blocks = sync_max_vis;
                    ms.draft_steps = run_draft_steps;
                    ms.is_2d_mrope = false;

                    Q4Engine::MtpDraftBatchOutputs mout{};
                    mout.draft_tokens =
                        run_draft_steps > 0 ? step_buf_.mtp_draft_out.get() : nullptr;
                    engine_->mtp_sync_and_draft(ms, mout);
                    mtp_b1_draft_bt_key_ = BlockTableLaneKey{};

                    if (has_spec_inline) {
                        worker_sync_stream_profiled(s);
                        std::copy_n(spec_prop.tokens.data(), spec_prop.count,
                                    rs->mtp_drafts.data());
                        rs->num_drafts = static_cast<int>(spec_prop.count);
                        rs->has_mtp_drafts = true;
                        rs->has_tree_drafts = false;
                        rs->draft_from_ngram = true;
                        rs->draft_source = spec_prop.source;
                    } else if (run_draft_steps > 0) {
                        Q4_CHECK(cudaMemcpyAsync(
                            host_buf_.mtp_draft_out.get(), step_buf_.mtp_draft_out.get(),
                            static_cast<size_t>(run_draft_steps) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, s));
                        worker_sync_stream_profiled(s);
                        std::copy_n(host_buf_.mtp_draft_out.get(),
                                    static_cast<size_t>(run_draft_steps),
                                    rs->mtp_drafts.data());
                        rs->num_drafts = run_draft_steps;
                        rs->has_mtp_drafts = true;
                        rs->has_tree_drafts = false;
                        rs->draft_from_ngram = false;
                        rs->draft_source = DraftSource::None;
                    }
                }
            }

            ctx.sched.on_step_complete(rs->request_id, n_verify_commit,
                                   emitted_this_step, finished);
            if (finished) {
                ctx.active_map.erase(rs->request_id);
                worker_finalize_request(ctx, rs, !alive || worker_is_cancelled(rs), nullptr, exact_tail);
            }
        } catch (...) {
            try {
                worker_flush_all_pending_mtp_drafts(ctx);
            } catch (...) {
                ctx.pending_b1_draft_rs.reset();
                ctx.pending_b1_draft_k = 0;
                ctx.pending_b1_draft_is_ngram = false;
                ctx.pending_batch_draft.active = false;
                ctx.pending_batch_draft.draft_steps = 0;
                ctx.pending_batch_draft.request_ids.clear();
                ctx.pending_batch_draft.lane_next_k.clear();
                ctx.pending_dflash.reset();
            }
            ctx.active_map.erase(rs->request_id);
            ctx.sched.cancel(rs->request_id);
            worker_finalize_request(ctx, rs, false, std::current_exception());
        }
        return;
    }

    // Batched MTP verify (B=2..16):
    // - Fast path: GPU-chained pipelined verify (forward_decode_mtp_verify_batch_pipelined)
    //   + async re-draft (mtp_sync_and_draft_batch_async), eliminating the second host
    //   sync and CPU PLE staging when can_pipeline_batch_mtp_verify(...) is true.
    // - Fallback: existing forward_decode_mtp_verify_batch + synchronous re-draft.
    worker_flush_pending_b1_mtp_drafts(ctx);
    const size_t B_v = verify_indices.size();
    try {
        // 每次即时投影必须包含整数个普通逐词生成批次（包括 5 或 7 条活跃通道时的填充）。
        const size_t rows = is_stochastic ? B_v :
            select_decode_graph_bucket(B_v, engine_cfg_.cuda_graph_buckets);
        const size_t graph_b_pad =
            (cfg_.enable_cuda_graphs &&
             K == static_cast<int>(mtp_clamped_depth(cfg_.mtp_depth)))
                ? (is_stochastic
                       ? select_mtp_graph_bucket(B_v, engine_->mtp_max_batch_size())
                       : rows)
                : 0u;
        const auto* vb_buf =
            (graph_b_pad >= 2u) ? engine_->verify_batch_graph_buffers(graph_b_pad)
                                : nullptr;
        const size_t B_cap = (vb_buf != nullptr) ? graph_b_pad : rows;

        bool stoch_pipe_ok = true;
        int max_pipe_top_k = 1;
        if (is_stochastic) {
            const size_t steps_u = static_cast<size_t>(K + 1);
            ctx.stoch_temps.resize(B_v);
            ctx.stoch_top_ks.resize(B_v);
            ctx.stoch_top_ps.resize(B_v);
            ctx.stoch_u_accept.resize(B_v * static_cast<size_t>(K));
            ctx.stoch_u_sample.resize(B_v * steps_u);
            for (size_t b = 0; b < B_v; ++b) {
                const auto& rs = ctx.mtp_decode_reqs[verify_indices[b]];
                ctx.stoch_temps[b] = rs->base_sampling.temperature;
                ctx.stoch_top_ks[b] = rs->base_sampling.top_k;
                ctx.stoch_top_ps[b] = rs->base_sampling.top_p;
                if (ctx.stoch_temps[b] > 0.0f) {
                    if (ctx.stoch_top_ks[b] <= 0 || ctx.stoch_top_ks[b] > 64) {
                        stoch_pipe_ok = false;
                    } else if (ctx.stoch_top_ks[b] > max_pipe_top_k) {
                        max_pipe_top_k = ctx.stoch_top_ks[b];
                    }
                }
                for (int d = 0; d < K; ++d) {
                    ctx.stoch_u_accept[b * static_cast<size_t>(K) + static_cast<size_t>(d)] =
                        rs->rng.next_uniform();
                }
                for (size_t t = 0; t < steps_u; ++t) {
                    ctx.stoch_u_sample[b * steps_u + t] = rs->rng.next_uniform();
                }
            }
        }

        auto is_batch_verify_graph_ready = [&](size_t b_bucket,
                                               bool stoch,
                                               int req_top_k) -> bool {
            if (b_bucket < 2u) return false;
            if (!stoch) {
                return engine_->has_captured_mtp_verify_graph(b_bucket);
            }
            if (!engine_->has_captured_mtp_verify_topk_graph(b_bucket)) {
                return false;
            }
            const auto it_k = mtp_batch_verify_captured_topk_k_.find(b_bucket);
            return it_k != mtp_batch_verify_captured_topk_k_.end() &&
                   it_k->second >= req_top_k;
        };

        const bool was_captured =
            (vb_buf != nullptr) &&
            is_batch_verify_graph_ready(B_cap, is_stochastic, max_pipe_top_k);
        const bool use_pipelined_batch =
            was_captured && stoch_pipe_ok &&
            engine_->can_pipeline_batch_mtp_verify(
                B_cap, K, is_stochastic, is_stochastic ? max_pipe_top_k : 0);

        std::array<int32_t, kMtpMaxBatchSize> lane_prev_pending{};
        std::array<std::array<int32_t, kMaxMtpDepth>, kMtpMaxBatchSize> lane_prev_drafts{};
        std::array<int32_t, kMtpMaxBatchSize> lane_src_idx{};
        lane_src_idx.fill(-1);

        cudaStream_t s = engine_->primary_stream();
        Q4Engine::MtpVerifyBatchStepResult bres{};

        if (use_pipelined_batch) {
            std::array<Q4Engine::MtpBatchVerifyLaneMeta, kMtpMaxBatchSize> pipe_lanes{};
            std::array<std::span<const PageId>, kMtpMaxBatchSize> pipe_pages{};
            std::array<uint8_t, kMtpMaxBatchSize> pipe_bt_dirty{};
            auto& staged_bt = mtp_batch_verify_staged_lanes_[B_cap];
            if (staged_bt.size() != B_cap) {
                staged_bt.assign(B_cap, BlockTableLaneKey{});
            }

            for (size_t b = 0; b < B_cap; ++b) {
                if (b < B_v) {
                    const auto& rs = ctx.mtp_decode_reqs[verify_indices[b]];
                    ++rs->summary.scheduler_steps;
                    lane_prev_pending[b] = *rs->pending_tok;
                    const int32_t src_lane = worker_find_pending_batch_lane(ctx, rs->request_id);
                    const bool use_gpu_src =
                        (src_lane >= 0 && ctx.pending_batch_draft.draft_steps >= K);
                    pipe_lanes[b].pending_tok = static_cast<int64_t>(*rs->pending_tok);
                    pipe_lanes[b].ple_prior[0] = rs->ple_prior[0];
                    pipe_lanes[b].ple_prior[1] = rs->ple_prior[1];
                    pipe_lanes[b].start_pos = static_cast<int64_t>(rs->next_decode_pos);
                    pipe_lanes[b].state_index = static_cast<int32_t>(rs->state_slot);
                    pipe_lanes[b].has_initial_state = 1u;
                    if (use_gpu_src) {
                        pipe_lanes[b].draft_src_lane = src_lane;
                        lane_src_idx[b] = src_lane;
                    } else {
                        pipe_lanes[b].draft_src_lane = -1;
                        for (int d = 0; d < K; ++d) {
                            pipe_lanes[b].inline_draft_tokens[static_cast<size_t>(d)] =
                                rs->mtp_drafts[static_cast<size_t>(d)];
                            lane_prev_drafts[b][static_cast<size_t>(d)] =
                                rs->mtp_drafts[static_cast<size_t>(d)];
                        }
                    }
                    pipe_pages[b] = rs->pages;
                    const BlockTableLaneKey key{rs->sid, rs->pages.size()};
                    const bool dirty = !(staged_bt[b] == key);
                    pipe_bt_dirty[b] = dirty ? 1u : 0u;
                    if (dirty) {
                        staged_bt[b] = key;
                    }
                } else {
                    pipe_lanes[b].pending_tok = 0;
                    pipe_lanes[b].ple_prior[0] = q4::PleTable::initial[0];
                    pipe_lanes[b].ple_prior[1] = q4::PleTable::initial[1];
                    pipe_lanes[b].start_pos = 0;
                    pipe_lanes[b].state_index = static_cast<int32_t>(pad_state_slot_);
                    pipe_lanes[b].has_initial_state = 0u;
                    pipe_lanes[b].draft_src_lane = -1;
                    pipe_pages[b] = std::span<const PageId>(&pad_page_id_, 1u);
                    const BlockTableLaneKey key{pad_session_id_, size_t{1}};
                    const bool dirty = !(staged_bt[b] == key);
                    pipe_bt_dirty[b] = dirty ? 1u : 0u;
                    if (dirty) {
                        staged_bt[b] = key;
                    }
                }
            }

            Q4Engine::MtpBatchPipelinedVerifyInputs pvin{};
            pvin.bucket_size = B_cap;
            pvin.active_batch_size = static_cast<int>(B_v);
            pvin.draft_len = K;
            pvin.src_draft_stride =
                ctx.pending_batch_draft.active ? ctx.pending_batch_draft.draft_steps : K;
            pvin.is_stochastic = is_stochastic;
            pvin.src_draft_tokens_dev =
                ctx.pending_batch_draft.active ? step_buf_.mtp_draft_out.get() : nullptr;
            pvin.lanes = std::span<const Q4Engine::MtpBatchVerifyLaneMeta>(
                pipe_lanes.data(), B_cap);
            pvin.lane_pages =
                std::span<const std::span<const PageId>>(pipe_pages.data(), B_cap);
            pvin.lane_block_table_dirty =
                std::span<const uint8_t>(pipe_bt_dirty.data(), B_cap);
            if (is_stochastic) {
                pvin.host_temperatures = ctx.stoch_temps.data();
                pvin.host_top_ks = ctx.stoch_top_ks.data();
                pvin.host_top_ps = ctx.stoch_top_ps.data();
                pvin.host_u_accept = ctx.stoch_u_accept.data();
                pvin.host_u_sample = ctx.stoch_u_sample.data();
            }

            bres = engine_->forward_decode_mtp_verify_batch_pipelined(pvin);
            // primary_stream_ is now synchronized: materialize all pending async
            // drafts from host_buf_.mtp_draft_out before re-draft reuses it.
            const int prev_stride = ctx.pending_batch_draft.draft_steps;
            for (size_t b = 0; b < B_v; ++b) {
                if (lane_src_idx[b] >= 0) {
                    std::copy_n(host_buf_.mtp_draft_out.get() +
                                    static_cast<size_t>(lane_src_idx[b]) *
                                        static_cast<size_t>(prev_stride),
                                static_cast<size_t>(K), lane_prev_drafts[b].data());
                }
            }
            worker_materialize_pending_batch_drafts_no_sync(ctx);
        } else {
            worker_flush_pending_batch_mtp_drafts(ctx);
            ctx.mtp_verify_descs.resize(B_v);
            for (size_t b = 0; b < B_v; ++b) {
                const auto& rs = ctx.mtp_decode_reqs[verify_indices[b]];
                ++rs->summary.scheduler_steps;
                lane_prev_pending[b] = *rs->pending_tok;
                std::copy_n(rs->mtp_drafts.data(), static_cast<size_t>(K),
                            lane_prev_drafts[b].data());
                ctx.mtp_verify_descs[b] = MtpVerifyLaneDesc{
                    *rs->pending_tok,
                    std::span<const int32_t>(rs->mtp_drafts.data(),
                                             static_cast<size_t>(K)),
                    rs->next_decode_pos,
                    rs->state_slot,
                    rs->pages,
                    rs->ple_prior};
            }

            const bool graph_already_captured =
                (vb_buf != nullptr) &&
                (is_stochastic
                     ? (engine_->has_captured_mtp_verify_topk_graph(B_cap) ||
                        engine_->has_captured_mtp_verify_logits_graph(B_cap))
                     : engine_->has_captured_mtp_verify_graph(B_cap));

            pack_mtp_verify_step_major(
                ctx.mtp_verify_descs, static_cast<size_t>(K),
                step_buf_.max_pages, ctx.mtp_verify_pack,
                B_cap, pad_state_slot_, pad_page_id_);

            const size_t M_cap = static_cast<size_t>(ctx.mtp_verify_pack.total_tokens);

            std::copy_n(ctx.mtp_verify_pack.token_ids.data(), M_cap, host_buf_.token_ids.get());
            std::copy_n(ctx.mtp_verify_pack.positions.data(), M_cap, host_buf_.positions.get());
            std::copy_n(ctx.mtp_verify_pack.positions_i32.data(), M_cap,
                        host_buf_.positions_i32.get());
            std::copy_n(ctx.mtp_verify_pack.seq_ids.data(), M_cap, host_buf_.seq_ids.get());
            std::copy_n(ctx.mtp_verify_pack.state_indices.data(), B_cap,
                        host_buf_.state_indices.get());
            std::copy_n(ctx.mtp_verify_pack.cu_seqlens_q.data(), B_cap + 1u,
                        host_buf_.cu_seqlens_q.get());
            std::copy_n(ctx.mtp_verify_pack.seq_lens.data(), B_cap, host_buf_.seq_lens.get());
            std::copy_n(ctx.mtp_verify_pack.visible_blocks.data(), M_cap,
                        host_buf_.visible_blocks.get());
            std::copy_n(ctx.mtp_verify_pack.block_table.data(),
                        ctx.mtp_verify_pack.block_table.size(), host_buf_.block_table.get());
            std::copy_n(ctx.mtp_verify_pack.has_initial_states.data(), B_cap,
                        host_buf_.has_initial_states.get());
            std::copy_n(ctx.mtp_verify_pack.draft_tokens.data(),
                        ctx.mtp_verify_pack.draft_tokens.size(),
                        host_buf_.mtp_verify_drafts.get());

            Q4Engine::MtpVerifyBatchStepInputs vin{};
            EngineForwardInputs& fin = vin.forward;
            if (vb_buf != nullptr && graph_already_captured) {
                Q4_CHECK(cudaMemcpyAsync(vb_buf->token_ids, host_buf_.token_ids.get(),
                                         M_cap * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(vb_buf->positions, host_buf_.positions.get(),
                                         M_cap * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(vb_buf->positions_i32,
                                         host_buf_.positions_i32.get(),
                                         M_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(vb_buf->seq_ids, host_buf_.seq_ids.get(),
                                         M_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(vb_buf->state_indices,
                                         host_buf_.state_indices.get(),
                                         B_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(vb_buf->cu_seqlens_q,
                                         host_buf_.cu_seqlens_q.get(),
                                         (B_cap + 1u) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(vb_buf->seq_lens, host_buf_.seq_lens.get(),
                                         B_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(vb_buf->visible_blocks,
                                         host_buf_.visible_blocks.get(),
                                         M_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                const size_t used_p =
                    static_cast<size_t>(ctx.mtp_verify_pack.max_pages_used);
                if (used_p == SessionGeometry::kMaxPagesPerSequence) {
                    Q4_CHECK(cudaMemcpyAsync(
                        vb_buf->block_table, host_buf_.block_table.get(),
                        ctx.mtp_verify_pack.block_table.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s));
                } else {
                    Q4_CHECK(cudaMemcpy2DAsync(
                        vb_buf->block_table,
                        SessionGeometry::kMaxPagesPerSequence * sizeof(int32_t),
                        host_buf_.block_table.get(), used_p * sizeof(int32_t),
                        used_p * sizeof(int32_t), B_cap, cudaMemcpyHostToDevice, s));
                }
                Q4_CHECK(cudaMemcpyAsync(vb_buf->has_initial_states,
                                         host_buf_.has_initial_states.get(),
                                         B_cap * sizeof(uint8_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(
                    vb_buf->draft_tokens, host_buf_.mtp_verify_drafts.get(),
                    ctx.mtp_verify_pack.draft_tokens.size() * sizeof(int32_t),
                    cudaMemcpyHostToDevice, s));
                mtp_batch_verify_staged_lanes_.erase(B_cap);

                fin.token_ids = vb_buf->token_ids;
                fin.positions = vb_buf->positions;
                fin.positions_i32 = vb_buf->positions_i32;
                fin.seq_ids = vb_buf->seq_ids;
                fin.state_indices = vb_buf->state_indices;
                fin.cu_seqlens_q = vb_buf->cu_seqlens_q;
                fin.seq_lens = vb_buf->seq_lens;
                fin.visible_blocks = vb_buf->visible_blocks;
                fin.block_table = vb_buf->block_table;
                fin.has_initial_states = vb_buf->has_initial_states;
                fin.max_pages = static_cast<int>(SessionGeometry::kMaxPagesPerSequence);
                vin.draft_tokens = vb_buf->draft_tokens;
            } else {
                Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(), host_buf_.token_ids.get(),
                                         M_cap * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                         M_cap * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(),
                                         host_buf_.positions_i32.get(),
                                         M_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                         M_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.state_indices.get(),
                                         host_buf_.state_indices.get(),
                                         B_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(),
                                         host_buf_.cu_seqlens_q.get(),
                                         (B_cap + 1u) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                         B_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(),
                                         host_buf_.visible_blocks.get(),
                                         M_cap * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(
                    step_buf_.block_table.get(), host_buf_.block_table.get(),
                    ctx.mtp_verify_pack.block_table.size() * sizeof(int32_t),
                    cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(step_buf_.has_initial_states.get(),
                                         host_buf_.has_initial_states.get(),
                                         B_cap * sizeof(uint8_t),
                                         cudaMemcpyHostToDevice, s));
                Q4_CHECK(cudaMemcpyAsync(
                    step_buf_.mtp_verify_drafts.get(), host_buf_.mtp_verify_drafts.get(),
                    ctx.mtp_verify_pack.draft_tokens.size() * sizeof(int32_t),
                    cudaMemcpyHostToDevice, s));

                fin.token_ids = step_buf_.token_ids.get();
                fin.positions = step_buf_.positions.get();
                fin.positions_i32 = step_buf_.positions_i32.get();
                fin.seq_ids = step_buf_.seq_ids.get();
                fin.state_indices = step_buf_.state_indices.get();
                fin.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
                fin.seq_lens = step_buf_.seq_lens.get();
                fin.visible_blocks = step_buf_.visible_blocks.get();
                fin.block_table = step_buf_.block_table.get();
                fin.has_initial_states = step_buf_.has_initial_states.get();
                fin.max_pages = ctx.mtp_verify_pack.max_pages_used;
                vin.draft_tokens = step_buf_.mtp_verify_drafts.get();
            }

            fin.ple_priors = ctx.mtp_verify_pack.ple_priors;
            fin.next_ple_priors = ctx.mtp_verify_pack.next_ple_priors;
            fin.num_seqs = static_cast<int>(B_cap);
            fin.total_tokens = static_cast<int>(M_cap);
            fin.max_visible_blocks = ctx.mtp_verify_pack.max_visible_blocks;
            EngineSamplingOptions batch_sampling{};
            batch_sampling.greedy = !is_stochastic;
            batch_sampling.temperature = is_stochastic ? 1.0f : 0.0f;
            fin.sampling = batch_sampling;

            vin.draft_len = K;
            vin.host_verify_tokens = ctx.mtp_verify_pack.token_ids.data();
            vin.active_batch_size = static_cast<int>(B_v);
            vin.host_state_indices = ctx.mtp_verify_pack.state_indices.data();
            if (is_stochastic) {
                vin.host_temperatures = ctx.stoch_temps.data();
                vin.host_top_ks = ctx.stoch_top_ks.data();
                vin.host_top_ps = ctx.stoch_top_ps.data();
                vin.host_u_accept = ctx.stoch_u_accept.data();
                vin.host_u_sample = ctx.stoch_u_sample.data();
            }

            bres = engine_->forward_decode_mtp_verify_batch(vin);
            if (vb_buf != nullptr) {
                mtp_batch_verify_staged_lanes_.erase(B_cap);
                if (is_stochastic && stoch_pipe_ok &&
                    engine_->has_captured_mtp_verify_topk_graph(B_cap)) {
                    const int prev_k = mtp_batch_verify_captured_topk_k_[B_cap];
                    mtp_batch_verify_captured_topk_k_[B_cap] =
                        (prev_k > 0 && max_pipe_top_k > prev_k)
                            ? 64
                            : std::max(prev_k, max_pipe_top_k);
                }
            }
        }

        const bool graph_used_now =
            (vb_buf != nullptr) &&
            (is_stochastic
                 ? (engine_->has_captured_mtp_verify_topk_graph(B_cap) ||
                    engine_->has_captured_mtp_verify_logits_graph(B_cap))
                 : engine_->has_captured_mtp_verify_graph(B_cap));
        const size_t used_graph_bucket = graph_used_now ? B_cap : size_t{0};

        size_t batch_drafted = 0;
        size_t batch_accepted = 0;
        size_t batch_rejected = 0;
        size_t batch_emitted = 0;
        std::string pool_err;
        ctx.mtp_sync_descs.resize(B_v);

        for (size_t b = 0; b < B_v; ++b) {
            const auto& rs = ctx.mtp_decode_reqs[verify_indices[b]];
            const auto& res = bres.lanes[b];
            const size_t n_accepted = static_cast<size_t>(
                std::max(0, std::min<int>(res.accepted, K)));
            const size_t n_verify_commit = n_accepted + 1u;
            const auto limit = verified_output_limit(
                rs->req, rs->emitted, {res.committed_tokens.data(), n_verify_commit});
            const bool exact_tail = limit.count == n_verify_commit;

            // Advance per-lane PLE prior strictly over accepted prefix
            // [lane_prev_pending[b], lane_prev_drafts[b][0..n_accepted-1]].
            std::array<int32_t, kMaxMtpDepth + 1> computed_i32{};
            for (size_t i = 0; i < n_verify_commit; ++i) {
                const int32_t tok = (i == 0) ? lane_prev_pending[b]
                                             : lane_prev_drafts[b][i - 1u];
                computed_i32[i] = tok;
                rs->ple_prior[0] = rs->ple_prior[1];
                rs->ple_prior[1] = static_cast<int64_t>(tok);
            }
            ple_histories_[rs->sid] = rs->ple_prior;

            rs->pending_tok = res.emitted_token;
            if (exact_tail &&
                !pool.commit_tokens(rs->sid, {computed_i32.data(), n_verify_commit},
                                    rs->pending_tok, &pool_err)) {
                throw std::runtime_error(
                    "Q4EngineBackend: commit batched MTP verify tokens failed: " +
                    pool_err);
            }

            rs->summary.mtp_drafted_tokens +=
                static_cast<size_t>(std::max(0, res.drafted));
            rs->summary.mtp_accepted_tokens += n_accepted;
            rs->summary.mtp_rejected_tokens +=
                static_cast<size_t>(std::max(0, res.rejected));
            trace_verification(rs->req, rs->summary);
            rs->summary.last_cuda_graph_bucket = used_graph_bucket;
            batch_drafted += static_cast<size_t>(std::max(0, res.drafted));
            batch_accepted += n_accepted;
            batch_rejected += static_cast<size_t>(std::max(0, res.rejected));

            bool alive = true;
            const bool hit_eos = limit.hit_stop;
            size_t emitted_this_step = 0;
            for (size_t i = 0; i < limit.count; ++i) {
                const int32_t tok_id = res.committed_tokens[i];
                const bool from_draft = (i < n_accepted);
                const size_t tok_pos = rs->next_decode_pos + 1u + i;
                alive = worker_push_token(rs, tok_id, tok_pos, from_draft);
                ++emitted_this_step;
                if (!alive) break;
            }
            if (alive && hit_eos) rs->summary.finish_reason = "stop";
            batch_emitted += emitted_this_step;
            rs->next_decode_pos += n_verify_commit;
            const DraftSource prev_src = rs->draft_source;
            rs->has_mtp_drafts = false;
            rs->num_drafts = 0;
            rs->has_tree_drafts = false;
            rs->draft_from_ngram = false;
            rs->draft_source = DraftSource::None;
            // 在批处理步骤中持续更新每条请求的自适应深度与 N-gram 历史，
            // 使剩余退回单并发的请求立刻使用正确的投机深度 K。
            rs->adaptive_depth.on_verify(static_cast<int>(n_accepted), K);
            rs->ngram_index.append(
                std::span<const int32_t>(res.committed_tokens.data(), emitted_this_step));
            if (rs->spec_drafter) {
                rs->spec_drafter->append_tokens(
                    std::span<const int32_t>(res.committed_tokens.data(), emitted_this_step));
                rs->spec_drafter->on_verify(n_accepted, static_cast<size_t>(K),
                                            prev_src);
            }

            const bool finished =
                !alive || hit_eos || rs->emitted >= rs->req.max_tokens;
            const size_t rem_after =
                rs->emitted < rs->req.max_tokens ? rs->req.max_tokens - rs->emitted : 0;

            ctx.mtp_sync_descs[b] = MtpSyncLaneInput{
                b,
                static_cast<int32_t>(n_accepted),
                res.emitted_token,
                finished,
                rs->next_decode_pos,
                rem_after,
                rs->state_slot,
                rs->pages,
                std::span<const int32_t>(lane_prev_drafts[b].data(), n_accepted)};

            ctx.sched.on_step_complete(rs->request_id, n_verify_commit,
                                   emitted_this_step, finished);
            if (finished) {
                ctx.active_map.erase(rs->request_id);
                worker_finalize_request(ctx, rs, !alive || worker_is_cancelled(rs), nullptr, exact_tail);
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            metrics_.mtp_drafted_tokens_total += batch_drafted;
            metrics_.mtp_accepted_tokens_total += batch_accepted;
            metrics_.mtp_rejected_tokens_total += batch_rejected;
            metrics_.decode_tokens_total += batch_emitted;
            record_graph_bucket_locked(used_graph_bucket);
        }

        // All verified states are committed and draft flags cleared.
        // 跳过下一次草稿生成，将整组路由到普通逐词生成。
        if (should_skip_mtp_redraft(ctx.mtp_sync_descs, K, is_stochastic,
                [&](size_t lane) -> const GenerationSummary& {
                    return ctx.mtp_decode_reqs[verify_indices[lane]]->summary;
                })) {
            return;
        }

        // Batched sync + re-draft for all continuing lanes with remaining > 1.
        pack_mtp_sync_from_verify(ctx.mtp_sync_descs, B_cap, cfg_.mtp_depth,
                                  step_buf_.max_pages, ctx.mtp_sync_pack);
        // When a batch drains to a single continuing lane, immediately honor its
        // warmed adaptive depth K so the very first B=1 step avoids an extra cycle.
        if (ctx.mtp_sync_pack.num_seqs == 1 && ctx.mtp_sync_pack.draft_steps > 0) {
            const size_t orig_b = ctx.mtp_sync_pack.orig_lanes[0];
            const auto& rs_last = ctx.mtp_decode_reqs[verify_indices[orig_b]];
            const size_t rem_last =
                rs_last->emitted < rs_last->req.max_tokens
                    ? (rs_last->req.max_tokens - rs_last->emitted)
                    : 0u;
            if (rem_last > 1u) {
                int adapt_k = 0;
                if (rs_last->spec_drafter && rs_last->spec_drafter->depth().enabled()) {
                    adapt_k = static_cast<int>(
                        rs_last->spec_drafter->depth().next_draft_k(rem_last));
                } else if (rs_last->adaptive_depth.configured_k() > 0) {
                    adapt_k = rs_last->adaptive_depth.next_draft_k(rem_last);
                }
                if (adapt_k >= 1 && adapt_k < ctx.mtp_sync_pack.draft_steps) {
                    ctx.mtp_sync_pack.draft_steps = adapt_k;
                    ctx.mtp_sync_pack.lane_next_k[0] = adapt_k;
                }
            }
        }
        if (ctx.mtp_sync_pack.num_seqs > 0 && ctx.mtp_sync_pack.draft_steps > 0) {
            const size_t B_s = static_cast<size_t>(ctx.mtp_sync_pack.num_seqs);
            const size_t T_s = static_cast<size_t>(ctx.mtp_sync_pack.total_tokens);
            const int sync_k = ctx.mtp_sync_pack.draft_steps;

            std::copy_n(ctx.mtp_sync_pack.draft_token_ids.data(), T_s,
                        host_buf_.mtp_draft_token_ids.get());
            std::copy_n(ctx.mtp_sync_pack.positions.data(), T_s, host_buf_.positions.get());
            std::copy_n(ctx.mtp_sync_pack.positions_i32.data(), T_s,
                        host_buf_.positions_i32.get());
            std::copy_n(ctx.mtp_sync_pack.seq_ids.data(), T_s, host_buf_.seq_ids.get());
            std::copy_n(ctx.mtp_sync_pack.visible_blocks.data(), T_s,
                        host_buf_.visible_blocks.get());
            std::copy_n(ctx.mtp_sync_pack.src_row_indices.data(), T_s,
                        host_buf_.mtp_sync_src_rows.get());
            std::copy_n(ctx.mtp_sync_pack.state_indices.data(), B_s,
                        host_buf_.state_indices.get());
            std::copy_n(ctx.mtp_sync_pack.cu_seqlens_q.data(), B_s + 1u,
                        host_buf_.cu_seqlens_q.get());
            std::copy_n(ctx.mtp_sync_pack.seq_lens.data(), B_s, host_buf_.seq_lens.get());
            std::copy_n(ctx.mtp_sync_pack.block_table.data(),
                        ctx.mtp_sync_pack.block_table.size(), host_buf_.block_table.get());

            Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(),
                                     host_buf_.mtp_draft_token_ids.get(),
                                     T_s * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(),
                                     host_buf_.positions.get(),
                                     T_s * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(),
                                     host_buf_.positions_i32.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(),
                                     host_buf_.seq_ids.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(),
                                     host_buf_.visible_blocks.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_sync_src_rows.get(),
                                     host_buf_.mtp_sync_src_rows.get(),
                                     T_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.state_indices.get(),
                                     host_buf_.state_indices.get(),
                                     B_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(),
                                     host_buf_.cu_seqlens_q.get(),
                                     (B_s + 1u) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(),
                                     host_buf_.seq_lens.get(),
                                     B_s * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(),
                                     host_buf_.block_table.get(),
                                     ctx.mtp_sync_pack.block_table.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));

            q4::BF16* packed_multi_hidden = engine_->mtp_gather_multi_hidden(
                step_buf_.mtp_sync_src_rows.get(), static_cast<int>(T_s));

            Q4Engine::MtpSyncInputs ms{};
            ms.draft_token_ids = step_buf_.mtp_draft_token_ids.get();
            ms.positions = step_buf_.positions.get();
            ms.positions_i32 = step_buf_.positions_i32.get();
            ms.seq_ids = step_buf_.seq_ids.get();
            ms.state_indices = step_buf_.state_indices.get();
            ms.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
            ms.seq_lens = step_buf_.seq_lens.get();
            ms.visible_blocks = step_buf_.visible_blocks.get();
            ms.block_table = step_buf_.block_table.get();
            ms.multi_hidden_in = packed_multi_hidden;
            ms.num_seqs = static_cast<int>(B_s);
            ms.total_tokens = static_cast<int>(T_s);
            ms.max_pages = ctx.mtp_sync_pack.max_pages_used;
            ms.max_visible_blocks = ctx.mtp_sync_pack.max_visible_blocks;
            ms.draft_steps = sync_k;
            ms.is_2d_mrope = false;
            ms.pad_state_slot = pad_state_slot_;
            ms.pad_page_id = pad_page_id_;

            const size_t next_b_cap =
                select_mtp_graph_bucket(B_s, engine_->mtp_max_batch_size());
            const bool launch_async_batch_draft =
                (B_s >= 2u) && stoch_pipe_ok &&
                is_batch_verify_graph_ready(next_b_cap, is_stochastic, max_pipe_top_k) &&
                engine_->can_pipeline_batch_mtp_verify(
                    next_b_cap, sync_k, is_stochastic,
                    is_stochastic ? max_pipe_top_k : 0);

            if (launch_async_batch_draft) {
                engine_->mtp_sync_and_draft_batch_async(
                    ms, step_buf_.mtp_draft_out.get(), host_buf_.mtp_draft_out.get(),
                    mtp_draft_done_evt_.get());
                mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                ctx.pending_batch_draft.active = true;
                ctx.pending_batch_draft.draft_steps = sync_k;
                ctx.pending_batch_draft.request_ids.clear();
                ctx.pending_batch_draft.lane_next_k.clear();
                ctx.pending_batch_draft.request_ids.reserve(B_s);
                ctx.pending_batch_draft.lane_next_k.reserve(B_s);
                for (size_t s_idx = 0; s_idx < B_s; ++s_idx) {
                    const size_t orig_b = ctx.mtp_sync_pack.orig_lanes[s_idx];
                    const auto& rs = ctx.mtp_decode_reqs[verify_indices[orig_b]];
                    const int nk = ctx.mtp_sync_pack.lane_next_k[s_idx];
                    rs->num_drafts = nk;
                    rs->has_mtp_drafts = true;
                    rs->has_tree_drafts = false;
                    rs->draft_from_ngram = false;
                    rs->draft_source = DraftSource::None;
                    ctx.pending_batch_draft.request_ids.push_back(rs->request_id);
                    ctx.pending_batch_draft.lane_next_k.push_back(nk);
                }
            } else {
                Q4Engine::MtpDraftBatchOutputs mout{};
                mout.draft_tokens = step_buf_.mtp_draft_out.get();
                engine_->mtp_sync_and_draft(ms, mout);
                mtp_b1_draft_bt_key_ = BlockTableLaneKey{};

                const size_t total_drafts = B_s * static_cast<size_t>(sync_k);
                Q4_CHECK(cudaMemcpyAsync(host_buf_.mtp_draft_out.get(),
                                         step_buf_.mtp_draft_out.get(),
                                         total_drafts * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, s));
                worker_sync_stream_profiled(s);

                for (size_t s_idx = 0; s_idx < B_s; ++s_idx) {
                    const size_t orig_b = ctx.mtp_sync_pack.orig_lanes[s_idx];
                    const auto& rs = ctx.mtp_decode_reqs[verify_indices[orig_b]];
                    const int nk = ctx.mtp_sync_pack.lane_next_k[s_idx];
                    std::copy_n(host_buf_.mtp_draft_out.get() +
                                    s_idx * static_cast<size_t>(sync_k),
                                static_cast<size_t>(nk), rs->mtp_drafts.data());
                    rs->num_drafts = nk;
                    rs->has_mtp_drafts = true;
                    rs->has_tree_drafts = false;
                    rs->draft_from_ngram = false;
                    rs->draft_source = DraftSource::None;
                }
            }
        }
    } catch (...) {
        try {
            worker_flush_all_pending_mtp_drafts(ctx);
        } catch (...) {
            ctx.pending_b1_draft_rs.reset();
            ctx.pending_b1_draft_k = 0;
            ctx.pending_b1_draft_is_ngram = false;
            ctx.pending_batch_draft.active = false;
            ctx.pending_batch_draft.draft_steps = 0;
            ctx.pending_batch_draft.request_ids.clear();
            ctx.pending_batch_draft.lane_next_k.clear();
            ctx.pending_dflash.reset();
        }
        const auto err = std::current_exception();
        for (size_t orig_idx : verify_indices) {
            const auto& rs = ctx.mtp_decode_reqs[orig_idx];
            if (ctx.active_map.erase(rs->request_id) > 0) {
                ctx.sched.cancel(rs->request_id);
                worker_finalize_request(ctx, rs, false, err);
            }
        }
    }
}

bool Q4EngineBackend::worker_run_mtp_step(WorkerContext& ctx) {
    // Reap cancelled decode items before MTP batch selection.
    ctx.mtp_candidates.clear();
    ctx.mtp_decode_reqs.clear();
    ctx.mtp_decode_items.clear();
    ctx.remaining_decode_items.clear();
    bool custom_greedy_stops = false;
    for (const auto& item : ctx.decode_items) {
        auto it = ctx.active_map.find(item.request_id);
        if (it == ctx.active_map.end()) continue;
        const auto& rs = it->second;
        if (worker_is_cancelled(rs)) {
            worker_flush_all_pending_mtp_drafts(ctx);
            worker_reap_cancelled_request(ctx, it);
            continue;
        }
        const size_t rem =
            rs->emitted < rs->req.max_tokens ? rs->req.max_tokens - rs->emitted : 0;
        if (rs->use_greedy) {
            for (int32_t token : rs->req.stop_token_ids) {
                custom_greedy_stops |= token != kEndOfTextTokenId && token != kImEndTokenId;
            }
        }
        ctx.mtp_candidates.push_back(MtpBatchLaneCandidate{
            rs->request_id,
            rs->use_greedy,
            rs->has_mtp_drafts,
            rs->num_drafts,
            rem,
            rs->pending_tok.has_value(),
            rs->penalties_active});
        ctx.mtp_decode_reqs.push_back(rs);
        ctx.mtp_decode_items.push_back(item);
    }

    align_mtp_greedy_candidates(ctx.mtp_candidates, engine_cfg_, step_buf_.max_tokens,
                                cfg_.enable_cuda_graphs && ctx.unify_mixed_temp_env,
                                custom_greedy_stops);
    const size_t eff_select_depth =
        (ctx.mtp_candidates.size() == 1u && ctx.mtp_decode_reqs[0]->draft_from_ngram)
            ? engine_->mtp_b1_max_verify_depth()
            : cfg_.mtp_depth;
    const MtpVerifyPartitionedSelection part_sel = select_mtp_verify_lanes(
        ctx.mtp_candidates, eff_select_depth, engine_->mtp_max_batch_size(),
        step_buf_.max_tokens);

    for (size_t idx : part_sel.fallback_indices) {
        ctx.remaining_decode_items.push_back(ctx.mtp_decode_items[idx]);
    }

    worker_run_mtp_verify_group(ctx, part_sel.greedy_verify_indices,
                                part_sel.greedy_draft_len, /*is_stochastic=*/false);
    worker_run_mtp_verify_group(ctx, part_sel.stochastic_verify_indices,
                                part_sel.stochastic_draft_len, /*is_stochastic=*/true);

    if (ctx.remaining_decode_items.empty()) {
        worker_sync_scheduler_stats(ctx);
        return true;
    }
    worker_flush_all_pending_mtp_drafts(ctx);
    ctx.decode_items.swap(ctx.remaining_decode_items);
    return false;
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
