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
#include <deque>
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

void Q4EngineBackend::worker_propagate_write_plan_dflash_meta(const WritePlan& plan) {
    if (plan.state_copy.has_value()) {
        const StateSlotId src = plan.state_copy->src_slot;
        const StateSlotId dst = plan.state_copy->dst_slot;
        auto it = dflash_slot_kv_meta_.find(src);
        if (it != dflash_slot_kv_meta_.end()) {
            dflash_slot_kv_meta_[dst] = it->second;
        } else {
            dflash_slot_kv_meta_.erase(dst);
        }
    }
}

void Q4EngineBackend::worker_sync_drafter_tool_config(RequestState& rs) {
    if (!rs.spec_drafter) return;
    if (!cfg_.enable_tool_spec) {
        if (rs.spec_drafter->tool().has_rules()) {
            rs.spec_drafter->clear_tools();
        }
        return;
    }
    ToolMarkers local_markers;
    std::vector<PreTokenizedToolSpec> local_specs;
    uint64_t ver = 0;
    bool need_update = false;
    {
        std::lock_guard<std::mutex> lock(mu_);
        ver = tool_spec_version_;
        if (ver != rs.spec_tool_version) {
            local_markers = tool_markers_;
            local_specs = tool_specs_;
            need_update = true;
        }
    }
    if (need_update) {
        rs.spec_drafter->configure_tools(std::move(local_markers), std::move(local_specs));
        rs.spec_tool_version = ver;
    }
}

void Q4EngineBackend::worker_ensure_spec_drafter(
    WorkerContext& ctx,
    const std::shared_ptr<RequestState>& rs,
    std::span<const int32_t> prompt_ids,
    std::optional<int32_t> first_tok) {
    if (!rs->spec_drafter) {
        if (!ctx.spec_drafter_pool.empty()) {
            rs->spec_drafter = std::move(ctx.spec_drafter_pool.back());
            ctx.spec_drafter_pool.pop_back();
        } else {
            rs->spec_drafter =
                std::make_unique<HybridSpecDrafter>(ctx.spec_drafter_cfg, ctx.spec_adaptive_max_k);
            rs->spec_tool_version = 0;
        }
    }
    worker_sync_drafter_tool_config(*rs);
    rs->spec_drafter->reset(ctx.spec_adaptive_max_k);
    if (!prompt_ids.empty()) {
        rs->spec_drafter->ingest_prompt(prompt_ids);
    }
    if (first_tok.has_value()) {
        rs->spec_drafter->append_token(*first_tok);
    }
}

void Q4EngineBackend::worker_release_spec_drafter(
    WorkerContext& ctx,
    const std::shared_ptr<RequestState>& rs) noexcept {
    if (rs && rs->spec_drafter) {
        rs->spec_drafter->reset(ctx.spec_adaptive_max_k);
        if (ctx.spec_drafter_pool.size() < ctx.spec_drafter_pool_cap) {
            ctx.spec_drafter_pool.push_back(std::move(rs->spec_drafter));
        } else {
            rs->spec_drafter.reset();
        }
    }
}

void Q4EngineBackend::worker_sync_stream_profiled(cudaStream_t stream) {
    if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
        const auto t_sync0 = std::chrono::steady_clock::now();
        Q4_CHECK(cudaStreamSynchronize(stream));
        const double sync_us = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - t_sync0)
                                   .count();
        engine_->record_host_sync_us(sync_us);
    } else {
        Q4_CHECK(cudaStreamSynchronize(stream));
    }
}

void Q4EngineBackend::worker_sync_dflash_pending_profiled(
    int32_t* host_out_drafts,
    int draft_len,
    std::span<float> confidence) {
    if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
        const auto t_sync0 = std::chrono::steady_clock::now();
        engine_->dflash_sync_pending_draft(host_out_drafts, draft_len, confidence);
        const double sync_us = std::chrono::duration<double, std::micro>(
                                   std::chrono::steady_clock::now() - t_sync0)
                                   .count();
        engine_->record_host_sync_us(sync_us);
    } else {
        engine_->dflash_sync_pending_draft(host_out_drafts, draft_len, confidence);
    }
}

void Q4EngineBackend::worker_flush_pending_b1_mtp_drafts(WorkerContext& ctx) {
    if (ctx.pending_b1_draft_rs != nullptr) {
        if (mtp_draft_done_evt_) {
            mtp_draft_done_evt_.synchronize();
        } else {
            worker_sync_stream_profiled(engine_->primary_stream());
        }
        if (!ctx.pending_b1_draft_is_ngram) {
            std::copy_n(host_buf_.mtp_draft_out.get(), static_cast<size_t>(ctx.pending_b1_draft_k),
                        ctx.pending_b1_draft_rs->mtp_drafts.data());
        }
        ctx.pending_b1_draft_rs->num_drafts = ctx.pending_b1_draft_k;
        ctx.pending_b1_draft_rs->has_mtp_drafts = true;
        ctx.pending_b1_draft_rs.reset();
        ctx.pending_b1_draft_k = 0;
        ctx.pending_b1_draft_is_ngram = false;
    }
}

void Q4EngineBackend::worker_materialize_pending_batch_drafts_no_sync(WorkerContext& ctx) {
    if (!ctx.pending_batch_draft.active) return;
    const int stride = ctx.pending_batch_draft.draft_steps;
    for (size_t s_idx = 0; s_idx < ctx.pending_batch_draft.request_ids.size(); ++s_idx) {
        auto it = ctx.active_map.find(ctx.pending_batch_draft.request_ids[s_idx]);
        if (it != ctx.active_map.end()) {
            const auto& rs = it->second;
            const int nk = ctx.pending_batch_draft.lane_next_k[s_idx];
            if (nk > 0) {
                std::copy_n(host_buf_.mtp_draft_out.get() + s_idx * static_cast<size_t>(stride),
                            static_cast<size_t>(nk), rs->mtp_drafts.data());
                rs->num_drafts = nk;
                rs->has_mtp_drafts = true;
            }
        }
    }
    ctx.pending_batch_draft.active = false;
    ctx.pending_batch_draft.draft_steps = 0;
    ctx.pending_batch_draft.request_ids.clear();
    ctx.pending_batch_draft.lane_next_k.clear();
}

void Q4EngineBackend::worker_flush_pending_batch_mtp_drafts(WorkerContext& ctx) {
    if (!ctx.pending_batch_draft.active) return;
    if (mtp_draft_done_evt_) {
        mtp_draft_done_evt_.synchronize();
    } else {
        worker_sync_stream_profiled(engine_->primary_stream());
    }
    worker_materialize_pending_batch_drafts_no_sync(ctx);
}

int32_t Q4EngineBackend::worker_find_pending_dflash_lane(
    const WorkerContext& ctx,
    const RequestState* rs) const noexcept {
    if (!ctx.pending_dflash.active || rs == nullptr) return -1;
    const size_t n = std::min(ctx.pending_dflash.count, kEngineDFlash2MaxVerifyBatch);
    for (size_t i = 0; i < n; ++i) {
        if (ctx.pending_dflash.reqs[i].get() == rs) {
            return ctx.pending_dflash.device_lanes[i];
        }
    }
    return -1;
}

void Q4EngineBackend::worker_flush_pending_dflash_draft(WorkerContext& ctx) {
    if (!ctx.pending_dflash.active) return;
    const int draft_k = ctx.pending_dflash.draft_k;
    const int bucket_b = std::max(ctx.pending_dflash.bucket_b, 1);
    if (ctx.pending_dflash.is_tree) {
        const auto rs = ctx.pending_dflash.reqs[0];
        try {
            if (rs && draft_k > 0) {
                engine_->dflash_sync_pending_tree_draft(
                    rs->dflash_drafts.data(),
                    rs->dflash_tree_drafts_b.data(),
                    draft_k, &rs->dflash_last_expected_accept);
                rs->dflash_num_drafts = draft_k;
                rs->has_dflash_drafts = true;
                rs->has_dflash_tree_drafts = true;
            } else {
                worker_sync_dflash_pending_profiled(nullptr, 0);
            }
        } catch (...) {
            ctx.pending_dflash.reset();
            throw;
        }
        ctx.pending_dflash.reset();
        return;
    }
    const int total_elems = bucket_b * draft_k;
    std::array<int32_t, kEngineDFlash2MaxVerifyBatch * kEngineDFlash2MaxDraftLen> host_drafts{};
    std::array<float, kEngineDFlash2MaxVerifyBatch> confidence{};
    const size_t lanes = std::min(static_cast<size_t>(bucket_b), confidence.size());
    const int clamped_elems =
        std::min<int>(total_elems, static_cast<int>(host_drafts.size()));
    try {
        if (clamped_elems > 0) {
            worker_sync_dflash_pending_profiled(host_drafts.data(), clamped_elems,
                                         std::span<float>(confidence.data(), lanes));
        } else {
            worker_sync_dflash_pending_profiled(nullptr, 0);
        }
    } catch (...) {
        ctx.pending_dflash.reset();
        throw;
    }
    const size_t n = std::min(ctx.pending_dflash.count, kEngineDFlash2MaxVerifyBatch);
    for (size_t i = 0; i < n; ++i) {
        const auto& rs = ctx.pending_dflash.reqs[i];
        const int32_t lane = ctx.pending_dflash.device_lanes[i];
        if (!rs || lane < 0 || draft_k <= 0) continue;
        const size_t offset = static_cast<size_t>(lane) * static_cast<size_t>(draft_k);
        if (static_cast<size_t>(lane) < lanes &&
            offset + static_cast<size_t>(draft_k) <= static_cast<size_t>(clamped_elems)) {
            std::copy_n(host_drafts.data() + offset,
                        static_cast<size_t>(draft_k),
                        rs->dflash_drafts.data());
            rs->dflash_last_expected_accept = confidence[static_cast<size_t>(lane)];
            rs->dflash_num_drafts = draft_k;
            rs->has_dflash_drafts = true;
            rs->has_dflash_tree_drafts = false;
        } else {
            rs->dflash_num_drafts = 0;
            rs->has_dflash_drafts = false;
            rs->has_dflash_tree_drafts = false;
        }
    }
    ctx.pending_dflash.reset();
}

void Q4EngineBackend::worker_flush_all_pending_mtp_drafts(WorkerContext& ctx) {
    worker_flush_pending_b1_mtp_drafts(ctx);
    worker_flush_pending_batch_mtp_drafts(ctx);
    worker_flush_pending_dflash_draft(ctx);
}

int32_t Q4EngineBackend::worker_find_pending_batch_lane(
    const WorkerContext& ctx,
    uint64_t req_id) const noexcept {
    if (!ctx.pending_batch_draft.active) return -1;
    for (size_t i = 0; i < ctx.pending_batch_draft.request_ids.size(); ++i) {
        if (ctx.pending_batch_draft.request_ids[i] == req_id) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

bool Q4EngineBackend::worker_push_token(
    const std::shared_ptr<RequestState>& rs,
    int32_t tok_id,
    size_t pos,
    bool from_mtp_draft) {
    if (!rs->first_token_recorded) {
        rs->t_first_token = std::chrono::steady_clock::now();
        rs->first_token_recorded = true;
    }
    GenerationToken gt{};
    gt.token_id = tok_id;
    gt.step_index = rs->emitted;
    gt.position = pos;
    gt.from_mtp_draft = from_mtp_draft;
    gt.is_eos = worker_is_stop_token(rs, tok_id);

    rs->summary.output_ids.push_back(tok_id);
    ++rs->emitted;
    if (!rs->has_callback) return true;

    bool cancelled = false;
    {
        std::lock_guard<std::mutex> lock(rs->mu);
        cancelled = rs->cancelled;
        if (!cancelled) {
            rs->token_queue.push_back(std::move(gt));
        }
    }
    rs->cv.notify_one();
    return !cancelled;
}

void Q4EngineBackend::worker_transfer_tree_ancestry(SessionId from, SessionId to) {
    auto transfer_owner = [&](auto& by_session) {
        auto entry = by_session.extract(from);
        if (!entry.empty()) {
            entry.key() = to;
            by_session.insert(std::move(entry));
        }
    };
    transfer_owner(session_parent_sid_);
    transfer_owner(session_prompt_snap_sid_);
    transfer_owner(kv_tier_exported_full_pages_);
}

void Q4EngineBackend::worker_write_through_session_to_kv_tier(
    SessionPool& pool,
    const std::shared_ptr<RequestState>& rs,
    SessionId target_sid,
    bool export_tail_state) {
    const bool any_wt =
        (cfg_.kv_tier.l2_capacity_gb > 0.0 && cfg_.kv_tier.l2_write_through) ||
        (cfg_.kv_tier.enable_l3_local_ssd && cfg_.kv_tier.l3_capacity_gb > 0.0 &&
         !cfg_.kv_tier.l3_ssd_dir.empty()) ||
        (!cfg_.kv_tier.l4_endpoint.empty() && cfg_.kv_tier.l4_write_through);
    if (kv_tier_ == nullptr || !kv_tier_->enabled() || !any_wt) {
        return;
    }
    if (!rs->req.commit_to_cache || rs->cfg_hash != pool.config().config_hash ||
        target_sid == kInvalidSession || worker_is_cancelled(rs)) {
        return;
    }
    const auto view = pool.inspect_session(target_sid);
    if (!view.has_value() || !view->state_valid ||
        view->committed_pos == 0 || view->state_slot == kInvalidStateSlot) {
        return;
    }
    const size_t committed_pos = view->committed_pos;
    const size_t page_tokens = pool.config().page_tokens;
    if (page_tokens == 0) {
        return;
    }
    const std::vector<int32_t> sess_tokens = pool.session_tokens(target_sid);
    const std::vector<PageId> sess_pages = pool.session_pages(target_sid);
    if (sess_tokens.size() < committed_pos) {
        return;
    }
    const size_t cur_full = committed_pos / page_tokens;
    const size_t prev_full = std::min(rs->wt_full_pages_exported, cur_full);
    if (cur_full > prev_full && sess_pages.size() >= cur_full) {
        kv_tier_->write_through_session_pages(
            std::span<const int32_t>(sess_tokens.data(), committed_pos),
            std::span<const int32_t>(sess_pages.data(), sess_pages.size()),
            prev_full,
            cur_full);
        rs->wt_full_pages_exported = cur_full;
        kv_tier_exported_full_pages_[target_sid] = cur_full;
    }
    if (export_tail_state) {
        const size_t rem = committed_pos % page_tokens;
        const size_t needed_pages = (committed_pos + page_tokens - 1u) / page_tokens;
        if (sess_pages.size() < needed_pages) {
            return;
        }
        kv_tier::CacheKey last_full_key{};
        if (cur_full > 0) {
            const auto page_keys = kv_tier::compute_page_key_chain(
                kv_tier_->model_fingerprint(),
                std::span<const int32_t>(sess_tokens.data(), cur_full * page_tokens),
                page_tokens);
            if (!page_keys.empty()) {
                last_full_key = page_keys.back();
            }
        }
        const int32_t partial_page_id =
            (rem > 0) ? static_cast<int32_t>(sess_pages[cur_full]) : -1;
        const std::span<const int32_t> tail_tokens(
            sess_tokens.data() + cur_full * page_tokens, rem);
        (void)kv_tier_->write_through_tail_state(
            static_cast<int32_t>(view->state_slot),
            partial_page_id,
            committed_pos,
            last_full_key,
            tail_tokens);
    }
}

void Q4EngineBackend::worker_finish_request(
    const std::shared_ptr<RequestState>& rs,
    bool cancelled,
    std::exception_ptr err,
    bool exact_tail,
    std::chrono::steady_clock::time_point t_end) {
    rs->has_tree_drafts = false;
    SessionPool& pool = engine_->sessions();
    if (err) {
        if (rs->sid != kInvalidSession) {
            ple_histories_.erase(rs->sid);
            session_parent_sid_.erase(rs->sid);
            session_prompt_snap_sid_.erase(rs->sid);
            kv_tier_exported_full_pages_.erase(rs->sid);
            try {
                pool.destroy_session(rs->sid);
            } catch (...) {
            }
            rs->sid = kInvalidSession;
            rs->state_slot = kInvalidStateSlot;
            rs->pages.clear();
        }
    } else {
        if (cancelled) {
            if (rs->has_callback) {
                std::lock_guard<std::mutex> lock(rs->mu);
                rs->summary.output_ids.resize(std::min(rs->delivered, rs->summary.output_ids.size()));
            }
            rs->summary.finish_reason = "cancelled";
        }
        rs->summary.completion_tokens = rs->summary.output_ids.size();
        rs->summary.wall_ms =
            std::chrono::duration<double, std::milli>(t_end - rs->t0).count();
        if (rs->first_token_recorded) {
            rs->summary.simulated_ttft_ms =
                std::chrono::duration<double, std::milli>(rs->t_first_token - rs->t0).count();
            if (rs->summary.completion_tokens > 1) {
                rs->summary.simulated_tpot_ms =
                    std::chrono::duration<double, std::milli>(t_end - rs->t_first_token)
                        .count() /
                    static_cast<double>(rs->summary.completion_tokens - 1);
            } else {
                rs->summary.simulated_tpot_ms = 0.0;
            }
        } else {
            rs->summary.simulated_ttft_ms = rs->summary.wall_ms;
            rs->summary.simulated_tpot_ms = 0.0;
        }
        if (rs->sid != kInvalidSession) {
            if (rs->req.commit_to_cache && !cancelled && exact_tail) {
                const bool pending_is_stop =
                    rs->pending_tok.has_value() && worker_is_stop_token(rs, *rs->pending_tok);
                if (should_clear_cached_pending_token(
                        rs->use_greedy, rs->penalties_active, pending_is_stop)) {
                    pool.set_pending_token(rs->sid, std::nullopt);
                }
                // 在解除 rs->sid 的活跃保护前，异步将新写满的整页与最终尾状态
                // 后台同步备份到内存或远端缓存。
                worker_write_through_session_to_kv_tier(pool, rs, rs->sid, /*export_tail_state=*/true);
                pool.set_active(rs->sid, false);
                pool.set_pinned(rs->sid, false);

                // Multi-turn resident-state superseding: once turn N commits beyond
                // turn N-1 (parent_sid), reclaim turn N-1's prompt-end snapshot and
                // turn N-2 (grandparent) while keeping parent_sid alive for 1-turn retry/fork.
                if (rs->parent_sid != kInvalidSession) {
                    const auto cur_view = pool.inspect_session(rs->sid);
                    const size_t cur_pos =
                        cur_view.has_value() ? cur_view->committed_pos : 0u;
                    const std::vector<SessionId> superseded =
                        collect_superseded_ancestor_sessions(
                            rs->sid, rs->parent_sid, cur_pos, rs->parent_committed_pos,
                            pad_session_id_, session_parent_sid_, session_prompt_snap_sid_,
                            pool);
                    for (SessionId dead_sid : superseded) {
                        const auto dead_view = pool.inspect_session(dead_sid);
                        const StateSlotId dead_slot =
                            dead_view.has_value() ? dead_view->state_slot : kInvalidStateSlot;
                        ple_histories_.erase(dead_sid);
                        session_parent_sid_.erase(dead_sid);
                        session_prompt_snap_sid_.erase(dead_sid);
                        kv_tier_exported_full_pages_.erase(dead_sid);
                        pool.destroy_session(dead_sid);
                        if (dead_slot != kInvalidStateSlot &&
                            pool.state_refcount(dead_slot) == 0) {
                            dflash_slot_kv_meta_.erase(dead_slot);
                        }
                    }
                    if (!superseded.empty()) {
                        if (auto sit = session_prompt_snap_sid_.find(rs->parent_sid);
                            sit != session_prompt_snap_sid_.end() &&
                            !pool.has_session(sit->second)) {
                            session_prompt_snap_sid_.erase(sit);
                        }
                        if (auto pit = session_parent_sid_.find(rs->parent_sid);
                            pit != session_parent_sid_.end() &&
                            !pool.has_session(pit->second)) {
                            session_parent_sid_.erase(pit);
                        }
                    }
                }
            } else {
                ple_histories_.erase(rs->sid);
                session_parent_sid_.erase(rs->sid);
                session_prompt_snap_sid_.erase(rs->sid);
                kv_tier_exported_full_pages_.erase(rs->sid);
                pool.destroy_session(rs->sid);
                if (rs->state_slot != kInvalidStateSlot &&
                    pool.state_refcount(rs->state_slot) == 0) {
                    dflash_slot_kv_meta_.erase(rs->state_slot);
                }
                rs->sid = kInvalidSession;
                rs->state_slot = kInvalidStateSlot;
                rs->pages.clear();
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!err) {
            metrics_.completion_tokens_total += rs->summary.completion_tokens;
            if (rs->sid != kInvalidSession && rs->req.commit_to_cache && !cancelled) {
                last_session_id_ = rs->sid;
            }
        }
        if (metrics_.requests_active > 0) --metrics_.requests_active;
    }

    {
        std::lock_guard<std::mutex> lock(rs->mu);
        rs->error = std::move(err);
        rs->finished = true;
    }
    rs->cv.notify_all();
}

void Q4EngineBackend::worker_finalize_request(
    WorkerContext& ctx,
    const std::shared_ptr<RequestState>& rs,
    bool cancelled,
    std::exception_ptr err,
    bool exact_tail) {
    worker_release_spec_drafter(ctx, rs);
    const auto generated_at = std::chrono::steady_clock::now();
    if (rs->has_callback && !cancelled && !err) {
        std::lock_guard<std::mutex> lock(rs->mu);
        cancelled = rs->cancelled;
        if (!cancelled && rs->delivered < rs->emitted) {
            ctx.pending_deliveries.push_back({rs, exact_tail, generated_at});
            rs->awaiting_delivery = true;
            if (rs->sid != kInvalidSession) engine_->sessions().set_awaiting_delivery(rs->sid, true);
            return;
        }
    }
    worker_finish_request(rs, cancelled, err, exact_tail, generated_at);
}

void Q4EngineBackend::worker_drain_deliveries(WorkerContext& ctx, bool discard_cache) {
    for (size_t i = 0; i < ctx.pending_deliveries.size();) {
        const auto& pending = ctx.pending_deliveries[i];
        const auto& rs = pending.request;
        bool cancelled;
        {
            std::lock_guard<std::mutex> lock(rs->mu);
            cancelled = rs->cancelled;
            if (!discard_cache && !cancelled && rs->delivered < rs->emitted) {
                ++i;
                continue;
            }
        }
        // 回调可能触发了重置，或在结果传递期间另一请求可能已经回收淘汰了这个尾页。
        const bool publish = !discard_cache && !cancelled && pending.exact_tail &&
            rs->req.commit_to_cache && rs->sid != kInvalidSession &&
            engine_->sessions().set_awaiting_delivery(rs->sid, false);
        worker_finish_request(rs, cancelled, nullptr, publish, pending.generated_at);
        if (i + 1 != ctx.pending_deliveries.size()) ctx.pending_deliveries[i] = std::move(ctx.pending_deliveries.back());
        ctx.pending_deliveries.pop_back();
    }
}

void Q4EngineBackend::worker_reap_cancelled_request(
    WorkerContext& ctx,
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>>::iterator it) {
    auto rs = std::move(it->second);
    ctx.active_map.erase(it);
    ctx.sched.cancel(rs->request_id);
    worker_finalize_request(ctx, rs, true);
}

void Q4EngineBackend::worker_prune_evicted_sessions(SessionPool& pool) {
    std::erase_if(ple_histories_, [&](const auto& kv) {
        return !pool.has_session(kv.first);
    });
    std::erase_if(session_parent_sid_, [&](const auto& kv) {
        return !pool.has_session(kv.first) || !pool.has_session(kv.second);
    });
    std::erase_if(session_prompt_snap_sid_, [&](const auto& kv) {
        return !pool.has_session(kv.first) || !pool.has_session(kv.second);
    });
    std::erase_if(kv_tier_exported_full_pages_, [&](const auto& kv) {
        return !pool.has_session(kv.first);
    });
    std::lock_guard<std::mutex> lock(mu_);
    if (last_session_id_ != kInvalidSession && !pool.has_session(last_session_id_)) {
        last_session_id_ = kInvalidSession;
    }
}

void Q4EngineBackend::worker_stage_penalties(
    RequestState& rs,
    EngineForwardInputs& fin,
    bool decode) {
    if (!rs.penalties_active) return;
    const bool repetition = rs.base_sampling.repetition_penalty != 1.0f;
    const size_t prompt_n = repetition ? rs.req.prompt_ids.size() : 0u;
    const size_t out_n = decode ? rs.summary.output_ids.size() : 0u;
    ensure_penalty_buffers(prompt_n, std::max<size_t>(rs.req.max_tokens, out_n));
    cudaStream_t stream = engine_->primary_stream();
    if (prompt_n != 0) {
        Q4_CHECK(cudaMemcpyAsync(step_buf_.prompt_ids_i32.get(), rs.req.prompt_ids.data(),
                                 prompt_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    if (out_n != 0) {
        Q4_CHECK(cudaMemcpyAsync(step_buf_.output_ids_i32.get(), rs.summary.output_ids.data(),
                                 out_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    fin.prompt_ids_i32 = prompt_n ? step_buf_.prompt_ids_i32.get() : nullptr;
    fin.prompt_len = static_cast<int>(prompt_n);
    fin.output_ids_i32 = out_n ? step_buf_.output_ids_i32.get() : nullptr;
    fin.output_len = static_cast<int>(out_n);
}

void Q4EngineBackend::worker_maybe_snapshot_prompt_tail(
    SessionPool& pool,
    const std::shared_ptr<RequestState>& rs,
    bool finished,
    PromptCapture capture) {
    const bool captured_hidden = capture != PromptCapture::None;
    if (captured_hidden && finished) {
        prompt_hidden_tags_[rs->state_slot] = {rs->sid, rs->req.prompt_ids.size(), capture};
    }
    // 当 commit_to_cache 为 true 且解码即将就地修改 rs->state_slot 与尾页（!finished）时，
    // 先在提示词末尾做一次写时复制快照，便于后续多轮对话、分支提示词或共享前缀
    // 仍能命中精确常驻尾页（即使下一轮后缀与生成词元不同，或 prompt_len < 2176）。
    if (!rs->req.commit_to_cache || finished || rs->req.prompt_ids.empty() ||
        rs->sid == kInvalidSession) {
        return;
    }
    // Snapshot completed prompt full pages & exact prompt-end tail state to L2/L4
    // before decode mutates rs->state_slot & the partial tail page in-place.
    worker_write_through_session_to_kv_tier(pool, rs, rs->sid, /*export_tail_state=*/true);
    if (!pool.config().enable_resident_tail) {
        return;
    }
    const size_t target_end_pos =
        std::max(rs->req.prompt_ids.size() + rs->req.max_tokens, size_t{1});
    // Newly reserved pages hold no prompt KV. Sharing them would force
    // the live writer to replace every empty continuation page.
    constexpr auto prompt_fork_pages = ForkPages::CommittedOnly;
    const size_t req_free_pages = prompt_tail_snapshot_required_free_pages(
        rs->req.prompt_ids.size(), target_end_pos, rs->pages.size(),
        pool.config().page_tokens, prompt_fork_pages);
    const SessionCapacitySnapshot cap = pool.capacity_snapshot();
    if (!can_snapshot_prompt_tail(cap, req_free_pages)) {
        return;
    }
    std::string snap_err;
    const SessionId snap_sid = pool.fork_session(
        rs->sid, kInvalidSession, &snap_err, prompt_fork_pages);
    if (snap_sid == kInvalidSession) {
        return;
    }
    detail::SessionGuard snapshot_guard{pool, snap_sid};
    const bool pending_is_stop =
        rs->pending_tok.has_value() && worker_is_stop_token(rs, *rs->pending_tok);
    if (rs->pending_tok.has_value() &&
        !should_clear_cached_pending_token(rs->use_greedy, rs->penalties_active,
                                           pending_is_stop)) {
        pool.set_pending_token(snap_sid, rs->pending_tok);
    }
    const size_t ev_before = pool.stats().lru_session_evictions;
    auto cow_plan = pool.prepare_write(rs->sid, target_end_pos, &snap_err);
    if (!cow_plan.has_value()) {
        if (pool.stats().lru_session_evictions != ev_before) {
            worker_prune_evicted_sessions(pool);
        }
        return;
    }
    if (pool.stats().lru_session_evictions != ev_before) {
        worker_prune_evicted_sessions(pool);
    }
    if (rs->state_slot != kInvalidStateSlot) {
        dflash_slot_kv_meta_[rs->state_slot] = {rs->dflash_kv_len, rs->dflash_kv_valid_start};
    }
    engine_->execute_write_plan(*cow_plan);
    worker_propagate_write_plan_dflash_meta(*cow_plan);
    if (captured_hidden && pool.has_session(snap_sid)) {
        prompt_hidden_tags_[rs->state_slot] = {snap_sid, rs->req.prompt_ids.size(), capture};
    }
    rs->state_slot = cow_plan->target_state_slot;
    rs->pages = std::move(cow_plan->target_pages);
    if (pool.has_session(snap_sid)) {
        session_prompt_snap_sid_[rs->sid] = snap_sid;
        ple_histories_[snap_sid] = rs->ple_prior;
        kv_tier_exported_full_pages_[snap_sid] = rs->wt_full_pages_exported;
        snapshot_guard.sid = kInvalidSession;
    }
    if (rs->state_slot != kInvalidStateSlot) {
        dflash_slot_kv_meta_[rs->state_slot] = {rs->dflash_kv_len, rs->dflash_kv_valid_start};
    }
    mtp_b1_verify_bt_key_ = BlockTableLaneKey{};
    mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
    dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
    dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
    // Invalidate any cached AR decode graph block-table entry for this session
    // because copy-on-write replaced physical page IDs while keeping sid and page count.
    for (auto& [bucket_key, staged_lanes] : bucket_staged_lanes_) {
        (void)bucket_key;
        for (auto& lane_key : staged_lanes) {
            if (lane_key.sid == rs->sid) {
                lane_key = BlockTableLaneKey{};
            }
        }
    }
}

size_t Q4EngineBackend::worker_target_end(const RequestState& rs) const noexcept {
    const size_t lookahead = engine_->dflash_enabled()
        ? std::min<size_t>(cfg_.dflash_block_size, kEngineDFlash2MaxBlockSize) : 0u;
    return std::clamp(rs.req.prompt_ids.size() + rs.req.max_tokens + lookahead,
                      size_t{1}, cfg_.max_seq_len);
}

Q4EngineBackend::ReusablePrefix Q4EngineBackend::worker_reusable_prefix(
    const std::shared_ptr<RequestState>& rs,
    const PrefixMatch& raw) const {
    ReusablePrefix result{};
    const size_t tokens = rs->req.prompt_ids.size();
    const size_t end = worker_target_end(*rs);
    result.reservation = prompt_write_reservation({}, 0, end);
    if (raw.matched_tokens == 0 || raw.state_slot == kInvalidStateSlot ||
        (raw.kind != PrefixMatchKind::ExactResidentTail &&
         raw.kind != PrefixMatchKind::CheckpointStateHit)) return result;
    const auto need = prompt_write_reservation(
        engine_->sessions().prefix_reservation(raw), raw.matched_tokens, end);
    if (!can_attach_prompt_tail(engine_->sessions().capacity_snapshot(), need)) return result;
    if (raw.matched_tokens < tokens) {
        result.usable = true;
        result.reservation = need;
        return result;
    }
    if (raw.kind != PrefixMatchKind::ExactResidentTail || raw.matched_tokens != tokens)
        return result;
    const auto source = engine_->sessions().inspect_session(raw.source_session);
    if (!source || source->active) return result;
    const auto pending = source->pending_token;
    const bool stop = pending && worker_is_stop_token(rs, *pending);
    if (can_reuse_exact_tail_pending_token(rs->use_greedy, rs->penalties_active, pending, stop)) {
        result.pending = pending;
    }
    const size_t slot = static_cast<size_t>(raw.state_slot);
    if (slot < prompt_hidden_tags_.size()) {
        const auto& tag = prompt_hidden_tags_[slot];
        if (tag.matches(*source, raw.state_slot, tokens) && tag.supports(rs->base_sampling)) {
            // Remember the projection path before admitting a new owner.
            result.capture = tag.capture;
        }
    }
    result.usable = result.pending || result.capture != PromptCapture::None;
    if (result.usable) result.reservation = need;
    return result;
}

void Q4EngineBackend::worker_admit_request(
    WorkerContext& ctx,
    const std::shared_ptr<RequestState>& rs,
    bool defer_initial_draft,
    const PrefixMatch* cached_match,
    uint64_t cached_epoch,
    SessionId cached_preferred) {
    if (rs->req.progress) {
        rs->summary.queue_wait_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - rs->t0).count();
    }
    SessionPool& pool = engine_->sessions();
    SessionId preferred = kInvalidSession;
    {
        std::lock_guard<std::mutex> lock(mu_);
        preferred = rs->req.session_id != kInvalidSession ? rs->req.session_id
                                                          : last_session_id_;
    }

    const bool reuse_cached =
        cached_match != nullptr &&
        cached_preferred == preferred &&
        pool.mutation_epoch() == cached_epoch;
    const PrefixMatch raw_match =
        reuse_cached
            ? *cached_match
            : pool.lookup_prefix(rs->req.prompt_ids, rs->cfg_hash, preferred,
                                 /*record_stats=*/true,
                                 /*require_idle_full_tail=*/true);
    if (reuse_cached) {
        pool.record_prefix_match_stats(raw_match);
    }

    const auto selected = worker_reusable_prefix(rs, raw_match);
    PrefixMatch miss{};
    miss.recompute_tokens = rs->req.prompt_ids.size();
    miss.aligned_vllm_recompute_tokens = raw_match.aligned_vllm_recompute_tokens;
    const PrefixMatch& l1_match = selected.usable ? raw_match : miss;
    const size_t l1_matched = l1_match.matched_tokens;
    PrefixMatch effective_match = l1_match;

    // Probe unified L2/L4 Tiered KV/State Cache when L1 did not match up to
    // prompt_ids.size() - 1. Always leave at least 1 prompt token to forward
    // through target BF16 lm_head so first-token logits are produced losslessly
    // without requiring a cached pending_token.
    kv_tier::TieredProbeResult tier_probe{};
    std::span<const int32_t> tier_probe_tokens{};
    if (kv_tier_ != nullptr && kv_tier_->enabled() &&
        rs->cfg_hash == pool.config().config_hash &&
        rs->req.prompt_ids.size() > 1u &&
        l1_matched < rs->req.prompt_ids.size() - 1u) {
        tier_probe_tokens = std::span<const int32_t>(
            rs->req.prompt_ids.data(), rs->req.prompt_ids.size() - 1u);
        tier_probe = kv_tier_->probe_prefix(
            tier_probe_tokens, l1_matched, /*require_tail_state=*/true);
    }

    SessionId sid = pool.create_session(rs->cfg_hash);
    if (sid == kInvalidSession) {
        throw std::runtime_error("Q4EngineBackend: failed to create session");
    }
    // 立即将此会话标记为活跃，确保并发准入时的缓存回收绝不会淘汰正在执行中的请求。
    pool.set_active(sid, true);
    rs->sid = sid;
    rs->summary.session_id = sid;
    if (l1_match.kind == PrefixMatchKind::ExactResidentTail &&
        l1_matched > 0 &&
        l1_match.source_session != kInvalidSession &&
        l1_match.source_session != pad_session_id_) {
        rs->parent_sid = l1_match.source_session;
        const auto pview = pool.inspect_session(l1_match.source_session);
        rs->parent_committed_pos =
            pview.has_value() ? pview->committed_pos : l1_matched;
        session_parent_sid_[sid] = l1_match.source_session;
    }

    std::string pool_err;
    if (l1_matched > 0) {
        if (!pool.attach_prefix(sid, l1_match, rs->req.prompt_ids, &pool_err)) {
            throw std::runtime_error("Q4EngineBackend: attach_prefix failed: " + pool_err);
        }
    }

    const size_t evictions_before = pool.stats().lru_session_evictions;
    const size_t target_end_pos = worker_target_end(*rs);
    auto write_plan = pool.prepare_write(sid, target_end_pos, &pool_err);
    if (!write_plan.has_value()) {
        if (pool.stats().lru_session_evictions != evictions_before) {
            worker_prune_evicted_sessions(pool);
        }
        throw std::runtime_error("Q4EngineBackend: prepare_write failed: " + pool_err);
    }
    const bool had_session_evictions =
        (pool.stats().lru_session_evictions != evictions_before);

    q4::PleTable::History ple_prior = q4::PleTable::initial;
    if (l1_matched > 0) {
        auto it = ple_histories_.find(l1_match.source_session);
        if (l1_match.kind == PrefixMatchKind::ExactResidentTail && it != ple_histories_.end()) {
            ple_prior = it->second;
        } else {
            ple_prior = detail::ple_history_before(rs->req.prompt_ids, l1_matched);
        }
    }
    if (had_session_evictions) {
        worker_prune_evicted_sessions(pool);
    }

    std::optional<DFlashKvMeta> matched_slot_meta;
    if (l1_matched > 0 && l1_match.state_slot != kInvalidStateSlot) {
        auto dit = dflash_slot_kv_meta_.find(l1_match.state_slot);
        if (dit != dflash_slot_kv_meta_.end()) {
            matched_slot_meta = dit->second;
        }
    }

    engine_->execute_write_plan(*write_plan);
    worker_propagate_write_plan_dflash_meta(*write_plan);

    rs->state_slot = write_plan->target_state_slot;
    rs->pages = std::move(write_plan->target_pages);
    if (rs->state_slot == kInvalidStateSlot) {
        throw std::runtime_error("Q4EngineBackend: invalid target state slot");
    }

    rs->wt_full_pages_exported = 0;
    const size_t page_tokens = pool.config().page_tokens;
    if (l1_matched > 0 && page_tokens > 0 && l1_match.source_session != kInvalidSession) {
        if (const auto wtit = kv_tier_exported_full_pages_.find(l1_match.source_session);
            wtit != kv_tier_exported_full_pages_.end()) {
            rs->wt_full_pages_exported = std::min(l1_matched / page_tokens, wtit->second);
        }
    }

    // 将命中的 L2/L4 KV 页与尾状态从内存或远端缓存读回 L1 显存。
    // 若出现任何校验和、读写或提交错误，会干净地回退到 L1 而不会破坏状态。
    bool promoted_from_tier = false;
    if (tier_probe.hit &&
        tier_probe.total_matched_tokens > l1_matched &&
        tier_probe.total_matched_tokens <= tier_probe_tokens.size() &&
        kv_tier_ != nullptr) {
        const auto prom = kv_tier_->promote_prefix(
            tier_probe,
            tier_probe_tokens,
            std::span<const int32_t>(rs->pages.data(), rs->pages.size()),
            static_cast<int32_t>(rs->state_slot));
        bool committed_in_pool = false;
        bool commit_ok = false;
        if (prom.ok &&
            prom.new_committed_tokens > l1_matched &&
            prom.new_committed_tokens <= tier_probe_tokens.size()) {
            const std::span<const int32_t> delta_tokens(
                rs->req.prompt_ids.data() + l1_matched,
                prom.new_committed_tokens - l1_matched);
            std::string commit_err;
            committed_in_pool =
                pool.commit_tokens(sid, delta_tokens, std::nullopt, &commit_err);
            commit_ok = committed_in_pool;
            if (commit_ok && pool.state_refcount(rs->state_slot) > 1) {
                auto wp2 = pool.prepare_write(sid, target_end_pos, &commit_err);
                if (wp2.has_value()) {
                    engine_->execute_write_plan(*wp2);
                    worker_propagate_write_plan_dflash_meta(*wp2);
                    rs->state_slot = wp2->target_state_slot;
                    rs->pages = std::move(wp2->target_pages);
                } else {
                    commit_ok = false;
                }
            }
        }
        if (commit_ok) {
            promoted_from_tier = true;
            const size_t new_committed = prom.new_committed_tokens;
            effective_match.kind = PrefixMatchKind::ExactResidentTail;
            effective_match.source_session = kInvalidSession;
            effective_match.matched_tokens = new_committed;
            effective_match.matched_full_pages =
                page_tokens > 0 ? (new_committed / page_tokens) : 0u;
            effective_match.recompute_tokens = rs->req.prompt_ids.size() - new_committed;
            const size_t vllm_aligned =
                (new_committed / SessionGeometry::kVllmAlignTokens) *
                SessionGeometry::kVllmAlignTokens;
            effective_match.aligned_vllm_recompute_tokens =
                rs->req.prompt_ids.size() - vllm_aligned;
            effective_match.resident_tail_saved_tokens =
                effective_match.aligned_vllm_recompute_tokens > effective_match.recompute_tokens
                    ? (effective_match.aligned_vllm_recompute_tokens -
                       effective_match.recompute_tokens)
                    : 0u;
            effective_match.state_slot = rs->state_slot;
            ple_prior = detail::ple_history_before(rs->req.prompt_ids, new_committed);
            matched_slot_meta.reset();
            rs->parent_sid = kInvalidSession;
            rs->parent_committed_pos = 0;
            session_parent_sid_.erase(sid);
            if (page_tokens > 0) {
                rs->wt_full_pages_exported = new_committed / page_tokens;
                kv_tier_exported_full_pages_[sid] = rs->wt_full_pages_exported;
            }
        } else if (l1_matched > 0 || committed_in_pool) {
            session_parent_sid_.erase(sid);
            kv_tier_exported_full_pages_.erase(sid);
            pool.destroy_session(sid);
            sid = pool.create_session(rs->cfg_hash);
            if (sid == kInvalidSession) {
                throw std::runtime_error(
                    "Q4EngineBackend: failed to recreate session after tier fallback");
            }
            pool.set_active(sid, true);
            rs->sid = sid;
            rs->summary.session_id = sid;
            std::string fb_err;
            bool reattached = false;
            if (l1_matched > 0) {
                reattached = pool.attach_prefix(sid, l1_match, rs->req.prompt_ids, &fb_err);
            }
            if (!reattached) {
                effective_match = miss;
                ple_prior = q4::PleTable::initial;
                matched_slot_meta.reset();
                rs->parent_sid = kInvalidSession;
                rs->parent_committed_pos = 0;
                rs->wt_full_pages_exported = 0;
            } else if (rs->parent_sid != kInvalidSession) {
                session_parent_sid_[sid] = rs->parent_sid;
            }
            auto fb_plan = pool.prepare_write(sid, target_end_pos, &fb_err);
            if (!fb_plan.has_value()) {
                throw std::runtime_error(
                    "Q4EngineBackend: prepare_write fallback failed: " + fb_err);
            }
            engine_->execute_write_plan(*fb_plan);
            worker_propagate_write_plan_dflash_meta(*fb_plan);
            rs->state_slot = fb_plan->target_state_slot;
            rs->pages = std::move(fb_plan->target_pages);
            if (rs->state_slot == kInvalidStateSlot) {
                throw std::runtime_error(
                    "Q4EngineBackend: invalid fallback target state slot");
            }
        }
    }

    const PrefixMatch& match = effective_match;
    rs->summary.request_id = rs->request_id;
    rs->summary.prompt_tokens = rs->req.prompt_ids.size();
    rs->summary.prefix_match_kind = match.kind;
    rs->summary.prefix_matched_tokens = match.matched_tokens;
    rs->summary.prefill_recompute_tokens = match.recompute_tokens;
    rs->summary.aligned_vllm_recompute_tokens = match.aligned_vllm_recompute_tokens;
    rs->summary.resident_tail_saved_tokens = match.resident_tail_saved_tokens;
    trace_admission(rs->req, rs->summary);

    {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.prompt_tokens_total += rs->summary.prompt_tokens;
        metrics_.prefix_hit_tokens_total += match.matched_tokens;
        metrics_.total_tokens_saved_by_tail += match.resident_tail_saved_tokens;
        switch (match.kind) {
            case PrefixMatchKind::ExactResidentTail:
                ++metrics_.resident_tail_hits_total;
                break;
            case PrefixMatchKind::AlignedPrefixHit:
            case PrefixMatchKind::CheckpointStateHit:
                ++metrics_.aligned_prefix_hits_total;
                break;
            case PrefixMatchKind::Miss:
                ++metrics_.prefix_misses_total;
                break;
        }
    }

    rs->ple_prior = ple_prior;
    ple_histories_[sid] = ple_prior;
    const DFlashKvMeta resolved_kv = resolve_dflash_prefix_kv_meta(
        match.kind, match.matched_tokens, matched_slot_meta, kBackendDFlash2SlidingWindow);
    rs->dflash_kv_len = resolved_kv.kv_len;
    rs->dflash_kv_valid_start = resolved_kv.valid_start;
    dflash_slot_kv_meta_[rs->state_slot] = resolved_kv;
    if (engine_->dflash_enabled()) {
        rs->dflash_adaptive.reset(static_cast<int>(engine_->dflash_block_size()),
                                  ctx.df_adaptive_cfg);
    } else {
        rs->dflash_adaptive.reset(0, ctx.df_adaptive_cfg);
    }
    rs->dflash_last_expected_accept = -1.0f;

    const size_t precomputed = match.matched_tokens;
    rs->has_valid_state = (precomputed > 0 && match.state_slot != kInvalidStateSlot);
    rs->prefill_done = (precomputed >= rs->req.prompt_ids.size());
    rs->pending_tok =
        (!promoted_from_tier && match.matched_tokens == rs->req.prompt_ids.size())
            ? selected.pending
            : std::nullopt;
    if (step_buf_.prompt_hidden.get()) {
        prompt_hidden_tags_[rs->state_slot] = {};
        if (rs->prefill_done && selected.capture != PromptCapture::None &&
            !rs->pending_tok && rs->req.max_tokens > 0) {
            EngineForwardInputs sample{};
            sample.sampling = rs->base_sampling;
            if (sample.sampling.temperature > 0.0f) {
                sample.sampling.uniform_u = rs->rng.next_uniform();
            }
            worker_stage_penalties(*rs, sample, false);
            engine_->sample_prompt_hidden(step_buf_.prompt_hidden.get() + match.state_slot * kHidden,
                                          sample, step_buf_.out_token_ids.get());
            rs->pending_tok = read_first_output_token(false);
        }
    }
    rs->next_decode_pos = rs->req.prompt_ids.size();
    rs->has_mtp_drafts = false;
    rs->num_drafts = 0;
    rs->has_dflash_drafts = false;
    rs->dflash_num_drafts = 0;

    auto enqueue_and_track = [&](size_t rem_new) {
        if (ctx.sched.enqueue(rs->request_id, sid, rs->req.prompt_ids, rem_new,
                              precomputed, 0, RequestPriority::Normal, 0,
                              rs->req.progress) != ScheduleStatus::Ok) {
            throw std::runtime_error("Q4EngineBackend: scheduler enqueue failed");
        }
        try {
            ctx.active_map.emplace(rs->request_id, rs);
        } catch (...) {
            ctx.sched.cancel(rs->request_id);
            throw;
        }
    };

    // A zero- or one-token hit can become the next preferred session
    // without changing the prompt. Preserve its resampling capability.
    if (rs->prefill_done && (rs->pending_tok || rs->req.max_tokens == 0)) {
        auto preserve_prompt_hidden = [&] {
            if (selected.capture == PromptCapture::None || !rs->req.commit_to_cache) return;
            if (rs->state_slot != match.state_slot) {
                Q4_CHECK(cudaMemcpyAsync(step_buf_.prompt_hidden.get() + rs->state_slot * kHidden,
                                         step_buf_.prompt_hidden.get() + match.state_slot * kHidden,
                                         kHidden * sizeof(q4::BF16), cudaMemcpyDeviceToDevice,
                                         engine_->primary_stream()));
            }
            prompt_hidden_tags_[rs->state_slot] = {sid, rs->req.prompt_ids.size(), selected.capture};
        };
        pool.set_pending_token(sid, rs->pending_tok);
        if (rs->req.max_tokens == 0) {
            preserve_prompt_hidden();
            rs->summary.finish_reason = "length";
            worker_finalize_request(ctx, rs, false);
            return;
        }
        const int32_t tok_id = *rs->pending_tok;
        const bool alive = worker_push_token(rs, tok_id, rs->next_decode_pos, false);
        const bool is_eos = worker_is_stop_token(rs, tok_id);
        if (is_eos && alive) {
            rs->summary.finish_reason = "stop";
        }
        if (!alive || is_eos || rs->emitted >= rs->req.max_tokens) {
            if (alive) preserve_prompt_hidden();
            worker_finalize_request(ctx, rs, !alive);
            return;
        }
        // 混合预填充只预热了解码通道；让普通逐词生成先填充尚未预热的草稿槽，
        // 随后再在 prepare_dflash_group 中尝试重新启用草稿。
        const bool cold_hidden = selected.capture == PromptCapture::PackedTopK &&
            rs->dflash_kv_len <= rs->dflash_kv_valid_start;
        if (!defer_initial_draft && !cold_hidden && engine_->dflash_runtime_ready() &&
            is_dflash_sampling_eligible(rs->use_greedy, rs->base_sampling.temperature,
                                        rs->base_sampling.top_k, rs->penalties_active) &&
            (rs->req.max_tokens - rs->emitted) >= 2u &&
            (ctx.active_map.size() + 1u) <= engine_->dflash_max_batch_size()) {
            if (ctx.df_hybrid_spec_active) {
                worker_ensure_spec_drafter(ctx, rs, rs->req.prompt_ids, tok_id);
            }
            const int cfg_blk = static_cast<int>(engine_->dflash_block_size());
            const size_t init_active_b = ctx.active_map.size() + 1u;
            const bool init_ragged_ok =
                ctx.dflash_ragged_kb_env && init_active_b <= 4u && cfg_blk >= 2 &&
                (rs->use_greedy ||
                 static_cast<int>(init_active_b) * cfg_blk <= kLmHeadMaxBatchM);
            const int blk = init_ragged_ok
                                ? cfg_blk
                                : select_dflash_initial_block_size(
                                      cfg_blk, init_active_b, ctx.dflash_b2_blk8_env);
            const int K = blk - 1;
            int spec_blk = 0;
            if (worker_try_hybrid_spec_dflash_draft(ctx,
                    rs, blk, /*allow_downsize_to_4=*/(ctx.active_map.size() == 0u), spec_blk)) {
                // An exact suffix or tool match skips the initial neural draft.
            } else {
                std::array<double, kEngineDFlash2MaxDraftLen> sel_u{};
                if (!rs->use_greedy) {
                    for (int d = 0; d < K; ++d) {
                        sel_u[static_cast<size_t>(d)] = rs->rng.next_uniform();
                    }
                }
                float exp_acc = -1.0f;
                worker_flush_pending_dflash_draft(ctx);
                engine_->dflash_draft_initial(
                    static_cast<int>(rs->state_slot),
                    static_cast<int>(rs->dflash_kv_len),
                    static_cast<int>(rs->dflash_kv_valid_start),
                    tok_id, blk, rs->use_greedy,
                    rs->use_greedy ? 0.0f : rs->base_sampling.temperature,
                    rs->use_greedy ? nullptr : sel_u.data(),
                    rs->dflash_drafts.data(),
                    rs->use_greedy ? 1.0f : rs->base_sampling.top_p,
                    &exp_acc);
                rs->dflash_last_expected_accept = exp_acc;
                rs->has_dflash_drafts = true;
                rs->dflash_num_drafts = K;
                rs->draft_from_ngram = false;
                rs->draft_source = DraftSource::None;
            }
        }
        // Enqueue remaining decode tokens (starting from pending_tok at next_decode_pos).
        enqueue_and_track(rs->req.max_tokens - rs->emitted);
        return;
    }

    // Prefill-only requests can occupy the entire context window.
    enqueue_and_track(rs->req.max_tokens);
}

bool Q4EngineBackend::worker_admit_pending_requests(WorkerContext& ctx) {
    ctx.adm_cfg.kv_admission_watermark = cfg_.admission_watermark();
auto compute_rs_prefix_fp = [&](const std::shared_ptr<RequestState>& rs) {
    if (rs->has_prefix_fingerprint) return;
    rs->has_prefix_fingerprint = true;
    if (ctx.adm_cfg.prefix_coalesce_min_tokens > 0 &&
        rs->req.prompt_ids.size() >= ctx.adm_cfg.prefix_coalesce_min_tokens) {
        const size_t fp_len = std::min(rs->req.prompt_ids.size(),
                                       ctx.adm_cfg.prefix_coalesce_min_tokens);
        rs->prefix_fingerprint = SessionPool::hash_block(
            0xC0A1E5CEULL,
            rs->cfg_hash,
            std::span<const int32_t>(rs->req.prompt_ids).first(fp_len));
    }
};

    // Prune cancelled entries before planning.
    for (size_t i = 0; i < ctx.pending_admissions.size();) {
        if (worker_is_cancelled(ctx.pending_admissions[i])) {
            worker_finalize_request(ctx, ctx.pending_admissions[i], true);
            ctx.pending_admissions.erase(ctx.pending_admissions.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
    if (ctx.pending_admissions.empty() || ctx.active_map.size() >= ctx.max_batch) {
        return false;
    }

    SessionPool& pool = engine_->sessions();
    const size_t avail_slots = ctx.max_batch - ctx.active_map.size();
    const bool need_planner =
        ctx.adm_cfg.enable_lpm || ctx.adm_cfg.prefix_coalesce_min_tokens > 0 ||
        ctx.adm_cfg.kv_admission_watermark > 0.0 || ctx.adm_cfg.short_prefill_first;

    struct PlannedPrefixLookup {
        PrefixMatch match{};
        uint64_t epoch = 0;
        SessionId preferred = kInvalidSession;
        bool valid = false;
    };
    std::vector<PlannedPrefixLookup> adm_matches;
    std::vector<PlannedPrefixLookup> to_admit_matches;

    if (!need_planner) {
        const size_t take = std::min(avail_slots, ctx.pending_admissions.size());
        ctx.to_admit.clear();
        for (size_t i = 0; i < take; ++i) {
            ctx.to_admit.push_back(std::move(ctx.pending_admissions[i]));
        }
        ctx.pending_admissions.erase(ctx.pending_admissions.begin(),
                                 ctx.pending_admissions.begin() + static_cast<std::ptrdiff_t>(take));
    } else {
        SessionId preferred = kInvalidSession;
        {
            std::lock_guard<std::mutex> lock(mu_);
            preferred = last_session_id_;
        }
        ctx.adm_candidates.clear();
        ctx.adm_candidates.reserve(ctx.pending_admissions.size());
        adm_matches.clear();
        adm_matches.reserve(ctx.pending_admissions.size());
        for (size_t i = 0; i < ctx.pending_admissions.size(); ++i) {
            const auto& rs = ctx.pending_admissions[i];
            compute_rs_prefix_fp(rs);
            const SessionId pref =
                rs->req.session_id != kInvalidSession ? rs->req.session_id : preferred;
            const uint64_t epoch_before = pool.mutation_epoch();
            PrefixMatch pm = pool.lookup_prefix(rs->req.prompt_ids, rs->cfg_hash, pref,
                                                /*record_stats=*/false,
                                                /*require_idle_full_tail=*/true);
            const auto candidate = worker_reusable_prefix(rs, pm);
            const size_t matched = candidate.usable ? pm.matched_tokens : 0u;
            const size_t recompute = rs->req.prompt_ids.size() - matched;
            AdmissionCandidate c{};
            c.index = i;
            c.prompt_len = rs->req.prompt_ids.size();
            c.matched_tokens = matched;
            c.recompute_tokens = recompute;
            c.prefix_fingerprint = rs->prefix_fingerprint;
            c.needed_pages = candidate.reservation.pages;
            c.needed_states = candidate.reservation.state_slots;
            c.wait_ticks = rs->pending_wait_ticks;
            c.has_large_prefix =
                ctx.adm_cfg.prefix_coalesce_min_tokens > 0 &&
                rs->req.prompt_ids.size() >= ctx.adm_cfg.prefix_coalesce_min_tokens;
            ctx.adm_candidates.push_back(c);
            PlannedPrefixLookup ppl{};
            ppl.match = std::move(pm);
            ppl.epoch = epoch_before;
            ppl.preferred = pref;
            ppl.valid = (pool.mutation_epoch() == epoch_before);
            adm_matches.push_back(std::move(ppl));
        }

        ctx.active_prefill_fps.clear();
        for (const auto& [rid, ars] : ctx.active_map) {
            (void)rid;
            if (!ars->prefill_done && ars->has_prefix_fingerprint &&
                ars->req.prompt_ids.size() >= ctx.adm_cfg.prefix_coalesce_min_tokens) {
                ctx.active_prefill_fps.push_back(ars->prefix_fingerprint);
            }
        }

        const SessionCapacitySnapshot cap = pool.capacity_snapshot();
        const AdmissionPlanResult plan = plan_pending_admissions(
            ctx.adm_candidates, ctx.active_prefill_fps, avail_slots, ctx.active_map.size(), cap, ctx.adm_cfg);

        if (plan.deferred_prefix_coalesce > 0 || plan.deferred_kv_watermark > 0) {
            std::lock_guard<std::mutex> lock(mu_);
            metrics_.prefix_coalesce_deferrals += plan.deferred_prefix_coalesce;
            metrics_.kv_watermark_deferrals += plan.deferred_kv_watermark;
        }

        ctx.admitted_flags.assign(ctx.pending_admissions.size(), 0);
        ctx.to_admit.clear();
        ctx.to_admit.reserve(plan.admit_indices.size());
        to_admit_matches.clear();
        to_admit_matches.reserve(plan.admit_indices.size());
        for (size_t idx : plan.admit_indices) {
            if (idx < ctx.pending_admissions.size() && !ctx.admitted_flags[idx]) {
                ctx.admitted_flags[idx] = 1;
                ctx.to_admit.push_back(std::move(ctx.pending_admissions[idx]));
                to_admit_matches.push_back(std::move(adm_matches[idx]));
            }
        }
        size_t write_pos = 0;
        for (size_t i = 0; i < ctx.pending_admissions.size(); ++i) {
            if (!ctx.admitted_flags[i]) {
                ++ctx.pending_admissions[i]->pending_wait_ticks;
                ctx.pending_admissions[write_pos++] = std::move(ctx.pending_admissions[i]);
            }
        }
        ctx.pending_admissions.resize(write_pos);
    }

    if (ctx.to_admit.empty()) {
        return false;
    }
    worker_flush_all_pending_mtp_drafts(ctx);
    // Let prepare_dflash_group batch warm slots once the decode group is known.
    // 混合普通逐词生成并发批因此不会消耗任何草稿核函数启动或草稿随机数。
    const bool defer_initial_draft = ctx.cache_packed_hidden && !ctx.df_hybrid_spec_active &&
        (ctx.to_admit.size() > 1u || !ctx.active_map.empty()) &&
        std::any_of(ctx.to_admit.begin(), ctx.to_admit.end(), [](const auto& rs) {
            return packed_prompt_topk_eligible(rs->base_sampling);
        });
    for (size_t i = 0; i < ctx.to_admit.size(); ++i) {
        const auto& rs = ctx.to_admit[i];
        if (worker_is_cancelled(rs)) {
            worker_finalize_request(ctx, rs, true);
            continue;
        }
        try {
            if (i < to_admit_matches.size() && to_admit_matches[i].valid) {
                worker_admit_request(ctx, rs, defer_initial_draft, &to_admit_matches[i].match,
                              to_admit_matches[i].epoch,
                              to_admit_matches[i].preferred);
            } else {
                worker_admit_request(ctx, rs, defer_initial_draft);
            }
        } catch (...) {
            auto it = ctx.active_map.find(rs->request_id);
            if (it != ctx.active_map.end() && it->second == rs) {
                ctx.active_map.erase(it);
                ctx.sched.cancel(rs->request_id);
            }
            worker_finalize_request(ctx, rs, false, std::current_exception());
        }
    }
    ctx.to_admit.clear();
    return true;
}

void Q4EngineBackend::worker_sync_scheduler_stats(WorkerContext& ctx) {
    std::lock_guard<std::mutex> lock(mu_);
    metrics_.scheduler_stats = ctx.sched.stats();
}

bool Q4EngineBackend::worker_run_mixed_batch_step(WorkerContext& ctx) {
    SessionPool& pool = engine_->sessions();
bool any_decode_has_dflash_drafts = false;
if (engine_->dflash_enabled()) {
    for (const auto& item : ctx.decode_items) {
        auto it = ctx.active_map.find(item.request_id);
        if (it != ctx.active_map.end() && it->second->has_dflash_drafts) {
            any_decode_has_dflash_drafts = true;
            break;
        }
    }
}
const bool dflash_allows_mixed = allow_mixed_batch_with_dflash(
    engine_->dflash_enabled(),
    ctx.active_map.size(),
    engine_->dflash_enabled() ? engine_->dflash_max_batch_size() : 0u,
    any_decode_has_dflash_drafts);
if (!ctx.prefill_items.empty() && !ctx.decode_items.empty() && cfg_.enable_mixed_batch &&
    dflash_allows_mixed) {
    bool mtp_hw_enabled_mix = false;
    mtp_hw_enabled_mix = (cfg_.mtp_depth > 0 && engine_->mtp_enabled());
    ctx.mix_dec_items.clear();
    ctx.mix_dec_reqs.clear();
    ctx.rem_dec_items.clear();
    bool any_dec_ready_drafts = false;
    bool all_dec_ready_drafts = true;
    size_t min_ready_k = std::min<size_t>(cfg_.mtp_depth, kMaxMtpDepth);
    float max_dec_ewma = 0.0f;
    const size_t max_dec_for_mixed =
        step_buf_.max_batch > 1u ? (step_buf_.max_batch - 1u) : 0u;
    for (const auto& item : ctx.decode_items) {
        auto it = ctx.active_map.find(item.request_id);
        if (it == ctx.active_map.end()) continue;
        const auto& rs = it->second;
        if (worker_is_cancelled(rs)) {
            worker_flush_all_pending_mtp_drafts(ctx);
            worker_reap_cancelled_request(ctx, it);
            continue;
        }
        const bool eligible_dec =
            !rs->penalties_active &&
            rs->pending_tok.has_value() &&
            rs->state_slot != kInvalidStateSlot &&
            ctx.mix_dec_reqs.size() < max_dec_for_mixed &&
            (ctx.mix_dec_reqs.size() + 1u) < step_buf_.max_tokens;
        if (eligible_dec) {
            const int32_t pb_lane = worker_find_pending_batch_lane(ctx, rs->request_id);
            const int ready_k =
                (ctx.pending_b1_draft_rs.get() == rs.get() && ctx.pending_b1_draft_k > 0)
                    ? ctx.pending_b1_draft_k
                    : ((pb_lane >= 0 &&
                        ctx.pending_batch_draft.lane_next_k[static_cast<size_t>(pb_lane)] > 0)
                           ? ctx.pending_batch_draft.lane_next_k[static_cast<size_t>(pb_lane)]
                           : (rs->has_mtp_drafts ? rs->num_drafts : 0));
            const size_t rem =
                rs->emitted < rs->req.max_tokens ? (rs->req.max_tokens - rs->emitted) : 0u;
            const bool has_ready = (ready_k > 0 && rem > 1u);
            if (has_ready) {
                any_dec_ready_drafts = true;
                const float lane_ewma = rs->spec_drafter
                                            ? rs->spec_drafter->depth().ewma()
                                            : rs->adaptive_depth.ewma_accept();
                max_dec_ewma = std::max(max_dec_ewma, lane_ewma);
                const size_t lane_cap_k = std::min<size_t>({
                    static_cast<size_t>(ready_k),
                    rem - 1u,
                    std::min<size_t>(cfg_.mtp_depth, kMaxMtpDepth)});
                min_ready_k = std::min(min_ready_k, lane_cap_k);
            } else {
                all_dec_ready_drafts = false;
                min_ready_k = 0u;
            }
            ctx.mix_dec_items.push_back(item);
            ctx.mix_dec_reqs.push_back(rs);
        } else {
            ctx.rem_dec_items.push_back(item);
        }
    }
    if (ctx.mix_dec_reqs.empty()) {
        all_dec_ready_drafts = false;
        min_ready_k = 0u;
    }

    ctx.mix_pf_items.clear();
    ctx.mix_pf_reqs.clear();
    ctx.rem_pf_items.clear();
    size_t mix_pf_tokens = 0;
    for (const auto& item : ctx.prefill_items) {
        auto it = ctx.active_map.find(item.request_id);
        if (it == ctx.active_map.end()) continue;
        const auto& rs = it->second;
        if (worker_is_cancelled(rs)) {
            worker_flush_all_pending_mtp_drafts(ctx);
            worker_reap_cancelled_request(ctx, it);
            continue;
        }
        const size_t n = item.num_tokens;
        const bool eligible_pf =
            !rs->penalties_active &&
            rs->state_slot != kInvalidStateSlot &&
            n > 0 &&
            (ctx.mix_dec_reqs.size() + ctx.mix_pf_reqs.size() < step_buf_.max_batch) &&
            (ctx.mix_dec_reqs.size() + mix_pf_tokens + n <= step_buf_.max_tokens);
        if (eligible_pf) {
            ctx.mix_pf_items.push_back(item);
            ctx.mix_pf_reqs.push_back(rs);
            mix_pf_tokens += n;
        } else {
            ctx.rem_pf_items.push_back(item);
        }
    }

    // 贪心校验要求使用普通逐词生成的投影顺序；混合预填充 + 多步校验的行排布不同。
    const bool greedy_mixed = mtp_hw_enabled_mix &&
        std::any_of(ctx.mix_dec_reqs.begin(), ctx.mix_dec_reqs.end(),
                    [](const auto& rs) { return rs->use_greedy; });
    bool ran_mixed_mtp = false;
    MixedMtpPolicyInput mix_mtp_policy{};
    mix_mtp_policy.enable_mixed_batch = cfg_.enable_mixed_batch;
    mix_mtp_policy.enable_mixed_mtp = cfg_.enable_mixed_mtp && !greedy_mixed;
    mix_mtp_policy.mtp_depth = mtp_hw_enabled_mix ? cfg_.mtp_depth : 0u;
    mix_mtp_policy.num_decode_seqs = ctx.mix_dec_reqs.size();
    mix_mtp_policy.num_prefill_seqs = ctx.mix_pf_reqs.size();
    mix_mtp_policy.prefill_tokens = mix_pf_tokens;
    mix_mtp_policy.draft_len = min_ready_k;
    mix_mtp_policy.all_decode_have_ready_drafts = all_dec_ready_drafts;
    mix_mtp_policy.any_penalties_active = false;
    mix_mtp_policy.max_batch_size = step_buf_.max_batch;
    mix_mtp_policy.max_batched_tokens = step_buf_.max_tokens;
    mix_mtp_policy.max_mtp_batch = engine_->mtp_max_batch_size();

        if (worker_run_mixed_mtp_step(ctx, mix_mtp_policy, min_ready_k)) {
            ran_mixed_mtp = true;
            if (ctx.prefill_items.empty() && ctx.decode_items.empty()) {
                return true;
            }
        }
    MixedBatchPolicyInput mix_policy{};
    mix_policy.enable_mixed_batch = cfg_.enable_mixed_batch;
    mix_policy.num_decode_seqs = ctx.mix_dec_reqs.size();
    mix_policy.num_prefill_seqs = ctx.mix_pf_reqs.size();
    mix_policy.prefill_tokens = mix_pf_tokens;
    mix_policy.max_batch_size = step_buf_.max_batch;
    mix_policy.max_batched_tokens = step_buf_.max_tokens;
    mix_policy.mtp_depth = mtp_hw_enabled_mix && !greedy_mixed ? cfg_.mtp_depth : 0u;
    mix_policy.decode_steps_per_prefill_chunk = cfg_.decode_steps_per_prefill_chunk;
    mix_policy.decode_has_ready_drafts = any_dec_ready_drafts;
    mix_policy.max_decode_mtp_ewma = max_dec_ewma;

    if (!ran_mixed_mtp && should_use_mixed_batch(mix_policy)) {
        const size_t B_d = ctx.mix_dec_reqs.size();
        const size_t B_p = ctx.mix_pf_reqs.size();
        const size_t B_all = B_d + B_p;

        // Fast path: when every prefill lane is a 1-token warm prefix-hit tail
        // recompute (num_tokens == 1 && has_valid_state), fold all B_d + B_p
        // lanes into one batched autoregressive decode CUDA Graph replay.
        bool ran_mixed_fold_n1 = false;
        {
            bool all_pf_warm_n1 = (B_p > 0u);
            bool any_greedy = false;
            bool any_stochastic = false;
            bool any_pf_packed_hidden_needed = false;
            size_t fold_max_vis_blocks = 0u;
            for (size_t d = 0; d < B_d; ++d) {
                const auto& rs = ctx.mix_dec_reqs[d];
                if (rs->use_greedy || rs->base_sampling.temperature <= 0.0f) {
                    any_greedy = true;
                } else {
                    any_stochastic = true;
                }
                fold_max_vis_blocks =
                    std::max(fold_max_vis_blocks, (rs->next_decode_pos + 1u) / 4u);
            }
            for (size_t p = 0; p < B_p; ++p) {
                const auto& item = ctx.mix_pf_items[p];
                const auto& rs = ctx.mix_pf_reqs[p];
                if (item.num_tokens != 1u || !rs->has_valid_state ||
                    item.start_pos >= rs->req.prompt_ids.size()) {
                    all_pf_warm_n1 = false;
                }
                if (item.is_last_prefill_chunk) {
                    if (rs->use_greedy || rs->base_sampling.temperature <= 0.0f) {
                        any_greedy = true;
                    } else {
                        any_stochastic = true;
                        if (ctx.cache_packed_hidden && rs->req.commit_to_cache &&
                            packed_prompt_topk_eligible(rs->base_sampling)) {
                            any_pf_packed_hidden_needed = true;
                        }
                    }
                }
                fold_max_vis_blocks =
                    std::max(fold_max_vis_blocks, (item.start_pos + 1u) / 4u);
            }

            size_t B_pad_fold =
                select_decode_graph_bucket(B_all, engine_cfg_.cuda_graph_buckets);
            MixedFoldN1PolicyInput fold_policy{};
            fold_policy.enabled = ctx.mixed_fold_n1_env;
            fold_policy.enable_cuda_graphs = cfg_.enable_cuda_graphs;
            fold_policy.mtp_enabled = mtp_hw_enabled_mix;
            fold_policy.cache_packed_hidden_needed = any_pf_packed_hidden_needed;
            fold_policy.unify_mixed_temp = ctx.unify_mixed_temp_env;
            fold_policy.any_greedy = any_greedy;
            fold_policy.any_stochastic = any_stochastic;
            fold_policy.num_decode_seqs = B_d;
            fold_policy.num_prefill_seqs = B_p;
            fold_policy.all_prefill_are_warm_n1 = all_pf_warm_n1;
            fold_policy.graph_bucket = B_pad_fold;

            if (can_fold_mixed_n1_to_decode_graph(fold_policy)) {
                const auto visibility = ar_vis_tier_enabled()
                    ? DecodeVisibility::select(fold_max_vis_blocks,
                                               engine_cfg_.intermediate_decode_graphs)
                    : DecodeVisibility{};
                auto prepare_fold_graph = [&](size_t active, size_t& padded, auto ensure) {
                    if (compact_ar_bucket(engine_cfg_, active) &&
                        !engine_->stage_profile_enabled() &&
                        ensure(active)) {
                        padded = active;
                        return true;
                    }
                    return padded > 0 && ensure(padded);
                };

                bool fold_use_topk = false;
                bool fold_graph_ready = false;
                if (!any_stochastic) {
                    fold_graph_ready = prepare_fold_graph(
                        B_all, B_pad_fold, [&](size_t rows) {
                            return ensure_decode_graph_bucket_locked(rows, visibility);
                        });
                } else {
                    bool all_fast_topk = (B_pad_fold > 0 && B_pad_fold <= 32u);
                    int max_active_topk = 1;
                    auto check_topk_lane = [&](const RequestState& rs) {
                        if (!rs.use_greedy && rs.base_sampling.temperature > 0.0f) {
                            if (rs.base_sampling.top_k <= 0 || rs.base_sampling.top_k > 64) {
                                all_fast_topk = false;
                            } else if (rs.base_sampling.top_k > max_active_topk) {
                                max_active_topk = rs.base_sampling.top_k;
                            }
                        }
                    };
                    for (size_t d = 0; all_fast_topk && d < B_d; ++d) {
                        check_topk_lane(*ctx.mix_dec_reqs[d]);
                    }
                    for (size_t p = 0; all_fast_topk && p < B_p; ++p) {
                        if (ctx.mix_pf_items[p].is_last_prefill_chunk) {
                            check_topk_lane(*ctx.mix_pf_reqs[p]);
                        }
                    }
                    fold_use_topk = all_fast_topk && prepare_fold_graph(
                        B_all, B_pad_fold, [&](size_t rows) {
                            return ensure_decode_topk_graph_bucket_locked(
                                rows, max_active_topk, visibility);
                        });
                    fold_graph_ready = fold_use_topk ||
                        (B_pad_fold > 0 &&
                         ensure_decode_logits_graph_bucket_locked(B_pad_fold, visibility));
                }

                if (fold_graph_ready) {
                    ran_mixed_fold_n1 = true;
                    try {
                        worker_flush_all_pending_mtp_drafts(ctx);
                        const auto* gb = engine_->bucket_buffers(B_pad_fold);
                        if (gb == nullptr) {
                            throw std::runtime_error(
                                "Q4EngineBackend: missing CUDA Graph bucket buffers");
                        }
                        cudaStream_t s = engine_->primary_stream();
                        const bool df_warm_fold =
                            engine_->dflash_runtime_ready() && B_pad_fold <= 16u;
                        if (df_warm_fold) {
                            ctx.df_warm_slots.resize(B_all);
                            ctx.df_warm_pos.resize(B_all);
                            for (size_t d = 0; d < B_d; ++d) {
                                ctx.df_warm_slots[d] =
                                    static_cast<int32_t>(ctx.mix_dec_reqs[d]->state_slot);
                                ctx.df_warm_pos[d] =
                                    static_cast<int32_t>(ctx.mix_dec_reqs[d]->next_decode_pos);
                            }
                            for (size_t p = 0; p < B_p; ++p) {
                                ctx.df_warm_slots[B_d + p] =
                                    static_cast<int32_t>(ctx.mix_pf_reqs[p]->state_slot);
                                ctx.df_warm_pos[B_d + p] =
                                    static_cast<int32_t>(ctx.mix_pf_items[p].start_pos);
                            }
                        }

                        if (any_stochastic) {
                            ctx.stoch_temps.resize(B_all);
                            ctx.stoch_top_ks.resize(B_all);
                            ctx.stoch_top_ps.resize(B_all);
                            ctx.stoch_u_sample.resize(B_all);
                            for (size_t d = 0; d < B_d; ++d) {
                                const auto& rs = ctx.mix_dec_reqs[d];
                                if (rs->use_greedy || rs->base_sampling.temperature <= 0.0f) {
                                    ctx.stoch_temps[d] = 0.0f;
                                    ctx.stoch_top_ks[d] = 0;
                                    ctx.stoch_top_ps[d] = 1.0f;
                                    ctx.stoch_u_sample[d] = 0.0;
                                } else {
                                    ctx.stoch_temps[d] = rs->base_sampling.temperature;
                                    ctx.stoch_top_ks[d] = rs->base_sampling.top_k;
                                    ctx.stoch_top_ps[d] = rs->base_sampling.top_p;
                                    ctx.stoch_u_sample[d] = rs->rng.next_uniform();
                                }
                            }
                            for (size_t p = 0; p < B_p; ++p) {
                                const size_t lane = B_d + p;
                                const auto& rs = ctx.mix_pf_reqs[p];
                                if (!ctx.mix_pf_items[p].is_last_prefill_chunk ||
                                    rs->use_greedy || rs->base_sampling.temperature <= 0.0f) {
                                    ctx.stoch_temps[lane] = 0.0f;
                                    ctx.stoch_top_ks[lane] = 0;
                                    ctx.stoch_top_ps[lane] = 1.0f;
                                    ctx.stoch_u_sample[lane] = 0.0;
                                } else {
                                    ctx.stoch_temps[lane] = rs->base_sampling.temperature;
                                    ctx.stoch_top_ks[lane] = rs->base_sampling.top_k;
                                    ctx.stoch_top_ps[lane] = rs->base_sampling.top_p;
                                    ctx.stoch_u_sample[lane] = rs->rng.next_uniform();
                                }
                            }
                        }

                        auto& staged = bucket_staged_lanes_[B_pad_fold];
                        if (staged.size() != B_pad_fold) {
                            staged.assign(B_pad_fold, BlockTableLaneKey{});
                        }
                        ctx.ple_priors.assign(B_pad_fold, q4::PleTable::initial);
                        ctx.next_ple_priors.resize(B_pad_fold);

                        size_t dirty_run_start = B_pad_fold;
                        auto flush_dirty_bt = [&](size_t run_end) {
                            if (dirty_run_start < run_end) {
                                const size_t offset = dirty_run_start * ctx.max_pages_geom;
                                const size_t elems = (run_end - dirty_run_start) * ctx.max_pages_geom;
                                Q4_CHECK(cudaMemcpyAsync(gb->block_table + offset,
                                                         host_buf_.block_table.get() + offset,
                                                         elems * sizeof(int32_t),
                                                         cudaMemcpyHostToDevice, s));
                                dirty_run_start = B_pad_fold;
                            }
                        };

                        for (size_t lane = 0; lane < B_pad_fold; ++lane) {
                            host_buf_.seq_ids.get()[lane] = static_cast<int32_t>(lane);
                            host_buf_.cu_seqlens_q.get()[lane] = static_cast<int32_t>(lane);
                            if (lane < B_all) {
                                const bool is_pf_lane = (lane >= B_d);
                                const auto& rs = is_pf_lane
                                    ? ctx.mix_pf_reqs[lane - B_d]
                                    : ctx.mix_dec_reqs[lane];
                                const int32_t in_tok = is_pf_lane
                                    ? rs->req.prompt_ids[ctx.mix_pf_items[lane - B_d].start_pos]
                                    : *rs->pending_tok;
                                const size_t pos = is_pf_lane
                                    ? ctx.mix_pf_items[lane - B_d].start_pos
                                    : rs->next_decode_pos;
                                host_buf_.token_ids.get()[lane] = static_cast<int64_t>(in_tok);
                                host_buf_.positions.get()[lane] = static_cast<int64_t>(pos);
                                host_buf_.positions_i32.get()[lane] = static_cast<int32_t>(pos);
                                host_buf_.state_indices.get()[lane] =
                                    static_cast<int32_t>(rs->state_slot);
                                host_buf_.seq_lens.get()[lane] = static_cast<int32_t>(pos + 1u);
                                host_buf_.visible_blocks.get()[lane] =
                                    static_cast<int32_t>((pos + 1u) / 4u);
                                host_buf_.has_initial_states.get()[lane] = 1u;
                                ctx.ple_priors[lane] = rs->ple_prior;
                                const BlockTableLaneKey key{rs->sid, rs->pages.size()};
                                if (!(staged[lane] == key)) {
                                    int32_t* row =
                                        host_buf_.block_table.get() + lane * ctx.max_pages_geom;
                                    std::fill_n(row, ctx.max_pages_geom, 0);
                                    const size_t copy_pages =
                                        std::min(rs->pages.size(), ctx.max_pages_geom);
                                    if (copy_pages > 0) {
                                        std::copy_n(rs->pages.data(), copy_pages, row);
                                    }
                                    staged[lane] = key;
                                    if (dirty_run_start == B_pad_fold) dirty_run_start = lane;
                                } else {
                                    flush_dirty_bt(lane);
                                }
                            } else {
                                host_buf_.token_ids.get()[lane] = 0;
                                host_buf_.positions.get()[lane] = 0;
                                host_buf_.positions_i32.get()[lane] = 0;
                                host_buf_.state_indices.get()[lane] =
                                    static_cast<int32_t>(pad_state_slot_);
                                host_buf_.seq_lens.get()[lane] = 1;
                                host_buf_.visible_blocks.get()[lane] = 0;
                                host_buf_.has_initial_states.get()[lane] = 0u;
                                const BlockTableLaneKey key{pad_session_id_, size_t{1}};
                                if (!(staged[lane] == key)) {
                                    int32_t* row =
                                        host_buf_.block_table.get() + lane * ctx.max_pages_geom;
                                    std::fill_n(row, ctx.max_pages_geom, 0);
                                    row[0] = static_cast<int32_t>(pad_page_id_);
                                    staged[lane] = key;
                                    if (dirty_run_start == B_pad_fold) dirty_run_start = lane;
                                } else {
                                    flush_dirty_bt(lane);
                                }
                            }
                        }
                        flush_dirty_bt(B_pad_fold);
                        host_buf_.cu_seqlens_q.get()[B_pad_fold] =
                            static_cast<int32_t>(B_pad_fold);

                        if (engine_->can_stage_decode_graph_meta_fast(B_pad_fold)) {
                            std::array<Q4Engine::DecodeGraphLaneMeta,
                                       Q4Engine::kDecodeGraphMetaMaxBatch>
                                fast_lanes{};
                            for (size_t lane = 0; lane < B_pad_fold; ++lane) {
                                fast_lanes[lane].token_id = host_buf_.token_ids.get()[lane];
                                fast_lanes[lane].position = host_buf_.positions.get()[lane];
                                fast_lanes[lane].ple_prior_0 = ctx.ple_priors[lane][0];
                                fast_lanes[lane].ple_prior_1 = ctx.ple_priors[lane][1];
                                fast_lanes[lane].position_i32 = host_buf_.positions_i32.get()[lane];
                                fast_lanes[lane].state_index = host_buf_.state_indices.get()[lane];
                                fast_lanes[lane].seq_len = host_buf_.seq_lens.get()[lane];
                                fast_lanes[lane].visible_blocks =
                                    host_buf_.visible_blocks.get()[lane];
                                fast_lanes[lane].has_initial_state =
                                    host_buf_.has_initial_states.get()[lane];
                                ctx.next_ple_priors[lane] = {ctx.ple_priors[lane][1],
                                                             host_buf_.token_ids.get()[lane]};
                            }
                            engine_->stage_decode_graph_meta_and_ple_async(
                                B_pad_fold, std::span<const Q4Engine::DecodeGraphLaneMeta>(
                                                fast_lanes.data(), B_pad_fold));
                        } else {
                            Q4_CHECK(cudaMemcpyAsync(gb->token_ids, host_buf_.token_ids.get(),
                                                     B_pad_fold * sizeof(int64_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(gb->positions, host_buf_.positions.get(),
                                                     B_pad_fold * sizeof(int64_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(gb->positions_i32,
                                                     host_buf_.positions_i32.get(),
                                                     B_pad_fold * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(gb->state_indices,
                                                     host_buf_.state_indices.get(),
                                                     B_pad_fold * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(gb->seq_lens, host_buf_.seq_lens.get(),
                                                     B_pad_fold * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(gb->visible_blocks,
                                                     host_buf_.visible_blocks.get(),
                                                     B_pad_fold * sizeof(int32_t),
                                                     cudaMemcpyHostToDevice, s));
                            Q4_CHECK(cudaMemcpyAsync(gb->has_initial_states,
                                                     host_buf_.has_initial_states.get(),
                                                     B_pad_fold * sizeof(uint8_t),
                                                     cudaMemcpyHostToDevice, s));
                            engine_->stage_ple_async(
                                std::span<const int64_t>(host_buf_.token_ids.get(), B_pad_fold),
                                {}, ctx.ple_priors, ctx.next_ple_priors);
                        }

                        if (!any_stochastic) {
                            if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
                                engine_->run_decode_bucket_eager_profiled(
                                    B_pad_fold, /*greedy=*/true);
                            } else {
                                engine_->launch_decode_graph(B_pad_fold, visibility);
                            }
                        } else if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
                            engine_->run_decode_bucket_eager_profiled(
                                B_pad_fold, /*greedy=*/false, static_cast<int>(B_all),
                                ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                                ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data());
                        } else if (fold_use_topk) {
                            engine_->launch_decode_topk_graph_and_sample(
                                B_pad_fold, static_cast<int>(B_all),
                                ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                                ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(), visibility);
                        } else {
                            engine_->launch_decode_logits_graph_and_sample(
                                B_pad_fold, static_cast<int>(B_all),
                                ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                                ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(), visibility);
                        }

                        Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), gb->out_token_ids,
                                                 B_all * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, s));
                        if (df_warm_fold) {
                            engine_->dflash_commit_decode_fallback_kv(
                                ctx.df_warm_slots, ctx.df_warm_pos);
                        }
                        worker_sync_stream_profiled(s);

                        {
                            std::lock_guard<std::mutex> lock(mu_);
                            ++metrics_.mixed_batch_steps_total;
                            metrics_.mixed_batch_decode_tokens_total += B_d;
                            metrics_.mixed_batch_prefill_tokens_total += B_p;
                            metrics_.decode_tokens_total += B_d;
                            metrics_.prefill_tokens_total += B_p;
                            record_graph_bucket_locked(B_pad_fold);
                        }

                        std::string pool_err;
                        for (size_t d = 0; d < B_d; ++d) {
                            const auto& rs = ctx.mix_dec_reqs[d];
                            try {
                                const int32_t in_tok = *rs->pending_tok;
                                const int32_t next_tok = host_buf_.out_token_ids.get()[d];
                                const size_t step_pos = rs->next_decode_pos;
                                rs->ple_prior = ctx.next_ple_priors[d];
                                ple_histories_[rs->sid] = rs->ple_prior;
                                ++rs->next_decode_pos;
                                ++rs->summary.scheduler_steps;
                                rs->summary.last_cuda_graph_bucket = B_pad_fold;
                                if (engine_->dflash_enabled()) {
                                    rs->has_dflash_drafts = false;
                                    rs->dflash_num_drafts = 0;
                                    if (df_warm_fold) {
                                        if (rs->dflash_kv_len != step_pos) {
                                            rs->dflash_kv_valid_start = step_pos;
                                        }
                                        rs->dflash_kv_len = step_pos + 1u;
                                    } else {
                                        rs->dflash_kv_valid_start = step_pos + 1u;
                                        rs->dflash_kv_len = step_pos + 1u;
                                    }
                                    dflash_slot_kv_meta_[rs->state_slot] = {
                                        rs->dflash_kv_len, rs->dflash_kv_valid_start};
                                }

                                rs->pending_tok = next_tok;
                                const std::span<const int32_t> computed_tok(&in_tok, 1);
                                if (!pool.commit_tokens(rs->sid, computed_tok, rs->pending_tok,
                                                        &pool_err)) {
                                    throw std::runtime_error(
                                        "Q4EngineBackend: commit folded mixed decode token failed: " +
                                        pool_err);
                                }

                                const bool alive =
                                    worker_push_token(rs, next_tok, rs->next_decode_pos, false);
                                const bool is_eos = worker_is_stop_token(rs, next_tok);
                                const bool finished =
                                    !alive || rs->emitted >= rs->req.max_tokens || is_eos;
                                if (rs->spec_drafter && !finished) {
                                    rs->spec_drafter->append_token(next_tok);
                                }
                                rs->draft_from_ngram = false;
                                rs->draft_source = DraftSource::None;
                                rs->has_tree_drafts = false;
                                rs->has_mtp_drafts = false;
                                rs->num_drafts = 0;
                                if (is_eos && alive) {
                                    rs->summary.finish_reason = "stop";
                                }
                                ctx.sched.on_step_complete(rs->request_id, 1, 1, finished);
                                if (finished) {
                                    ctx.active_map.erase(rs->request_id);
                                    worker_finalize_request(ctx, rs, !alive);
                                }
                            } catch (...) {
                                ctx.active_map.erase(rs->request_id);
                                ctx.sched.cancel(rs->request_id);
                                worker_finalize_request(ctx, rs, false, std::current_exception());
                            }
                        }

                        for (size_t p = 0; p < B_p; ++p) {
                            const auto& item = ctx.mix_pf_items[p];
                            const auto& rs = ctx.mix_pf_reqs[p];
                            try {
                                rs->ple_prior = ctx.next_ple_priors[B_d + p];
                                ple_histories_[rs->sid] = rs->ple_prior;
                                rs->has_valid_state = true;
                                ++rs->summary.scheduler_steps;
                                rs->summary.last_cuda_graph_bucket = B_pad_fold;
                                if (engine_->dflash_enabled()) {
                                    rs->has_dflash_drafts = false;
                                    rs->dflash_num_drafts = 0;
                                    if (df_warm_fold) {
                                        if (rs->dflash_kv_len != item.start_pos) {
                                            rs->dflash_kv_valid_start = item.start_pos;
                                        }
                                        rs->dflash_kv_len = item.start_pos + 1u;
                                    } else {
                                        rs->dflash_kv_valid_start = item.start_pos + 1u;
                                        rs->dflash_kv_len = item.start_pos + 1u;
                                    }
                                    dflash_slot_kv_meta_[rs->state_slot] = {
                                        rs->dflash_kv_len, rs->dflash_kv_valid_start};
                                }

                                const std::span<const int32_t> prompt_chunk(
                                    rs->req.prompt_ids.data() + item.start_pos, 1u);
                                if (item.is_last_prefill_chunk) {
                                    rs->prefill_done = true;
                                    const int32_t first_tok =
                                        host_buf_.out_token_ids.get()[B_d + p];
                                    rs->pending_tok = first_tok;
                                    if (!pool.commit_tokens(rs->sid, prompt_chunk, rs->pending_tok,
                                                            &pool_err)) {
                                        throw std::runtime_error(
                                            "Q4EngineBackend: commit folded mixed prompt failed: " +
                                            pool_err);
                                    }
                                    bool alive = true;
                                    if (rs->req.max_tokens > 0) {
                                        alive = worker_push_token(
                                            rs, first_tok, rs->req.prompt_ids.size(), false);
                                    }
                                    const bool is_eos =
                                        (rs->req.max_tokens > 0 &&
                                         worker_is_stop_token(rs, first_tok));
                                    const bool finished =
                                        !alive || rs->emitted >= rs->req.max_tokens || is_eos;
                                    rs->draft_from_ngram = false;
                                    rs->draft_source = DraftSource::None;
                                    rs->has_tree_drafts = false;
                                    rs->has_mtp_drafts = false;
                                    rs->num_drafts = 0;
                                    if (is_eos && alive) {
                                        rs->summary.finish_reason = "stop";
                                    }
                                    worker_maybe_snapshot_prompt_tail(
                                        pool, rs, finished, PromptCapture::None);
                                    ctx.sched.on_step_complete(
                                        rs->request_id, 1u,
                                        rs->req.max_tokens > 0 ? 1u : 0u, finished);
                                    if (finished) {
                                        ctx.active_map.erase(rs->request_id);
                                        worker_finalize_request(ctx, rs, !alive);
                                    }
                                } else {
                                    if (!pool.commit_tokens(rs->sid, prompt_chunk, std::nullopt,
                                                            &pool_err)) {
                                        throw std::runtime_error(
                                            "Q4EngineBackend: commit folded mixed prefill chunk failed: " +
                                            pool_err);
                                    }
                                    rs->has_mtp_drafts = false;
                                    rs->num_drafts = 0;
                                    ctx.sched.on_step_complete(rs->request_id, 1u, 0u, false);
                                }
                            } catch (...) {
                                ctx.active_map.erase(rs->request_id);
                                ctx.sched.cancel(rs->request_id);
                                worker_finalize_request(ctx, rs, false, std::current_exception());
                            }
                        }
                    } catch (...) {
                        bucket_staged_lanes_.erase(B_pad_fold);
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
                }
            }
        }

        if (!ran_mixed_fold_n1) try {
            worker_flush_all_pending_mtp_drafts(ctx);
            ctx.mix_dec_descs.resize(B_d);
            ctx.mix_pf_descs.resize(B_p);
            ctx.ple_priors.resize(B_all);
            ctx.next_ple_priors.resize(B_all);
            for (size_t d = 0; d < B_d; ++d) {
                const auto& rs = ctx.mix_dec_reqs[d];
                ++rs->summary.scheduler_steps;
                ctx.mix_dec_descs[d] = MixedDecodeSeqDesc{
                    *rs->pending_tok,
                    rs->next_decode_pos,
                    rs->state_slot,
                    rs->pages,
                };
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
                    rs->has_valid_state,
                };
                ctx.ple_priors[B_d + p] = rs->ple_prior;
                ctx.next_ple_priors[B_d + p] = rs->ple_prior;
            }

            pack_mixed_batch_inputs(
                ctx.mix_dec_descs, ctx.mix_pf_descs, step_buf_.max_pages, ctx.mix_pack,
                step_buf_.max_batch, step_buf_.max_tokens);

            const size_t M_all = static_cast<size_t>(ctx.mix_pack.total_tokens);
            const size_t M_p = static_cast<size_t>(ctx.mix_pack.prefill_tokens);
            const size_t E_emit = static_cast<size_t>(ctx.mix_pack.num_emit_seqs);
            cudaStream_t s = engine_->primary_stream();

            // 将全部 14 个混合批主机到设备元数据数组合并为 1 次锁页连续缓冲区 DMA 拷贝。
            detail::MixedH2DSlabWriter slab3b{
                host_buf_.mixed_h2d_slab_host.get(),
                step_buf_.mixed_h2d_slab_dev.get(),
                host_buf_.mixed_h2d_slab_bytes,
                0u};
            int64_t* dev3b_token_ids = slab3b.push(ctx.mix_pack.token_ids.data(), M_all);
            int64_t* dev3b_positions = slab3b.push(ctx.mix_pack.positions.data(), M_all);
            int32_t* dev3b_positions_i32 =
                slab3b.push(ctx.mix_pack.positions_i32.data(), M_all);
            int32_t* dev3b_seq_ids = slab3b.push(ctx.mix_pack.seq_ids.data(), M_all);
            int32_t* dev3b_state_indices =
                slab3b.push(ctx.mix_pack.state_indices.data(), B_all);
            int32_t* dev3b_cu_seqlens_q =
                slab3b.push(ctx.mix_pack.cu_seqlens_q.data(), B_all + 1u);
            int32_t* dev3b_chunk_offsets =
                ctx.mix_pack.use_chunked_cp_prefill
                    ? slab3b.push(ctx.mix_pack.prefill_chunk_offsets.data(), B_p + 1u)
                    : nullptr;
            int32_t* dev3b_prefill_cu_seqlens_q =
                slab3b.push(ctx.mix_pack.prefill_cu_seqlens_q.data(), B_p + 1u);
            int32_t* dev3b_prefill_seq_ids =
                slab3b.push(ctx.mix_pack.prefill_seq_ids.data(), M_p);
            int32_t* dev3b_emit_token_indices =
                slab3b.push(ctx.mix_pack.emit_token_indices.data(), E_emit);
            int32_t* dev3b_seq_lens = slab3b.push(ctx.mix_pack.seq_lens.data(), B_all);
            int32_t* dev3b_visible_blocks =
                slab3b.push(ctx.mix_pack.visible_blocks.data(), M_all);
            int32_t* dev3b_block_table =
                slab3b.push(ctx.mix_pack.block_table.data(), ctx.mix_pack.block_table.size());
            uint8_t* dev3b_has_initial_states =
                slab3b.push(ctx.mix_pack.has_initial_states.data(), B_all);
            if (slab3b.cursor > 0u) {
                Q4_CHECK(cudaMemcpyAsync(step_buf_.mixed_h2d_slab_dev.get(),
                                         host_buf_.mixed_h2d_slab_host.get(),
                                         slab3b.cursor,
                                         cudaMemcpyHostToDevice, s));
            }

            EngineForwardInputs fin{};
            fin.token_ids = dev3b_token_ids;
            fin.positions = dev3b_positions;
            fin.positions_i32 = dev3b_positions_i32;
            fin.seq_ids = dev3b_seq_ids;
            fin.state_indices = dev3b_state_indices;
            fin.cu_seqlens_q = dev3b_cu_seqlens_q;
            if (ctx.mix_pack.use_chunked_cp_prefill) {
                fin.chunk_offsets = dev3b_chunk_offsets;
                fin.total_chunks = ctx.mix_pack.prefill_total_chunks;
            }
            fin.seq_lens = dev3b_seq_lens;
            fin.visible_blocks = dev3b_visible_blocks;
            fin.block_table = dev3b_block_table;
            fin.has_initial_states = dev3b_has_initial_states;
            fin.host_tokens_for_ple = ctx.mix_pack.token_ids;
            fin.ple_priors = ctx.ple_priors;
            fin.host_cu_seqlens_q = ctx.mix_pack.cu_seqlens_q;
            fin.next_ple_priors = ctx.next_ple_priors;
            fin.num_seqs = ctx.mix_pack.num_seqs;
            fin.total_tokens = ctx.mix_pack.total_tokens;
            fin.max_pages = ctx.mix_pack.max_pages_used;
            fin.max_visible_blocks = std::max(ctx.mix_pack.max_visible_blocks_decode,
                                              ctx.mix_pack.max_visible_blocks_prefill);
            fin.num_decode_seqs = ctx.mix_pack.num_decode_seqs;
            fin.num_prefill_seqs = ctx.mix_pack.num_prefill_seqs;
            fin.max_prefill_seq_len = ctx.mix_pack.max_prefill_seq_len;
            fin.max_visible_blocks_decode = ctx.mix_pack.max_visible_blocks_decode;
            fin.max_visible_blocks_prefill = ctx.mix_pack.max_visible_blocks_prefill;
            fin.prefill_cu_seqlens_q = dev3b_prefill_cu_seqlens_q;
            fin.prefill_seq_ids = dev3b_prefill_seq_ids;
            fin.emit_token_indices = dev3b_emit_token_indices;
            fin.num_emit_seqs = ctx.mix_pack.num_emit_seqs;
            EngineSamplingOptions mix_sampling{};
            mix_sampling.greedy = true;
            fin.sampling = mix_sampling;

            const auto sampling = worker_prepare_prompt_sampling(ctx,
                E_emit, B_d, ctx.cache_packed_hidden && !mtp_hw_enabled_mix,
                [&](size_t e) -> const auto& {
                    const int32_t d = ctx.mix_pack.emit_to_decode_idx[e];
                    if (d >= 0) return ctx.mix_dec_reqs[static_cast<size_t>(d)];
                    return ctx.mix_pf_reqs[static_cast<size_t>(ctx.mix_pack.emit_to_prefill_idx[e])];
                });

            q4::BF16* mtp_mh = nullptr;
            if (mtp_hw_enabled_mix) {
                mtp_mh = engine_->mtp_last_multi_hidden_buf();
            }
            const bool df_warm_mix_dec =
                engine_->dflash_runtime_ready() && B_d > 0u && B_d <= 16u;
            if (!sampling.stochastic) {
                EngineForwardOutputs fout{};
                fout.out_token_ids = step_buf_.out_token_ids.get();
                fout.out_multi_hidden = mtp_mh;
                if (df_warm_mix_dec) {
                    fout.out_dflash_aux = engine_->dflash_decode_fallback_aux_buf();
                    fout.dflash_aux_row_offset = 0;
                    fout.dflash_aux_max_rows = static_cast<int>(B_d);
                }
                engine_->forward_mixed(fin, fout);
            } else {
                q4::BF16* df_mix_aux = nullptr;
                int df_mix_aux_max_rows = 0;
                if (df_warm_mix_dec) {
                    df_mix_aux = engine_->dflash_decode_fallback_aux_buf();
                    df_mix_aux_max_rows = static_cast<int>(B_d);
                }
                engine_->forward_mixed_and_sample(
                    fin, step_buf_.out_token_ids.get(),
                    ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                    ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(),
                    mtp_mh, df_mix_aux, df_mix_aux_max_rows, sampling.destinations());
            }

            if (df_warm_mix_dec) {
                ctx.df_warm_slots.resize(B_d);
                ctx.df_warm_pos.resize(B_d);
                for (size_t d = 0; d < B_d; ++d) {
                    ctx.df_warm_slots[d] = static_cast<int32_t>(ctx.mix_dec_reqs[d]->state_slot);
                    ctx.df_warm_pos[d] = static_cast<int32_t>(ctx.mix_dec_descs[d].pos);
                }
                engine_->dflash_commit_decode_fallback_kv(ctx.df_warm_slots, ctx.df_warm_pos);
            }

            Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), step_buf_.out_token_ids.get(),
                                     E_emit * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, s));
            worker_sync_stream_profiled(s);

            ctx.mix_dec_emitted.assign(B_d, 0);
            ctx.mix_pf_emitted.assign(B_p, 0);
            for (size_t e = 0; e < E_emit; ++e) {
                const int32_t tok = host_buf_.out_token_ids.get()[e];
                const int32_t d_idx = ctx.mix_pack.emit_to_decode_idx[e];
                const int32_t p_idx = ctx.mix_pack.emit_to_prefill_idx[e];
                if (d_idx >= 0) {
                    ctx.mix_dec_emitted[static_cast<size_t>(d_idx)] = tok;
                } else if (p_idx >= 0) {
                    ctx.mix_pf_emitted[static_cast<size_t>(p_idx)] = tok;
                }
            }

            // 在 maybe_snapshot_prompt_tail 做任何写时复制快照分叉状态槽之前，
            // 先确保投机草稿层的稀疏注意力缓存完全同步！按连续的解码切片 [0, B_d) 与
            // 预填充切片 [B_d, B_d + B_p) 分开处理，使中间预填充块只跑轻量的
            // mtp_sync_only（draft_steps=0），而继续解码的请求保留已就绪草稿供后续校验使用。
            int mix_dec_draft_steps = 0;
            int mix_pf_draft_steps = 0;
            if (mtp_hw_enabled_mix) {
                const int max_cfg_k =
                    static_cast<int>(std::min<size_t>(cfg_.mtp_depth, kMaxMtpDepth));

                // Stage all M_all = B_d + M_p shifted tokens in ONE H2D copy using
                // strictly disjoint slices: [0, B_d) decode, [B_d, B_d + M_p) prefill.
                for (size_t d = 0; d < B_d; ++d) {
                    host_buf_.mtp_draft_token_ids.get()[d] =
                        static_cast<int64_t>(ctx.mix_dec_emitted[d]);
                }
                for (size_t p = 0; p < B_p; ++p) {
                    const auto& item = ctx.mix_pf_items[p];
                    const auto& rs = ctx.mix_pf_reqs[p];
                    const size_t base =
                        B_d + static_cast<size_t>(ctx.mix_pack.prefill_cu_seqlens_q[p]);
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
                                         M_all * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s));

                // 1) Decode slice [0, B_d):
                bool any_dec_continuing = false;
                int want_dec_k = max_cfg_k;
                for (size_t d = 0; d < B_d; ++d) {
                    const auto& rs = ctx.mix_dec_reqs[d];
                    const int32_t next_tok = ctx.mix_dec_emitted[d];
                    const size_t emitted_after = rs->emitted + 1u;
                    if (emitted_after < rs->req.max_tokens &&
                        !worker_is_stop_token(rs, next_tok)) {
                        const size_t rem_after = rs->req.max_tokens - emitted_after;
                        if (rem_after > 1u) {
                            any_dec_continuing = true;
                            if (B_d == 1u && rs->adaptive_depth.configured_k() > 0) {
                                want_dec_k = rs->adaptive_depth.next_draft_k(rem_after);
                            }
                        }
                    }
                }
                if (any_dec_continuing && want_dec_k > 0) {
                    bool all_dec_page_safe = true;
                    for (size_t d = 0; d < B_d; ++d) {
                        const size_t cap_toks =
                            ctx.mix_dec_reqs[d]->pages.size() * SessionGeometry::kPageTokens;
                        if (ctx.mix_dec_descs[d].pos +
                                static_cast<size_t>(want_dec_k - 1) >=
                            cap_toks) {
                            all_dec_page_safe = false;
                            break;
                        }
                    }
                    mix_dec_draft_steps = all_dec_page_safe ? want_dec_k : 1;
                }
                Q4Engine::MtpSyncInputs ms_dec{};
                ms_dec.draft_token_ids = step_buf_.mtp_draft_token_ids.get();
                ms_dec.positions = dev3b_positions;
                ms_dec.positions_i32 = dev3b_positions_i32;
                ms_dec.seq_ids = dev3b_seq_ids;
                ms_dec.state_indices = dev3b_state_indices;
                ms_dec.cu_seqlens_q = dev3b_cu_seqlens_q;
                ms_dec.seq_lens = dev3b_seq_lens;
                ms_dec.visible_blocks = dev3b_visible_blocks;
                ms_dec.block_table = dev3b_block_table;
                ms_dec.multi_hidden_in = engine_->mtp_last_multi_hidden_buf();
                ms_dec.num_seqs = ctx.mix_pack.num_decode_seqs;
                ms_dec.total_tokens = ctx.mix_pack.num_decode_seqs;
                ms_dec.max_pages = ctx.mix_pack.max_pages_used;
                ms_dec.max_visible_blocks = ctx.mix_pack.max_visible_blocks_decode;
                ms_dec.draft_steps = mix_dec_draft_steps;
                ms_dec.is_2d_mrope = false;
                ms_dec.pad_state_slot = pad_state_slot_;
                ms_dec.pad_page_id = pad_page_id_;

                Q4Engine::MtpDraftBatchOutputs mout_dec{};
                mout_dec.draft_tokens =
                    mix_dec_draft_steps > 0 ? step_buf_.mtp_draft_out.get() : nullptr;
                engine_->mtp_sync_and_draft(ms_dec, mout_dec);
                mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                if (mix_dec_draft_steps > 0) {
                    const size_t total_dec_drafts =
                        B_d * static_cast<size_t>(mix_dec_draft_steps);
                    Q4_CHECK(cudaMemcpyAsync(host_buf_.mtp_draft_out.get(),
                                             step_buf_.mtp_draft_out.get(),
                                             total_dec_drafts * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, s));
                    worker_sync_stream_profiled(s);
                    ctx.mix_dec_mtp_drafts.assign(host_buf_.mtp_draft_out.get(),
                                              host_buf_.mtp_draft_out.get() + total_dec_drafts);
                }

                // 2) Prefill slice [B_d, B_d + B_p):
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
                Q4Engine::MtpSyncInputs ms_pf{};
                ms_pf.draft_token_ids = step_buf_.mtp_draft_token_ids.get() + B_d;
                ms_pf.positions = dev3b_positions + B_d;
                ms_pf.positions_i32 = dev3b_positions_i32 + B_d;
                ms_pf.seq_ids = dev3b_prefill_seq_ids;
                ms_pf.state_indices = dev3b_state_indices + B_d;
                ms_pf.cu_seqlens_q = dev3b_prefill_cu_seqlens_q;
                ms_pf.seq_lens = dev3b_seq_lens + B_d;
                ms_pf.visible_blocks = dev3b_visible_blocks + B_d;
                ms_pf.block_table =
                    dev3b_block_table +
                    B_d * static_cast<size_t>(ctx.mix_pack.max_pages_used);
                ms_pf.multi_hidden_in =
                    engine_->mtp_last_multi_hidden_buf() + B_d * kHcDim;
                ms_pf.num_seqs = ctx.mix_pack.num_prefill_seqs;
                ms_pf.total_tokens = ctx.mix_pack.prefill_tokens;
                ms_pf.max_pages = ctx.mix_pack.max_pages_used;
                ms_pf.max_visible_blocks = ctx.mix_pack.max_visible_blocks_prefill;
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
                }
                worker_sync_stream_profiled(s);
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                ++metrics_.mixed_batch_steps_total;
                metrics_.mixed_batch_decode_tokens_total += B_d;
                metrics_.mixed_batch_prefill_tokens_total += M_p;
                metrics_.decode_tokens_total += B_d;
                metrics_.prefill_tokens_total += M_p;
                record_graph_bucket_locked(0);
            }

            std::string pool_err;
            for (size_t d = 0; d < B_d; ++d) {
                const auto& rs = ctx.mix_dec_reqs[d];
                try {
                    const int32_t in_tok = ctx.mix_dec_descs[d].token_id;
                    const int32_t next_tok = ctx.mix_dec_emitted[d];
                    const size_t step_pos = rs->next_decode_pos;
                    rs->ple_prior = ctx.next_ple_priors[d];
                    ple_histories_[rs->sid] = rs->ple_prior;
                    ++rs->next_decode_pos;
                    rs->summary.last_cuda_graph_bucket = 0;
                    if (engine_->dflash_enabled()) {
                        rs->has_dflash_drafts = false;
                        rs->dflash_num_drafts = 0;
                        if (df_warm_mix_dec) {
                            if (rs->dflash_kv_len != step_pos) {
                                rs->dflash_kv_valid_start = step_pos;
                            }
                            rs->dflash_kv_len = step_pos + 1u;
                        } else {
                            rs->dflash_kv_valid_start = step_pos + 1u;
                            rs->dflash_kv_len = step_pos + 1u;
                        }
                        dflash_slot_kv_meta_[rs->state_slot] = {
                            rs->dflash_kv_len, rs->dflash_kv_valid_start};
                    }

                    rs->pending_tok = next_tok;
                    const std::span<const int32_t> computed_tok(&in_tok, 1);
                    if (!pool.commit_tokens(rs->sid, computed_tok, rs->pending_tok,
                                            &pool_err)) {
                        throw std::runtime_error(
                            "Q4EngineBackend: commit mixed decode token failed: " +
                            pool_err);
                    }

                    const bool alive =
                        worker_push_token(rs, next_tok, rs->next_decode_pos, false);
                    const bool is_eos = worker_is_stop_token(rs, next_tok);
                    const bool finished =
                        !alive || rs->emitted >= rs->req.max_tokens || is_eos;
                    if (rs->spec_drafter && !finished) {
                        rs->spec_drafter->append_token(next_tok);
                    }
                    rs->draft_from_ngram = false;
                    rs->draft_source = DraftSource::None;
                    rs->has_tree_drafts = false;
                    if (mtp_hw_enabled_mix && !finished && mix_dec_draft_steps > 0) {
                        rs->ngram_index.append(next_tok);
                        const size_t rem_after = rs->req.max_tokens - rs->emitted;
                        const int lane_k =
                            rem_after > 1u
                                ? std::min<int>(mix_dec_draft_steps,
                                                static_cast<int>(rem_after - 1u))
                                : 0;
                        if (lane_k > 0) {
                            std::copy_n(
                                ctx.mix_dec_mtp_drafts.data() +
                                    d * static_cast<size_t>(mix_dec_draft_steps),
                                static_cast<size_t>(lane_k), rs->mtp_drafts.data());
                            rs->num_drafts = lane_k;
                            rs->has_mtp_drafts = true;
                        } else {
                            rs->num_drafts = 0;
                            rs->has_mtp_drafts = false;
                        }
                    } else {
                        rs->has_mtp_drafts = false;
                        rs->num_drafts = 0;
                    }
                    if (is_eos && alive) {
                        rs->summary.finish_reason = "stop";
                    }
                    ctx.sched.on_step_complete(rs->request_id, 1, 1, finished);
                    if (finished) {
                        ctx.active_map.erase(rs->request_id);
                        worker_finalize_request(ctx, rs, !alive);
                    }
                } catch (...) {
                    ctx.active_map.erase(rs->request_id);
                    ctx.sched.cancel(rs->request_id);
                    worker_finalize_request(ctx, rs, false, std::current_exception());
                }
            }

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
                                "Q4EngineBackend: commit mixed prompt failed: " +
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
                        if (mtp_hw_enabled_mix && !finished && mix_pf_draft_steps > 0) {
                            const size_t rem_after = rs->req.max_tokens - rs->emitted;
                            const int lane_k =
                                rem_after > 1u
                                    ? std::min<int>(mix_pf_draft_steps,
                                                    static_cast<int>(rem_after - 1u))
                                    : 0;
                            if (lane_k > 0) {
                                std::copy_n(
                                    host_buf_.mtp_draft_out.get() +
                                        p * static_cast<size_t>(mix_pf_draft_steps),
                                    static_cast<size_t>(lane_k), rs->mtp_drafts.data());
                                rs->num_drafts = lane_k;
                                rs->has_mtp_drafts = true;
                                rs->adaptive_depth.reset_for_mode(
                                    static_cast<int>(
                                        std::min<size_t>(cfg_.mtp_depth, kMaxMtpDepth)),
                                    /*is_stochastic=*/!rs->use_greedy);
                                rs->ngram_index.reset(rs->req.prompt_ids);
                                rs->ngram_index.append(first_tok);
                                worker_ensure_spec_drafter(ctx, rs, rs->req.prompt_ids, first_tok);
                                if (cfg_.enable_cuda_graphs) {
                                    const bool is_stoch = !rs->use_greedy;
                                    const int tk =
                                        is_stoch
                                            ? ((rs->base_sampling.temperature <= 0.0f)
                                                   ? 1
                                                   : rs->base_sampling.top_k)
                                            : 0;
                                    engine_->precapture_b1_mtp_graphs_if_needed(is_stoch,
                                                                                tk);
                                    mtp_b1_verify_bt_key_ = BlockTableLaneKey{};
                                    mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                                }
                            } else {
                                rs->num_drafts = 0;
                                rs->has_mtp_drafts = false;
                            }
                        } else {
                            rs->has_mtp_drafts = false;
                            rs->num_drafts = 0;
                        }
                        if (is_eos && alive) {
                            rs->summary.finish_reason = "stop";
                        }
                        worker_maybe_snapshot_prompt_tail(pool, rs, finished,
                            sampling.capture_for(rs->state_slot));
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
                                "Q4EngineBackend: commit mixed prefill chunk failed: " +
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
        if (ctx.prefill_items.empty() && ctx.decode_items.empty()) {
            return true;
        }
    }
}
    return false;
}

void Q4EngineBackend::worker_run_prefill_step(WorkerContext& ctx) {
    SessionPool& pool = engine_->sessions();
if (!ctx.prefill_items.empty()) {
    worker_flush_all_pending_mtp_drafts(ctx);
    ctx.pf_batch_items.clear();
    ctx.pf_batch_reqs.clear();
    ctx.pf_single_items.clear();
    bool mtp_hw_enabled = false;
    mtp_hw_enabled = (cfg_.mtp_depth > 0 && engine_->mtp_enabled());
    bool batch_is_mtp = false;
    const bool dflash_hw_enabled = engine_->dflash_runtime_ready();
    DFlashPrefillBatchMode df_pf_mode = DFlashPrefillBatchMode::Disabled;
    bool mixed_ar_prefill = false;
    if (ctx.prefill_items.size() > 1u) {
        size_t packed_tokens = 0;
        bool any_stoch_emit_pf = false;
        for (const auto& item : ctx.prefill_items) {
            auto it = ctx.active_map.find(item.request_id);
            if (it == ctx.active_map.end()) continue;
            std::shared_ptr<RequestState> rs = it->second;
            if (worker_is_cancelled(rs)) {
                worker_reap_cancelled_request(ctx, it);
                continue;
            }
            const size_t n = item.num_tokens;
            const bool mtp_for_req =
                should_use_mtp_prefill(cfg_.mtp_depth, mtp_hw_enabled, rs->penalties_active);
            const bool eligible = mtp_hw_enabled
                ? should_batch_mtp_prefill_item(
                      rs->penalties_active, mtp_for_req, item.is_last_prefill_chunk,
                      rs->req.max_tokens, n, step_buf_.max_tokens)
                : should_batch_prefill_item(
                      rs->penalties_active, mtp_for_req, n, step_buf_.max_tokens);
            if (eligible && ctx.pf_batch_reqs.size() < step_buf_.max_batch &&
                packed_tokens + n <= step_buf_.max_tokens) {
                if (item.is_last_prefill_chunk && !rs->use_greedy) {
                    any_stoch_emit_pf = true;
                }
                ctx.pf_batch_items.push_back(item);
                ctx.pf_batch_reqs.push_back(std::move(rs));
                packed_tokens += n;
            } else {
                ctx.pf_single_items.push_back(item);
            }
        }
        if (ctx.pf_batch_reqs.size() == 1u) {
            ctx.pf_single_items.push_back(ctx.pf_batch_items[0]);
            ctx.pf_batch_items.clear();
            ctx.pf_batch_reqs.clear();
        } else if (ctx.pf_batch_reqs.size() > 1u) {
            mixed_ar_prefill = ctx.mixed_ar_enabled && any_stoch_emit_pf &&
                std::any_of(ctx.pf_batch_reqs.begin(), ctx.pf_batch_reqs.end(),
                            [](const auto& rs) { return rs->use_greedy; });
            df_pf_mode = select_dflash_prefill_batch_mode(
                dflash_hw_enabled,
                ctx.active_map.size(),
                dflash_hw_enabled ? engine_->dflash_max_batch_size() : 0u,
                packed_tokens,
                any_stoch_emit_pf,
                kBackendDFlash2SlidingWindow,
                mixed_ar_prefill || (ctx.batch_stoch_prefill && ctx.pf_batch_reqs.size() >= 4u));
            if (df_pf_mode == DFlashPrefillBatchMode::FallbackSingleSeq) {
                for (const auto& item : ctx.pf_batch_items) {
                    ctx.pf_single_items.push_back(item);
                }
                ctx.pf_batch_items.clear();
                ctx.pf_batch_reqs.clear();
            } else {
                batch_is_mtp = mtp_hw_enabled;
            }
        }
    } else {
        for (const auto& item : ctx.prefill_items) {
            ctx.pf_single_items.push_back(item);
        }
    }

    if (ctx.pf_batch_reqs.size() > 1u) {
        const size_t B_pf = ctx.pf_batch_reqs.size();
        try {
            ctx.pf_descs.resize(B_pf);
            ctx.ple_priors.resize(B_pf);
            ctx.next_ple_priors.resize(B_pf);
            for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                const auto& item = ctx.pf_batch_items[s_idx];
                const auto& rs = ctx.pf_batch_reqs[s_idx];
                ++rs->summary.scheduler_steps;
                ctx.pf_descs[s_idx] = BatchedPrefillSeqDesc{
                    rs->req.prompt_ids,
                    item.start_pos,
                    item.num_tokens,
                    rs->state_slot,
                    rs->pages,
                    rs->has_valid_state,
                };
                ctx.ple_priors[s_idx] = rs->ple_prior;
                ctx.next_ple_priors[s_idx] = rs->ple_prior;
            }

            pack_batched_prefill_inputs(ctx.pf_descs, step_buf_.max_pages, ctx.pf_pack);
            const size_t total_toks = static_cast<size_t>(ctx.pf_pack.total_tokens);
            cudaStream_t s = engine_->primary_stream();

            std::copy_n(ctx.pf_pack.token_ids.data(), total_toks, host_buf_.token_ids.get());
            std::copy_n(ctx.pf_pack.positions.data(), total_toks, host_buf_.positions.get());
            std::copy_n(ctx.pf_pack.positions_i32.data(), total_toks, host_buf_.positions_i32.get());
            std::copy_n(ctx.pf_pack.seq_ids.data(), total_toks, host_buf_.seq_ids.get());
            std::copy_n(ctx.pf_pack.state_indices.data(), B_pf, host_buf_.state_indices.get());
            std::copy_n(ctx.pf_pack.cu_seqlens_q.data(), B_pf + 1u, host_buf_.cu_seqlens_q.get());
            if (ctx.pf_pack.use_chunked_cp) {
                std::copy_n(ctx.pf_pack.chunk_offsets.data(), B_pf + 1u,
                            host_buf_.chunk_offsets.get());
            }
            std::copy_n(ctx.pf_pack.seq_lens.data(), B_pf, host_buf_.seq_lens.get());
            std::copy_n(ctx.pf_pack.visible_blocks.data(), total_toks,
                        host_buf_.visible_blocks.get());
            std::copy_n(ctx.pf_pack.block_table.data(), ctx.pf_pack.block_table.size(),
                        host_buf_.block_table.get());
            std::copy_n(ctx.pf_pack.has_initial_states.data(), B_pf,
                        host_buf_.has_initial_states.get());

            Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(), host_buf_.token_ids.get(),
                                     total_toks * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                     total_toks * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions_i32.get(),
                                     host_buf_.positions_i32.get(),
                                     total_toks * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                     total_toks * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.state_indices.get(),
                                     host_buf_.state_indices.get(),
                                     B_pf * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(),
                                     host_buf_.cu_seqlens_q.get(),
                                     (B_pf + 1u) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            if (ctx.pf_pack.use_chunked_cp) {
                Q4_CHECK(cudaMemcpyAsync(step_buf_.chunk_offsets.get(),
                                         host_buf_.chunk_offsets.get(),
                                         (B_pf + 1u) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
            }
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                     B_pf * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.visible_blocks.get(),
                                     host_buf_.visible_blocks.get(),
                                     total_toks * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                                     ctx.pf_pack.block_table.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, s));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.has_initial_states.get(),
                                     host_buf_.has_initial_states.get(),
                                     B_pf * sizeof(uint8_t),
                                     cudaMemcpyHostToDevice, s));

            EngineForwardInputs fin{};
            fin.token_ids = step_buf_.token_ids.get();
            fin.positions = step_buf_.positions.get();
            fin.positions_i32 = step_buf_.positions_i32.get();
            fin.seq_ids = step_buf_.seq_ids.get();
            fin.state_indices = step_buf_.state_indices.get();
            fin.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
            if (ctx.pf_pack.use_chunked_cp) {
                fin.chunk_offsets = step_buf_.chunk_offsets.get();
                fin.total_chunks = ctx.pf_pack.total_chunks;
            }
            fin.seq_lens = step_buf_.seq_lens.get();
            fin.visible_blocks = step_buf_.visible_blocks.get();
            fin.block_table = step_buf_.block_table.get();
            fin.has_initial_states = step_buf_.has_initial_states.get();
            fin.host_tokens_for_ple = ctx.pf_pack.token_ids;
            fin.ple_priors = ctx.ple_priors;
            fin.host_cu_seqlens_q = ctx.pf_pack.cu_seqlens_q;
            fin.next_ple_priors = ctx.next_ple_priors;
            fin.num_seqs = ctx.pf_pack.num_seqs;
            fin.total_tokens = ctx.pf_pack.total_tokens;
            size_t max_pf_len = 0;
            for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                max_pf_len = std::max(max_pf_len, ctx.pf_batch_items[s_idx].num_tokens);
            }
            fin.max_prefill_seq_len = static_cast<int>(max_pf_len);
            fin.max_pages = ctx.pf_pack.max_pages_used;
            fin.max_visible_blocks = ctx.pf_pack.max_visible_blocks;
            EngineSamplingOptions batch_sampling{};
            batch_sampling.greedy = true;
            fin.sampling = batch_sampling;

            // Selective lm_head: emit ONLY sequences on their last prefill chunk
            // (skips dead 1.017 GB BF16 lm_head completely when E_pf == 0).
            ctx.pf_emit_token_indices.clear();
            ctx.pf_emit_to_pf_idx.clear();
            ctx.pf_seq_to_emit_idx.assign(B_pf, -1);
            for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                if (ctx.pf_batch_items[s_idx].is_last_prefill_chunk) {
                    ctx.pf_seq_to_emit_idx[s_idx] =
                        static_cast<int32_t>(ctx.pf_emit_token_indices.size());
                    ctx.pf_emit_token_indices.push_back(ctx.pf_pack.cu_seqlens_q[s_idx + 1u] - 1);
                    ctx.pf_emit_to_pf_idx.push_back(s_idx);
                }
            }
            const size_t E_pf = ctx.pf_emit_token_indices.size();
            fin.num_emit_seqs = static_cast<int>(E_pf);
            if (E_pf > 0) {
                std::copy_n(ctx.pf_emit_token_indices.data(), E_pf,
                            host_buf_.emit_token_indices.get());
                Q4_CHECK(cudaMemcpyAsync(step_buf_.emit_token_indices.get(),
                                         host_buf_.emit_token_indices.get(),
                                         E_pf * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
                fin.emit_token_indices = step_buf_.emit_token_indices.get();
            } else {
                fin.emit_token_indices = nullptr;
            }

            const auto sampling = worker_prepare_prompt_sampling(ctx,
                E_pf, 0, ctx.cache_packed_hidden && !batch_is_mtp,
                [&](size_t e) -> const auto& {
                    return ctx.pf_batch_reqs[ctx.pf_emit_to_pf_idx[e]];
                });
            if (!sampling.stochastic) {
                EngineForwardOutputs fout{};
                fout.out_token_ids = (E_pf > 0) ? step_buf_.out_token_ids.get() : nullptr;
                if (batch_is_mtp) {
                    fout.out_multi_hidden = engine_->mtp_last_multi_hidden_buf();
                }
                if (df_pf_mode == DFlashPrefillBatchMode::CaptureAndCommit) {
                    fout.out_dflash_aux = engine_->dflash_prefill_aux_buf();
                    fout.dflash_aux_row_offset = 0;
                }
                engine_->forward_prefill(fin, fout);
            } else {
                q4::BF16* mtp_mh = nullptr;
                if (batch_is_mtp) {
                    mtp_mh = engine_->mtp_last_multi_hidden_buf();
                }
                q4::BF16* df_aux = nullptr;
                if (df_pf_mode == DFlashPrefillBatchMode::CaptureAndCommit) {
                    df_aux = engine_->dflash_prefill_aux_buf();
                }
                engine_->forward_prefill_and_sample(
                    fin, step_buf_.out_token_ids.get(),
                    ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                    ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(),
                    mtp_mh, df_aux, sampling.destinations());
            }
            if (E_pf > 0) {
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), step_buf_.out_token_ids.get(),
                                         E_pf * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, s));
            }
            if (df_pf_mode == DFlashPrefillBatchMode::CaptureAndCommit) {
                for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                    const auto& item = ctx.pf_batch_items[s_idx];
                    const auto& rs = ctx.pf_batch_reqs[s_idx];
                    const int base = ctx.pf_pack.cu_seqlens_q[s_idx];
                    const int n_tok = static_cast<int>(item.num_tokens);
                    if (n_tok > 0) {
                        engine_->dflash_commit_prefill_kv_slice(
                            base, static_cast<int>(rs->state_slot),
                            static_cast<int>(item.start_pos), n_tok);
                        if (rs->dflash_kv_len != item.start_pos) {
                            rs->dflash_kv_valid_start = item.start_pos;
                        }
                        rs->dflash_kv_len = item.start_pos + item.num_tokens;
                        dflash_slot_kv_meta_[rs->state_slot] = {
                            rs->dflash_kv_len, rs->dflash_kv_valid_start};
                    }
                }
            } else if (df_pf_mode == DFlashPrefillBatchMode::SkipDraftKv) {
                for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                    const auto& item = ctx.pf_batch_items[s_idx];
                    const auto& rs = ctx.pf_batch_reqs[s_idx];
                    rs->has_dflash_drafts = false;
                    rs->dflash_num_drafts = 0;
                    rs->dflash_kv_len = item.start_pos + item.num_tokens;
                    rs->dflash_kv_valid_start = item.start_pos + item.num_tokens;
                    dflash_slot_kv_meta_[rs->state_slot] = {
                        rs->dflash_kv_len, rs->dflash_kv_valid_start};
                }
            }
            worker_sync_stream_profiled(s);

            int batch_mtp_draft_steps = 0;
            if (batch_is_mtp) {
                bool any_continuing = false;
                for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                    const auto& rs = ctx.pf_batch_reqs[s_idx];
                    const int32_t emit_idx = ctx.pf_seq_to_emit_idx[s_idx];
                    if (emit_idx < 0) continue;
                    const int32_t first_tok = host_buf_.out_token_ids.get()[emit_idx];
                    if (rs->req.max_tokens > 1u && !worker_is_stop_token(rs, first_tok)) {
                        any_continuing = true;
                        break;
                    }
                }
                batch_mtp_draft_steps =
                    any_continuing
                        ? static_cast<int>(std::min<size_t>(cfg_.mtp_depth, kMaxMtpDepth))
                        : 0;
                for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                    const auto& item = ctx.pf_batch_items[s_idx];
                    const auto& rs = ctx.pf_batch_reqs[s_idx];
                    const size_t base = static_cast<size_t>(ctx.pf_pack.cu_seqlens_q[s_idx]);
                    const size_t n = item.num_tokens;
                    for (size_t i = 0; i + 1u < n; ++i) {
                        host_buf_.mtp_draft_token_ids.get()[base + i] =
                            static_cast<int64_t>(rs->req.prompt_ids[item.start_pos + i + 1u]);
                    }
                    const int32_t emit_idx = ctx.pf_seq_to_emit_idx[s_idx];
                    host_buf_.mtp_draft_token_ids.get()[base + n - 1u] =
                        emit_idx >= 0
                            ? static_cast<int64_t>(host_buf_.out_token_ids.get()[emit_idx])
                            : static_cast<int64_t>(
                                  rs->req.prompt_ids[item.start_pos + n]);
                }
                Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(),
                                         host_buf_.mtp_draft_token_ids.get(),
                                         total_toks * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s));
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
                ms.multi_hidden_in = engine_->mtp_last_multi_hidden_buf();
                ms.num_seqs = ctx.pf_pack.num_seqs;
                ms.total_tokens = ctx.pf_pack.total_tokens;
                ms.max_pages = ctx.pf_pack.max_pages_used;
                ms.max_visible_blocks = ctx.pf_pack.max_visible_blocks;
                ms.draft_steps = batch_mtp_draft_steps;
                ms.is_2d_mrope = false;
                ms.pad_state_slot = pad_state_slot_;
                ms.pad_page_id = pad_page_id_;

                Q4Engine::MtpDraftBatchOutputs mout{};
                mout.draft_tokens =
                    batch_mtp_draft_steps > 0 ? step_buf_.mtp_draft_out.get() : nullptr;
                engine_->mtp_sync_and_draft(ms, mout);
                mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                if (batch_mtp_draft_steps > 0) {
                    const size_t total_drafts =
                        B_pf * static_cast<size_t>(batch_mtp_draft_steps);
                    Q4_CHECK(cudaMemcpyAsync(host_buf_.mtp_draft_out.get(),
                                             step_buf_.mtp_draft_out.get(),
                                             total_drafts * sizeof(int32_t),
                                             cudaMemcpyDeviceToHost, s));
                    worker_sync_stream_profiled(s);
                }
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                metrics_.prefill_tokens_total += total_toks;
                record_graph_bucket_locked(0);
            }

            std::string pool_err;
            std::vector<std::shared_ptr<RequestState>> pf_df_draft_reqs;
            std::vector<int32_t> pf_df_slots;
            std::vector<int32_t> pf_df_lens;
            std::vector<int32_t> pf_df_starts;
            std::vector<int32_t> pf_df_anchors;
            for (size_t s_idx = 0; s_idx < B_pf; ++s_idx) {
                const auto& item = ctx.pf_batch_items[s_idx];
                const auto& rs = ctx.pf_batch_reqs[s_idx];
                try {
                    const size_t n = item.num_tokens;
                    rs->ple_prior = ctx.next_ple_priors[s_idx];
                    ple_histories_[rs->sid] = rs->ple_prior;
                    rs->has_valid_state = true;
                    rs->summary.last_cuda_graph_bucket = 0;

                    const std::span<const int32_t> prompt_chunk(
                        rs->req.prompt_ids.data() + item.start_pos, n);
                    if (item.is_last_prefill_chunk) {
                        rs->prefill_done = true;
                        const int32_t emit_idx = ctx.pf_seq_to_emit_idx[s_idx];
                        const int32_t first_tok = host_buf_.out_token_ids.get()[emit_idx];
                        rs->pending_tok = first_tok;
                        if (!pool.commit_tokens(rs->sid, prompt_chunk, rs->pending_tok,
                                                &pool_err)) {
                            throw std::runtime_error(
                                "Q4EngineBackend: commit prompt failed: " + pool_err);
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
                        if (batch_is_mtp && !finished && batch_mtp_draft_steps > 0) {
                            std::copy_n(
                                host_buf_.mtp_draft_out.get() +
                                    s_idx * static_cast<size_t>(batch_mtp_draft_steps),
                                static_cast<size_t>(batch_mtp_draft_steps),
                                rs->mtp_drafts.data());
                            rs->num_drafts = batch_mtp_draft_steps;
                            rs->has_mtp_drafts = true;
                            rs->has_tree_drafts = false;
                            rs->draft_from_ngram = false;
                            rs->draft_source = DraftSource::None;
                            rs->adaptive_depth.reset_for_mode(
                                batch_mtp_draft_steps, /*is_stochastic=*/!rs->use_greedy);
                            rs->ngram_index.reset(rs->req.prompt_ids);
                            rs->ngram_index.append(first_tok);
                            worker_ensure_spec_drafter(ctx, rs, rs->req.prompt_ids, first_tok);
                            if (cfg_.enable_cuda_graphs) {
                                const bool is_stoch = !rs->use_greedy;
                                const int tk = is_stoch
                                                   ? ((rs->base_sampling.temperature <= 0.0f)
                                                          ? 1
                                                          : rs->base_sampling.top_k)
                                                   : 0;
                                engine_->precapture_b1_mtp_graphs_if_needed(is_stoch, tk);
                                mtp_b1_verify_bt_key_ = BlockTableLaneKey{};
                                mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                            }
                        }
                        if (is_eos && alive) {
                            rs->summary.finish_reason = "stop";
                        }
                        worker_maybe_snapshot_prompt_tail(pool, rs, finished,
                            sampling.capture_for(rs->state_slot));
                        if (df_pf_mode == DFlashPrefillBatchMode::CaptureAndCommit &&
                            !mixed_ar_prefill && !finished &&
                            is_dflash_sampling_eligible(rs->use_greedy,
                                                        rs->base_sampling.temperature,
                                                        rs->base_sampling.top_k,
                                                        rs->penalties_active) &&
                            (rs->req.max_tokens - rs->emitted) >= 2u) {
                            pf_df_draft_reqs.push_back(rs);
                            pf_df_slots.push_back(static_cast<int32_t>(rs->state_slot));
                            pf_df_lens.push_back(static_cast<int32_t>(rs->dflash_kv_len));
                            pf_df_starts.push_back(
                                static_cast<int32_t>(rs->dflash_kv_valid_start));
                            pf_df_anchors.push_back(first_tok);
                        }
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
                                "Q4EngineBackend: commit prefill chunk failed: " +
                                pool_err);
                        }
                        ctx.sched.on_step_complete(rs->request_id, n, 0, false);
                    }
                } catch (...) {
                    ctx.active_map.erase(rs->request_id);
                    ctx.sched.cancel(rs->request_id);
                    worker_finalize_request(ctx, rs, false, std::current_exception());
                }
            }
            if (!pf_df_draft_reqs.empty() &&
                ctx.active_map.size() <= engine_->dflash_max_batch_size()) {
                const int cfg_blk = static_cast<int>(engine_->dflash_block_size());
                bool pf_any_stoch = false;
                for (const auto& drs : pf_df_draft_reqs) {
                    if (!drs->use_greedy) {
                        pf_any_stoch = true;
                        break;
                    }
                }
                const bool pf_ragged_ok =
                    ctx.dflash_ragged_kb_env && ctx.active_map.size() <= 4u && cfg_blk >= 2 &&
                    (!pf_any_stoch ||
                     static_cast<int>(ctx.active_map.size()) * cfg_blk <= kLmHeadMaxBatchM);
                const int blk = pf_ragged_ok
                                    ? cfg_blk
                                    : select_dflash_initial_block_size(
                                          cfg_blk, ctx.active_map.size(), ctx.dflash_b2_blk8_env);
                const int K = blk - 1;
                worker_flush_pending_dflash_draft(ctx);
                std::vector<std::shared_ptr<RequestState>> neural_reqs;
                std::vector<int32_t> n_slots, n_lens, n_starts, n_anchors;
                for (size_t i = 0; i < pf_df_draft_reqs.size(); ++i) {
                    auto& drs = pf_df_draft_reqs[i];
                    drs->dflash_adaptive.reset(cfg_blk, ctx.df_adaptive_cfg);
                    if (ctx.df_hybrid_spec_active) {
                        worker_ensure_spec_drafter(ctx, drs, drs->req.prompt_ids, pf_df_anchors[i]);
                    }
                    int spec_blk = 0;
                    if (worker_try_hybrid_spec_dflash_draft(ctx,
                            drs, blk, /*allow_downsize_to_4=*/false, spec_blk)) {
                        continue;
                    }
                    neural_reqs.push_back(drs);
                    n_slots.push_back(pf_df_slots[i]);
                    n_lens.push_back(pf_df_lens[i]);
                    n_starts.push_back(pf_df_starts[i]);
                    n_anchors.push_back(pf_df_anchors[i]);
                }
                if (!neural_reqs.empty()) {
                    std::vector<int32_t> batch_drafts(
                        neural_reqs.size() * static_cast<size_t>(K));
                    std::vector<float> batch_exp_acc(neural_reqs.size(), -1.0f);
                    DFlashDraftSampling draft_sampling;
                    for (size_t i = 0; i < neural_reqs.size(); ++i) {
                        const auto& drs = neural_reqs[i];
                        draft_sampling.set_lane(i, static_cast<size_t>(K), drs->use_greedy,
                                                drs->base_sampling.temperature,
                                                drs->base_sampling.top_p, drs->rng);
                    }
                    engine_->dflash_draft_batch(
                        n_slots, n_lens, n_starts, n_anchors,
                        blk, draft_sampling.greedy,
                        draft_sampling.greedy ? nullptr : draft_sampling.temperatures.data(),
                        draft_sampling.greedy ? nullptr : draft_sampling.uniforms.data(),
                        batch_drafts.data(),
                        draft_sampling.greedy ? nullptr : draft_sampling.top_ps.data(),
                        batch_exp_acc.data());
                    for (size_t i = 0; i < neural_reqs.size(); ++i) {
                        auto& drs = neural_reqs[i];
                        std::copy_n(batch_drafts.data() + i * static_cast<size_t>(K),
                                    static_cast<size_t>(K), drs->dflash_drafts.data());
                        drs->has_dflash_drafts = true;
                        drs->dflash_num_drafts = K;
                        drs->draft_from_ngram = false;
                        drs->draft_source = DraftSource::None;
                        drs->dflash_last_expected_accept = batch_exp_acc[i];
                    }
                }
                dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
                dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
            }
        } catch (...) {
            const auto err = std::current_exception();
            for (const auto& rs : ctx.pf_batch_reqs) {
                if (ctx.active_map.erase(rs->request_id) > 0) {
                    ctx.sched.cancel(rs->request_id);
                    worker_finalize_request(ctx, rs, false, err);
                }
            }
        }
    }
} else {
    ctx.pf_single_items.clear();
}

// Single-sequence prefill fallback (chunked prefill with fast CP-GDN + optional MTP3 sync/draft).
for (const auto& item : ctx.pf_single_items) {
    auto it = ctx.active_map.find(item.request_id);
    if (it == ctx.active_map.end()) continue;
    std::shared_ptr<RequestState> rs = it->second;
    ++rs->summary.scheduler_steps;

    if (worker_is_cancelled(rs)) {
        worker_reap_cancelled_request(ctx, it);
        continue;
    }

    try {
        const size_t n = item.num_tokens;
        if (n == 0 || n > step_buf_.max_tokens) {
            throw std::runtime_error(
                "Q4EngineBackend: prefill chunk size exceeds pre-allocated limit");
        }
        ctx.host_tokens.resize(n);
        ctx.host_positions.resize(n);
        ctx.host_positions_i32.resize(n);
        ctx.host_seq_ids.assign(n, 0);
        ctx.host_visible_blocks.resize(n);
        int32_t max_vis = 1;
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = item.start_pos + i;
            ctx.host_tokens[i] = static_cast<int64_t>(rs->req.prompt_ids[pos]);
            ctx.host_positions[i] = static_cast<int64_t>(pos);
            ctx.host_positions_i32[i] = static_cast<int32_t>(pos);
            const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
            ctx.host_visible_blocks[i] = vis;
            max_vis = std::max(max_vis, vis);
        }
        const int32_t seq_len = static_cast<int32_t>(item.start_pos + n);
        stage_step_metadata(ctx.host_tokens, ctx.host_positions, ctx.host_positions_i32,
                            ctx.host_seq_ids, rs->state_slot, seq_len, ctx.host_visible_blocks,
                            rs->pages, rs->has_valid_state, /*use_graph_bucket_1=*/false);

        q4::PleTable::History next_prior = rs->ple_prior;
        EngineSamplingOptions step_sampling = rs->base_sampling;
        if (step_sampling.temperature > 0.0f && item.is_last_prefill_chunk) {
            step_sampling.uniform_u = rs->rng.next_uniform();
        }

        EngineForwardInputs fin{};
        fin.token_ids = step_buf_.token_ids.get();
        fin.positions = step_buf_.positions.get();
        fin.positions_i32 = step_buf_.positions_i32.get();
        fin.seq_ids = step_buf_.seq_ids.get();
        fin.state_indices = step_buf_.state_indices.get();
        fin.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
        if (n > 64u) {
            fin.chunk_offsets = step_buf_.chunk_offsets.get();
            fin.total_chunks = static_cast<int>((n + 63u) / 64u);
        }
        fin.seq_lens = step_buf_.seq_lens.get();
        fin.visible_blocks = step_buf_.visible_blocks.get();
        fin.block_table = step_buf_.block_table.get();
        fin.has_initial_states = step_buf_.has_initial_states.get();
        if (item.is_last_prefill_chunk) worker_stage_penalties(*rs, fin, false);
        fin.host_tokens_for_ple = ctx.host_tokens;
        fin.ple_prior = rs->ple_prior;
        fin.ple_next_prior = &next_prior;
        fin.num_seqs = 1;
        fin.total_tokens = static_cast<int>(n);
        fin.max_prefill_seq_len = static_cast<int>(n);
        fin.max_pages = static_cast<int>(std::max<size_t>(rs->pages.size(), 1u));
        fin.max_visible_blocks = max_vis;
        fin.sampling = step_sampling;
        if (!item.is_last_prefill_chunk) {
            fin.num_emit_seqs = 0;
            fin.emit_token_indices = nullptr;
        }

        EngineForwardOutputs fout{};
        fout.out_token_ids =
            item.is_last_prefill_chunk ? step_buf_.out_token_ids.get() : nullptr;
        if (step_buf_.prompt_hidden.get() && item.is_last_prefill_chunk && rs->req.commit_to_cache) {
            fout.out_prompt_hidden = step_buf_.prompt_hidden.get() + rs->state_slot * kHidden;
        }
        const bool use_mtp_prefill = should_use_mtp_prefill(
            cfg_.mtp_depth, engine_->mtp_enabled(), rs->penalties_active);
        if (use_mtp_prefill) {
            fout.out_multi_hidden = engine_->mtp_last_multi_hidden_buf();
        }
        const bool use_dflash_prefill =
            engine_->dflash_runtime_ready() &&
            (ctx.active_map.size() <= engine_->dflash_max_batch_size() ||
             rs->req.commit_to_cache);
        int dflash_capture_len = 0;
        if (use_dflash_prefill) {
            dflash_capture_len = static_cast<int>(
                std::min<size_t>(n, kEngineDFlash2SlidingWindow));
            fout.out_dflash_aux = engine_->dflash_prefill_aux_buf();
            fout.dflash_aux_row_offset = static_cast<int>(n) - dflash_capture_len;
        }

        engine_->forward_prefill(fin, fout);
        rs->ple_prior = next_prior;
        ple_histories_[rs->sid] = rs->ple_prior;
        if (use_dflash_prefill && dflash_capture_len > 0) {
            const int commit_start =
                static_cast<int>(item.start_pos + n) - dflash_capture_len;
            engine_->dflash_commit_prefill_kv(
                static_cast<int>(rs->state_slot), commit_start, dflash_capture_len);
            if (rs->dflash_kv_len != static_cast<size_t>(commit_start)) {
                rs->dflash_kv_valid_start = static_cast<size_t>(commit_start);
            }
            rs->dflash_kv_len = item.start_pos + n;
            dflash_slot_kv_meta_[rs->state_slot] = {
                rs->dflash_kv_len, rs->dflash_kv_valid_start};
        } else if (engine_->dflash_enabled()) {
            rs->has_dflash_drafts = false;
            rs->dflash_num_drafts = 0;
            rs->dflash_kv_len = item.start_pos + n;
            rs->dflash_kv_valid_start = item.start_pos + n;
            dflash_slot_kv_meta_[rs->state_slot] = {
                rs->dflash_kv_len, rs->dflash_kv_valid_start};
        }
        rs->has_valid_state = true;
        rs->summary.last_cuda_graph_bucket = 0;
        {
            std::lock_guard<std::mutex> lock(mu_);
            metrics_.prefill_tokens_total += n;
            record_graph_bucket_locked(0);
        }

        std::string pool_err;
        const std::span<const int32_t> prompt_chunk(
            rs->req.prompt_ids.data() + item.start_pos, n);
        if (item.is_last_prefill_chunk) {
            rs->prefill_done = true;
            const int32_t first_tok =
                read_first_output_token(/*from_graph_bucket_1=*/false);
            rs->pending_tok = first_tok;
            if (!pool.commit_tokens(rs->sid, prompt_chunk, rs->pending_tok, &pool_err)) {
                throw std::runtime_error(
                    "Q4EngineBackend: commit prompt failed: " + pool_err);
            }
            bool alive = true;
            if (rs->req.max_tokens > 0) {
                alive = worker_push_token(rs, first_tok, rs->req.prompt_ids.size(), false);
            }
            const bool is_eos = (rs->req.max_tokens > 0 && worker_is_stop_token(rs, first_tok));
            const bool finished = !alive || rs->emitted >= rs->req.max_tokens || is_eos;
            if (use_mtp_prefill && !finished) {
                const int draft_steps =
                    static_cast<int>(std::min<size_t>(cfg_.mtp_depth, kMaxMtpDepth));
                for (size_t i = 0; i + 1u < n; ++i) {
                    host_buf_.mtp_draft_token_ids.get()[i] =
                        static_cast<int64_t>(rs->req.prompt_ids[item.start_pos + i + 1u]);
                }
                host_buf_.mtp_draft_token_ids.get()[n - 1u] = static_cast<int64_t>(first_tok);
                cudaStream_t s = engine_->primary_stream();
                const bool drafted_tree = worker_try_tree_mtp_draft_b1(ctx,
                    rs,
                    std::span<const int64_t>(host_buf_.mtp_draft_token_ids.get(), n),
                    item.start_pos,
                    engine_->mtp_last_multi_hidden_buf(),
                    draft_steps,
                    max_vis);
                if (!drafted_tree) {
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(),
                                             host_buf_.mtp_draft_token_ids.get(),
                                             n * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, s));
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
                    ms.multi_hidden_in = engine_->mtp_last_multi_hidden_buf();
                    ms.num_seqs = 1;
                    ms.total_tokens = static_cast<int>(n);
                    ms.max_pages =
                        static_cast<int>(std::max<size_t>(rs->pages.size(), 1u));
                    ms.max_visible_blocks = max_vis;
                    ms.draft_steps = draft_steps;
                    ms.is_2d_mrope = false;

                    Q4Engine::MtpDraftBatchOutputs mout{};
                    mout.draft_tokens =
                        draft_steps > 0 ? step_buf_.mtp_draft_out.get() : nullptr;
                    engine_->mtp_sync_and_draft(ms, mout);
                    mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                    if (draft_steps > 0) {
                        Q4_CHECK(cudaMemcpyAsync(
                            host_buf_.mtp_draft_out.get(), step_buf_.mtp_draft_out.get(),
                            static_cast<size_t>(draft_steps) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, s));
                        worker_sync_stream_profiled(s);
                        std::copy_n(host_buf_.mtp_draft_out.get(),
                                    static_cast<size_t>(draft_steps),
                                    rs->mtp_drafts.data());
                        rs->num_drafts = draft_steps;
                        rs->has_mtp_drafts = true;
                        rs->has_tree_drafts = false;
                        rs->draft_from_ngram = false;
                        rs->draft_source = DraftSource::None;
                    }
                }
                if (draft_steps > 0) {
                    rs->adaptive_depth.reset_for_mode(draft_steps,
                                                      /*is_stochastic=*/!rs->use_greedy);
                    rs->ngram_index.reset(rs->req.prompt_ids);
                    rs->ngram_index.append(first_tok);
                    worker_ensure_spec_drafter(ctx, rs, rs->req.prompt_ids, first_tok);
                    if (cfg_.enable_cuda_graphs) {
                        const bool is_stoch = !rs->use_greedy;
                        const int tk = is_stoch
                                           ? ((rs->base_sampling.temperature <= 0.0f)
                                                  ? 1
                                                  : rs->base_sampling.top_k)
                                           : 0;
                        engine_->precapture_b1_mtp_graphs_if_needed(is_stoch, tk);
                        mtp_b1_verify_bt_key_ = BlockTableLaneKey{};
                        mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                    }
                }
            }
            if (is_eos && alive) {
                rs->summary.finish_reason = "stop";
            }
            worker_maybe_snapshot_prompt_tail(pool, rs, finished,
                fout.out_prompt_hidden ? PromptCapture::Single : PromptCapture::None);
            if (use_dflash_prefill && !finished &&
                is_dflash_sampling_eligible(rs->use_greedy,
                                            rs->base_sampling.temperature,
                                            rs->base_sampling.top_k,
                                            rs->penalties_active) &&
                (rs->req.max_tokens - rs->emitted) >= 2u &&
                ctx.active_map.size() <= engine_->dflash_max_batch_size()) {
                const int cfg_blk = static_cast<int>(engine_->dflash_block_size());
                const bool single_ragged_ok =
                    ctx.dflash_ragged_kb_env && ctx.active_map.size() <= 4u && cfg_blk >= 2 &&
                    (rs->use_greedy ||
                     static_cast<int>(ctx.active_map.size()) * cfg_blk <= kLmHeadMaxBatchM);
                const int blk = single_ragged_ok
                                    ? cfg_blk
                                    : select_dflash_initial_block_size(
                                          cfg_blk, ctx.active_map.size(), ctx.dflash_b2_blk8_env);
                const int K = blk - 1;
                if (ctx.df_hybrid_spec_active) {
                    worker_ensure_spec_drafter(ctx, rs, rs->req.prompt_ids, first_tok);
                }
                rs->dflash_adaptive.reset(cfg_blk, ctx.df_adaptive_cfg);
                int spec_blk = 0;
                if (worker_try_hybrid_spec_dflash_draft(ctx,
                        rs, blk, /*allow_downsize_to_4=*/(ctx.active_map.size() == 1u),
                        spec_blk)) {
                    // An exact suffix or tool match skips the initial neural draft.
                    dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
                    dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
                } else {
                    std::array<double, kEngineDFlash2MaxDraftLen> sel_u{};
                    if (!rs->use_greedy) {
                        for (int d = 0; d < K; ++d) {
                            sel_u[static_cast<size_t>(d)] = rs->rng.next_uniform();
                        }
                    }
                    float exp_acc = -1.0f;
                    const int init_req_k =
                        rs->use_greedy
                            ? 0
                            : ((rs->base_sampling.temperature <= 0.0f) ? 1 : rs->base_sampling.top_k);
                    const bool b1_prewarmed_shape =
                        (blk == 4 || blk == 8) &&
                        ((rs->dflash_kv_len + static_cast<size_t>(blk)) / 4u <= 512u) &&
                        (rs->use_greedy ||
                         (rs->base_sampling.temperature > 0.0f &&
                          init_req_k >= 1 && init_req_k <= 20));
                    const bool async_b1_init =
                        (ctx.active_map.size() == 1u) && cfg_.enable_cuda_graphs &&
                        cfg_.prewarm_small_graphs && !engine_->stage_profile_enabled() &&
                        b1_prewarmed_shape &&
                        engine_->dflash_b1_graphs_ready(blk, !rs->use_greedy, init_req_k,
                                                        /*vis_tier=*/0);
                    worker_flush_pending_dflash_draft(ctx);
                    if (async_b1_init) {
                        // Launch initial graphed draft asynchronously on primary_stream_;
                        // Step 1 verify consumes dflash_draft_tokens_dev_ directly (zero sync/bubble!).
                        engine_->dflash_draft_initial(
                            static_cast<int>(rs->state_slot),
                            static_cast<int>(rs->dflash_kv_len),
                            static_cast<int>(rs->dflash_kv_valid_start),
                            first_tok, blk, rs->use_greedy,
                            rs->use_greedy ? 0.0f : rs->base_sampling.temperature,
                            rs->use_greedy ? nullptr : sel_u.data(),
                            /*host_out_drafts=*/nullptr,
                            rs->use_greedy ? 1.0f : rs->base_sampling.top_p,
                            /*host_out_expected_accept=*/nullptr);
                        ctx.pending_dflash.active = true;
                        ctx.pending_dflash.draft_k = K;
                        ctx.pending_dflash.bucket_b = 1;
                        ctx.pending_dflash.count = 1u;
                        ctx.pending_dflash.reqs[0] = rs;
                        ctx.pending_dflash.device_lanes[0] = 0;
                        rs->dflash_last_expected_accept = -1.0f;
                    } else {
                        // Launch initial draft (sync to host so B>1 paths have drafts ready).
                        engine_->dflash_draft_initial(
                            static_cast<int>(rs->state_slot),
                            static_cast<int>(rs->dflash_kv_len),
                            static_cast<int>(rs->dflash_kv_valid_start),
                            first_tok, blk, rs->use_greedy,
                            rs->use_greedy ? 0.0f : rs->base_sampling.temperature,
                            rs->use_greedy ? nullptr : sel_u.data(),
                            rs->dflash_drafts.data(),
                            rs->use_greedy ? 1.0f : rs->base_sampling.top_p,
                            &exp_acc);
                        rs->dflash_last_expected_accept = exp_acc;
                    }
                    rs->has_dflash_drafts = true;
                    rs->dflash_num_drafts = K;
                    rs->draft_from_ngram = false;
                    rs->draft_source = DraftSource::None;
                    dflash_b1_verify_bt_key_ = BlockTableLaneKey{};
                    dflash_batch_verify_bt_keys_.fill(BlockTableLaneKey{});
                }
            }
            ctx.sched.on_step_complete(rs->request_id, n, rs->req.max_tokens > 0 ? 1 : 0,
                                   finished);
            if (finished) {
                ctx.active_map.erase(rs->request_id);
                worker_finalize_request(ctx, rs, !alive);
            }
        } else {
            if (!pool.commit_tokens(rs->sid, prompt_chunk, std::nullopt, &pool_err)) {
                throw std::runtime_error(
                    "Q4EngineBackend: commit prefill chunk failed: " + pool_err);
            }
            if (use_mtp_prefill) {
                for (size_t i = 0; i + 1u < n; ++i) {
                    host_buf_.mtp_draft_token_ids.get()[i] =
                        static_cast<int64_t>(rs->req.prompt_ids[item.start_pos + i + 1u]);
                }
                host_buf_.mtp_draft_token_ids.get()[n - 1u] =
                    static_cast<int64_t>(rs->req.prompt_ids[item.start_pos + n]);
                cudaStream_t s = engine_->primary_stream();
                Q4_CHECK(cudaMemcpyAsync(step_buf_.mtp_draft_token_ids.get(),
                                         host_buf_.mtp_draft_token_ids.get(),
                                         n * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, s));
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
                ms.multi_hidden_in = engine_->mtp_last_multi_hidden_buf();
                ms.num_seqs = 1;
                ms.total_tokens = static_cast<int>(n);
                ms.max_pages = static_cast<int>(std::max<size_t>(rs->pages.size(), 1u));
                ms.max_visible_blocks = max_vis;
                ms.draft_steps = 0;
                ms.is_2d_mrope = false;

                Q4Engine::MtpDraftBatchOutputs mout{};
                mout.draft_tokens = nullptr;
                engine_->mtp_sync_and_draft(ms, mout);
                mtp_b1_draft_bt_key_ = BlockTableLaneKey{};
                rs->num_drafts = 0;
                rs->has_mtp_drafts = false;
            }
            // Ensure async H2D PLE staging DMA completes before the next chunk overwrites pinned host memory.
            worker_sync_stream_profiled(engine_->primary_stream());
            ctx.sched.on_step_complete(rs->request_id, n, 0, false);
        }
    } catch (...) {
        ctx.active_map.erase(rs->request_id);
        ctx.sched.cancel(rs->request_id);
        worker_finalize_request(ctx, rs, false, std::current_exception());
    }
}
}

void Q4EngineBackend::worker_run_ar_decode_step(WorkerContext& ctx, size_t df_total_live_b) {
    SessionPool& pool = engine_->sessions();
// Partition decode items into Path B1 (greedy CUDA Graph), Path B2 (unified
// greedy+stochastic penalty-free CUDA Graph + fast batched sampler), and Path C (eager).
// When both greedy and stochastic penalty-free lanes coexist in a decode step,
// unify them into 1 forward pass (exact argmax for temp<=0 lanes) to avoid 2x weight reads!
ctx.graph_reqs.clear();
ctx.graph_items.clear();
ctx.stoch_graph_reqs.clear();
ctx.stoch_graph_items.clear();
ctx.eager_reqs.clear();
ctx.eager_items.clear();
bool any_stoch_graph_lane = false;
if (ctx.unify_mixed_temp_env && cfg_.enable_cuda_graphs) {
    for (const auto& item : ctx.decode_items) {
        auto it = ctx.active_map.find(item.request_id);
        if (it == ctx.active_map.end()) continue;
        const auto& rs = it->second;
        if (!rs->penalties_active && !rs->use_greedy &&
            rs->base_sampling.temperature > 0.0f) {
            any_stoch_graph_lane = true;
            break;
        }
    }
}
const bool unify_mixed_temp = ctx.unify_mixed_temp_env && any_stoch_graph_lane;
for (const auto& item : ctx.decode_items) {
    auto it = ctx.active_map.find(item.request_id);
    if (it == ctx.active_map.end()) continue;
    const auto& rs = it->second;
    if (worker_is_cancelled(rs)) {
        worker_reap_cancelled_request(ctx, it);
        continue;
    }
    const DecodeRoute route = classify_decode_route(
        cfg_.enable_cuda_graphs, rs->use_greedy, rs->penalties_active, unify_mixed_temp);
    if (route == DecodeRoute::GreedyGraph) {
        ctx.graph_reqs.push_back(rs);
        ctx.graph_items.push_back(item);
    } else if (route == DecodeRoute::StochasticGraph) {
        ctx.stoch_graph_reqs.push_back(rs);
        ctx.stoch_graph_items.push_back(item);
    } else {
        ctx.eager_reqs.push_back(rs);
        ctx.eager_items.push_back(item);
    }
}

// Path B: Batched CUDA Graph Decode (B = 1..max_batch_size).
// Preserve the padded fallback when the smaller graph cannot be captured.
auto prepare_ar_graph = [&](size_t active, size_t& padded, auto ensure) {
    if (compact_ar_bucket(engine_cfg_, active) && !engine_->stage_profile_enabled() &&
        ensure(active)) {
        padded = active;
        return true;
    }
    return padded > 0 && ensure(padded);
};
auto dflash_wants_warm_subbatch =
    [&](const std::vector<std::shared_ptr<RequestState>>& reqs, size_t sub_pad_b) -> bool {
    if (!engine_->dflash_runtime_ready()) return false;
    bool any_commit = false;
    bool any_rem1 = false;
    for (const auto& rs : reqs) {
        if (rs->req.commit_to_cache) any_commit = true;
        const size_t rem =
            rs->emitted < rs->req.max_tokens ? rs->req.max_tokens - rs->emitted : 0u;
        if (rem <= 1u) any_rem1 = true;
    }
    return should_warm_dflash_fallback_decode(
        true, df_total_live_b, sub_pad_b, any_commit, any_rem1);
};

if (!ctx.graph_reqs.empty()) {
    const size_t B = ctx.graph_reqs.size();
    size_t B_pad =
        select_decode_graph_bucket(B, engine_cfg_.cuda_graph_buckets);
    size_t max_vis_blocks = 0u;
    for (const auto& rs : ctx.graph_reqs) {
        max_vis_blocks = std::max(max_vis_blocks, (rs->next_decode_pos + 1u) / 4u);
    }
    const auto visibility = ar_vis_tier_enabled()
        ? DecodeVisibility::select(max_vis_blocks, engine_cfg_.intermediate_decode_graphs)
        : DecodeVisibility{};
    if (prepare_ar_graph(B, B_pad, [&](size_t rows) {
            return ensure_decode_graph_bucket_locked(rows, visibility);
        })) {
        try {
            const auto* gb = engine_->bucket_buffers(B_pad);
            if (gb == nullptr) {
                throw std::runtime_error(
                    "Q4EngineBackend: missing CUDA Graph bucket buffers");
            }
            cudaStream_t s = engine_->primary_stream();
            const bool df_warm_b1 = dflash_wants_warm_subbatch(ctx.graph_reqs, B_pad);
            if (df_warm_b1) {
                ctx.df_warm_slots.resize(B);
                ctx.df_warm_pos.resize(B);
                for (size_t lane = 0; lane < B; ++lane) {
                    ctx.df_warm_slots[lane] = static_cast<int32_t>(ctx.graph_reqs[lane]->state_slot);
                    ctx.df_warm_pos[lane] = static_cast<int32_t>(ctx.graph_reqs[lane]->next_decode_pos);
                }
            }
            if (B == 1u && B_pad == 1u) {
                // Ultra-low-latency direct B=1 bucket path using pinned host buffers
                // and dirty-only block_table H2D staging.
                const auto& rs = ctx.graph_reqs[0];
                if (!rs->pending_tok.has_value()) {
                    throw std::runtime_error(
                        "Q4EngineBackend: missing pending token for decode");
                }
                const int32_t in_tok = *rs->pending_tok;
                const size_t pos = rs->next_decode_pos;
                auto& staged = bucket_staged_lanes_[1];
                const BlockTableLaneKey key{rs->sid, rs->pages.size()};
                if (staged.size() != 1u || !(staged[0] == key)) {
                    std::fill_n(host_buf_.block_table.get(), ctx.max_pages_geom, 0);
                    const size_t copy_pages = std::min(rs->pages.size(), ctx.max_pages_geom);
                    if (copy_pages > 0) {
                        std::copy_n(rs->pages.data(), copy_pages, host_buf_.block_table.get());
                    }
                    Q4_CHECK(cudaMemcpyAsync(gb->block_table, host_buf_.block_table.get(),
                                             ctx.max_pages_geom * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    staged.assign(1u, key);
                }
                q4::PleTable::History next_prior = {rs->ple_prior[1],
                                                    static_cast<int64_t>(in_tok)};
                if (engine_->can_stage_decode_graph_meta_fast(1u)) {
                    Q4Engine::DecodeGraphLaneMeta lane{};
                    lane.token_id = static_cast<int64_t>(in_tok);
                    lane.position = static_cast<int64_t>(pos);
                    lane.ple_prior_0 = rs->ple_prior[0];
                    lane.ple_prior_1 = rs->ple_prior[1];
                    lane.position_i32 = static_cast<int32_t>(pos);
                    lane.state_index = static_cast<int32_t>(rs->state_slot);
                    lane.seq_len = static_cast<int32_t>(pos + 1u);
                    lane.visible_blocks = static_cast<int32_t>((pos + 1u) / 4u);
                    lane.has_initial_state = 1u;
                    engine_->stage_decode_graph_meta_and_ple_async(
                        1u, std::span<const Q4Engine::DecodeGraphLaneMeta>(&lane, 1u));
                } else {
                    host_buf_.token_ids.get()[0] = static_cast<int64_t>(in_tok);
                    host_buf_.positions.get()[0] = static_cast<int64_t>(pos);
                    host_buf_.positions_i32.get()[0] = static_cast<int32_t>(pos);
                    host_buf_.state_indices.get()[0] = static_cast<int32_t>(rs->state_slot);
                    host_buf_.seq_lens.get()[0] = static_cast<int32_t>(pos + 1u);
                    host_buf_.visible_blocks.get()[0] = static_cast<int32_t>((pos + 1u) / 4u);
                    host_buf_.has_initial_states.get()[0] = 1u;

                    Q4_CHECK(cudaMemcpyAsync(gb->token_ids, host_buf_.token_ids.get(),
                                             sizeof(int64_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions, host_buf_.positions.get(),
                                             sizeof(int64_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions_i32, host_buf_.positions_i32.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->state_indices, host_buf_.state_indices.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->seq_lens, host_buf_.seq_lens.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->visible_blocks, host_buf_.visible_blocks.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->has_initial_states,
                                             host_buf_.has_initial_states.get(), sizeof(uint8_t),
                                             cudaMemcpyHostToDevice, s));

                    engine_->stage_ple_async(
                        std::span<const int64_t>(host_buf_.token_ids.get(), 1u),
                        rs->ple_prior, next_prior);
                }
                if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
                    engine_->run_decode_bucket_eager_profiled(1, /*greedy=*/true);
                } else {
                    engine_->launch_decode_graph(1, visibility);
                }
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), gb->out_token_ids,
                                         sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                if (df_warm_b1) {
                    engine_->dflash_commit_decode_fallback_kv(ctx.df_warm_slots, ctx.df_warm_pos);
                }
                worker_sync_stream_profiled(s);
                ctx.next_ple_priors.assign(1, next_prior);
            } else {
                // Batched pinned H2D staging for active lanes [0..B-1] +
                // pad_session_ [B..B_pad-1], with dirty-only block_table H2D copies.
                auto& staged = bucket_staged_lanes_[B_pad];
                if (staged.size() != B_pad) {
                    staged.assign(B_pad, BlockTableLaneKey{});
                }
                ctx.ple_priors.assign(B_pad, q4::PleTable::initial);
                ctx.next_ple_priors.resize(B_pad);

                size_t dirty_run_start = B_pad;
                auto flush_dirty_bt = [&](size_t run_end) {
                    if (dirty_run_start < run_end) {
                        const size_t offset = dirty_run_start * ctx.max_pages_geom;
                        const size_t elems = (run_end - dirty_run_start) * ctx.max_pages_geom;
                        Q4_CHECK(cudaMemcpyAsync(gb->block_table + offset,
                                                 host_buf_.block_table.get() + offset,
                                                 elems * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, s));
                        dirty_run_start = B_pad;
                    }
                };

                for (size_t lane = 0; lane < B_pad; ++lane) {
                    host_buf_.seq_ids.get()[lane] = static_cast<int32_t>(lane);
                    host_buf_.cu_seqlens_q.get()[lane] = static_cast<int32_t>(lane);
                    if (lane < B) {
                        const auto& rs = ctx.graph_reqs[lane];
                        if (!rs->pending_tok.has_value()) {
                            throw std::runtime_error(
                                "Q4EngineBackend: missing pending token for decode");
                        }
                        const int32_t in_tok = *rs->pending_tok;
                        const size_t pos = rs->next_decode_pos;
                        host_buf_.token_ids.get()[lane] = static_cast<int64_t>(in_tok);
                        host_buf_.positions.get()[lane] = static_cast<int64_t>(pos);
                        host_buf_.positions_i32.get()[lane] = static_cast<int32_t>(pos);
                        host_buf_.state_indices.get()[lane] = static_cast<int32_t>(rs->state_slot);
                        host_buf_.seq_lens.get()[lane] = static_cast<int32_t>(pos + 1u);
                        host_buf_.visible_blocks.get()[lane] =
                            static_cast<int32_t>((pos + 1u) / 4u);
                        host_buf_.has_initial_states.get()[lane] = 1u;
                        ctx.ple_priors[lane] = rs->ple_prior;
                        const BlockTableLaneKey key{rs->sid, rs->pages.size()};
                        if (!(staged[lane] == key)) {
                            int32_t* row = host_buf_.block_table.get() + lane * ctx.max_pages_geom;
                            std::fill_n(row, ctx.max_pages_geom, 0);
                            const size_t copy_pages =
                                std::min(rs->pages.size(), ctx.max_pages_geom);
                            if (copy_pages > 0) {
                                std::copy_n(rs->pages.data(), copy_pages, row);
                            }
                            staged[lane] = key;
                            if (dirty_run_start == B_pad) dirty_run_start = lane;
                        } else {
                            flush_dirty_bt(lane);
                        }
                    } else {
                        host_buf_.token_ids.get()[lane] = 0;
                        host_buf_.positions.get()[lane] = 0;
                        host_buf_.positions_i32.get()[lane] = 0;
                        host_buf_.state_indices.get()[lane] =
                            static_cast<int32_t>(pad_state_slot_);
                        host_buf_.seq_lens.get()[lane] = 1;
                        host_buf_.visible_blocks.get()[lane] = 0;
                        host_buf_.has_initial_states.get()[lane] = 0u;
                        const BlockTableLaneKey key{pad_session_id_, size_t{1}};
                        if (!(staged[lane] == key)) {
                            int32_t* row = host_buf_.block_table.get() + lane * ctx.max_pages_geom;
                            std::fill_n(row, ctx.max_pages_geom, 0);
                            row[0] = static_cast<int32_t>(pad_page_id_);
                            staged[lane] = key;
                            if (dirty_run_start == B_pad) dirty_run_start = lane;
                        } else {
                            flush_dirty_bt(lane);
                        }
                    }
                }
                flush_dirty_bt(B_pad);
                host_buf_.cu_seqlens_q.get()[B_pad] = static_cast<int32_t>(B_pad);

                if (engine_->can_stage_decode_graph_meta_fast(B_pad)) {
                    std::array<Q4Engine::DecodeGraphLaneMeta,
                               Q4Engine::kDecodeGraphMetaMaxBatch>
                        fast_lanes{};
                    for (size_t lane = 0; lane < B_pad; ++lane) {
                        fast_lanes[lane].token_id = host_buf_.token_ids.get()[lane];
                        fast_lanes[lane].position = host_buf_.positions.get()[lane];
                        fast_lanes[lane].ple_prior_0 = ctx.ple_priors[lane][0];
                        fast_lanes[lane].ple_prior_1 = ctx.ple_priors[lane][1];
                        fast_lanes[lane].position_i32 = host_buf_.positions_i32.get()[lane];
                        fast_lanes[lane].state_index = host_buf_.state_indices.get()[lane];
                        fast_lanes[lane].seq_len = host_buf_.seq_lens.get()[lane];
                        fast_lanes[lane].visible_blocks = host_buf_.visible_blocks.get()[lane];
                        fast_lanes[lane].has_initial_state =
                            host_buf_.has_initial_states.get()[lane];
                        ctx.next_ple_priors[lane] = {ctx.ple_priors[lane][1],
                                                 host_buf_.token_ids.get()[lane]};
                    }
                    engine_->stage_decode_graph_meta_and_ple_async(
                        B_pad, std::span<const Q4Engine::DecodeGraphLaneMeta>(
                                   fast_lanes.data(), B_pad));
                } else {
                    Q4_CHECK(cudaMemcpyAsync(gb->token_ids, host_buf_.token_ids.get(),
                                             B_pad * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions, host_buf_.positions.get(),
                                             B_pad * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions_i32, host_buf_.positions_i32.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->state_indices, host_buf_.state_indices.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->seq_lens, host_buf_.seq_lens.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->visible_blocks, host_buf_.visible_blocks.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->has_initial_states,
                                             host_buf_.has_initial_states.get(),
                                             B_pad * sizeof(uint8_t),
                                             cudaMemcpyHostToDevice, s));
                    engine_->stage_ple_async(
                        std::span<const int64_t>(host_buf_.token_ids.get(), B_pad),
                        {}, ctx.ple_priors, ctx.next_ple_priors);
                }
                if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
                    engine_->run_decode_bucket_eager_profiled(B_pad, /*greedy=*/true);
                } else {
                    engine_->launch_decode_graph(B_pad, visibility);
                }
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), gb->out_token_ids,
                                         B * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, s));
                if (df_warm_b1) {
                    engine_->dflash_commit_decode_fallback_kv(ctx.df_warm_slots, ctx.df_warm_pos);
                }
                worker_sync_stream_profiled(s);
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                metrics_.decode_tokens_total += B;
                record_graph_bucket_locked(B_pad);
            }

            std::string pool_err;
            for (size_t lane = 0; lane < B; ++lane) {
                const auto& rs = ctx.graph_reqs[lane];
                try {
                    const int32_t in_tok = *rs->pending_tok;
                    const int32_t next_tok = host_buf_.out_token_ids.get()[lane];
                    const size_t step_pos = rs->next_decode_pos;
                    rs->ple_prior = ctx.next_ple_priors[lane];
                    ple_histories_[rs->sid] = rs->ple_prior;
                    rs->has_mtp_drafts = false;
                    rs->num_drafts = 0;
                    if (engine_->dflash_enabled()) {
                        rs->has_dflash_drafts = false;
                        rs->dflash_num_drafts = 0;
                        if (df_warm_b1) {
                            if (rs->dflash_kv_len != step_pos) {
                                rs->dflash_kv_valid_start = step_pos;
                            }
                            rs->dflash_kv_len = step_pos + 1u;
                        } else {
                            rs->dflash_kv_valid_start = step_pos + 1u;
                            rs->dflash_kv_len = step_pos + 1u;
                        }
                        dflash_slot_kv_meta_[rs->state_slot] = {
                            rs->dflash_kv_len, rs->dflash_kv_valid_start};
                    }
                    ++rs->next_decode_pos;
                    ++rs->summary.scheduler_steps;
                    rs->summary.last_cuda_graph_bucket = B_pad;

                    rs->pending_tok = next_tok;
                    const std::span<const int32_t> computed_tok(&in_tok, 1);
                    if (!pool.commit_tokens(rs->sid, computed_tok, rs->pending_tok,
                                            &pool_err)) {
                        throw std::runtime_error(
                            "Q4EngineBackend: commit decode token failed: " + pool_err);
                    }

                    const bool alive = worker_push_token(rs, next_tok, rs->next_decode_pos, false);
                    const bool is_eos = worker_is_stop_token(rs, next_tok);
                    const bool finished =
                        !alive || rs->emitted >= rs->req.max_tokens || is_eos;
                    if (rs->spec_drafter && !finished) {
                        rs->spec_drafter->append_token(next_tok);
                    }
                    // Async pre-arm blk=4 probe on last bypass step (solitary B=1).
                    if (B == 1u && df_warm_b1 && !finished &&
                        engine_->dflash_runtime_ready() &&
                        rs->dflash_adaptive.is_probing() &&
                        is_dflash_sampling_eligible(rs->use_greedy,
                                                    rs->base_sampling.temperature,
                                                    rs->base_sampling.top_k,
                                                    rs->penalties_active) &&
                        (rs->req.max_tokens - rs->emitted) >= 2u &&
                        (rs->next_decode_pos + 4u) <= cfg_.max_seq_len &&
                        rs->dflash_kv_len == rs->next_decode_pos &&
                        rs->dflash_kv_len > rs->dflash_kv_valid_start) {
                        int spec_blk = 0;
                        if (worker_try_hybrid_spec_dflash_draft(ctx,
                                rs, 4, /*allow_downsize_to_4=*/false, spec_blk)) {
                            // Exact suffix/tool match pre-armed for probe step!
                        } else {
                            const int vis_tier =
                                ((rs->dflash_kv_len + 4u) / 4u <= 512u) ? 0 : 1;
                            const int probe_tree_mode =
                                ((ctx.active_map.size() == 1u) && !rs->penalties_active &&
                                 engine_->dflash_tree_b1_supported())
                                    ? dflash_tree_mode(/*stochastic=*/false)
                                    : 0;
                            const bool want_tree_probe = (probe_tree_mode > 0);
                            const bool probe_tree_ready =
                                want_tree_probe && cfg_.enable_cuda_graphs &&
                                !engine_->stage_profile_enabled() &&
                                ((probe_tree_mode == 3)
                                     ? engine_->dflash_router3_b1_graphs_ready(
                                           /*is_stochastic=*/false, /*top_k=*/0, vis_tier)
                                     : engine_->dflash_tree_b1_graphs_ready(
                                           4, /*is_stochastic=*/false, /*top_k=*/0,
                                           vis_tier));
                            if (probe_tree_ready) {
                                worker_flush_pending_dflash_draft(ctx);
                                engine_->dflash_draft_initial_tree_b1(
                                    static_cast<int>(rs->state_slot),
                                    static_cast<int>(rs->dflash_kv_len),
                                    static_cast<int>(rs->dflash_kv_valid_start),
                                    next_tok, 4, /*greedy=*/true,
                                    0.0f, nullptr, nullptr,
                                    /*host_out_drafts_a=*/nullptr,
                                    /*host_out_drafts_b=*/nullptr,
                                    1.0f, /*host_out_expected_accept=*/nullptr);
                                ctx.pending_dflash.reset();
                                ctx.pending_dflash.active = true;
                                ctx.pending_dflash.is_tree = true;
                                ctx.pending_dflash.is_router3 = (probe_tree_mode == 3);
                                ctx.pending_dflash.draft_k = 3;
                                ctx.pending_dflash.bucket_b = 1;
                                ctx.pending_dflash.count = 1u;
                                ctx.pending_dflash.reqs[0] = rs;
                                ctx.pending_dflash.device_lanes[0] = 0;
                                rs->has_dflash_drafts = true;
                                rs->has_dflash_tree_drafts = true;
                                rs->dflash_num_drafts = 3;
                                rs->draft_from_ngram = false;
                                rs->draft_source = DraftSource::None;
                                rs->dflash_last_expected_accept = -1.0f;
                                rs->dflash_router3_metrics_valid = false;
                            } else if (!want_tree_probe &&
                                       cfg_.enable_cuda_graphs &&
                                       !engine_->stage_profile_enabled() &&
                                       engine_->dflash_b1_graphs_ready(
                                           4, /*is_stochastic=*/false, /*top_k=*/0,
                                           vis_tier)) {
                                worker_flush_pending_dflash_draft(ctx);
                                engine_->dflash_draft_initial(
                                    static_cast<int>(rs->state_slot),
                                    static_cast<int>(rs->dflash_kv_len),
                                    static_cast<int>(rs->dflash_kv_valid_start),
                                    next_tok, 4, /*greedy=*/true,
                                    0.0f, nullptr, /*host_out_drafts=*/nullptr,
                                    1.0f, /*host_out_expected_accept=*/nullptr);
                                ctx.pending_dflash.reset();
                                ctx.pending_dflash.active = true;
                                ctx.pending_dflash.is_tree = false;
                                ctx.pending_dflash.draft_k = 3;
                                ctx.pending_dflash.bucket_b = 1;
                                ctx.pending_dflash.count = 1u;
                                ctx.pending_dflash.reqs[0] = rs;
                                ctx.pending_dflash.device_lanes[0] = 0;
                                rs->has_dflash_drafts = true;
                                rs->has_dflash_tree_drafts = false;
                                rs->dflash_num_drafts = 3;
                                rs->draft_from_ngram = false;
                                rs->draft_source = DraftSource::None;
                                rs->dflash_last_expected_accept = -1.0f;
                            }
                        }
                    }
                    if (is_eos && alive) {
                        rs->summary.finish_reason = "stop";
                    }
                    ctx.sched.on_step_complete(rs->request_id, 1, 1, finished);
                    if (finished) {
                        ctx.active_map.erase(rs->request_id);
                        worker_finalize_request(ctx, rs, !alive);
                    }
                } catch (...) {
                    ctx.active_map.erase(rs->request_id);
                    ctx.sched.cancel(rs->request_id);
                    worker_finalize_request(ctx, rs, false, std::current_exception());
                }
            }
        } catch (...) {
            bucket_staged_lanes_.erase(B_pad);
            const auto err = std::current_exception();
            for (const auto& rs : ctx.graph_reqs) {
                if (ctx.active_map.erase(rs->request_id) > 0) {
                    ctx.sched.cancel(rs->request_id);
                    worker_finalize_request(ctx, rs, false, err);
                }
            }
        }
    } else {
        for (size_t i = 0; i < ctx.graph_reqs.size(); ++i) {
            ctx.eager_reqs.push_back(std::move(ctx.graph_reqs[i]));
            ctx.eager_items.push_back(ctx.graph_items[i]);
        }
    }
}

// Path B2: Batched Stochastic Penalty-Free CUDA Graph Decode (B = 1..max_batch_size):
// - B_pad <= 32 and all lanes have temp <= 0 or 1 <= top_k <= 64: fused Top-K CUDA Graph
//   (ZERO [B, 248320] logits DRAM write/read!) + launch_sample_from_topk_f32_batched.
// - Otherwise: full logits CUDA Graph + fast SM120 batched sampler.
if (!ctx.stoch_graph_reqs.empty()) {
    const size_t B = ctx.stoch_graph_reqs.size();
    size_t B_pad =
        select_decode_graph_bucket(B, engine_cfg_.cuda_graph_buckets);
    bool all_fast_topk = (B_pad > 0 && B_pad <= 32u);
    int max_active_topk = 1;
    for (size_t lane = 0; all_fast_topk && lane < B; ++lane) {
        const auto& rs = ctx.stoch_graph_reqs[lane];
        if (!rs->use_greedy && rs->base_sampling.temperature > 0.0f) {
            if (rs->base_sampling.top_k <= 0 || rs->base_sampling.top_k > 64) {
                all_fast_topk = false;
            } else if (rs->base_sampling.top_k > max_active_topk) {
                max_active_topk = rs->base_sampling.top_k;
            }
        }
    }
    size_t max_vis_blocks = 0u;
    for (const auto& rs : ctx.stoch_graph_reqs) {
        max_vis_blocks = std::max(max_vis_blocks, (rs->next_decode_pos + 1u) / 4u);
    }
    const auto visibility = ar_vis_tier_enabled()
        ? DecodeVisibility::select(max_vis_blocks, engine_cfg_.intermediate_decode_graphs)
        : DecodeVisibility{};
    const bool use_topk_graph = all_fast_topk && prepare_ar_graph(B, B_pad, [&](size_t rows) {
        return ensure_decode_topk_graph_bucket_locked(rows, max_active_topk, visibility);
    });
    if (B_pad > 0 &&
        (use_topk_graph || ensure_decode_logits_graph_bucket_locked(B_pad, visibility))) {
        try {
            const auto* gb = engine_->bucket_buffers(B_pad);
            if (gb == nullptr) {
                throw std::runtime_error(
                    "Q4EngineBackend: missing CUDA Graph bucket buffers");
            }
            cudaStream_t s = engine_->primary_stream();
            const bool df_warm_b2 = dflash_wants_warm_subbatch(ctx.stoch_graph_reqs, B_pad);
            if (df_warm_b2) {
                ctx.df_warm_slots.resize(B);
                ctx.df_warm_pos.resize(B);
                for (size_t lane = 0; lane < B; ++lane) {
                    ctx.df_warm_slots[lane] =
                        static_cast<int32_t>(ctx.stoch_graph_reqs[lane]->state_slot);
                    ctx.df_warm_pos[lane] =
                        static_cast<int32_t>(ctx.stoch_graph_reqs[lane]->next_decode_pos);
                }
            }

            ctx.stoch_temps.resize(B);
            ctx.stoch_top_ks.resize(B);
            ctx.stoch_top_ps.resize(B);
            ctx.stoch_u_sample.resize(B);
            for (size_t lane = 0; lane < B; ++lane) {
                const auto& rs = ctx.stoch_graph_reqs[lane];
                if (rs->use_greedy || rs->base_sampling.temperature <= 0.0f) {
                    // Exact argmax lane unified inside stochastic top-k/logits graph.
                    ctx.stoch_temps[lane] = 0.0f;
                    ctx.stoch_top_ks[lane] = 0;
                    ctx.stoch_top_ps[lane] = 1.0f;
                    ctx.stoch_u_sample[lane] = 0.0;
                } else {
                    ctx.stoch_temps[lane] = rs->base_sampling.temperature;
                    ctx.stoch_top_ks[lane] = rs->base_sampling.top_k;
                    ctx.stoch_top_ps[lane] = rs->base_sampling.top_p;
                    ctx.stoch_u_sample[lane] = rs->rng.next_uniform();
                }
            }

            if (B == 1u && B_pad == 1u) {
                const auto& rs = ctx.stoch_graph_reqs[0];
                if (!rs->pending_tok.has_value()) {
                    throw std::runtime_error(
                        "Q4EngineBackend: missing pending token for decode");
                }
                const int32_t in_tok = *rs->pending_tok;
                const size_t pos = rs->next_decode_pos;
                auto& staged = bucket_staged_lanes_[1];
                const BlockTableLaneKey key{rs->sid, rs->pages.size()};
                if (staged.size() != 1u || !(staged[0] == key)) {
                    std::fill_n(host_buf_.block_table.get(), ctx.max_pages_geom, 0);
                    const size_t copy_pages = std::min(rs->pages.size(), ctx.max_pages_geom);
                    if (copy_pages > 0) {
                        std::copy_n(rs->pages.data(), copy_pages, host_buf_.block_table.get());
                    }
                    Q4_CHECK(cudaMemcpyAsync(gb->block_table, host_buf_.block_table.get(),
                                             ctx.max_pages_geom * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    staged.assign(1u, key);
                }

                q4::PleTable::History next_prior = {rs->ple_prior[1],
                                                    static_cast<int64_t>(in_tok)};
                if (engine_->can_stage_decode_graph_meta_fast(1u)) {
                    Q4Engine::DecodeGraphLaneMeta lane{};
                    lane.token_id = static_cast<int64_t>(in_tok);
                    lane.position = static_cast<int64_t>(pos);
                    lane.ple_prior_0 = rs->ple_prior[0];
                    lane.ple_prior_1 = rs->ple_prior[1];
                    lane.position_i32 = static_cast<int32_t>(pos);
                    lane.state_index = static_cast<int32_t>(rs->state_slot);
                    lane.seq_len = static_cast<int32_t>(pos + 1u);
                    lane.visible_blocks = static_cast<int32_t>((pos + 1u) / 4u);
                    lane.has_initial_state = 1u;
                    engine_->stage_decode_graph_meta_and_ple_async(
                        1u, std::span<const Q4Engine::DecodeGraphLaneMeta>(&lane, 1u));
                } else {
                    host_buf_.token_ids.get()[0] = static_cast<int64_t>(in_tok);
                    host_buf_.positions.get()[0] = static_cast<int64_t>(pos);
                    host_buf_.positions_i32.get()[0] = static_cast<int32_t>(pos);
                    host_buf_.state_indices.get()[0] = static_cast<int32_t>(rs->state_slot);
                    host_buf_.seq_lens.get()[0] = static_cast<int32_t>(pos + 1u);
                    host_buf_.visible_blocks.get()[0] = static_cast<int32_t>((pos + 1u) / 4u);
                    host_buf_.has_initial_states.get()[0] = 1u;

                    Q4_CHECK(cudaMemcpyAsync(gb->token_ids, host_buf_.token_ids.get(),
                                             sizeof(int64_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions, host_buf_.positions.get(),
                                             sizeof(int64_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions_i32, host_buf_.positions_i32.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->state_indices, host_buf_.state_indices.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->seq_lens, host_buf_.seq_lens.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->visible_blocks, host_buf_.visible_blocks.get(),
                                             sizeof(int32_t), cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->has_initial_states,
                                             host_buf_.has_initial_states.get(), sizeof(uint8_t),
                                             cudaMemcpyHostToDevice, s));

                    engine_->stage_ple_async(
                        std::span<const int64_t>(host_buf_.token_ids.get(), 1u),
                        rs->ple_prior, next_prior);
                }
                if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
                    engine_->run_decode_bucket_eager_profiled(
                        1, /*greedy=*/false, 1,
                        ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                        ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data());
                } else if (use_topk_graph) {
                    engine_->launch_decode_topk_graph_and_sample(
                        1, 1, ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                        ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(), visibility);
                } else {
                    engine_->launch_decode_logits_graph_and_sample(
                        1, 1, ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                        ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(), visibility);
                }
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), gb->out_token_ids,
                                         sizeof(int32_t), cudaMemcpyDeviceToHost, s));
                if (df_warm_b2) {
                    engine_->dflash_commit_decode_fallback_kv(ctx.df_warm_slots, ctx.df_warm_pos);
                }
                worker_sync_stream_profiled(s);
                ctx.next_ple_priors.assign(1, next_prior);
            } else {
                auto& staged = bucket_staged_lanes_[B_pad];
                if (staged.size() != B_pad) {
                    staged.assign(B_pad, BlockTableLaneKey{});
                }
                ctx.ple_priors.assign(B_pad, q4::PleTable::initial);
                ctx.next_ple_priors.resize(B_pad);

                size_t dirty_run_start = B_pad;
                auto flush_dirty_bt = [&](size_t run_end) {
                    if (dirty_run_start < run_end) {
                        const size_t offset = dirty_run_start * ctx.max_pages_geom;
                        const size_t elems = (run_end - dirty_run_start) * ctx.max_pages_geom;
                        Q4_CHECK(cudaMemcpyAsync(gb->block_table + offset,
                                                 host_buf_.block_table.get() + offset,
                                                 elems * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, s));
                        dirty_run_start = B_pad;
                    }
                };

                for (size_t lane = 0; lane < B_pad; ++lane) {
                    host_buf_.seq_ids.get()[lane] = static_cast<int32_t>(lane);
                    host_buf_.cu_seqlens_q.get()[lane] = static_cast<int32_t>(lane);
                    if (lane < B) {
                        const auto& rs = ctx.stoch_graph_reqs[lane];
                        if (!rs->pending_tok.has_value()) {
                            throw std::runtime_error(
                                "Q4EngineBackend: missing pending token for decode");
                        }
                        const int32_t in_tok = *rs->pending_tok;
                        const size_t pos = rs->next_decode_pos;
                        host_buf_.token_ids.get()[lane] = static_cast<int64_t>(in_tok);
                        host_buf_.positions.get()[lane] = static_cast<int64_t>(pos);
                        host_buf_.positions_i32.get()[lane] = static_cast<int32_t>(pos);
                        host_buf_.state_indices.get()[lane] = static_cast<int32_t>(rs->state_slot);
                        host_buf_.seq_lens.get()[lane] = static_cast<int32_t>(pos + 1u);
                        host_buf_.visible_blocks.get()[lane] =
                            static_cast<int32_t>((pos + 1u) / 4u);
                        host_buf_.has_initial_states.get()[lane] = 1u;
                        ctx.ple_priors[lane] = rs->ple_prior;
                        const BlockTableLaneKey key{rs->sid, rs->pages.size()};
                        if (!(staged[lane] == key)) {
                            int32_t* row = host_buf_.block_table.get() + lane * ctx.max_pages_geom;
                            std::fill_n(row, ctx.max_pages_geom, 0);
                            const size_t copy_pages =
                                std::min(rs->pages.size(), ctx.max_pages_geom);
                            if (copy_pages > 0) {
                                std::copy_n(rs->pages.data(), copy_pages, row);
                            }
                            staged[lane] = key;
                            if (dirty_run_start == B_pad) dirty_run_start = lane;
                        } else {
                            flush_dirty_bt(lane);
                        }
                    } else {
                        host_buf_.token_ids.get()[lane] = 0;
                        host_buf_.positions.get()[lane] = 0;
                        host_buf_.positions_i32.get()[lane] = 0;
                        host_buf_.state_indices.get()[lane] =
                            static_cast<int32_t>(pad_state_slot_);
                        host_buf_.seq_lens.get()[lane] = 1;
                        host_buf_.visible_blocks.get()[lane] = 0;
                        host_buf_.has_initial_states.get()[lane] = 0u;
                        const BlockTableLaneKey key{pad_session_id_, size_t{1}};
                        if (!(staged[lane] == key)) {
                            int32_t* row = host_buf_.block_table.get() + lane * ctx.max_pages_geom;
                            std::fill_n(row, ctx.max_pages_geom, 0);
                            row[0] = static_cast<int32_t>(pad_page_id_);
                            staged[lane] = key;
                            if (dirty_run_start == B_pad) dirty_run_start = lane;
                        } else {
                            flush_dirty_bt(lane);
                        }
                    }
                }
                flush_dirty_bt(B_pad);
                host_buf_.cu_seqlens_q.get()[B_pad] = static_cast<int32_t>(B_pad);

                if (engine_->can_stage_decode_graph_meta_fast(B_pad)) {
                    std::array<Q4Engine::DecodeGraphLaneMeta,
                               Q4Engine::kDecodeGraphMetaMaxBatch>
                        fast_lanes{};
                    for (size_t lane = 0; lane < B_pad; ++lane) {
                        fast_lanes[lane].token_id = host_buf_.token_ids.get()[lane];
                        fast_lanes[lane].position = host_buf_.positions.get()[lane];
                        fast_lanes[lane].ple_prior_0 = ctx.ple_priors[lane][0];
                        fast_lanes[lane].ple_prior_1 = ctx.ple_priors[lane][1];
                        fast_lanes[lane].position_i32 = host_buf_.positions_i32.get()[lane];
                        fast_lanes[lane].state_index = host_buf_.state_indices.get()[lane];
                        fast_lanes[lane].seq_len = host_buf_.seq_lens.get()[lane];
                        fast_lanes[lane].visible_blocks = host_buf_.visible_blocks.get()[lane];
                        fast_lanes[lane].has_initial_state =
                            host_buf_.has_initial_states.get()[lane];
                        ctx.next_ple_priors[lane] = {ctx.ple_priors[lane][1],
                                                 host_buf_.token_ids.get()[lane]};
                    }
                    engine_->stage_decode_graph_meta_and_ple_async(
                        B_pad, std::span<const Q4Engine::DecodeGraphLaneMeta>(
                                   fast_lanes.data(), B_pad));
                } else {
                    Q4_CHECK(cudaMemcpyAsync(gb->token_ids, host_buf_.token_ids.get(),
                                             B_pad * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions, host_buf_.positions.get(),
                                             B_pad * sizeof(int64_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->positions_i32, host_buf_.positions_i32.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->state_indices, host_buf_.state_indices.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->seq_lens, host_buf_.seq_lens.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->visible_blocks, host_buf_.visible_blocks.get(),
                                             B_pad * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, s));
                    Q4_CHECK(cudaMemcpyAsync(gb->has_initial_states,
                                             host_buf_.has_initial_states.get(),
                                             B_pad * sizeof(uint8_t),
                                             cudaMemcpyHostToDevice, s));
                    engine_->stage_ple_async(
                        std::span<const int64_t>(host_buf_.token_ids.get(), B_pad),
                        {}, ctx.ple_priors, ctx.next_ple_priors);
                }
                if (__builtin_expect(engine_->stage_profile_enabled(), 0)) {
                    engine_->run_decode_bucket_eager_profiled(
                        B_pad, /*greedy=*/false, static_cast<int>(B),
                        ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                        ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data());
                } else if (use_topk_graph) {
                    engine_->launch_decode_topk_graph_and_sample(
                        B_pad, static_cast<int>(B),
                        ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                        ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(), visibility);
                } else {
                    engine_->launch_decode_logits_graph_and_sample(
                        B_pad, static_cast<int>(B),
                        ctx.stoch_temps.data(), ctx.stoch_top_ks.data(),
                        ctx.stoch_top_ps.data(), ctx.stoch_u_sample.data(), visibility);
                }
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), gb->out_token_ids,
                                         B * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, s));
                if (df_warm_b2) {
                    engine_->dflash_commit_decode_fallback_kv(ctx.df_warm_slots, ctx.df_warm_pos);
                }
                worker_sync_stream_profiled(s);
            }

            {
                std::lock_guard<std::mutex> lock(mu_);
                metrics_.decode_tokens_total += B;
                record_graph_bucket_locked(B_pad);
            }

            std::string pool_err;
            for (size_t lane = 0; lane < B; ++lane) {
                const auto& rs = ctx.stoch_graph_reqs[lane];
                try {
                    const int32_t in_tok = *rs->pending_tok;
                    const int32_t next_tok = host_buf_.out_token_ids.get()[lane];
                    const size_t step_pos = rs->next_decode_pos;
                    rs->ple_prior = ctx.next_ple_priors[lane];
                    ple_histories_[rs->sid] = rs->ple_prior;
                    rs->has_mtp_drafts = false;
                    rs->num_drafts = 0;
                    if (engine_->dflash_enabled()) {
                        rs->has_dflash_drafts = false;
                        rs->dflash_num_drafts = 0;
                        if (df_warm_b2) {
                            if (rs->dflash_kv_len != step_pos) {
                                rs->dflash_kv_valid_start = step_pos;
                            }
                            rs->dflash_kv_len = step_pos + 1u;
                        } else {
                            rs->dflash_kv_valid_start = step_pos + 1u;
                            rs->dflash_kv_len = step_pos + 1u;
                        }
                        dflash_slot_kv_meta_[rs->state_slot] = {
                            rs->dflash_kv_len, rs->dflash_kv_valid_start};
                    }
                    ++rs->next_decode_pos;
                    ++rs->summary.scheduler_steps;
                    rs->summary.last_cuda_graph_bucket = B_pad;

                    rs->pending_tok = next_tok;
                    const std::span<const int32_t> computed_tok(&in_tok, 1);
                    if (!pool.commit_tokens(rs->sid, computed_tok, rs->pending_tok,
                                            &pool_err)) {
                        throw std::runtime_error(
                            "Q4EngineBackend: commit decode token failed: " + pool_err);
                    }

                    const bool alive = worker_push_token(rs, next_tok, rs->next_decode_pos, false);
                    const bool is_eos = worker_is_stop_token(rs, next_tok);
                    const bool finished =
                        !alive || rs->emitted >= rs->req.max_tokens || is_eos;
                    if (rs->spec_drafter && !finished) {
                        rs->spec_drafter->append_token(next_tok);
                    }
                    // Async pre-arm blk=4 probe on last bypass step (solitary B=1 stochastic).
                    if (B == 1u && df_warm_b2 && !finished &&
                        engine_->dflash_runtime_ready() &&
                        rs->dflash_adaptive.is_probing() &&
                        is_dflash_sampling_eligible(rs->use_greedy,
                                                    rs->base_sampling.temperature,
                                                    rs->base_sampling.top_k,
                                                    rs->penalties_active) &&
                        (rs->req.max_tokens - rs->emitted) >= 2u &&
                        (rs->next_decode_pos + 4u) <= cfg_.max_seq_len &&
                        rs->dflash_kv_len == rs->next_decode_pos &&
                        rs->dflash_kv_len > rs->dflash_kv_valid_start) {
                        int spec_blk = 0;
                        if (worker_try_hybrid_spec_dflash_draft(ctx,
                                rs, 4, /*allow_downsize_to_4=*/false, spec_blk)) {
                            // Exact suffix/tool match pre-armed for probe step!
                        } else {
                            const int req_k =
                                (rs->base_sampling.temperature <= 0.0f)
                                    ? 1
                                    : rs->base_sampling.top_k;
                            const int vis_tier =
                                ((rs->dflash_kv_len + 4u) / 4u <= 512u) ? 0 : 1;
                            const int probe_tree_mode =
                                ((ctx.active_map.size() == 1u) && !rs->penalties_active &&
                                 engine_->dflash_tree_b1_supported())
                                    ? dflash_tree_mode(/*stochastic=*/true)
                                    : 0;
                            const bool want_tree_probe = (probe_tree_mode > 0);
                            const bool probe_tree_ready =
                                want_tree_probe && cfg_.enable_cuda_graphs &&
                                !engine_->stage_profile_enabled() &&
                                ((probe_tree_mode == 3)
                                     ? engine_->dflash_router3_b1_graphs_ready(
                                           /*is_stochastic=*/true, req_k, vis_tier)
                                     : engine_->dflash_tree_b1_graphs_ready(
                                           4, /*is_stochastic=*/true, req_k, vis_tier));
                            if (probe_tree_ready) {
                                std::array<double, kEngineDFlash2MaxDraftLen> sel_u_a{};
                                std::array<double, kEngineDFlash2MaxDraftLen> sel_u_b{};
                                for (int d = 0; d < 3; ++d) {
                                    sel_u_a[static_cast<size_t>(d)] = rs->rng.next_uniform();
                                    sel_u_b[static_cast<size_t>(d)] = rs->rng.next_uniform();
                                }
                                worker_flush_pending_dflash_draft(ctx);
                                engine_->dflash_draft_initial_tree_b1(
                                    static_cast<int>(rs->state_slot),
                                    static_cast<int>(rs->dflash_kv_len),
                                    static_cast<int>(rs->dflash_kv_valid_start),
                                    next_tok, 4, /*greedy=*/false,
                                    rs->base_sampling.temperature,
                                    sel_u_a.data(), sel_u_b.data(),
                                    /*host_out_drafts_a=*/nullptr,
                                    /*host_out_drafts_b=*/nullptr,
                                    rs->base_sampling.top_p,
                                    /*host_out_expected_accept=*/nullptr);
                                ctx.pending_dflash.reset();
                                ctx.pending_dflash.active = true;
                                ctx.pending_dflash.is_tree = true;
                                ctx.pending_dflash.is_router3 = (probe_tree_mode == 3);
                                ctx.pending_dflash.draft_k = 3;
                                ctx.pending_dflash.bucket_b = 1;
                                ctx.pending_dflash.count = 1u;
                                ctx.pending_dflash.reqs[0] = rs;
                                ctx.pending_dflash.device_lanes[0] = 0;
                                rs->has_dflash_drafts = true;
                                rs->has_dflash_tree_drafts = true;
                                rs->dflash_num_drafts = 3;
                                rs->draft_from_ngram = false;
                                rs->draft_source = DraftSource::None;
                                rs->dflash_last_expected_accept = -1.0f;
                                rs->dflash_router3_metrics_valid = false;
                            } else if (!want_tree_probe &&
                                       cfg_.enable_cuda_graphs &&
                                       !engine_->stage_profile_enabled() &&
                                       engine_->dflash_b1_graphs_ready(
                                           4, /*is_stochastic=*/true, req_k, vis_tier)) {
                                std::array<double, kEngineDFlash2MaxDraftLen> sel_u{};
                                for (int d = 0; d < 3; ++d) {
                                    sel_u[static_cast<size_t>(d)] = rs->rng.next_uniform();
                                }
                                worker_flush_pending_dflash_draft(ctx);
                                engine_->dflash_draft_initial(
                                    static_cast<int>(rs->state_slot),
                                    static_cast<int>(rs->dflash_kv_len),
                                    static_cast<int>(rs->dflash_kv_valid_start),
                                    next_tok, 4, /*greedy=*/false,
                                    rs->base_sampling.temperature, sel_u.data(),
                                    /*host_out_drafts=*/nullptr,
                                    rs->base_sampling.top_p,
                                    /*host_out_expected_accept=*/nullptr);
                                ctx.pending_dflash.reset();
                                ctx.pending_dflash.active = true;
                                ctx.pending_dflash.is_tree = false;
                                ctx.pending_dflash.draft_k = 3;
                                ctx.pending_dflash.bucket_b = 1;
                                ctx.pending_dflash.count = 1u;
                                ctx.pending_dflash.reqs[0] = rs;
                                ctx.pending_dflash.device_lanes[0] = 0;
                                rs->has_dflash_drafts = true;
                                rs->has_dflash_tree_drafts = false;
                                rs->dflash_num_drafts = 3;
                                rs->draft_from_ngram = false;
                                rs->draft_source = DraftSource::None;
                                rs->dflash_last_expected_accept = -1.0f;
                            }
                        }
                    }
                    if (is_eos && alive) {
                        rs->summary.finish_reason = "stop";
                    }
                    ctx.sched.on_step_complete(rs->request_id, 1, 1, finished);
                    if (finished) {
                        ctx.active_map.erase(rs->request_id);
                        worker_finalize_request(ctx, rs, !alive);
                    }
                } catch (...) {
                    ctx.active_map.erase(rs->request_id);
                    ctx.sched.cancel(rs->request_id);
                    worker_finalize_request(ctx, rs, false, std::current_exception());
                }
            }
        } catch (...) {
            bucket_staged_lanes_.erase(B_pad);
            const auto err = std::current_exception();
            for (const auto& rs : ctx.stoch_graph_reqs) {
                if (ctx.active_map.erase(rs->request_id) > 0) {
                    ctx.sched.cancel(rs->request_id);
                    worker_finalize_request(ctx, rs, false, err);
                }
            }
        }
    } else {
        for (size_t i = 0; i < ctx.stoch_graph_reqs.size(); ++i) {
            ctx.eager_reqs.push_back(std::move(ctx.stoch_graph_reqs[i]));
            ctx.eager_items.push_back(ctx.stoch_graph_items[i]);
        }
    }
}

// Path C: history-aware single-request sampling or eager decode fallback.
for (size_t i = 0; i < ctx.eager_reqs.size(); ++i) {
    const auto& rs = ctx.eager_reqs[i];
    ++rs->summary.scheduler_steps;
    try {
        if (!rs->pending_tok.has_value()) {
            throw std::runtime_error("Q4EngineBackend: missing pending token for decode");
        }
        const int32_t in_tok = *rs->pending_tok;
        const size_t pos = rs->next_decode_pos;
        ctx.host_tokens.assign(1, static_cast<int64_t>(in_tok));
        ctx.host_positions.assign(1, static_cast<int64_t>(pos));
        ctx.host_positions_i32.assign(1, static_cast<int32_t>(pos));
        ctx.host_seq_ids.assign(1, 0);
        const int32_t vis = static_cast<int32_t>((pos + 1u) / 4u);
        ctx.host_visible_blocks.assign(1, vis);
        const int32_t seq_len = static_cast<int32_t>(pos + 1u);

        const auto visibility = ar_vis_tier_enabled()
            ? DecodeVisibility::select(static_cast<size_t>(vis),
                                       engine_cfg_.intermediate_decode_graphs)
            : DecodeVisibility{};
        const bool use_graph = rs->penalties_active && ctx.penalty_graph_enabled &&
            !engine_->stage_profile_enabled() &&
            ensure_decode_logits_graph_bucket_locked(1, visibility);
        if (use_graph) {
            // This path stages the full table, invalidating the dirty-lane cache.
            bucket_staged_lanes_.erase(1);
        }
        stage_step_metadata(ctx.host_tokens, ctx.host_positions, ctx.host_positions_i32,
                            ctx.host_seq_ids, rs->state_slot, seq_len, ctx.host_visible_blocks,
                            rs->pages, /*has_initial_state=*/true, use_graph);

        EngineSamplingOptions step_sampling = rs->base_sampling;
        if (step_sampling.temperature > 0.0f) {
            step_sampling.uniform_u = rs->rng.next_uniform();
        }
        q4::PleTable::History next_prior = rs->ple_prior;
        EngineForwardInputs fin{};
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
        worker_stage_penalties(*rs, fin, true);
        fin.host_tokens_for_ple = ctx.host_tokens;
        fin.ple_prior = rs->ple_prior;
        fin.ple_next_prior = &next_prior;
        fin.num_seqs = 1;
        fin.total_tokens = 1;
        fin.max_pages = static_cast<int>(std::max<size_t>(rs->pages.size(), 1u));
        fin.max_visible_blocks = std::max(1, vis);
        fin.sampling = step_sampling;

        EngineForwardOutputs fout{};
        fout.out_token_ids = step_buf_.out_token_ids.get();
        const size_t eager_rem =
            rs->emitted < rs->req.max_tokens ? rs->req.max_tokens - rs->emitted : 0u;
        const bool df_warm_c = should_warm_dflash_fallback_decode(
            engine_->dflash_runtime_ready(), df_total_live_b, 1u,
            rs->req.commit_to_cache, eager_rem <= 1u);
        if (df_warm_c) {
            fout.out_dflash_aux = engine_->dflash_decode_fallback_aux_buf();
            fout.dflash_aux_row_offset = 0;
        }

        if (use_graph) {
            engine_->stage_ple_async(ctx.host_tokens, rs->ple_prior, next_prior);
            engine_->launch_decode_penalty_graph(fin, fout.out_token_ids, visibility);
        } else {
            engine_->forward_decode(fin, fout);
        }
        if (df_warm_c) {
            ctx.df_warm_slots.assign(1, static_cast<int32_t>(rs->state_slot));
            ctx.df_warm_pos.assign(1, static_cast<int32_t>(pos));
            engine_->dflash_commit_decode_fallback_kv(ctx.df_warm_slots, ctx.df_warm_pos);
        }
        const int32_t next_tok = read_first_output_token(/*from_graph_bucket_1=*/false);
        rs->ple_prior = next_prior;
        ple_histories_[rs->sid] = rs->ple_prior;
        rs->has_mtp_drafts = false;
        rs->num_drafts = 0;
        if (engine_->dflash_enabled()) {
            rs->has_dflash_drafts = false;
            rs->dflash_num_drafts = 0;
            if (df_warm_c) {
                if (rs->dflash_kv_len != pos) {
                    rs->dflash_kv_valid_start = pos;
                }
                rs->dflash_kv_len = pos + 1u;
            } else {
                rs->dflash_kv_valid_start = pos + 1u;
                rs->dflash_kv_len = pos + 1u;
            }
            dflash_slot_kv_meta_[rs->state_slot] = {
                rs->dflash_kv_len, rs->dflash_kv_valid_start};
        }
        ++rs->next_decode_pos;
        rs->summary.last_cuda_graph_bucket = use_graph ? 1u : 0u;
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.decode_tokens_total;
            record_graph_bucket_locked(rs->summary.last_cuda_graph_bucket);
        }

        std::string pool_err;
        rs->pending_tok = next_tok;
        const std::span<const int32_t> computed_tok(&in_tok, 1);
        if (!pool.commit_tokens(rs->sid, computed_tok, rs->pending_tok, &pool_err)) {
            throw std::runtime_error(
                "Q4EngineBackend: commit decode token failed: " + pool_err);
        }

        const bool alive = worker_push_token(rs, next_tok, rs->next_decode_pos, false);
        const bool is_eos = worker_is_stop_token(rs, next_tok);
        const bool finished = !alive || rs->emitted >= rs->req.max_tokens || is_eos;
        if (rs->spec_drafter && !finished) {
            rs->spec_drafter->append_token(next_tok);
        }
        if (is_eos && alive) {
            rs->summary.finish_reason = "stop";
        }
        ctx.sched.on_step_complete(rs->request_id, 1, 1, finished);
        if (finished) {
            ctx.active_map.erase(rs->request_id);
            worker_finalize_request(ctx, rs, !alive);
        }
    } catch (...) {
        ctx.active_map.erase(rs->request_id);
        ctx.sched.cancel(rs->request_id);
        worker_finalize_request(ctx, rs, false, std::current_exception());
    }
}
}

void Q4EngineBackend::start_worker(bool prewarm) {
    // Construct the scheduler synchronously so allocation errors reach the reload caller.
    auto ctx = std::make_unique<WorkerContext>(cfg_, engine_cfg_, step_buf_);
    std::lock_guard<std::mutex> lock(mu_);
    delivery_ready_ = false;
    worker_busy_ = true;
    stop_ = false;
    try {
        worker_ = std::thread([this, ctx = std::move(ctx), prewarm] {
            worker_loop(*ctx, prewarm);
        });
    } catch (...) {
        worker_busy_ = false;
        stop_ = true;
        throw;
    }
}

void Q4EngineBackend::worker_loop(WorkerContext& ctx, bool prewarm) {
    try {
    if (prewarm && cfg_.prewarm_small_graphs && cfg_.enable_cuda_graphs) {
        for (size_t b : kPrewarmSmallGraphBuckets) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (stop_) {
                    break;
                }
            }
            if (b > cfg_.max_batch_size || b > engine_cfg_.max_batch_size) {
                continue;
            }
            if (select_decode_graph_bucket(b, engine_cfg_.cuda_graph_buckets) != b) {
                continue;
            }
            (void)ensure_decode_graph_bucket_locked(b, ar_vis_tier_enabled());
        }
        if (cfg_.dflash_enabled() && engine_->dflash_runtime_ready()) {
            try {
                engine_->prewarm_dflash_b1_graphs();
            } catch (...) {
                // Best-effort prewarm; lazy capture still runs on first request if needed.
            }
        }
    }

    while (true) {
        // 1. Wait when idle or draining for reset_session_cache().
        ctx.to_admit.clear();
        bool stopping = false;
        bool resetting = false;
        {
            std::unique_lock<std::mutex> lock(mu_);
            while (true) {
                const bool discard_cache = stop_ || reset_waiters_ > 0;
                if (delivery_ready_ || (discard_cache && !ctx.pending_deliveries.empty())) {
                    delivery_ready_ = false;
                    worker_busy_ = true;
                    lock.unlock();
                    worker_drain_deliveries(ctx, discard_cache);
                    lock.lock();
                    continue;
                }
                if (stop_ && incoming_queue_.empty() && ctx.pending_admissions.empty() &&
                    ctx.active_map.empty()) {
                    worker_busy_ = false;
                    active_count_ = 0;
                    metrics_.scheduler_stats = ctx.sched.stats();
                    idle_cv_.notify_all();
                    return;
                }
                if (!stop_ && pause_waiters_ > 0) {
                    worker_paused_ = true;
                    worker_busy_ = false;
                    active_count_ = ctx.active_map.size() + ctx.pending_admissions.size() + ctx.pending_deliveries.size();
                    idle_cv_.notify_all();
                    cv_.wait(lock, [&]() { return pause_waiters_ == 0 || stop_; });
                    worker_paused_ = false;
                    continue;
                }
                if (!stop_ && reset_waiters_ > 0 && ctx.active_map.empty() && ctx.pending_admissions.empty()) {
                    worker_busy_ = false;
                    active_count_ = 0;
                    metrics_.scheduler_stats = ctx.sched.stats();
                    idle_cv_.notify_all();
                    cv_.wait(lock, [&]() { return reset_waiters_ == 0 || stop_; });
                    if (!stop_) {
                        ctx.sched.reset();
                        metrics_.scheduler_stats = ctx.sched.stats();
                    }
                    continue;
                }
                if (stop_ && ctx.active_map.empty() &&
                    (!incoming_queue_.empty() || !ctx.pending_admissions.empty())) {
                    // Fail any unstarted requests on shutdown.
                    while (!incoming_queue_.empty()) {
                        ctx.pending_admissions.push_back(std::move(incoming_queue_.front()));
                        incoming_queue_.pop_front();
                    }
                    ctx.to_admit = std::move(ctx.pending_admissions);
                    ctx.pending_admissions.clear();
                    stopping = true;
                    worker_busy_ = true;
                    break;
                }
                if (!incoming_queue_.empty() && reset_waiters_ == 0 && !stop_) {
                    // 从空闲唤醒时短暂合并同时到达的多个请求，使同时放行的并发批（如 B=2、B=4）
                    // 进入同一次批处理预填充，避免因对端线程进入 generate() 前被操作系统短暂挂起
                    // 而被拆成 1+1 或 1+3 多批运行。
                    if (ctx.active_map.empty() && ctx.pending_admissions.empty() &&
                        incoming_queue_.size() < ctx.max_batch) {
                        bool has_inflight =
                            inflight_enqueues_.load(std::memory_order_acquire) > 0u;
                        if (!has_inflight && incoming_queue_.size() == 1u && ctx.max_batch > 1u) {
                            constexpr auto kInitialBurstGrace = std::chrono::microseconds(40);
                            cv_.wait_until(
                                lock, std::chrono::steady_clock::now() + kInitialBurstGrace,
                                [&]() {
                                    return stop_ || reset_waiters_ > 0 || pause_waiters_ > 0 ||
                                           incoming_queue_.size() >= 2u ||
                                           inflight_enqueues_.load(std::memory_order_acquire) > 0u;
                                });
                            has_inflight =
                                inflight_enqueues_.load(std::memory_order_acquire) > 0u;
                        }
                        if (!stop_ && reset_waiters_ == 0 && pause_waiters_ == 0 &&
                            (has_inflight || incoming_queue_.size() >= 2u)) {
                            constexpr auto kQuietWindow = std::chrono::microseconds(120);
                            constexpr auto kMaxCoalesce = std::chrono::microseconds(600);
                            const auto t_cap = std::chrono::steady_clock::now() + kMaxCoalesce;
                            while (!stop_ && reset_waiters_ == 0 && pause_waiters_ == 0 &&
                                   incoming_queue_.size() < ctx.max_batch) {
                                const size_t prev_q = incoming_queue_.size();
                                const bool still_inflight =
                                    inflight_enqueues_.load(std::memory_order_acquire) > 0u;
                                const auto now = std::chrono::steady_clock::now();
                                if (now >= t_cap) {
                                    break;
                                }
                                const auto wait_until_tp = std::min(t_cap, now + kQuietWindow);
                                cv_.wait_until(lock, wait_until_tp, [&]() {
                                    return stop_ || reset_waiters_ > 0 || pause_waiters_ > 0 ||
                                           incoming_queue_.size() > prev_q ||
                                           (still_inflight &&
                                            inflight_enqueues_.load(std::memory_order_acquire) == 0u);
                                });
                                if (incoming_queue_.size() == prev_q &&
                                    inflight_enqueues_.load(std::memory_order_acquire) == 0u) {
                                    break;
                                }
                            }
                        }
                    }
                    // 把已到达的请求全部取出放进待准入队列，统一做前缀匹配排序、合并与水位检查。
                    while (!incoming_queue_.empty()) {
                        ctx.pending_admissions.push_back(std::move(incoming_queue_.front()));
                        incoming_queue_.pop_front();
                    }
                    stopping = stop_;
                    resetting = (reset_waiters_ > 0);
                    worker_busy_ = true;
                    break;
                }
                if (!ctx.active_map.empty() || !ctx.pending_admissions.empty()) {
                    stopping = stop_;
                    resetting = (reset_waiters_ > 0);
                    worker_busy_ = true;
                    break;
                }
                worker_busy_ = false;
                active_count_ = ctx.pending_deliveries.size();
                metrics_.scheduler_stats = ctx.sched.stats();
                idle_cv_.notify_all();
                cv_.wait(lock, [&]() {
                    return stop_ || delivery_ready_ || reset_waiters_ > 0 || pause_waiters_ > 0 ||
                           !incoming_queue_.empty();
                });
            }
        }

        // Handle shutdown drain of unstarted requests.
        if (stopping && ctx.active_map.empty() && (!ctx.to_admit.empty() || !ctx.pending_admissions.empty())) {
            worker_flush_all_pending_mtp_drafts(ctx);
            const auto err = std::make_exception_ptr(
                std::runtime_error("Q4EngineBackend shutting down"));
            for (const auto& rs : ctx.to_admit) {
                worker_finalize_request(ctx, rs, true, err);
            }
            for (const auto& rs : ctx.pending_admissions) {
                worker_finalize_request(ctx, rs, true, err);
            }
            ctx.pending_admissions.clear();
            continue;
        }

        // 2. 规划并准入待处理请求（最长前缀匹配优先 + 相同长前缀合并 + KV 水位保护）。
        // 重置操作会停止从 incoming_queue_ 接收新请求，但仍会等待活跃集合和待准入集合排空，
        // 因此待处理请求仍需继续推进。
        const bool admitted_any = !stopping && worker_admit_pending_requests(ctx);

        // 准入后的短时并发合并：如果刚好有晚到线程在准入初始并发批期间送进新请求，
        // 仍通过同一个规划器合并处理，使同时到达的 3x266K 请求稳定合并，避免 B=2/B=4 被拆开。
        if (admitted_any && !stopping && !resetting && ctx.active_map.size() < ctx.max_batch) {
            while (true) {
                bool drained_more = false;
                {
                    std::unique_lock<std::mutex> lock(mu_);
                    if (stop_ || reset_waiters_ > 0 || pause_waiters_ > 0 ||
                        ctx.active_map.size() >= ctx.max_batch) {
                        break;
                    }
                    const bool has_more =
                        !incoming_queue_.empty() ||
                        inflight_enqueues_.load(std::memory_order_acquire) > 0u;
                    if (!has_more) {
                        break;
                    }
                    constexpr auto kQuietWindow = std::chrono::microseconds(120);
                    constexpr auto kMaxCoalesce = std::chrono::microseconds(400);
                    const auto t_cap = std::chrono::steady_clock::now() + kMaxCoalesce;
                    while (!stop_ && reset_waiters_ == 0 && pause_waiters_ == 0 &&
                           ctx.active_map.size() + ctx.pending_admissions.size() + incoming_queue_.size() <
                               ctx.max_batch) {
                        const size_t prev_q = incoming_queue_.size();
                        const bool still_inflight =
                            inflight_enqueues_.load(std::memory_order_acquire) > 0u;
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= t_cap) {
                            break;
                        }
                        const auto wait_until_tp = std::min(t_cap, now + kQuietWindow);
                        cv_.wait_until(lock, wait_until_tp, [&]() {
                            return stop_ || reset_waiters_ > 0 || pause_waiters_ > 0 ||
                                   incoming_queue_.size() > prev_q ||
                                   (still_inflight &&
                                    inflight_enqueues_.load(std::memory_order_acquire) == 0u);
                        });
                        if (incoming_queue_.size() == prev_q &&
                            inflight_enqueues_.load(std::memory_order_acquire) == 0u) {
                            break;
                        }
                    }
                    while (!incoming_queue_.empty()) {
                        ctx.pending_admissions.push_back(std::move(incoming_queue_.front()));
                        incoming_queue_.pop_front();
                        drained_more = true;
                    }
                }
                if (!drained_more || !worker_admit_pending_requests(ctx)) {
                    break;
                }
            }
            ctx.to_admit.clear();
        }

        // 3. Reap any active requests that were cancelled by their caller threads.
        bool reaped_any_cancel = false;
        for (auto it = ctx.active_map.begin(); it != ctx.active_map.end();) {
            if (worker_is_cancelled(it->second)) {
                worker_flush_all_pending_mtp_drafts(ctx);
                auto rs = it->second;
                it = ctx.active_map.erase(it);
                ctx.sched.cancel(rs->request_id);
                worker_finalize_request(ctx, rs, true);
                reaped_any_cancel = true;
            } else {
                ++it;
            }
        }
        if (reaped_any_cancel) {
            worker_sync_scheduler_stats(ctx);
        }

        if (ctx.active_map.empty()) {
            worker_flush_all_pending_mtp_drafts(ctx);
            continue;
        }

        // 4. Schedule next continuous-batching step.
        {
            std::lock_guard<std::mutex> lock(mu_);
            active_count_ = ctx.active_map.size();
        }
        ctx.sched.schedule_step(ctx.step_out);
        if (ctx.step_out.items.empty()) {
            worker_sync_scheduler_stats(ctx);
            continue;
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.scheduler_steps_total;
            metrics_.scheduler_stats = ctx.sched.stats();
        }

        ctx.prefill_items.clear();
        ctx.decode_items.clear();
        for (const auto& item : ctx.step_out.items) {
            auto it = ctx.active_map.find(item.request_id);
            if (it == ctx.active_map.end()) continue;
            if (item.is_prefill) {
                ctx.prefill_items.push_back(item);
            } else {
                ctx.decode_items.push_back(item);
            }
        }

        // 4b. Unified mixed batch (prefill + decode, with optional multi-step MTP verify).
        if (worker_run_mixed_batch_step(ctx)) {
            continue;
        }

        // 5. Execute prefill items (batched + single-seq fallback).
        if (!ctx.prefill_items.empty()) {
            worker_run_prefill_step(ctx);
        }

        if (ctx.decode_items.empty()) {
            worker_sync_scheduler_stats(ctx);
            continue;
        }

        // 6. 执行解码批（DFlash2 -> MTP -> 普通逐词生成 CUDA 固化执行图 / 即时执行）。
        size_t df_total_live_b = ctx.decode_items.size();
        if (engine_->dflash_runtime_ready()) {
            if (worker_run_dflash2_step(ctx, df_total_live_b)) {
                continue;
            }
        }
        if (cfg_.mtp_depth > 0 && engine_->mtp_enabled()) {
            if (worker_run_mtp_step(ctx)) {
                continue;
            }
        }

        worker_run_ar_decode_step(ctx, df_total_live_b);
        worker_sync_scheduler_stats(ctx);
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
        // Never allow an unhandled exception to escape the worker std::thread
        // (std::terminate) or leave callers hung waiting on rs->cv.
        const auto err = std::current_exception();
        std::deque<std::shared_ptr<RequestState>> pending_drain;
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            worker_busy_ = false;
            active_count_ = 0;
            pending_drain.swap(incoming_queue_);
        }
        auto safe_fail = [&](const std::shared_ptr<RequestState>& rs) {
            if (!rs) return;
            bool already_done = false;
            {
                std::lock_guard<std::mutex> lock(rs->mu);
                already_done = rs->finished;
            }
            if (already_done) return;
            try {
                worker_finalize_request(ctx, rs, false, err);
            } catch (...) {
                std::lock_guard<std::mutex> lock(rs->mu);
                rs->error = err;
                rs->finished = true;
                rs->cv.notify_all();
            }
        };
        for (auto& [req_id, rs] : ctx.active_map) {
            (void)req_id;
            safe_fail(rs);
        }
        ctx.active_map.clear();
        for (const auto& rs : ctx.to_admit) {
            safe_fail(rs);
        }
        for (const auto& rs : ctx.pending_admissions) {
            safe_fail(rs);
        }
        ctx.pending_admissions.clear();
        for (const auto& rs : pending_drain) {
            safe_fail(rs);
        }
        for (const auto& pending : ctx.pending_deliveries) safe_fail(pending.request);
        idle_cv_.notify_all();
    }
}

} // namespace q4::engine

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
