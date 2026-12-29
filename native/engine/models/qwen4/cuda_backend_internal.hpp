#pragma once

#include "engine/models/qwen4/cuda_backend.hpp"
#include "engine/core/generation_delivery.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4::engine {

namespace detail {

inline bool env_flag_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

inline q4::PleTable::History ple_history_before(std::span<const int32_t> tokens,
                                                size_t pos) noexcept {
    q4::PleTable::History h = q4::PleTable::initial;
    if (pos == 1 && tokens.size() >= 1) {
        h[1] = static_cast<int64_t>(tokens[0]);
    } else if (pos >= 2 && tokens.size() >= pos) {
        h[0] = static_cast<int64_t>(tokens[pos - 2]);
        h[1] = static_cast<int64_t>(tokens[pos - 1]);
    }
    return h;
}

// Reuse vector capacity across decode steps. The worker owns one set of buffers.
// Pending drafts retain their own request references independently of this scope.
template <class Request>
struct DFlashDecodeBuffers {
    struct Group {
        std::vector<std::shared_ptr<Request>> candidates;
        std::vector<ScheduledItem> items;
        std::vector<std::shared_ptr<Request>> ready;

        void clear() noexcept {
            candidates.clear();
            items.clear();
            ready.clear();
        }
    };

    Group greedy, stochastic;
    std::vector<ScheduledItem> fallback;

    struct Step {
        explicit Step(DFlashDecodeBuffers& buffers) : buffers(buffers) {}
        Step(const Step&) = delete;
        Step& operator=(const Step&) = delete;

        ~Step() {
            buffers.greedy.clear();
            buffers.stochastic.clear();
            buffers.fallback.clear();
        }

        // The caller has already checked that the entire live batch fits.
        void add(const ScheduledItem& item, const std::shared_ptr<Request>& rs,
                 size_t max_seq_len) {
            const size_t rem = rs->emitted < rs->req.max_tokens
                ? rs->req.max_tokens - rs->emitted : 0;
            if (!is_dflash_sampling_eligible(rs->use_greedy, rs->base_sampling.temperature,
                                             rs->base_sampling.top_k, rs->penalties_active) ||
                !rs->pending_tok || rem < 2u || rs->next_decode_pos + 2u > max_seq_len) {
                buffers.fallback.push_back(item);
                return;
            }
            auto& group = rs->use_greedy ? buffers.greedy : buffers.stochastic;
            group.candidates.push_back(rs);
            group.items.push_back(item);
        }

    private:
        DFlashDecodeBuffers& buffers;
    };

    [[nodiscard]] Step begin_step() { return Step{*this}; }
};

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

inline DFlashAdaptiveConfig make_dflash_adaptive_config_from_env() noexcept {
    return parse_dflash_adaptive_config(
        std::getenv("Q4_DFLASH_PROBE_INTERVAL"),
        std::getenv("Q4_DFLASH_STOCH_GATE_MODE"),
        std::getenv("Q4_DFLASH_STOCH_GATE_MIN_B"));
}

struct MixedH2DSlabWriter {
    uint8_t* host_base = nullptr;
    uint8_t* dev_base = nullptr;
    size_t capacity = 0;
    size_t cursor = 0;

    template <typename T>
    T* push(const T* src, size_t count) {
        if (count == 0u) return nullptr;
        const size_t aligned = round_up_slab_256(cursor);
        const size_t bytes = count * sizeof(T);
        if (aligned + bytes > capacity) {
            throw std::overflow_error("MixedH2DSlabWriter: slab capacity exceeded");
        }
        std::memcpy(host_base + aligned, src, bytes);
        T* dev_ptr = reinterpret_cast<T*>(dev_base + aligned);
        cursor = aligned + bytes;
        return dev_ptr;
    }
};

inline SchedulerConfig make_local_scheduler_config(const BackendConfig& cfg) {
    SchedulerConfig sc{};
    sc.max_batch_size = std::max<size_t>(cfg.max_batch_size, 1u);
    const size_t raw_chunk = cfg.max_prefill_chunk > 0
                                 ? cfg.max_prefill_chunk
                                 : kCudaBackendMaxPrefillChunk;
    const size_t capped_chunk = std::min<size_t>(raw_chunk, kCudaBackendMaxPrefillChunk);
    const size_t raw_batched = cfg.max_batched_tokens > 0
                                   ? cfg.max_batched_tokens
                                   : kCudaBackendMaxPrefillChunk;
    sc.max_prefill_chunk = std::max<size_t>(1u, std::min(capped_chunk, raw_batched));
    sc.max_batched_tokens = std::max<size_t>(1u, std::min(raw_batched, kCudaBackendMaxPrefillChunk));
    sc.max_prefill_chunk_with_decode = cfg.max_prefill_chunk_with_decode;
    sc.decode_steps_per_prefill_chunk = cfg.decode_steps_per_prefill_chunk;
    sc.decode_recent_grace_steps = cfg.decode_recent_grace_steps;
    sc.short_prefill_fast_tokens = cfg.short_prefill_fast_tokens;
    sc.short_prefill_first = cfg.short_prefill_first;
    sc.allow_mixed_steps = cfg.enable_mixed_batch;
    sc.max_seq_len = cfg.max_seq_len;
    sc.mtp_depth = cfg.speculation_enabled ? std::min<size_t>(cfg.mtp_depth, kMaxMtpDepth) : 0u;
    if (cfg.max_batch_size >= 64u && cfg.max_resident_states >= 64u &&
        std::find(sc.cuda_graph_buckets.begin(), sc.cuda_graph_buckets.end(), size_t{64}) ==
            sc.cuda_graph_buckets.end()) {
        sc.cuda_graph_buckets.push_back(64u);
    }
    return sc;
}

// Forked sessions remain private until their ownership is registered.
struct SessionGuard {
    SessionPool& pool;
    SessionId sid;
    ~SessionGuard() {
        if (sid != kInvalidSession) {
            try {
                pool.destroy_session(sid);
            } catch (...) {
                // Destructors must also work during exception unwinding.
            }
        }
    }
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace detail

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct Q4EngineBackend::RequestState : detail::GenerationDelivery {
    GenerationRequest req{};
    uint64_t request_id = 0;
    uint64_t cfg_hash = 0;
    std::chrono::steady_clock::time_point t0{};
    bool penalties_active = false;
    EngineSamplingOptions base_sampling{};
    bool use_greedy = true;

    // Worker-only state (never accessed by caller thread).
    SessionId sid = kInvalidSession;
    SessionId parent_sid = kInvalidSession;
    size_t parent_committed_pos = 0;
    StateSlotId state_slot = kInvalidStateSlot;
    std::vector<PageId> pages;
    q4::PleTable::History ple_prior = q4::PleTable::initial;
    bool has_valid_state = false;
    bool prefill_done = false;
    bool first_token_recorded = false;
    std::chrono::steady_clock::time_point t_first_token{};
    std::optional<int32_t> pending_tok;
    size_t next_decode_pos = 0;
    RequestRng rng{std::nullopt};
    bool has_mtp_drafts = false;
    int num_drafts = 0;
    std::array<int32_t, kMaxMtpDepth> mtp_drafts{};
    bool has_dflash_drafts = false;
    bool has_dflash_tree_drafts = false;
    int dflash_num_drafts = 0;
    std::array<int32_t, kEngineDFlash2MaxDraftLen> dflash_drafts{};
    std::array<int32_t, kEngineDFlash2MaxDraftLen> dflash_tree_drafts_b{};
    size_t dflash_kv_len = 0;
    size_t dflash_kv_valid_start = 0;
    DFlashAdaptiveController dflash_adaptive{};
    float dflash_last_expected_accept = -1.0f;
    size_t dflash_greedy_probe_after = 0;
    bool dflash_router3_want_tree = false;
    float dflash_router3_chosen_exp_acc = -1.0f;
    bool dflash_router3_metrics_valid = false;
    std::array<float, 3> dflash_router3_metrics{0.0f, 0.0f, 0.0f};
    // Linear drafts replace the candidate IDs and q_A. The previous branch B
    // and its routing scores refer to a different proposal, even at equal K.
    void invalidate_dflash_branch_b() noexcept {
        has_dflash_tree_drafts = false;
        dflash_router3_metrics_valid = false;
    }

    // Fallback advances the anchor. Neither the old proposal nor its
    // source/confidence may participate in the next routing decision.
    void discard_dflash_proposal() noexcept {
        invalidate_dflash_branch_b();
        has_dflash_drafts = false;
        dflash_num_drafts = 0;
        dflash_last_expected_accept = -1.0f;
        dflash_router3_want_tree = false;
        dflash_router3_chosen_exp_acc = -1.0f;
        draft_from_ngram = false;
        draft_source = DraftSource::None;
    }

    bool has_tree_drafts = false;
    std::array<int32_t, kMaxMtpDepth> mtp_tree_drafts_b{};
    bool draft_from_ngram = false;
    DraftSource draft_source = DraftSource::None;
    MtpAdaptiveDepthController adaptive_depth{};
    PromptHistoryNgramIndex ngram_index{};
    std::unique_ptr<HybridSpecDrafter> spec_drafter;
    uint64_t spec_tool_version = 0;
    uint64_t prefix_fingerprint = 0;
    bool has_prefix_fingerprint = false;
    size_t pending_wait_ticks = 0;
    size_t wt_full_pages_exported = 0;
};

struct Q4EngineBackend::ReusablePrefix {
    PrefixReservation reservation{};
    bool usable = false;
    std::optional<int32_t> pending;
    PromptCapture capture = PromptCapture::None;
};

struct Q4EngineBackend::PromptSampling {
    bool stochastic = false;
    size_t count = 0;
    std::array<q4::BF16*, kPackedPromptRows> rows{};
    std::array<StateSlotId, kPackedPromptRows> slots{};

    std::span<q4::BF16* const> destinations() const noexcept {
        return {rows.data(), count};
    }

    // Called before maybe_snapshot_prompt_tail forks the writer's slot.
    PromptCapture capture_for(StateSlotId slot) const noexcept {
        for (size_t e = 0; e < count; ++e) {
            if (rows[e] && slots[e] == slot) return PromptCapture::PackedTopK;
        }
        return PromptCapture::None;
    }
};

struct Q4EngineBackend::WorkerContext {
    struct PendingBatchMtpDraft {
        bool active = false;
        int draft_steps = 0; // src_draft_stride in step_buf_.mtp_draft_out
        std::vector<uint64_t> request_ids;
        std::vector<int> lane_next_k;
    };

    struct PendingDFlashDraft {
        bool active = false;
        bool is_tree = false;
        bool is_router3 = false;
        int draft_k = 0;
        int bucket_b = 0;
        size_t count = 0;
        std::array<std::shared_ptr<RequestState>, kEngineDFlash2MaxVerifyBatch> reqs{};
        std::array<int32_t, kEngineDFlash2MaxVerifyBatch> device_lanes{};

        void reset() noexcept {
            active = false;
            is_tree = false;
            is_router3 = false;
            draft_k = 0;
            bucket_b = 0;
            const size_t n = std::min(count, kEngineDFlash2MaxVerifyBatch);
            for (size_t i = 0; i < n; ++i) {
                reqs[i].reset();
                device_lanes[i] = -1;
            }
            count = 0;
        }
    };

    struct PendingDelivery {
        std::shared_ptr<RequestState> request;
        bool exact_tail = true;
        std::chrono::steady_clock::time_point generated_at{};
    };

    Scheduler sched;
    ScheduleOutput step_out{};
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>> active_map;

    // Reusable host staging vectors (zero per-step heap churn).
    std::vector<int64_t> host_tokens;
    std::vector<int64_t> host_positions;
    std::vector<int32_t> host_positions_i32;
    std::vector<int32_t> host_seq_ids;
    std::vector<int32_t> host_visible_blocks;
    std::vector<q4::PleTable::History> ple_priors;
    std::vector<q4::PleTable::History> next_ple_priors;
    std::vector<int32_t> df_warm_slots;
    std::vector<int32_t> df_warm_pos;

    // Immutable per-worker environment & drafter configs.
    const HybridSpecDrafterConfig spec_drafter_cfg;
    const DFlashAdaptiveConfig df_adaptive_cfg;
    const bool gate_greedy_batch;
    const bool gate_stoch_batch;
    const bool df_hybrid_spec_env;
    const bool df_smart_next_env;
    const bool unify_mixed_temp_env;
    const bool cache_packed_hidden;
    const bool penalty_graph_enabled;
    const bool mixed_ar_enabled;
    const bool mixed_fold_n1_env;
    const size_t spec_adaptive_max_k;
    const size_t spec_drafter_pool_cap;
    const bool df_hybrid_spec_active;
    const bool dflash_b2_blk8_env;
    const bool dflash_ragged_kb_env;
    const bool batch_stoch_prefill;
    const size_t max_batch;
    const size_t max_pages_geom = SessionGeometry::kMaxPagesPerSequence;

    std::vector<std::unique_ptr<HybridSpecDrafter>> spec_drafter_pool;

    // MTP / DFlash staging & async draft tracking.
    std::vector<int64_t> host_shifted_tokens;
    std::vector<MtpBatchLaneCandidate> mtp_candidates;
    std::vector<std::shared_ptr<RequestState>> mtp_decode_reqs;
    std::vector<ScheduledItem> mtp_decode_items;
    std::vector<MtpVerifyLaneDesc> mtp_verify_descs;
    MtpVerifyPack mtp_verify_pack{};
    std::vector<MtpSyncLaneInput> mtp_sync_descs;
    MtpSyncPack mtp_sync_pack{};
    std::vector<int32_t> host_mtp_drafts;
    std::vector<ScheduledItem> remaining_decode_items;
    std::shared_ptr<RequestState> pending_b1_draft_rs;
    int pending_b1_draft_k = 0;
    bool pending_b1_draft_is_ngram = false;
    PendingBatchMtpDraft pending_batch_draft{};
    PendingDFlashDraft pending_dflash{};

    // Mixed batch + MTP reusable host buffers.
    std::vector<MtpVerifyLaneDesc> mix_mtp_dec_descs;
    MixedMtpBatchPack mix_mtp_pack{};
    std::vector<int64_t> mix_mtp_ple_ids;
    std::vector<float> mix_pf_temps;
    std::vector<int32_t> mix_pf_top_ks;
    std::vector<float> mix_pf_top_ps;
    std::vector<double> mix_pf_u_sample;

    // Delivery queue.
    std::vector<PendingDelivery> pending_deliveries;

    // Per-step schedule partition & packing buffers.
    std::vector<ScheduledItem> prefill_items;
    std::vector<ScheduledItem> pf_batch_items;
    std::vector<std::shared_ptr<RequestState>> pf_batch_reqs;
    std::vector<BatchedPrefillSeqDesc> pf_descs;
    BatchedPrefillPack pf_pack{};
    std::vector<int32_t> pf_emit_token_indices;
    std::vector<size_t> pf_emit_to_pf_idx;
    std::vector<int32_t> pf_seq_to_emit_idx;
    std::vector<ScheduledItem> pf_single_items;
    std::vector<ScheduledItem> decode_items;
    std::vector<ScheduledItem> mix_dec_items;
    std::vector<ScheduledItem> mix_pf_items;
    std::vector<ScheduledItem> rem_dec_items;
    std::vector<ScheduledItem> rem_pf_items;
    std::vector<std::shared_ptr<RequestState>> mix_dec_reqs;
    std::vector<std::shared_ptr<RequestState>> mix_pf_reqs;
    std::vector<MixedDecodeSeqDesc> mix_dec_descs;
    std::vector<MixedPrefillSeqDesc> mix_pf_descs;
    MixedBatchPack mix_pack{};
    std::vector<int32_t> mix_dec_emitted;
    std::vector<int32_t> mix_pf_emitted;
    std::vector<int32_t> mix_dec_mtp_drafts;
    std::vector<std::shared_ptr<RequestState>> graph_reqs;
    std::vector<ScheduledItem> graph_items;
    std::vector<std::shared_ptr<RequestState>> stoch_graph_reqs;
    std::vector<ScheduledItem> stoch_graph_items;
    std::vector<std::shared_ptr<RequestState>> eager_reqs;
    std::vector<ScheduledItem> eager_items;
    std::vector<float> stoch_temps;
    std::vector<int32_t> stoch_top_ks;
    std::vector<float> stoch_top_ps;
    std::vector<double> stoch_u_accept;
    std::vector<double> stoch_u_sample;

    detail::DFlashDecodeBuffers<RequestState> df_groups;

    // Batch-level stochastic DFlash2 fallback step counter.
    uint64_t dflash_batch_fallbacks_total = 0;

    // Admission planning buffers.
    std::vector<std::shared_ptr<RequestState>> to_admit;
    std::vector<std::shared_ptr<RequestState>> pending_admissions;
    std::vector<AdmissionCandidate> adm_candidates;
    std::vector<uint64_t> active_prefill_fps;
    std::vector<uint8_t> admitted_flags;
    AdmissionPlanConfig adm_cfg{};

    WorkerContext(const BackendConfig& cfg,
                  const EngineConfig& engine_cfg,
                  const DeviceStepBuffers& step_buf)
        : sched(detail::make_local_scheduler_config(cfg)),
          spec_drafter_cfg(make_hybrid_spec_drafter_config(cfg)),
          df_adaptive_cfg(detail::make_dflash_adaptive_config_from_env()),
          gate_greedy_batch(detail::env_flag_default_on("Q4_DFLASH_GREEDY_BATCH_GATE")),
          gate_stoch_batch(detail::env_flag_default_on("Q4_DFLASH_STOCH_BATCH_GATE")),
          df_hybrid_spec_env([]() {
              const char* v = std::getenv("Q4_DFLASH_HYBRID_SPEC");
              return v != nullptr && v[0] == '1' && v[1] == '\0';
          }()),
          df_smart_next_env(detail::env_flag_default_on("Q4_DFLASH_SMART_NEXT_DRAFT")),
          unify_mixed_temp_env(detail::env_flag_default_on("Q4_UNIFY_MIXED_TEMP_BATCH")),
          cache_packed_hidden([&]() {
              const char* packed_flag = std::getenv("Q4_CACHE_PACKED_HIDDEN");
              return static_cast<bool>(step_buf.prompt_hidden) && cfg.mtp_depth == 0 &&
                     packed_flag != nullptr && std::string_view(packed_flag) == "1";
          }()),
          penalty_graph_enabled(cfg.enable_cuda_graphs &&
                                detail::env_flag_default_on("Q4_PENALTY_GRAPH")),
          mixed_ar_enabled(cfg.enable_cuda_graphs && unify_mixed_temp_env &&
                           detail::env_flag_default_on("Q4_DFLASH_MIXED_AR")),
          mixed_fold_n1_env(detail::env_flag_default_on("Q4_QWEN4_MIXED_FOLD_N1")),
          spec_adaptive_max_k(effective_adaptive_mtp_depth(cfg)),
          spec_drafter_pool_cap(std::max<size_t>(cfg.max_batch_size, 4u)),
          df_hybrid_spec_active(df_hybrid_spec_env &&
                                (spec_drafter_cfg.enable_suffix_index ||
                                 spec_drafter_cfg.enable_tool_template)),
          dflash_b2_blk8_env(detail::env_flag_default_on("Q4_DFLASH_B2_BLK8")),
          dflash_ragged_kb_env(detail::env_flag_default_on("Q4_DFLASH_RAGGED_KB")),
          batch_stoch_prefill(detail::env_flag_default_on("Q4_DFLASH_BATCH_STOCH_PREFILL")),
          max_batch(std::max<size_t>(1u, engine_cfg.max_batch_size)) {
        spec_drafter_pool.reserve(spec_drafter_pool_cap);
        adm_cfg.enable_lpm = cfg.enable_lpm_admission;
        adm_cfg.short_prefill_first = cfg.short_prefill_first;
        adm_cfg.prefix_coalesce_min_tokens = cfg.prefix_coalesce_min_tokens;
        adm_cfg.kv_admission_watermark = cfg.admission_watermark();
    }
};

template <typename RequestAt>
Q4EngineBackend::PromptSampling Q4EngineBackend::worker_prepare_prompt_sampling(
    WorkerContext& ctx,
    size_t emit_count,
    size_t decode_count,
    bool cache_enabled,
    const RequestAt& request_at) {
    PromptSampling plan{};
    for (size_t e = 0; e < emit_count; ++e) {
        if (!request_at(e)->use_greedy) {
            plan.stochastic = true;
            break;
        }
    }
    if (!plan.stochastic) return plan;

    ctx.stoch_temps.resize(emit_count);
    ctx.stoch_top_ks.resize(emit_count);
    ctx.stoch_top_ps.resize(emit_count);
    ctx.stoch_u_sample.resize(emit_count);
    bool compatible = cache_enabled && emit_count > decode_count &&
                      emit_count <= kPackedPromptRows;
    for (size_t e = 0; e < emit_count; ++e) {
        const auto& rs = request_at(e);
        if (rs->use_greedy) {
            ctx.stoch_temps[e] = 0.0f;
            ctx.stoch_top_ks[e] = 0;
            ctx.stoch_top_ps[e] = 1.0f;
            ctx.stoch_u_sample[e] = 0.0;
            continue;
        }
        ctx.stoch_temps[e] = rs->base_sampling.temperature;
        ctx.stoch_top_ks[e] = rs->base_sampling.top_k;
        ctx.stoch_top_ps[e] = rs->base_sampling.top_p;
        ctx.stoch_u_sample[e] = rs->rng.next_uniform();

        // Every emitted lane affects the head dispatch, including decode
        // and non-caching requests. Keep the full gather order with holes.
        compatible = compatible && packed_prompt_topk_eligible(rs->base_sampling);
        if (!compatible || e < decode_count || !rs->req.commit_to_cache) continue;
        const size_t slot = static_cast<size_t>(rs->state_slot);
        if (slot >= prompt_hidden_tags_.size()) {
            throw std::logic_error("invalid packed prompt state slot");
        }
        plan.rows[e] = step_buf_.prompt_hidden.get() + slot * kHidden;
        plan.slots[e] = rs->state_slot;
        plan.count = emit_count;
    }
    if (!compatible) plan.count = 0;
    return plan;
}

inline bool Q4EngineBackend::worker_is_cancelled(const std::shared_ptr<RequestState>& rs) {
    std::lock_guard<std::mutex> lock(rs->mu);
    return rs->cancelled;
}

inline bool Q4EngineBackend::worker_is_stop_token(const std::shared_ptr<RequestState>& rs,
                                                  int32_t tok_id) noexcept {
    return is_generation_stop_token(rs->req, tok_id);
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
