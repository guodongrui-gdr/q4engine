#pragma once

#include "engine/core/session.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4::engine {

class RequestProgress;

inline constexpr size_t kMaxMtpDepth = 5;
inline constexpr std::array<size_t, 10> kDefaultCudaGraphBuckets = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};

enum class MtpPhase {
    Idle,
    Drafting,
    Verifying,
    Committed,
    RolledBack,
};

struct MtpStats {
    size_t verify_steps = 0;
    size_t drafted_tokens = 0;
    size_t accepted_tokens = 0;
    size_t rejected_tokens = 0;
    size_t bonus_tokens = 0;
    size_t committed_tokens = 0;
    std::array<size_t, kMaxMtpDepth + 1> accept_histogram{};

    double acceptance_rate() const {
        return drafted_tokens == 0 ? 0.0
                                   : static_cast<double>(accepted_tokens) /
                                         static_cast<double>(drafted_tokens);
    }
    double mean_committed_per_step() const {
        return verify_steps == 0 ? 0.0
                                 : static_cast<double>(committed_tokens) /
                                       static_cast<double>(verify_steps);
    }
};

struct MtpVerifyResult {
    size_t drafted = 0;
    size_t accepted = 0;
    size_t rejected = 0;
    bool needs_rollback = false;
    // Last accepted token boundary before committing correction/bonus token.
    size_t rollback_to_pos = 0;
    // New committed position after committing accepted drafts + bonus/corrected token.
    size_t new_committed_pos = 0;
    std::vector<int32_t> committed_tokens;
    std::vector<StateSlotId> accepted_state_slots;
    std::vector<StateSlotId> discarded_state_slots;
    MtpPhase phase = MtpPhase::Committed;
};

// MTP Speculative Draft/Verify/Rollback State Machine (configurable depth 0..5, default 0).
// Draft states are tracked separately from committed session state and rolled back exactly
// on partial accept, zero accept, or cancellation.
class MtpController {
public:
    explicit MtpController(size_t mtp_depth = 0,
                           size_t max_seq_len = SessionGeometry::kMaxContextTokens);

    size_t depth() const { return mtp_depth_; }
    MtpPhase phase() const { return phase_; }
    size_t committed_pos() const { return committed_pos_; }
    size_t draft_count() const { return draft_tokens_.size(); }
    const std::vector<int32_t>& draft_tokens() const { return draft_tokens_; }
    const std::vector<StateSlotId>& draft_state_slots() const { return draft_state_slots_; }
    const MtpStats& stats() const { return stats_; }

    // Synchronize the controller's committed position (e.g. after prefill finishes).
    void reset(size_t committed_pos);

    // Begin a speculative draft round starting at committed_pos_.
    bool begin_draft(std::string* error = nullptr);
    bool push_draft_token(int32_t token_id,
                          StateSlotId draft_state_slot = kInvalidStateSlot,
                          std::string* error = nullptr);
    bool begin_verify(std::string* error = nullptr);

    // Greedy/exact-match verification against target model predictions:
    // target_tokens has length == draft_tokens.size() (prediction for each draft step),
    // bonus_token is the target model's prediction after the last accepted draft token
    // when all draft tokens match.
    std::optional<MtpVerifyResult> resolve_verify(std::span<const int32_t> target_tokens,
                                                  int32_t bonus_token,
                                                  std::string* error = nullptr);

    // Stochastic / rejection-sampling verification overload where the sampler determines
    // exact accepted_count in [0, draft_tokens.size()] and the emitted correction/bonus token.
    std::optional<MtpVerifyResult> resolve_verify_count(size_t accepted_count,
                                                        int32_t next_token,
                                                        std::string* error = nullptr);

    // Abort an active draft/verify round (e.g. request cancel) and return discarded slots.
    std::vector<StateSlotId> abort_and_rollback();

private:
    size_t mtp_depth_ = 0;
    size_t max_seq_len_ = SessionGeometry::kMaxContextTokens;
    MtpPhase phase_ = MtpPhase::Idle;
    size_t committed_pos_ = 0;
    size_t draft_base_pos_ = 0;
    std::vector<int32_t> draft_tokens_;
    std::vector<StateSlotId> draft_state_slots_;
    MtpStats stats_{};
};

struct SchedulerConfig {
    size_t max_batched_tokens = 8192;
    size_t max_batch_size = 32;
    size_t max_prefill_chunk = 8192;
    // Decode-protected chunked prefill controls (0 or false disables each limit).
    // When decode_queue_ is non-empty, cap co-scheduled non-fast-lane prefill chunks to this limit
    // (0 => use max_prefill_chunk).
    size_t max_prefill_chunk_with_decode = 0;
    // Number of decode-only steps to run after each non-fast-lane co-scheduled prefill chunk
    // (0 => disabled; fast-lane short prefills and starving/deadline-aged prefills bypass cooldown).
    size_t decode_steps_per_prefill_chunk = 0;
    // Number of post-decode steps to keep throttling non-fast-lane prefills to
    // max_prefill_chunk_with_decode after decode_queue_ momentarily empties
    // Set to zero to disable.
    size_t decode_recent_grace_steps = 0;
    // Prefills with remaining_prefill() <= this threshold qualify for the short-prefill fast lane.
    size_t short_prefill_fast_tokens = 512;
    // 相同优先级且未触发防饿死老化时，剩余预填充词元越短的请求越优先。
    bool short_prefill_first = false;
    size_t max_seq_len = SessionGeometry::kMaxContextTokens;
    // Upper bound for max_seq_len validation (0 => SessionGeometry::kMaxContextTokens).
    size_t max_context_limit = SessionGeometry::kMaxContextTokens;
    // Starvation guards: force progress when waiting prefill or stalled decode hits limit.
    size_t prefill_starvation_steps = 8;
    size_t decode_starvation_steps = 4;
    // MTP speculative depth (0..5, default 0).
    size_t mtp_depth = 0;
    // Sorted CUDA Graph batch buckets; 0 returned for empty or eager fallback > max bucket.
    std::vector<size_t> cuda_graph_buckets{1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    // Soft admission cap on total queued/active requests (prefill + decode);
    // The default value of 0 disables the cap.
    size_t max_queued_requests = 0;
    // Priority & anti-starvation deadline aging:
    // Every `priority_aging_steps` consecutive unscheduled steps boosts a request's
    // effective priority by +1 tier (0 disables gradual tier aging; hard deadline still applies).
    size_t priority_aging_steps = 4;
    // Hard anti-starvation deadline (consecutive unscheduled steps) after which a waiting/stalled
    // request receives deadline-urgent promotion ahead of non-urgent higher-priority traffic.
    // 0 defaults to max(1, 2 * max(prefill_starvation_steps, decode_starvation_steps)).
    size_t max_aging_deadline_steps = 0;
    // When disabled, a step contains either Prefill or Decode. Both still age.
    bool allow_mixed_steps = true;
};

enum class RequestPriority : int32_t {
    Batch = -1,
    Normal = 0,
    Interactive = 1,
    Critical = 2,
};

enum class RequestState {
    Waiting,
    Prefilling,
    Decoding,
    Finished,
    Cancelled,
    Preempted,
};

enum class ScheduleStatus {
    Ok,
    InvalidRequest,
    DuplicateRequest,
    ExceedsMaxLength,
    NotFound,
    QueueFull,
};

struct SchedulerRequest {
    uint64_t request_id = 0;
    SessionId session_id = kInvalidSession;
    std::vector<int32_t> prompt_tokens;
    size_t max_new_tokens = 128;
    size_t computed_tokens = 0;
    size_t generated_tokens = 0;
    uint64_t arrival_step = 0;
    size_t wait_steps = 0;
    size_t decode_stall_steps = 0;
    RequestState state = RequestState::Waiting;
    MtpController mtp;
    RequestPriority priority = RequestPriority::Normal;
    // Optional per-request anti-starvation deadline (consecutive unscheduled steps);
    // 0 inherits SchedulerConfig::max_aging_deadline_steps (or derived default).
    size_t deadline_steps = 0;
    std::shared_ptr<RequestProgress> progress{};

    explicit SchedulerRequest(size_t mtp_depth = 0,
                              size_t max_seq_len = SessionGeometry::kMaxContextTokens)
        : mtp(mtp_depth, max_seq_len) {}

    size_t prompt_len() const { return prompt_tokens.size(); }
    size_t remaining_prefill() const {
        return computed_tokens < prompt_tokens.size()
                   ? prompt_tokens.size() - computed_tokens
                   : 0;
    }
    size_t total_len() const { return prompt_tokens.size() + generated_tokens; }
};

struct ScheduledItem {
    uint64_t request_id = 0;
    SessionId session_id = kInvalidSession;
    bool is_prefill = false;
    bool is_last_prefill_chunk = false;
    size_t start_pos = 0;
    size_t num_tokens = 0;
    size_t mtp_draft_count = 0;
    RequestPriority priority = RequestPriority::Normal;
    bool deadline_aged = false;
};

struct StreamOverlapPlan {
    bool enable_dual_stream = false;
    // Primary stream: routed FP8 MoE experts, GDN in_proj_qkvz, QSA attention.
    // Secondary stream: BF16 shared expert, GDN in_proj_ba.
    bool overlap_moe_shared_expert = false;
    bool overlap_gdn_in_proj_ba = false;
    bool cuda_graph_safe = false;
    size_t graph_bucket = 0;
};

struct ScheduleOutput {
    uint64_t step_index = 0;
    std::vector<ScheduledItem> items;
    size_t total_scheduled_tokens = 0;
    size_t prefill_tokens = 0;
    size_t decode_tokens = 0;
    size_t decode_batch_size = 0;
    size_t cuda_graph_bucket = 0;
    StreamOverlapPlan overlap{};
    bool has_prefill = false;
    bool has_decode = false;
    bool prefill_starvation_triggered = false;
    bool decode_starvation_triggered = false;
    bool deadline_aging_triggered = false;
    std::vector<uint64_t> preempted_request_ids;

    void clear_for_reuse() {
        step_index = 0;
        items.clear();
        total_scheduled_tokens = 0;
        prefill_tokens = 0;
        decode_tokens = 0;
        decode_batch_size = 0;
        cuda_graph_bucket = 0;
        overlap = StreamOverlapPlan{};
        has_prefill = false;
        has_decode = false;
        prefill_starvation_triggered = false;
        decode_starvation_triggered = false;
        deadline_aging_triggered = false;
        preempted_request_ids.clear();
    }
};

struct SchedulerStats {
    uint64_t total_steps = 0;
    size_t total_enqueued = 0;
    size_t total_completed = 0;
    size_t total_cancelled = 0;
    size_t total_preempted = 0;
    size_t active_requests = 0;
    size_t waiting_requests = 0;
    size_t decoding_requests = 0;
    size_t prefill_starvation_events = 0;
    size_t decode_starvation_events = 0;
    size_t total_prefill_tokens = 0;
    size_t total_decode_tokens = 0;
    MtpStats aggregate_mtp{};
    size_t total_rejected_backpressure = 0;
    size_t deadline_aging_promotions = 0;
    uint64_t prefill_chunks_throttled_for_decode = 0;
    uint64_t decode_cadence_prefill_deferrals = 0;
    uint64_t short_prefill_fast_lane_hits = 0;
};

// Continuous batching & chunked prefill scheduler with starvation guards, CUDA Graph
// bucket selector (B in {1,2,3,4,6,8,12,16,24,32}), and per-request MTP3 state machines.
class Scheduler {
public:
    explicit Scheduler(SchedulerConfig config = {});
    Scheduler(const Scheduler& other);
    Scheduler& operator=(const Scheduler& other);
    Scheduler(Scheduler&&) noexcept = default;
    Scheduler& operator=(Scheduler&&) noexcept = default;

    // Returns smallest configured bucket >= batch_size, or 0 if batch_size == 0
    // or exceeds the largest configured bucket (eager fallback).
    size_t select_cuda_graph_bucket(size_t batch_size) const;

    // Recommend dynamic MTP depth in [0, 3] based on active batch size and observed
    // acceptance rate (memory-bound low batch sizes benefit most from deeper speculation).
    size_t recommend_mtp_depth(size_t active_batch_size, double acceptance_rate) const;

    ScheduleStatus enqueue(uint64_t request_id,
                           SessionId session_id,
                           std::vector<int32_t> prompt_tokens,
                           size_t max_new_tokens,
                           size_t precomputed_prefix_tokens = 0,
                           std::optional<size_t> mtp_depth_override = std::nullopt,
                           RequestPriority priority = RequestPriority::Normal,
                           size_t deadline_steps = 0,
                           std::shared_ptr<RequestProgress> progress = {});

    size_t queued_requests() const { return requests_.size(); }
    bool is_queue_full() const {
        return cfg_.max_queued_requests > 0 && requests_.size() >= cfg_.max_queued_requests;
    }
    size_t effective_deadline_steps(const SchedulerRequest& req) const;
    int64_t effective_priority(const SchedulerRequest& req, bool is_prefill) const;
    bool is_deadline_aged(const SchedulerRequest& req, bool is_prefill) const;

    // Zero-allocation hot-path overload reusing caller-provided output buffers.
    void schedule_step(ScheduleOutput& out);

    // Build the next continuous-batching step respecting max_batched_tokens,
    // max_batch_size, max_prefill_chunk, and starvation guards.
    ScheduleOutput schedule_step();

    // Report completed execution of a scheduled item.
    bool on_step_complete(uint64_t request_id,
                          size_t tokens_processed,
                          size_t tokens_committed,
                          bool reached_eos = false);

    // Cancel or preempt a request cleanly (aborts any active MTP speculative round).
    std::vector<StateSlotId> cancel(uint64_t request_id);
    std::vector<StateSlotId> preempt(uint64_t request_id);

    // 清空所有排队与活跃请求、步数计数、冷却/缓冲状态及统计信息
    // while keeping the configured SchedulerConfig.
    void reset();

    SchedulerRequest* find_request(uint64_t request_id);
    const SchedulerRequest* find_request(uint64_t request_id) const;

    bool empty() const;
    const SchedulerConfig& config() const { return cfg_; }
    SchedulerStats stats() const;

    // Exhaustive structural consistency check (queue-pointer validity, uniqueness,
    // zero orphaned requests, state/position bounds).
    bool verify_invariants(std::string& error) const;

private:
    struct QueueEntry {
        uint64_t id = 0;
        SchedulerRequest* req = nullptr;
        uint64_t last_scheduled_step = 0;
    };

    void rebind_queue_pointers();
    void retire_request(std::unordered_map<uint64_t, SchedulerRequest>::iterator it);

    SchedulerConfig cfg_;
    uint64_t step_index_ = 0;
    std::unordered_map<uint64_t, SchedulerRequest> requests_;
    std::vector<QueueEntry> prefill_queue_;
    std::vector<QueueEntry> decode_queue_;
    std::vector<size_t> scratch_order_;
    std::vector<size_t> scratch_aged_prefills_;
    bool any_decode_stalled_ = false;
    size_t non_default_priority_count_ = 0;
    size_t decode_only_cooldown_ = 0;
    size_t decode_grace_remaining_ = 0;
    MtpStats retired_mtp_stats_{};
    SchedulerStats stats_{};
};

} // namespace q4::engine
