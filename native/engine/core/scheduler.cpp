#include "engine/core/scheduler.hpp"
#include "engine/core/request_trace.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace q4::engine {
namespace {

void set_error(std::string* error, std::string msg) {
    if (error != nullptr) {
        *error = std::move(msg);
    }
}

template <typename Queue>
void remove_from_queue(Queue& q, uint64_t id) {
    for (auto it = q.begin(); it != q.end(); ++it) {
        if (it->id == id) {
            q.erase(it);
            return;
        }
    }
}

bool has_custom_sla(const SchedulerRequest& req) {
    return req.priority != RequestPriority::Normal || req.deadline_steps != 0;
}

} // namespace

// -----------------------------------------------------------------------------
// MtpController
// -----------------------------------------------------------------------------

MtpController::MtpController(size_t mtp_depth, size_t max_seq_len)
    : mtp_depth_(mtp_depth), max_seq_len_(max_seq_len) {
    if (mtp_depth_ > kMaxMtpDepth) {
        throw std::invalid_argument("mtp_depth must be in [0, 5]");
    }
    if (mtp_depth_ > 0) {
        draft_tokens_.reserve(mtp_depth_);
        draft_state_slots_.reserve(mtp_depth_);
    }
}

void MtpController::reset(size_t committed_pos) {
    phase_ = MtpPhase::Idle;
    committed_pos_ = committed_pos;
    draft_base_pos_ = committed_pos;
    draft_tokens_.clear();
    draft_state_slots_.clear();
}

bool MtpController::begin_draft(std::string* error) {
    if (mtp_depth_ == 0) {
        set_error(error, "MTP disabled (mtp_depth == 0)");
        return false;
    }
    if (phase_ == MtpPhase::Drafting || phase_ == MtpPhase::Verifying) {
        set_error(error, "MTP round already active");
        return false;
    }
    phase_ = MtpPhase::Drafting;
    draft_base_pos_ = committed_pos_;
    draft_tokens_.clear();
    draft_state_slots_.clear();
    return true;
}

bool MtpController::push_draft_token(int32_t token_id,
                                     StateSlotId draft_state_slot,
                                     std::string* error) {
    if (phase_ != MtpPhase::Drafting) {
        set_error(error, "push_draft_token requires Drafting phase");
        return false;
    }
    if (draft_tokens_.size() >= mtp_depth_) {
        set_error(error, "draft token count exceeds mtp_depth");
        return false;
    }
    if (draft_base_pos_ >= max_seq_len_ ||
        draft_tokens_.size() >= max_seq_len_ - draft_base_pos_) {
        set_error(error, "draft exceeds max_seq_len");
        return false;
    }
    draft_tokens_.push_back(token_id);
    draft_state_slots_.push_back(draft_state_slot);
    return true;
}

bool MtpController::begin_verify(std::string* error) {
    if (phase_ != MtpPhase::Drafting) {
        set_error(error, "begin_verify requires Drafting phase");
        return false;
    }
    if (draft_tokens_.empty()) {
        set_error(error, "cannot verify zero drafted tokens");
        return false;
    }
    phase_ = MtpPhase::Verifying;
    return true;
}

std::optional<MtpVerifyResult> MtpController::resolve_verify(
    std::span<const int32_t> target_tokens, int32_t bonus_token, std::string* error) {
    if (phase_ != MtpPhase::Verifying) {
        set_error(error, "resolve_verify requires Verifying phase");
        return std::nullopt;
    }
    if (target_tokens.size() != draft_tokens_.size()) {
        set_error(error, "target_tokens length must equal draft_tokens length");
        return std::nullopt;
    }
    size_t accepted = 0;
    while (accepted < draft_tokens_.size() &&
           draft_tokens_[accepted] == target_tokens[accepted]) {
        ++accepted;
    }
    const int32_t next_token =
        (accepted == draft_tokens_.size()) ? bonus_token : target_tokens[accepted];
    return resolve_verify_count(accepted, next_token, error);
}

std::optional<MtpVerifyResult> MtpController::resolve_verify_count(
    size_t accepted_count, int32_t next_token, std::string* error) {
    if (phase_ != MtpPhase::Verifying) {
        set_error(error, "resolve_verify_count requires Verifying phase");
        return std::nullopt;
    }
    const size_t drafted = draft_tokens_.size();
    if (accepted_count > drafted) {
        set_error(error, "accepted_count exceeds drafted token count");
        return std::nullopt;
    }
    if (draft_base_pos_ >= max_seq_len_ ||
        accepted_count >= max_seq_len_ - draft_base_pos_) {
        set_error(error, "commit exceeds max_seq_len");
        return std::nullopt;
    }

    MtpVerifyResult res;
    res.drafted = drafted;
    res.accepted = accepted_count;
    res.rejected = drafted - accepted_count;
    res.needs_rollback = (res.rejected > 0);
    res.rollback_to_pos = draft_base_pos_ + accepted_count;
    res.new_committed_pos = draft_base_pos_ + accepted_count + 1;

    res.committed_tokens.reserve(accepted_count + 1);
    for (size_t i = 0; i < accepted_count; ++i) {
        res.committed_tokens.push_back(draft_tokens_[i]);
        if (draft_state_slots_[i] != kInvalidStateSlot) {
            res.accepted_state_slots.push_back(draft_state_slots_[i]);
        }
    }
    res.committed_tokens.push_back(next_token);
    for (size_t i = accepted_count; i < drafted; ++i) {
        if (draft_state_slots_[i] != kInvalidStateSlot) {
            res.discarded_state_slots.push_back(draft_state_slots_[i]);
        }
    }

    committed_pos_ = res.new_committed_pos;
    draft_base_pos_ = committed_pos_;
    draft_tokens_.clear();
    draft_state_slots_.clear();
    phase_ = res.needs_rollback ? MtpPhase::RolledBack : MtpPhase::Committed;
    res.phase = phase_;

    ++stats_.verify_steps;
    stats_.drafted_tokens += drafted;
    stats_.accepted_tokens += accepted_count;
    stats_.rejected_tokens += res.rejected;
    stats_.bonus_tokens += 1;
    stats_.committed_tokens += res.committed_tokens.size();
    if (accepted_count <= kMaxMtpDepth) {
        ++stats_.accept_histogram[accepted_count];
    }
    return res;
}

std::vector<StateSlotId> MtpController::abort_and_rollback() {
    std::vector<StateSlotId> discarded;
    for (StateSlotId slot : draft_state_slots_) {
        if (slot != kInvalidStateSlot) {
            discarded.push_back(slot);
        }
    }
    draft_tokens_.clear();
    draft_state_slots_.clear();
    draft_base_pos_ = committed_pos_;
    if (phase_ == MtpPhase::Drafting || phase_ == MtpPhase::Verifying) {
        phase_ = MtpPhase::RolledBack;
    } else {
        phase_ = MtpPhase::Idle;
    }
    return discarded;
}

// -----------------------------------------------------------------------------
// Scheduler
// -----------------------------------------------------------------------------

Scheduler::Scheduler(SchedulerConfig config) : cfg_(std::move(config)) {
    if (cfg_.max_batched_tokens == 0) {
        throw std::invalid_argument("max_batched_tokens must be positive");
    }
    if (cfg_.max_batch_size == 0) {
        throw std::invalid_argument("max_batch_size must be positive");
    }
    if (cfg_.max_prefill_chunk == 0) {
        cfg_.max_prefill_chunk = cfg_.max_batched_tokens;
    }
    cfg_.max_prefill_chunk = std::min(cfg_.max_prefill_chunk, cfg_.max_batched_tokens);
    const size_t max_ctx_limit =
        cfg_.max_context_limit > 0 ? cfg_.max_context_limit : SessionGeometry::kMaxContextTokens;
    if (cfg_.max_seq_len == 0 || cfg_.max_seq_len > max_ctx_limit) {
        throw std::invalid_argument(
            "max_seq_len must be in [1, " + std::to_string(max_ctx_limit) + "]");
    }
    if (cfg_.mtp_depth > kMaxMtpDepth) {
        throw std::invalid_argument("mtp_depth must be in [0, 5]");
    }
    cfg_.cuda_graph_buckets.erase(
        std::remove(cfg_.cuda_graph_buckets.begin(), cfg_.cuda_graph_buckets.end(), size_t{0}),
        cfg_.cuda_graph_buckets.end());
    std::sort(cfg_.cuda_graph_buckets.begin(), cfg_.cuda_graph_buckets.end());
    cfg_.cuda_graph_buckets.erase(
        std::unique(cfg_.cuda_graph_buckets.begin(), cfg_.cuda_graph_buckets.end()),
        cfg_.cuda_graph_buckets.end());
    prefill_queue_.reserve(cfg_.max_batch_size);
    decode_queue_.reserve(cfg_.max_batch_size);
    scratch_order_.reserve(cfg_.max_batch_size);
    scratch_aged_prefills_.reserve(cfg_.max_batch_size);
}

Scheduler::Scheduler(const Scheduler& other)
    : cfg_(other.cfg_),
      step_index_(other.step_index_),
      requests_(other.requests_),
      prefill_queue_(other.prefill_queue_),
      decode_queue_(other.decode_queue_),
      scratch_order_(other.scratch_order_),
      scratch_aged_prefills_(other.scratch_aged_prefills_),
      any_decode_stalled_(other.any_decode_stalled_),
      non_default_priority_count_(other.non_default_priority_count_),
      decode_only_cooldown_(other.decode_only_cooldown_),
      decode_grace_remaining_(other.decode_grace_remaining_),
      retired_mtp_stats_(other.retired_mtp_stats_),
      stats_(other.stats_) {
    rebind_queue_pointers();
}

Scheduler& Scheduler::operator=(const Scheduler& other) {
    if (this != &other) {
        cfg_ = other.cfg_;
        step_index_ = other.step_index_;
        requests_ = other.requests_;
        prefill_queue_ = other.prefill_queue_;
        decode_queue_ = other.decode_queue_;
        scratch_order_ = other.scratch_order_;
        scratch_aged_prefills_ = other.scratch_aged_prefills_;
        any_decode_stalled_ = other.any_decode_stalled_;
        non_default_priority_count_ = other.non_default_priority_count_;
        decode_only_cooldown_ = other.decode_only_cooldown_;
        decode_grace_remaining_ = other.decode_grace_remaining_;
        retired_mtp_stats_ = other.retired_mtp_stats_;
        stats_ = other.stats_;
        rebind_queue_pointers();
    }
    return *this;
}

void Scheduler::rebind_queue_pointers() {
    for (auto& e : prefill_queue_) {
        e.req = &requests_.at(e.id);
    }
    for (auto& e : decode_queue_) {
        e.req = &requests_.at(e.id);
    }
}

void Scheduler::retire_request(std::unordered_map<uint64_t, SchedulerRequest>::iterator it) {
    if (has_custom_sla(it->second) && non_default_priority_count_ > 0) {
        --non_default_priority_count_;
    }
    const auto& m = it->second.mtp.stats();
    retired_mtp_stats_.verify_steps += m.verify_steps;
    retired_mtp_stats_.drafted_tokens += m.drafted_tokens;
    retired_mtp_stats_.accepted_tokens += m.accepted_tokens;
    retired_mtp_stats_.rejected_tokens += m.rejected_tokens;
    retired_mtp_stats_.bonus_tokens += m.bonus_tokens;
    retired_mtp_stats_.committed_tokens += m.committed_tokens;
    for (size_t i = 0; i <= kMaxMtpDepth; ++i) {
        retired_mtp_stats_.accept_histogram[i] += m.accept_histogram[i];
    }
    requests_.erase(it);
}

size_t Scheduler::select_cuda_graph_bucket(size_t batch_size) const {
    if (batch_size == 0) return 0;
    for (size_t b : cfg_.cuda_graph_buckets) {
        if (batch_size <= b) return b;
    }
    // Exceeds largest CUDA Graph bucket: caller uses eager execution.
    return 0;
}

size_t Scheduler::recommend_mtp_depth(size_t active_batch_size, double acceptance_rate) const {
    if (cfg_.mtp_depth == 0 || active_batch_size == 0) return 0;
    // Clamp NaN/negative/overflow acceptance rates defensively.
    if (!(acceptance_rate >= 0.0)) acceptance_rate = 0.0;
    if (acceptance_rate > 1.0) acceptance_rate = 1.0;

    size_t target = cfg_.mtp_depth;
    // At high concurrency, compute dominates over memory bandwidth; scale draft depth down
    // unless acceptance rate is exceptionally high.
    if (active_batch_size >= 16) {
        target = (acceptance_rate >= 0.85) ? 1 : 0;
    } else if (active_batch_size >= 8) {
        target = (acceptance_rate >= 0.70) ? 2 : (acceptance_rate >= 0.45 ? 1 : 0);
    } else if (active_batch_size >= 4) {
        target = (acceptance_rate >= 0.55) ? 3 : (acceptance_rate >= 0.30 ? 2 : 1);
    } else {
        // Low-concurrency (B = 1..3) is strictly GDDR7 bandwidth-bound on LM head & MoE.
        target = (acceptance_rate >= 0.25) ? 3 : (acceptance_rate >= 0.10 ? 2 : 1);
    }
    return std::min(target, cfg_.mtp_depth);
}

size_t Scheduler::effective_deadline_steps(const SchedulerRequest& req) const {
    if (req.deadline_steps > 0) return req.deadline_steps;
    if (cfg_.max_aging_deadline_steps > 0) return cfg_.max_aging_deadline_steps;
    const size_t base = std::max(cfg_.prefill_starvation_steps, cfg_.decode_starvation_steps);
    if (base == 0) return 1;
    if (base > std::numeric_limits<size_t>::max() / 2) {
        return std::numeric_limits<size_t>::max();
    }
    return 2 * base;
}

int64_t Scheduler::effective_priority(const SchedulerRequest& req, bool is_prefill) const {
    const int64_t base = static_cast<int64_t>(req.priority);
    if (cfg_.priority_aging_steps == 0) {
        return base;
    }
    const size_t wait = is_prefill ? req.wait_steps : req.decode_stall_steps;
    const size_t boost = std::min<size_t>(wait / cfg_.priority_aging_steps,
                                          static_cast<size_t>(1ULL << 40));
    return base + static_cast<int64_t>(boost);
}

bool Scheduler::is_deadline_aged(const SchedulerRequest& req, bool is_prefill) const {
    const size_t wait = is_prefill ? req.wait_steps : req.decode_stall_steps;
    return wait > 0 && wait >= effective_deadline_steps(req);
}

ScheduleStatus Scheduler::enqueue(uint64_t request_id,
                                  SessionId session_id,
                                  std::vector<int32_t> prompt_tokens,
                                  size_t max_new_tokens,
                                  size_t precomputed_prefix_tokens,
                                  std::optional<size_t> mtp_depth_override,
                                  RequestPriority priority,
                                  size_t deadline_steps,
                                  std::shared_ptr<RequestProgress> progress) {
    if (request_id == 0 || prompt_tokens.empty()) {
        return ScheduleStatus::InvalidRequest;
    }
    if (requests_.contains(request_id)) {
        return ScheduleStatus::DuplicateRequest;
    }
    if (prompt_tokens.size() > cfg_.max_seq_len ||
        max_new_tokens > cfg_.max_seq_len - prompt_tokens.size()) {
        return ScheduleStatus::ExceedsMaxLength;
    }
    if (precomputed_prefix_tokens > prompt_tokens.size()) {
        return ScheduleStatus::InvalidRequest;
    }
    const size_t mtp_depth = mtp_depth_override.value_or(cfg_.mtp_depth);
    if (mtp_depth > kMaxMtpDepth) {
        return ScheduleStatus::InvalidRequest;
    }

    // 等待队列达到软上限时直接过载限流：不静默丢弃请求，也不改动已有状态。
    if (cfg_.max_queued_requests > 0 && requests_.size() >= cfg_.max_queued_requests) {
        ++stats_.total_rejected_backpressure;
        return ScheduleStatus::QueueFull;
    }

    // Fully precomputed zero-generation request completes immediately without queueing.
    if (max_new_tokens == 0 && precomputed_prefix_tokens == prompt_tokens.size()) {
        ++stats_.total_enqueued;
        ++stats_.total_completed;
        return ScheduleStatus::Ok;
    }

    SchedulerRequest req(mtp_depth, cfg_.max_seq_len);
    req.request_id = request_id;
    req.session_id = session_id;
    req.prompt_tokens = std::move(prompt_tokens);
    req.max_new_tokens = max_new_tokens;
    req.computed_tokens = precomputed_prefix_tokens;
    req.arrival_step = step_index_;
    req.priority = priority;
    req.deadline_steps = deadline_steps;
    req.progress = std::move(progress);
    req.mtp.reset(precomputed_prefix_tokens);

    const bool is_decode = (req.remaining_prefill() == 0);
    const bool custom_sla = has_custom_sla(req);
    // Reserve target queue BEFORE mutating requests_ so OOM leaves scheduler state intact.
    if (is_decode) {
        decode_queue_.reserve(decode_queue_.size() + 1);
    } else {
        prefill_queue_.reserve(prefill_queue_.size() + 1);
    }

    auto [it, inserted] = requests_.emplace(request_id, std::move(req));
    (void)inserted;
    SchedulerRequest* req_ptr = &it->second;
    if (custom_sla) {
        ++non_default_priority_count_;
    }
    if (is_decode) {
        req_ptr->state = RequestState::Decoding;
        decode_queue_.push_back(QueueEntry{request_id, req_ptr, 0});
    } else {
        req_ptr->state = RequestState::Waiting;
        prefill_queue_.push_back(QueueEntry{request_id, req_ptr, 0});
    }
    ++stats_.total_enqueued;
    return ScheduleStatus::Ok;
}

ScheduleOutput Scheduler::schedule_step() {
    ScheduleOutput out;
    out.items.reserve(cfg_.max_batch_size);
    schedule_step(out);
    return out;
}

void Scheduler::schedule_step(ScheduleOutput& out) {
    out.clear_for_reuse();
    const uint64_t step = ++step_index_;
    out.step_index = step;
    ++stats_.total_steps;

    size_t token_budget = cfg_.max_batched_tokens;
    size_t slot_budget = cfg_.max_batch_size;

    auto effective_decode_draft = [&](const SchedulerRequest& r) -> size_t {
        size_t draft = r.mtp.depth();
        if (draft == 0) return 0;
        const size_t max_budget_draft = cfg_.max_batched_tokens - 1;
        const size_t rem_new =
            (r.max_new_tokens > r.generated_tokens) ? (r.max_new_tokens - r.generated_tokens - 1) : 0;
        const size_t cur_len = r.total_len();
        const size_t rem_seq = (cfg_.max_seq_len > cur_len) ? (cfg_.max_seq_len - cur_len - 1) : 0;
        return std::min({draft, max_budget_draft, rem_new, rem_seq});
    };

    auto should_precede = [&](const SchedulerRequest& a, const SchedulerRequest& b,
                              bool is_prefill) -> bool {
        const size_t a_wait = is_prefill ? a.wait_steps : a.decode_stall_steps;
        const size_t b_wait = is_prefill ? b.wait_steps : b.decode_stall_steps;
        const size_t a_dl = effective_deadline_steps(a);
        const size_t b_dl = effective_deadline_steps(b);
        const bool a_aged = (a_wait > 0 && a_wait >= a_dl);
        const bool b_aged = (b_wait > 0 && b_wait >= b_dl);
        if (a_aged != b_aged) return a_aged;
        if (a_aged) {
            const size_t a_over = a_wait - a_dl;
            const size_t b_over = b_wait - b_dl;
            if (a_over != b_over) return a_over > b_over;
            if (a_wait != b_wait) return a_wait > b_wait;
            return static_cast<int32_t>(a.priority) > static_cast<int32_t>(b.priority);
        }
        const int64_t a_eff = effective_priority(a, is_prefill);
        const int64_t b_eff = effective_priority(b, is_prefill);
        if (a_eff != b_eff) return a_eff > b_eff;
        if (is_prefill && cfg_.short_prefill_first) {
            const size_t a_rem = a.remaining_prefill();
            const size_t b_rem = b.remaining_prefill();
            if (a_rem != b_rem) return a_rem < b_rem;
        }
        if (a_wait != b_wait) return a_wait > b_wait;
        return static_cast<int32_t>(a.priority) > static_cast<int32_t>(b.priority);
    };

    auto try_schedule_prefill = [&](QueueEntry& entry, bool force_starved, size_t max_chunk_cap) {
        if (!cfg_.allow_mixed_steps && out.has_decode) return false;
        if (slot_budget == 0 || token_budget == 0 || max_chunk_cap == 0 ||
            entry.last_scheduled_step == step) {
            return false;
        }
        SchedulerRequest& r = *entry.req;
        const size_t rem = r.remaining_prefill();
        if (rem == 0) return false;
        const size_t chunk = std::min({rem, cfg_.max_prefill_chunk, token_budget, max_chunk_cap});
        if (chunk == 0) return false;
        const bool was_deadline_aged = is_deadline_aged(r, /*is_prefill=*/true);
        r.state = RequestState::Prefilling;
        if (r.progress) r.progress->prefill_started();
        r.wait_steps = 0;
        ScheduledItem item;
        item.request_id = entry.id;
        item.session_id = r.session_id;
        item.is_prefill = true;
        item.is_last_prefill_chunk = (chunk == rem);
        item.start_pos = r.computed_tokens;
        item.num_tokens = chunk;
        item.priority = r.priority;
        item.deadline_aged = was_deadline_aged;
        out.items.push_back(item);
        out.prefill_tokens += chunk;
        out.total_scheduled_tokens += chunk;
        out.has_prefill = true;
        if (force_starved) {
            out.prefill_starvation_triggered = true;
            ++stats_.prefill_starvation_events;
        }
        if (was_deadline_aged) {
            out.deadline_aging_triggered = true;
            ++stats_.deadline_aging_promotions;
        }
        token_budget -= chunk;
        --slot_budget;
        entry.last_scheduled_step = step;
        return true;
    };

    auto try_schedule_decode = [&](QueueEntry& entry, bool force_starved) {
        if (!cfg_.allow_mixed_steps && out.has_prefill) return false;
        if (slot_budget == 0 || entry.last_scheduled_step == step) {
            return false;
        }
        SchedulerRequest& r = *entry.req;
        const size_t draft = effective_decode_draft(r);
        const size_t cost = 1 + draft;
        if (cost > token_budget) return false;
        const bool was_deadline_aged = is_deadline_aged(r, /*is_prefill=*/false);
        r.state = RequestState::Decoding;
        r.decode_stall_steps = 0;
        ScheduledItem item;
        item.request_id = entry.id;
        item.session_id = r.session_id;
        item.is_prefill = false;
        item.start_pos = r.prompt_len() + r.generated_tokens;
        item.num_tokens = cost;
        item.mtp_draft_count = draft;
        item.priority = r.priority;
        item.deadline_aged = was_deadline_aged;
        out.items.push_back(item);
        out.decode_tokens += cost;
        out.total_scheduled_tokens += cost;
        ++out.decode_batch_size;
        out.has_decode = true;
        if (force_starved) {
            out.decode_starvation_triggered = true;
            ++stats_.decode_starvation_events;
        }
        if (was_deadline_aged) {
            out.deadline_aging_triggered = true;
            ++stats_.deadline_aging_promotions;
        }
        token_budget -= cost;
        --slot_budget;
        entry.last_scheduled_step = step;
        return true;
    };

    auto is_decode_starving = [&](const SchedulerRequest& r) -> bool {
        return r.decode_stall_steps > 0 && r.decode_stall_steps >= cfg_.decode_starvation_steps;
    };
    auto is_prefill_starving = [&](const SchedulerRequest& r) -> bool {
        return r.wait_steps > 0 && r.wait_steps >= cfg_.prefill_starvation_steps;
    };

    auto schedule_decodes_fair = [&]() {
        if (decode_queue_.empty()) {
            any_decode_stalled_ = false;
            return;
        }
        bool still_stalled = false;
        const bool needs_sort =
            decode_queue_.size() > 1 && (any_decode_stalled_ || non_default_priority_count_ > 0);
        if (!needs_sort) {
            // Fast path: zero sorting when homogeneous Normal priority and no decode stalled.
            for (QueueEntry& entry : decode_queue_) {
                if (entry.last_scheduled_step == step) continue;
                const bool was_starving = is_decode_starving(*entry.req);
                if (!try_schedule_decode(entry, was_starving)) {
                    ++entry.req->decode_stall_steps;
                    still_stalled = true;
                }
            }
        } else {
            // Priority + deadline aging fairness path (stable tie-break by FIFO queue order).
            scratch_order_.resize(decode_queue_.size());
            for (size_t i = 0; i < decode_queue_.size(); ++i) scratch_order_[i] = i;
            std::stable_sort(scratch_order_.begin(), scratch_order_.end(),
                             [&](size_t a, size_t b) {
                                 return should_precede(*decode_queue_[a].req,
                                                       *decode_queue_[b].req,
                                                       /*is_prefill=*/false);
                             });
            for (size_t idx : scratch_order_) {
                QueueEntry& entry = decode_queue_[idx];
                if (entry.last_scheduled_step == step) continue;
                const bool was_starving = is_decode_starving(*entry.req);
                if (!try_schedule_decode(entry, was_starving)) {
                    ++entry.req->decode_stall_steps;
                    still_stalled = true;
                }
            }
        }
        any_decode_stalled_ = still_stalled;
    };

    if (prefill_queue_.empty()) {
        if (decode_queue_.empty()) {
            decode_only_cooldown_ = 0;
            decode_grace_remaining_ = 0;
        } else {
            if (decode_only_cooldown_ > 0) {
                --decode_only_cooldown_;
            }
            decode_grace_remaining_ = cfg_.decode_recent_grace_steps;
        }
        schedule_decodes_fair();
    } else {
        const bool has_waiting_decodes = !decode_queue_.empty();
        bool grace_throttled = false;
        if (has_waiting_decodes) {
            decode_grace_remaining_ = cfg_.decode_recent_grace_steps;
        } else if (decode_grace_remaining_ > 0 &&
                   cfg_.max_prefill_chunk_with_decode > 0 &&
                   cfg_.max_prefill_chunk_with_decode < cfg_.max_prefill_chunk) {
            --decode_grace_remaining_;
            grace_throttled = true;
        }
        const bool throttle_prefill_chunk =
            (has_waiting_decodes && cfg_.max_prefill_chunk_with_decode > 0) || grace_throttled;
        const size_t effective_prefill_chunk =
            throttle_prefill_chunk
                ? std::min(cfg_.max_prefill_chunk, cfg_.max_prefill_chunk_with_decode)
                : cfg_.max_prefill_chunk;
        size_t remaining_co_prefill_budget =
            throttle_prefill_chunk ? effective_prefill_chunk : token_budget;
        const bool in_decode_cooldown =
            has_waiting_decodes && cfg_.decode_steps_per_prefill_chunk > 0 &&
            decode_only_cooldown_ > 0;
        if (!has_waiting_decodes) {
            decode_only_cooldown_ = 0;
        } else if (in_decode_cooldown) {
            --decode_only_cooldown_;
        }
        bool scheduled_non_fast_lane_prefill = false;

        // 1. Starvation & deadline-aging guard across prefill vs decode queues.
        scratch_aged_prefills_.clear();
        QueueEntry* starving_prefill = nullptr;
        size_t max_prefill_overdue = 0;
        for (size_t i = 0; i < prefill_queue_.size(); ++i) {
            QueueEntry& entry = prefill_queue_[i];
            const SchedulerRequest& r = *entry.req;
            if (is_deadline_aged(r, /*is_prefill=*/true)) {
                scratch_aged_prefills_.push_back(i);
                const size_t over = r.wait_steps - effective_deadline_steps(r);
                max_prefill_overdue = std::max(max_prefill_overdue, over);
            }
            if (is_prefill_starving(r)) {
                if (starving_prefill == nullptr ||
                    should_precede(r, *starving_prefill->req, /*is_prefill=*/true)) {
                    starving_prefill = &entry;
                }
            }
        }

        size_t max_decode_stall = 0;
        bool decode_starving = false;
        bool decode_deadline_aged = false;
        size_t max_decode_overdue = 0;
        for (const QueueEntry& entry : decode_queue_) {
            const SchedulerRequest& r = *entry.req;
            if (is_decode_starving(r)) {
                decode_starving = true;
                max_decode_stall = std::max(max_decode_stall, r.decode_stall_steps);
            }
            if (is_deadline_aged(r, /*is_prefill=*/false)) {
                decode_deadline_aged = true;
                const size_t over = r.decode_stall_steps - effective_deadline_steps(r);
                max_decode_overdue = std::max(max_decode_overdue, over);
            }
        }

        const bool aged_prefills_override =
            !scratch_aged_prefills_.empty() &&
            (!decode_deadline_aged || max_prefill_overdue > max_decode_overdue);

        if (aged_prefills_override) {
            if (scratch_aged_prefills_.size() > 1) {
                std::stable_sort(scratch_aged_prefills_.begin(), scratch_aged_prefills_.end(),
                                 [&](size_t a, size_t b) {
                                     return should_precede(*prefill_queue_[a].req,
                                                           *prefill_queue_[b].req,
                                                           /*is_prefill=*/true);
                                 });
            }
            // Share slots fairly with active decodes when multiple prefills hit their deadline
            // simultaneously (up to half of slot_budget, min 1), and split token budget fairly
            // so a giant 1M-context prompt cannot block other deadline-aged prefills.
            const size_t max_aged_slots =
                decode_queue_.empty() ? slot_budget : std::max<size_t>(1, slot_budget / 2);
            const size_t aged_to_try = std::min(scratch_aged_prefills_.size(), max_aged_slots);
            size_t decode_reserve = 0;
            const size_t max_co_decodes =
                cfg_.allow_mixed_steps && slot_budget > aged_to_try
                    ? std::min(decode_queue_.size(), slot_budget - aged_to_try)
                    : 0;
            for (size_t i = 0; i < max_co_decodes; ++i) {
                decode_reserve += 1 + effective_decode_draft(*decode_queue_[i].req);
            }
            size_t aged_token_budget =
                (token_budget > decode_reserve) ? (token_budget - decode_reserve) : token_budget;
            for (size_t i = 0; i < aged_to_try && slot_budget > 0 && aged_token_budget > 0; ++i) {
                const size_t remaining_aged = aged_to_try - i;
                const size_t fair_cap = (aged_token_budget >= remaining_aged)
                                            ? (aged_token_budget / remaining_aged)
                                            : aged_token_budget;
                QueueEntry& entry = prefill_queue_[scratch_aged_prefills_[i]];
                const size_t rem_before = entry.req->remaining_prefill();
                const bool is_fast = (has_waiting_decodes || grace_throttled) &&
                                     cfg_.short_prefill_fast_tokens > 0 &&
                                     rem_before <= cfg_.short_prefill_fast_tokens;
                const size_t cap = is_fast
                                       ? std::min(fair_cap, cfg_.short_prefill_fast_tokens)
                                       : std::min({fair_cap, effective_prefill_chunk,
                                                   remaining_co_prefill_budget});
                const size_t prev_prefill_tokens = out.prefill_tokens;
                if (try_schedule_prefill(entry, is_prefill_starving(*entry.req), cap)) {
                    const size_t used = out.prefill_tokens - prev_prefill_tokens;
                    aged_token_budget = (aged_token_budget > used) ? (aged_token_budget - used) : 0;
                    if (is_fast) {
                        ++stats_.short_prefill_fast_lane_hits;
                    } else {
                        scheduled_non_fast_lane_prefill = true;
                        remaining_co_prefill_budget = (remaining_co_prefill_budget > used)
                                                          ? (remaining_co_prefill_budget - used)
                                                          : 0;
                        if (used < rem_before && effective_prefill_chunk < cfg_.max_prefill_chunk) {
                            ++stats_.prefill_chunks_throttled_for_decode;
                        }
                    }
                }
            }
        } else {
            // Break mutual starvation by comparing starvation excess over each threshold
            // so neither starving decodes nor starving prefills can permanently block the other.
            const bool prefill_overrides_decode =
                (starving_prefill != nullptr) && !decode_deadline_aged &&
                (!decode_starving ||
                 (starving_prefill->req->wait_steps - cfg_.prefill_starvation_steps >
                  max_decode_stall - cfg_.decode_starvation_steps));

            if (prefill_overrides_decode) {
                // Reserve decode tokens if the step budget comfortably fits both the starving
                // prefill chunk and active decodes, avoiding unnecessary interactive decode stalls.
                size_t decode_reserve = 0;
                const size_t max_co_decodes =
                    cfg_.allow_mixed_steps && slot_budget > 1
                        ? std::min(decode_queue_.size(), slot_budget - 1) : 0;
                for (size_t i = 0; i < max_co_decodes; ++i) {
                    decode_reserve += 1 + effective_decode_draft(*decode_queue_[i].req);
                }
                const size_t raw_cap =
                    (token_budget > decode_reserve) ? (token_budget - decode_reserve) : token_budget;
                const size_t rem_before = starving_prefill->req->remaining_prefill();
                const bool is_fast = (has_waiting_decodes || grace_throttled) &&
                                     cfg_.short_prefill_fast_tokens > 0 &&
                                     rem_before <= cfg_.short_prefill_fast_tokens;
                const size_t chunk_cap = is_fast
                                             ? std::min(raw_cap, cfg_.short_prefill_fast_tokens)
                                             : std::min({raw_cap, effective_prefill_chunk,
                                                         remaining_co_prefill_budget});
                const size_t prev_prefill_tokens = out.prefill_tokens;
                if (try_schedule_prefill(*starving_prefill, true, chunk_cap)) {
                    const size_t used = out.prefill_tokens - prev_prefill_tokens;
                    if (is_fast) {
                        ++stats_.short_prefill_fast_lane_hits;
                    } else {
                        scheduled_non_fast_lane_prefill = true;
                        remaining_co_prefill_budget = (remaining_co_prefill_budget > used)
                                                          ? (remaining_co_prefill_budget - used)
                                                          : 0;
                        if (used < rem_before && effective_prefill_chunk < cfg_.max_prefill_chunk) {
                            ++stats_.prefill_chunks_throttled_for_decode;
                        }
                    }
                }
            }
        }

        // 2. Schedule active decode requests (low-latency first, priority + anti-starvation ordering).
        schedule_decodes_fair();

        // 3. Fill remaining token & batch-size budget with chunked prefills.
        //    按防饿死老化、有效优先级、可选的短请求优先以及等待步数依次排序。
        auto try_step3_prefill = [&](QueueEntry& entry) {
            if (entry.last_scheduled_step == step) return;
            if (slot_budget == 0 || token_budget == 0) {
                ++entry.req->wait_steps;
                return;
            }
            const size_t rem_before = entry.req->remaining_prefill();
            const bool is_fast = (has_waiting_decodes || grace_throttled) &&
                                 cfg_.short_prefill_fast_tokens > 0 &&
                                 rem_before <= cfg_.short_prefill_fast_tokens;
            const bool was_starving = is_prefill_starving(*entry.req);
            const bool is_aged = is_deadline_aged(*entry.req, /*is_prefill=*/true);
            if (in_decode_cooldown && !is_fast && !was_starving && !is_aged) {
                ++entry.req->wait_steps;
                ++stats_.decode_cadence_prefill_deferrals;
                return;
            }
            if (!is_fast && (has_waiting_decodes || grace_throttled) &&
                remaining_co_prefill_budget == 0) {
                ++entry.req->wait_steps;
                return;
            }
            const size_t cap = is_fast
                                   ? std::min(token_budget, cfg_.short_prefill_fast_tokens)
                                   : std::min({token_budget, effective_prefill_chunk,
                                               remaining_co_prefill_budget});
            const size_t prev_prefill_tokens = out.prefill_tokens;
            if (try_schedule_prefill(entry, was_starving, cap)) {
                const size_t used = out.prefill_tokens - prev_prefill_tokens;
                if (is_fast) {
                    ++stats_.short_prefill_fast_lane_hits;
                } else {
                    scheduled_non_fast_lane_prefill = true;
                    if (has_waiting_decodes || grace_throttled) {
                        remaining_co_prefill_budget = (remaining_co_prefill_budget > used)
                                                          ? (remaining_co_prefill_budget - used)
                                                          : 0;
                        if (used < rem_before &&
                            effective_prefill_chunk < cfg_.max_prefill_chunk) {
                            ++stats_.prefill_chunks_throttled_for_decode;
                        }
                    }
                }
            } else {
                ++entry.req->wait_steps;
            }
        };

        bool any_prefill_waited = false;
        for (const QueueEntry& entry : prefill_queue_) {
            if (entry.last_scheduled_step != step && entry.req->wait_steps > 0) {
                any_prefill_waited = true;
                break;
            }
        }
        const bool prefill_needs_sort =
            prefill_queue_.size() > 1 &&
            (any_prefill_waited || non_default_priority_count_ > 0 || cfg_.short_prefill_first);
        if (!prefill_needs_sort) {
            for (QueueEntry& entry : prefill_queue_) {
                try_step3_prefill(entry);
            }
        } else {
            scratch_order_.resize(prefill_queue_.size());
            for (size_t i = 0; i < prefill_queue_.size(); ++i) scratch_order_[i] = i;
            std::stable_sort(scratch_order_.begin(), scratch_order_.end(),
                             [&](size_t a, size_t b) {
                                 return should_precede(*prefill_queue_[a].req,
                                                       *prefill_queue_[b].req,
                                                       /*is_prefill=*/true);
                             });
            for (size_t idx : scratch_order_) {
                try_step3_prefill(prefill_queue_[idx]);
            }
        }

        if (has_waiting_decodes && scheduled_non_fast_lane_prefill &&
            cfg_.decode_steps_per_prefill_chunk > 0) {
            decode_only_cooldown_ = cfg_.decode_steps_per_prefill_chunk;
        }
    }

    out.cuda_graph_bucket = out.has_decode ? select_cuda_graph_bucket(out.decode_batch_size) : 0;
    out.overlap.graph_bucket = out.cuda_graph_bucket;
    out.overlap.cuda_graph_safe = (out.has_decode && !out.has_prefill && out.cuda_graph_bucket > 0);
    // Enable dual-stream overlap descriptors (routed FP8 MoE || shared BF16 expert,
    // GDN in_proj_qkvz || in_proj_ba) whenever work is scheduled.
    out.overlap.enable_dual_stream = !out.items.empty();
    out.overlap.overlap_moe_shared_expert = !out.items.empty();
    out.overlap.overlap_gdn_in_proj_ba = !out.items.empty();
}

bool Scheduler::on_step_complete(uint64_t request_id,
                                 size_t tokens_processed,
                                 size_t tokens_committed,
                                 bool reached_eos) {
    auto it = requests_.find(request_id);
    if (it == requests_.end()) return false;
    SchedulerRequest& r = it->second;
    if (r.state == RequestState::Finished || r.state == RequestState::Cancelled ||
        r.state == RequestState::Preempted) {
        return false;
    }

    if (r.remaining_prefill() > 0) {
        const size_t advance = std::min(tokens_processed, r.remaining_prefill());
        const size_t rem_after = r.remaining_prefill() - advance;
        const size_t rem_gen =
            r.max_new_tokens > r.generated_tokens ? (r.max_new_tokens - r.generated_tokens) : 0;
        const size_t actual_committed =
            (reached_eos || rem_after == 0) ? std::min(tokens_committed, rem_gen) : 0;
        const bool finishes =
            (reached_eos || rem_after == 0) &&
            (reached_eos || r.generated_tokens + actual_committed >= r.max_new_tokens);
        const bool moves_to_decode = (rem_after == 0) && !finishes;
        // Reserve decode_queue_ BEFORE mutating r or removing from prefill_queue_
        // so OOM cannot orphan the request.
        if (moves_to_decode) {
            decode_queue_.reserve(decode_queue_.size() + 1);
        }

        r.computed_tokens += advance;
        if (r.progress) r.progress->prefill_processed(advance, rem_after == 0);
        stats_.total_prefill_tokens += advance;
        r.mtp.reset(r.computed_tokens);
        if (reached_eos || rem_after == 0) {
            remove_from_queue(prefill_queue_, request_id);
            if (actual_committed > 0) {
                r.generated_tokens += actual_committed;
                stats_.total_decode_tokens += actual_committed;
            }
            if (finishes) {
                r.state = RequestState::Finished;
                ++stats_.total_completed;
                retire_request(it);
            } else {
                r.state = RequestState::Decoding;
                decode_queue_.push_back(QueueEntry{request_id, &r, 0});
            }
        }
        return true;
    }

    // Decode step completion.
    if (cfg_.decode_recent_grace_steps > 0) {
        decode_grace_remaining_ = cfg_.decode_recent_grace_steps;
    }
    const size_t rem_gen =
        r.max_new_tokens > r.generated_tokens ? (r.max_new_tokens - r.generated_tokens) : 0;
    const size_t actual_committed = std::min(tokens_committed, rem_gen);
    r.generated_tokens += actual_committed;
    stats_.total_decode_tokens += actual_committed;
    if (reached_eos || r.generated_tokens >= r.max_new_tokens) {
        remove_from_queue(decode_queue_, request_id);
        r.state = RequestState::Finished;
        ++stats_.total_completed;
        retire_request(it);
    } else {
        r.state = RequestState::Decoding;
    }
    return true;
}

std::vector<StateSlotId> Scheduler::cancel(uint64_t request_id) {
    auto it = requests_.find(request_id);
    if (it == requests_.end()) return {};
    SchedulerRequest& r = it->second;
    if (r.state == RequestState::Decoding && cfg_.decode_recent_grace_steps > 0) {
        decode_grace_remaining_ = cfg_.decode_recent_grace_steps;
    }
    remove_from_queue(prefill_queue_, request_id);
    remove_from_queue(decode_queue_, request_id);
    auto discarded = r.mtp.abort_and_rollback();
    if (r.state != RequestState::Cancelled && r.state != RequestState::Finished) {
        r.state = RequestState::Cancelled;
        ++stats_.total_cancelled;
    }
    retire_request(it);
    return discarded;
}

std::vector<StateSlotId> Scheduler::preempt(uint64_t request_id) {
    auto it = requests_.find(request_id);
    if (it == requests_.end()) return {};
    SchedulerRequest& r = it->second;
    remove_from_queue(decode_queue_, request_id);
    remove_from_queue(prefill_queue_, request_id);
    auto discarded = r.mtp.abort_and_rollback();
    if (r.state != RequestState::Finished && r.state != RequestState::Cancelled &&
        r.state != RequestState::Preempted) {
        r.state = RequestState::Preempted;
        ++stats_.total_preempted;
    }
    retire_request(it);
    return discarded;
}

void Scheduler::reset() {
    step_index_ = 0;
    requests_.clear();
    prefill_queue_.clear();
    decode_queue_.clear();
    scratch_order_.clear();
    scratch_aged_prefills_.clear();
    any_decode_stalled_ = false;
    non_default_priority_count_ = 0;
    decode_only_cooldown_ = 0;
    decode_grace_remaining_ = 0;
    retired_mtp_stats_ = {};
    stats_ = {};
}

SchedulerRequest* Scheduler::find_request(uint64_t request_id) {
    auto it = requests_.find(request_id);
    return it == requests_.end() ? nullptr : &it->second;
}

const SchedulerRequest* Scheduler::find_request(uint64_t request_id) const {
    auto it = requests_.find(request_id);
    return it == requests_.end() ? nullptr : &it->second;
}

bool Scheduler::empty() const {
    return prefill_queue_.empty() && decode_queue_.empty();
}

SchedulerStats Scheduler::stats() const {
    SchedulerStats s = stats_;
    s.waiting_requests = prefill_queue_.size();
    s.decoding_requests = decode_queue_.size();
    s.active_requests = prefill_queue_.size() + decode_queue_.size();
    MtpStats agg = retired_mtp_stats_;
    for (const auto& [id, r] : requests_) {
        (void)id;
        const auto& m = r.mtp.stats();
        agg.verify_steps += m.verify_steps;
        agg.drafted_tokens += m.drafted_tokens;
        agg.accepted_tokens += m.accepted_tokens;
        agg.rejected_tokens += m.rejected_tokens;
        agg.bonus_tokens += m.bonus_tokens;
        agg.committed_tokens += m.committed_tokens;
        for (size_t i = 0; i <= kMaxMtpDepth; ++i) {
            agg.accept_histogram[i] += m.accept_histogram[i];
        }
    }
    s.aggregate_mtp = agg;
    return s;
}

bool Scheduler::verify_invariants(std::string& error) const {
    if (prefill_queue_.size() + decode_queue_.size() != requests_.size()) {
        error = "scheduler queue total != requests_.size() (orphaned or duplicate request)";
        return false;
    }
    if (cfg_.max_queued_requests > 0 && requests_.size() > cfg_.max_queued_requests) {
        error = "scheduler requests_.size() exceeds max_queued_requests";
        return false;
    }
    size_t custom_sla_count = 0;
    for (const auto& [id, r] : requests_) {
        (void)id;
        if (has_custom_sla(r)) ++custom_sla_count;
    }
    if (custom_sla_count != non_default_priority_count_) {
        error = "scheduler non_default_priority_count_ mismatch";
        return false;
    }
    std::unordered_map<uint64_t, uint8_t> seen;
    seen.reserve(requests_.size());
    for (const auto& e : prefill_queue_) {
        auto it = requests_.find(e.id);
        if (it == requests_.end()) {
            error = "prefill_queue_ references missing request " + std::to_string(e.id);
            return false;
        }
        if (e.req != &it->second) {
            error = "prefill_queue_ dangling pointer for request " + std::to_string(e.id);
            return false;
        }
        if (seen.contains(e.id)) {
            error = "duplicate request " + std::to_string(e.id) + " in queues";
            return false;
        }
        seen.emplace(e.id, 1);
        const SchedulerRequest& r = *e.req;
        if (r.remaining_prefill() == 0) {
            error = "prefill_queue_ entry " + std::to_string(e.id) + " has 0 remaining prefill";
            return false;
        }
        if (r.state != RequestState::Waiting && r.state != RequestState::Prefilling) {
            error = "prefill_queue_ entry " + std::to_string(e.id) + " has invalid state";
            return false;
        }
        if (r.computed_tokens > r.prompt_tokens.size() || r.total_len() > cfg_.max_seq_len) {
            error = "prefill_queue_ entry " + std::to_string(e.id) + " position out of bounds";
            return false;
        }
    }
    for (const auto& e : decode_queue_) {
        auto it = requests_.find(e.id);
        if (it == requests_.end()) {
            error = "decode_queue_ references missing request " + std::to_string(e.id);
            return false;
        }
        if (e.req != &it->second) {
            error = "decode_queue_ dangling pointer for request " + std::to_string(e.id);
            return false;
        }
        if (seen.contains(e.id)) {
            error = "duplicate request " + std::to_string(e.id) + " across queues";
            return false;
        }
        seen.emplace(e.id, 1);
        const SchedulerRequest& r = *e.req;
        if (r.remaining_prefill() != 0) {
            error = "decode_queue_ entry " + std::to_string(e.id) + " still has remaining prefill";
            return false;
        }
        if (r.generated_tokens >= r.max_new_tokens) {
            error = "decode_queue_ entry " + std::to_string(e.id) + " already hit max_new_tokens";
            return false;
        }
        if (r.state != RequestState::Decoding) {
            error = "decode_queue_ entry " + std::to_string(e.id) + " not in Decoding state";
            return false;
        }
        if (r.total_len() > cfg_.max_seq_len) {
            error = "decode_queue_ entry " + std::to_string(e.id) + " exceeds max_seq_len";
            return false;
        }
    }
    return true;
}

} // namespace q4::engine
