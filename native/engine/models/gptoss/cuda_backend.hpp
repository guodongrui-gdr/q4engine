#pragma once

#include "engine/core/app_backend.hpp"
#include "engine/core/kv_tier/coordinator.hpp"
#include "engine/core/sampling.hpp"
#include "engine/models/gptoss/backend_register.hpp"
#include "engine/models/gptoss/engine.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace q4::engine {

// ============================================================================
// Pure-CPU Helpers (always available under both Q4_CUDA=ON and Q4_CUDA=OFF)
// ============================================================================

GptOssEngineConfig to_gptoss_engine_config(const BackendConfig& cfg);
BudgetSnapshot gptoss_backend_budget_from_engine(const BackendConfig& cfg);

// Check whether a compatible Blackwell / SM120+ CUDA device is visible.
bool gptoss_cuda_backend_device_available(std::string* error = nullptr) noexcept;

// Factory registration status and explicit registration hook for GptOssCudaBackend.
bool gptoss_cuda_backend_registered() noexcept;
void register_gptoss_cuda_backend() noexcept;

// Runtime bridge hooks for apps (cli/serve/bench) without coupling core/app_backend.hpp.
bool is_gptoss_cuda_backend(const IEngineBackend& backend) noexcept;
bool set_gptoss_backend_stage_profile_enabled(IEngineBackend& backend, bool enabled);
std::optional<ColdStartProfile> get_gptoss_backend_cold_start_profile(
    const IEngineBackend& backend);
uint64_t get_gptoss_backend_extra_graph_bucket_hits(const IEngineBackend& backend,
                                                    size_t bucket) noexcept;

using GptOssRequestRng = RequestRng;

inline bool gptoss_has_sampling_penalties(const GenerationRequest& req) noexcept {
    return has_sampling_penalties(req);
}

// Pure-CPU temperature / top-k / top-p draw over GPU-extracted top-K (K <= 64) logits.
// Avoids transferring full [B, vocab_size] BF16 logits for penalty-free stochastic decode.
inline int32_t gptoss_sample_from_topk_cpu(std::span<const float> topk_vals,
                                           std::span<const int32_t> topk_ids,
                                           float temperature,
                                           int top_k,
                                           float top_p,
                                           double uniform_u) noexcept {
    const size_t raw_n = std::min<size_t>({topk_vals.size(), topk_ids.size(), size_t{64}});
    std::array<std::pair<float, int32_t>, 64> items{};
    size_t n = 0;
    for (size_t i = 0; i < raw_n; ++i) {
        const float v = topk_vals[i];
        const int32_t id = topk_ids[i];
        if (id >= 0 && std::isfinite(v)) {
            items[n++] = {v, id};
        }
    }
    if (n == 0) {
        return 0;
    }
    std::sort(items.begin(), items.begin() + static_cast<ptrdiff_t>(n),
              [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                  if (a.first != b.first) return a.first > b.first;
                  return a.second < b.second;
              });
    if (temperature <= 0.0f || top_k == 1) {
        return items[0].second;
    }
    if (top_k > 0 && static_cast<size_t>(top_k) < n) {
        n = static_cast<size_t>(top_k);
    }

    const double inv_t = 1.0 / static_cast<double>(temperature);
    const double max_l = static_cast<double>(items[0].first);
    std::array<double, 64> probs{};
    double sum_w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = std::exp((static_cast<double>(items[i].first) - max_l) * inv_t);
        probs[i] = w;
        sum_w += w;
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) {
        return items[0].second;
    }
    for (size_t i = 0; i < n; ++i) {
        probs[i] /= sum_w;
    }

    size_t keep = n;
    double kept_sum = 1.0;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        keep = 0;
        for (size_t i = 0; i < n; ++i) {
            cum += probs[i];
            ++keep;
            if (cum >= static_cast<double>(top_p)) {
                break;
            }
        }
        if (keep == 0) keep = 1;
        kept_sum = cum > 0.0 ? cum : probs[0];
    }

    const double u_clamped =
        std::clamp(uniform_u, 0.0, std::nextafter(1.0, 0.0)) * kept_sum;
    double cdf = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        cdf += probs[i];
        if (u_clamped < cdf) {
            return items[i].second;
        }
    }
    return items[keep - 1u].second;
}

// Pure-CPU SWA-256 ring slot LRU manager.
// Slots [0, total_slots - 1) serve active and cached sessions; the last slot is permanently
// pinned as the pad slot for CUDA Graph bucket padding.
struct GptOssSwaSlotEntry {
    SessionId owner_session = kInvalidSession;
    size_t committed_pos = 0;
    uint64_t lru_tick = 0;
    bool pinned = false;
};

struct GptOssSwaAcquireResult {
    int32_t slot = -1;
    int32_t copy_from_slot = -1; // >= 0 => caller must copy_swa_slot_async(slot, copy_from_slot)
    bool swa_reused = false;
};

class GptOssSwaSlotManager {
public:
    explicit GptOssSwaSlotManager(size_t total_slots = 0) { reset(total_slots); }

    void reset(size_t total_slots) {
        slots_.assign(total_slots, GptOssSwaSlotEntry{});
        lru_clock_ = 1;
        pad_slot_ = total_slots > 0 ? static_cast<int32_t>(total_slots - 1u) : -1;
        if (pad_slot_ >= 0) {
            slots_[static_cast<size_t>(pad_slot_)].pinned = true;
            slots_[static_cast<size_t>(pad_slot_)].owner_session = kInvalidSession;
        }
    }

    size_t total_slots() const noexcept { return slots_.size(); }
    size_t usable_slots() const noexcept { return slots_.size() > 0 ? slots_.size() - 1u : 0u; }
    int32_t pad_slot() const noexcept { return pad_slot_; }

    bool has_available_slot() const noexcept {
        const size_t usable = usable_slots();
        for (size_t i = 0; i < usable; ++i) {
            if (!slots_[i].pinned) return true;
        }
        return false;
    }

    GptOssSwaAcquireResult acquire(SessionId sid,
                                   SessionId preferred_src_sid,
                                   size_t matched_tokens) noexcept {
        GptOssSwaAcquireResult res{};
        const size_t usable = usable_slots();
        if (usable == 0) {
            return res;
        }

        int32_t src_slot = -1;
        int32_t empty_slot = -1;
        int32_t lru_any = -1;
        uint64_t lru_any_tick = UINT64_MAX;
        int32_t lru_other = -1;
        uint64_t lru_other_tick = UINT64_MAX;

        if (preferred_src_sid != kInvalidSession && matched_tokens > 0) {
            for (size_t i = 0; i < usable; ++i) {
                const auto& e = slots_[i];
                if (e.owner_session == preferred_src_sid && e.committed_pos == matched_tokens) {
                    src_slot = static_cast<int32_t>(i);
                    break;
                }
            }
        }

        for (size_t i = 0; i < usable; ++i) {
            const auto& e = slots_[i];
            if (e.pinned) continue;
            if (e.owner_session == kInvalidSession && empty_slot < 0) {
                empty_slot = static_cast<int32_t>(i);
            }
            if (e.lru_tick < lru_any_tick) {
                lru_any_tick = e.lru_tick;
                lru_any = static_cast<int32_t>(i);
            }
            if (static_cast<int32_t>(i) != src_slot && e.lru_tick < lru_other_tick) {
                lru_other_tick = e.lru_tick;
                lru_other = static_cast<int32_t>(i);
            }
        }

        if (src_slot >= 0) {
            if (empty_slot >= 0) {
                auto& dst = slots_[static_cast<size_t>(empty_slot)];
                dst.owner_session = sid;
                dst.committed_pos = matched_tokens;
                dst.pinned = true;
                dst.lru_tick = ++lru_clock_;
                slots_[static_cast<size_t>(src_slot)].lru_tick = ++lru_clock_;
                res.slot = empty_slot;
                res.copy_from_slot = src_slot;
                res.swa_reused = true;
                return res;
            }
            if (!slots_[static_cast<size_t>(src_slot)].pinned) {
                auto& s = slots_[static_cast<size_t>(src_slot)];
                s.owner_session = sid;
                s.committed_pos = matched_tokens;
                s.pinned = true;
                s.lru_tick = ++lru_clock_;
                res.slot = src_slot;
                res.copy_from_slot = -1;
                res.swa_reused = true;
                return res;
            }
            if (lru_other >= 0) {
                auto& dst = slots_[static_cast<size_t>(lru_other)];
                dst.owner_session = sid;
                dst.committed_pos = matched_tokens;
                dst.pinned = true;
                dst.lru_tick = ++lru_clock_;
                res.slot = lru_other;
                res.copy_from_slot = src_slot;
                res.swa_reused = true;
                return res;
            }
            return res;
        }

        const int32_t chosen = (empty_slot >= 0) ? empty_slot : lru_any;
        if (chosen < 0) {
            return res;
        }
        auto& dst = slots_[static_cast<size_t>(chosen)];
        dst.owner_session = sid;
        dst.committed_pos = 0;
        dst.pinned = true;
        dst.lru_tick = ++lru_clock_;
        res.slot = chosen;
        res.copy_from_slot = -1;
        res.swa_reused = false;
        return res;
    }

    void update_committed_pos(int32_t slot, size_t committed_pos) noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= usable_slots()) return;
        auto& e = slots_[static_cast<size_t>(slot)];
        e.committed_pos = committed_pos;
        e.lru_tick = ++lru_clock_;
    }

    void release_pin(int32_t slot, size_t committed_pos, bool keep_cached) noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= usable_slots()) return;
        auto& e = slots_[static_cast<size_t>(slot)];
        e.pinned = false;
        if (keep_cached) {
            e.committed_pos = committed_pos;
            e.lru_tick = ++lru_clock_;
        } else {
            e.owner_session = kInvalidSession;
            e.committed_pos = 0;
            e.lru_tick = 0;
        }
    }

    void invalidate_session(SessionId sid) noexcept {
        if (sid == kInvalidSession) return;
        const size_t usable = usable_slots();
        for (size_t i = 0; i < usable; ++i) {
            auto& e = slots_[i];
            if (e.owner_session == sid && !e.pinned) {
                e.owner_session = kInvalidSession;
                e.committed_pos = 0;
                e.lru_tick = 0;
            }
        }
    }

    const GptOssSwaSlotEntry* entry(int32_t slot) const noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return nullptr;
        return &slots_[static_cast<size_t>(slot)];
    }

private:
    std::vector<GptOssSwaSlotEntry> slots_;
    uint64_t lru_clock_ = 1;
    int32_t pad_slot_ = -1;
};

// Pure-CPU prefill start position calculation for alternating Global + SWA-128 prefix reuse:
// - If `swa_reused` is true, no matched tokens are recomputed (except stepping back by 1 when
//   matched_tokens == prompt_len so the final prompt token always emits logits).
// - If `swa_reused` is false and matched_tokens > 0, recompute the last
//   `min(matched_tokens, swa_window)` tokens so the SWA-128 ring is exact while skipping
//   all Global KV prefix tokens before `matched_tokens - swa_window`.
inline size_t gptoss_compute_swa_recompute_start(
    size_t matched_tokens,
    size_t prompt_len,
    bool swa_reused,
    size_t swa_window = kGptOssSlidingWindow) noexcept {
    if (prompt_len == 0) return 0;
    const size_t m = std::min(matched_tokens, prompt_len);
    if (m == 0) return 0;
    if (swa_reused) {
        return (m == prompt_len) ? (prompt_len - 1u) : m;
    }
    const size_t back = std::min(m, swa_window);
    size_t start = m - back;
    if (start >= prompt_len) {
        start = prompt_len - 1u;
    }
    return start;
}

// Reserve pages for the full sequence even when it initially shares prefix pages.
// A later write may need a private copy-on-write page. One global KV page stays
// pinned as the pad page for CUDA Graph padding.
inline size_t gptoss_request_kv_pages(const GenerationRequest& req) noexcept {
    return (req.prompt_ids.size() + req.max_tokens + kGptOssPageTokens - 1u) / kGptOssPageTokens;
}

inline bool gptoss_can_admit_kv(size_t max_pages,
                                size_t active_pages,
                                size_t needed_pages,
                                double watermark) noexcept {
    if (active_pages > 0 && needed_pages > 2u && watermark > 0.0 && watermark < 1.0) {
        max_pages = static_cast<size_t>(static_cast<double>(max_pages) * watermark);
    }
    return active_pages < max_pages && needed_pages <= max_pages - active_pages - 1u;
}

inline bool gptoss_requires_runtime_rebuild(const GptOssEngineConfig& current,
                                            const GptOssEngineConfig& next) noexcept {
    return next.max_batch_size != current.max_batch_size ||
           next.max_batched_tokens != current.max_batched_tokens ||
           next.max_kv_pages != current.max_kv_pages ||
           next.enable_cuda_graphs != current.enable_cuda_graphs ||
           next.scratch_bytes != current.scratch_bytes ||
           next.config_hash != current.config_hash;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Thin GPU KV/SWA serialization codec connecting GptOssEngine to TieredKvCoordinator (L2/L4).
class GptOssKvCodec final : public kv_tier::IKvPageCodec {
public:
    GptOssKvCodec(GptOssEngine& engine, kv_tier::ModelCacheIdentity identity)
        : engine_(engine), identity_(std::move(identity)) {}

    const kv_tier::ModelCacheIdentity& identity() const noexcept override {
        return identity_;
    }

    size_t serialized_kv_page_bytes(size_t valid_tokens) const noexcept override {
        return engine_.serialized_kv_page_bytes(valid_tokens);
    }

    size_t serialized_state_bytes(size_t committed_pos) const noexcept override {
        return engine_.serialized_swa_slot_bytes(committed_pos);
    }

    bool export_kv_page(int32_t page_id,
                        size_t valid_tokens,
                        void* host_dst,
                        size_t host_dst_bytes) override {
        return engine_.export_kv_page_to_host(page_id, valid_tokens, host_dst, host_dst_bytes);
    }

    bool import_kv_page(int32_t page_id,
                        size_t valid_tokens,
                        const void* host_src,
                        size_t host_src_bytes) override {
        return engine_.import_kv_page_from_host(page_id, valid_tokens, host_src, host_src_bytes);
    }

    bool export_state_slot(int32_t state_slot_id,
                           size_t committed_pos,
                           void* host_dst,
                           size_t host_dst_bytes) override {
        return engine_.export_swa_slot_to_host(state_slot_id, committed_pos, host_dst, host_dst_bytes);
    }

    bool import_state_slot(int32_t state_slot_id,
                           size_t committed_pos,
                           const void* host_src,
                           size_t host_src_bytes) override {
        return engine_.import_swa_slot_from_host(state_slot_id, committed_pos, host_src, host_src_bytes);
    }

private:
    GptOssEngine& engine_;
    kv_tier::ModelCacheIdentity identity_;
};

// Live SM120 IEngineBackend adapter wrapping GptOssEngine (MXFP4 MoE + alternating
// SWA-128 / Global BF16 attention). Runs a continuous-batching worker thread with:
//   - Chunked and batched prefill
//   - Unified mixed prefill + decode
//   - Lazy per-bucket CUDA Graph decode (B in {1,2,3,4,6,8,12,16,24,32,48,64})
//   - Prefix cache reuse via SessionPool + LRU SWA-256 ring slots + optional L2/L4 KV tiers
//   - Safe caller-owned streaming delivery and cancellation via GenerationDelivery
//   - Hot-reload reconfiguration (online watermark, drained scheduler update, or KV/SWA/graph
//     rebuild while keeping the 60.77 GiB model weights resident in VRAM)
class GptOssCudaBackend final : public IEngineBackend {
public:
    explicit GptOssCudaBackend(BackendConfig cfg = {});
    ~GptOssCudaBackend() override;

    GptOssCudaBackend(const GptOssCudaBackend&) = delete;
    GptOssCudaBackend& operator=(const GptOssCudaBackend&) = delete;

    const BackendConfig& config() const noexcept override { return cfg_; }
    const ModelSpec& model_spec() const noexcept override { return spec_; }
    size_t vocab_size() const noexcept override { return engine_cfg_.shape.vocab_size; }
    std::vector<int32_t> default_stop_token_ids() const override { return spec_.eos_token_ids; }
    bool is_dry_run() const noexcept override { return false; }
    bool is_ready() const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        return engine_ != nullptr && !stop_;
    }
    BudgetSnapshot budget() const override { return budget_; }
    BackendMetrics metrics() const override;

    GenerationSummary generate(const GenerationRequest& req,
                               const TokenCallback& on_token = {}) override;
    void reset_session_cache() override;
    std::optional<BudgetSnapshot> resident_budget(const BackendConfig& next) const override;
    void reconfigure(const BackendConfig& next) override;

    GptOssEngine& engine() { return *engine_; }
    const GptOssEngine& engine() const { return *engine_; }

    const ColdStartProfile& cold_start_profile() const noexcept { return cold_start_; }
    void set_stage_profile_enabled(bool enabled) override;
    void reset_stage_profile() override;
    std::optional<GenericStageProfileReport> generic_stage_profile_report() const override;
    GptOssStageProfileReport stage_profile_report() const;
    uint64_t extra_graph_bucket_hits(size_t bucket) const noexcept;

private:
    struct DeviceStepBuffers {
        CudaDeviceBuffer<int32_t> token_ids;            // sized for coalesced mixed H2D slab
        CudaDeviceBuffer<int32_t> positions;            // [max_tokens]
        CudaDeviceBuffer<int32_t> seq_ids;              // [max_tokens]
        CudaDeviceBuffer<int32_t> swa_slot_ids;         // [max_batch]
        CudaDeviceBuffer<int32_t> cu_seqlens_q;         // [max_batch + 1]
        CudaDeviceBuffer<int32_t> prefill_cu_seqlens_q; // [max_batch + 1]
        CudaDeviceBuffer<int32_t> emit_token_indices;   // [max_batch]
        CudaDeviceBuffer<int32_t> seq_lens;             // [max_batch]
        CudaDeviceBuffer<int32_t> block_table;          // [max_batch * max_pages]
        CudaDeviceBuffer<int32_t> out_token_ids;        // [max_batch]
        CudaDeviceBuffer<float> out_topk_vals;          // [max_batch * 64]
        CudaDeviceBuffer<int32_t> out_topk_ids;         // [max_batch * 64]
        CudaDeviceBuffer<nv_bfloat16> eager_logits;     // [1, vocab_size] (lazy for penalty/eager sampling)
        CudaDeviceBuffer<int32_t> prompt_ids_i32;
        CudaDeviceBuffer<int32_t> output_ids_i32;
    };

    struct PinnedHostBuffers {
        CudaPinnedBuffer<int32_t> token_ids;
        CudaPinnedBuffer<int32_t> positions;
        CudaPinnedBuffer<int32_t> seq_ids;
        CudaPinnedBuffer<int32_t> swa_slot_ids;
        CudaPinnedBuffer<int32_t> cu_seqlens_q;
        CudaPinnedBuffer<int32_t> prefill_cu_seqlens_q;
        CudaPinnedBuffer<int32_t> emit_token_indices;
        CudaPinnedBuffer<int32_t> seq_lens;
        CudaPinnedBuffer<int32_t> block_table;
        CudaPinnedBuffer<int32_t> out_token_ids;
        CudaPinnedBuffer<float> out_topk_vals;
        CudaPinnedBuffer<int32_t> out_topk_ids;
        CudaPinnedBuffer<int32_t> ar_input;
    };

    struct RequestState;
    struct WorkerContext;

    void allocate_step_buffers();
    void ensure_eager_logits_buffer();
    void ensure_penalty_buffers(size_t prompt_need, size_t output_need);
    void init_swa_slots_locked();
    void allocate_pad_session_locked();
    void destroy_pad_session_locked() noexcept;
    GptOssSwaAcquireResult acquire_swa_slot_locked(SessionId sid,
                                                   SessionId preferred_src_sid,
                                                   size_t matched_tokens);
    void release_swa_slot_pin_locked(int32_t slot, size_t committed_pos, bool keep_cached);
    void invalidate_swa_slot_for_session_locked(SessionId sid);
    void execute_write_plan_pages(const WritePlan& plan, cudaStream_t stream);
    bool ensure_decode_graph_bucket(size_t bucket, bool topk_mode, cudaStream_t stream);
    void prewarm_configured_graphs();
    void record_graph_bucket_locked(size_t bucket);

    // Worker loop helpers.
    void push_emitted_token(const std::shared_ptr<RequestState>& rs,
                            int32_t tok_id,
                            bool& hit_eos);
    void write_through_request(const std::shared_ptr<RequestState>& rs, bool include_tail_state);
    void finish_request(const std::shared_ptr<RequestState>& rs,
                        bool cancelled,
                        bool keep_cache,
                        std::exception_ptr err,
                        std::chrono::steady_clock::time_point t_end);
    void finalize_request(WorkerContext& ctx,
                          const std::shared_ptr<RequestState>& rs,
                          bool keep_cache,
                          std::exception_ptr err);
    void drain_deliveries(WorkerContext& ctx, bool discard_cache);
    void retire_active_request(WorkerContext& ctx,
                               const std::shared_ptr<RequestState>& rs,
                               bool keep_cache,
                               std::exception_ptr err);
    bool wait_and_dequeue_incoming(WorkerContext& ctx);
    bool admit_single_request(WorkerContext& ctx, const std::shared_ptr<RequestState>& rs);
    void admit_pending_requests(WorkerContext& ctx);
    void reap_cancelled_requests(WorkerContext& ctx);
    bool can_run_mixed_step(const WorkerContext& ctx,
                            const std::vector<ScheduledItem>& dec_items,
                            const std::vector<ScheduledItem>& pf_items) const;
    void run_mixed_step(WorkerContext& ctx,
                        const std::vector<ScheduledItem>& dec_items,
                        const std::vector<ScheduledItem>& pf_items);
    void run_prefill_group(WorkerContext& ctx,
                           const std::vector<ScheduledItem>& items,
                           bool eager_single);
    void run_prefill_step(WorkerContext& ctx, const std::vector<ScheduledItem>& pf_items);
    void run_decode_step(WorkerContext& ctx, const std::vector<ScheduledItem>& dec_items);
    void fail_all_on_worker_error(WorkerContext& ctx, std::exception_ptr err) noexcept;
    void initialize_runtime();
    void start_worker();
    void worker_loop(WorkerContext& ctx);

    template <typename Fn>
    decltype(auto) with_worker_paused(Fn&& fn) const;

    BackendConfig cfg_;
    ModelSpec spec_;
    GptOssEngineConfig engine_cfg_;
    SessionPoolConfig pool_cfg_{};
    BudgetSnapshot budget_{};
    ColdStartProfile cold_start_{};
    std::vector<size_t> effective_graph_buckets_;
    std::unique_ptr<GptOssEngine> engine_;
    std::unique_ptr<SessionPool> pool_;
    std::unique_ptr<kv_tier::TieredKvCoordinator> kv_tier_;
    DeviceStepBuffers step_buf_{};
    PinnedHostBuffers host_buf_{};
    size_t bucket_staged_lanes_ = 0;
    std::vector<size_t> ar_width_;

    // Permanent pinned pad session and SWA slot for CUDA Graph bucket padding.
    SessionId pad_session_id_ = kInvalidSession;
    PageId pad_page_id_ = kInvalidPage;
    int32_t pad_swa_slot_ = -1;

    // SWA-256 ring slot LRU manager (slots [0..max_swa_slots-2] active/cached; last slot = pad).
    GptOssSwaSlotManager swa_mgr_{};

    std::unordered_set<size_t> captured_buckets_;
    std::unordered_set<size_t> bucket_capture_failed_;
    std::unordered_set<size_t> captured_topk_buckets_;
    std::unordered_set<size_t> topk_bucket_capture_failed_;

    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    mutable std::condition_variable idle_cv_;
    std::deque<std::shared_ptr<RequestState>> incoming_queue_;
    std::atomic<size_t> inflight_enqueues_{0};
    bool delivery_ready_ = false;
    bool stop_ = false;
    bool worker_busy_ = true;
    size_t active_count_ = 0;
    size_t reset_waiters_ = 0;
    mutable size_t pause_waiters_ = 0;
    bool worker_paused_ = false;

    BackendMetrics metrics_{};
    uint64_t bucket_48_hits_ = 0;
    uint64_t bucket_64_hits_ = 0;
    uint64_t next_req_id_ = 1;
    SessionId last_session_id_ = kInvalidSession;

    std::thread worker_;
};

using GptOssEngineBackend = GptOssCudaBackend;

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
