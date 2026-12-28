#pragma once

#include "engine/core/app_backend.hpp"
#include "engine/core/kv_tier/coordinator.hpp"
#include "engine/core/sampling.hpp"
#include "engine/models/hy41/backend_register.hpp"
#include "engine/models/hy41/engine.hpp"

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "engine/core/cuda_raii.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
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
#include <vector>

namespace q4::engine {

// 纯 CPU 辅助函数（Q4_CUDA=ON 与 Q4_CUDA=OFF 均可用）。
void set_hy41_default_kv_dtype(hy41::Hy41KvDtype dt) noexcept;
hy41::Hy41KvDtype hy41_default_kv_dtype() noexcept;
bool hy41_adaptive_dfly2_enabled_from_env() noexcept;

hy41::Hy41EngineConfig to_hy41_engine_config(const BackendConfig& cfg);
BudgetSnapshot hy41_backend_budget_from_engine(const BackendConfig& cfg);

// 单条请求的 DFly2.1 自适应草稿槽位控制器状态。
// 初始按 0.65 乐观起步，让高接受率文本和代码在首步即用满全部草稿槽位；
// 若持续接受率偏低则自动降槽位或进入 16 步普通解码冷却，冷却结束后用 3 槽探测恢复。
struct Hy41AdaptiveDfly2State {
    double ema_accept = 0.65;
    int cooldown_ar_steps = 0;
    int steps_seen = 0;
    bool probe_after_cooldown = false;
};

inline size_t hy41_adaptive_dfly2_select_slots(Hy41AdaptiveDfly2State& st,
                                               size_t active_decode_batch_size,
                                               size_t max_allowed_slots,
                                               bool adaptive_enabled) noexcept {
    if (max_allowed_slots == 0u) return 0u;
    if (!adaptive_enabled) {
        return max_allowed_slots;
    }
    if (st.cooldown_ar_steps > 0) {
        --st.cooldown_ar_steps;
        return 0u;
    }
    if (st.probe_after_cooldown) {
        st.probe_after_cooldown = false;
        return std::min<size_t>(3u, max_allowed_slots);
    }
    if (st.steps_seen < 2) {
        return max_allowed_slots;
    }

    const double ema = st.ema_accept;
    size_t target = 0u;
    if (active_decode_batch_size <= 1u) {
        if (ema >= 0.35) {
            target = 7u;
        } else if (ema >= 0.22) {
            target = 4u;
        } else if (ema >= 0.12) {
            target = 2u;
        }
    } else if (active_decode_batch_size <= 4u) {
        if (ema >= 0.40) {
            target = 7u;
        } else if (ema >= 0.25) {
            target = 4u;
        }
    } else {
        if (ema >= 0.45) {
            target = 7u;
        } else if (ema >= 0.30) {
            target = 4u;
        }
    }

    if (target == 0u) {
        // 接受率持续偏低：进入 16 步普通解码冷却（本步计为第 1 步），结束后用 3 槽探测恢复。
        st.cooldown_ar_steps = 15;
        st.probe_after_cooldown = true;
        return 0u;
    }
    return std::min<size_t>(target, max_allowed_slots);
}

inline void hy41_adaptive_dfly2_observe(Hy41AdaptiveDfly2State& st,
                                        size_t drafted,
                                        size_t accepted) noexcept {
    if (drafted == 0u) return;
    const double alpha =
        static_cast<double>(std::min(accepted, drafted)) / static_cast<double>(drafted);
    st.ema_accept = 0.7 * st.ema_accept + 0.3 * alpha;
    ++st.steps_seen;
}

// 检测当前环境是否存在可用的 Blackwell/SM120 CUDA 设备。
bool hy41_cuda_backend_device_available(std::string* error = nullptr) noexcept;

// 插件工厂注册查询与显式注册入口。
bool hy41_cuda_backend_registered() noexcept;
void register_hy41_cuda_backend() noexcept;

// 运行时桥接辅助（供 apps/ 查询冷启动画像等，不耦合 core/app_backend.hpp）。
bool is_hy41_cuda_backend(const IEngineBackend& backend) noexcept;
std::optional<ColdStartProfile> get_hy41_backend_cold_start_profile(
    const IEngineBackend& backend);

// 纯 CPU 30 层 SWA-512 滑窗槽位 LRU 管理器。
struct Hy41SwaSlotEntry {
    SessionId owner_session = kInvalidSession;
    size_t committed_pos = 0;
    uint64_t lru_tick = 0;
    bool pinned = false;
};

struct Hy41SwaAcquireResult {
    int32_t slot = -1;
    int32_t copy_from_slot = -1;
    bool swa_reused = false;
};

class Hy41SwaSlotManager {
public:
    explicit Hy41SwaSlotManager(size_t total_slots = 0) { reset(total_slots); }

    void reset(size_t total_slots) {
        slots_.assign(total_slots, Hy41SwaSlotEntry{});
        lru_clock_ = 1;
    }

    size_t total_slots() const noexcept { return slots_.size(); }

    bool has_available_slot() const noexcept {
        for (const auto& e : slots_) {
            if (!e.pinned) return true;
        }
        return false;
    }

    Hy41SwaAcquireResult acquire(SessionId sid,
                                 SessionId preferred_src_sid,
                                 size_t matched_tokens) noexcept {
        Hy41SwaAcquireResult res{};
        const size_t n = slots_.size();
        if (n == 0) return res;

        int32_t src_slot = -1;
        int32_t empty_slot = -1;
        int32_t lru_any = -1;
        uint64_t lru_any_tick = UINT64_MAX;
        int32_t lru_other = -1;
        uint64_t lru_other_tick = UINT64_MAX;

        if (preferred_src_sid != kInvalidSession && matched_tokens > 0) {
            for (size_t i = 0; i < n; ++i) {
                const auto& e = slots_[i];
                if (e.owner_session == preferred_src_sid && e.committed_pos == matched_tokens) {
                    src_slot = static_cast<int32_t>(i);
                    break;
                }
            }
        }

        for (size_t i = 0; i < n; ++i) {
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
        if (chosen < 0) return res;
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
        if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return;
        slots_[static_cast<size_t>(slot)].committed_pos = committed_pos;
        slots_[static_cast<size_t>(slot)].lru_tick = ++lru_clock_;
    }

    void release_pin(int32_t slot, size_t committed_pos, bool keep_cached) noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return;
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

private:
    std::vector<Hy41SwaSlotEntry> slots_;
    uint64_t lru_clock_ = 1;
};

// 计算带 SWA-512 与 IndexPool 4-token 对齐的前缀重算起始位置。
inline size_t hy41_compute_prefill_recompute_start(
    size_t matched_tokens,
    size_t prompt_len,
    bool swa_reused,
    size_t swa_window = hy41::Hy41Config::kSwaWindowSize) noexcept {
    if (prompt_len == 0) return 0;
    const size_t m = std::min(matched_tokens, prompt_len);
    if (m == 0) return 0;
    if (swa_reused) {
        return (m == prompt_len) ? (prompt_len - 1u) : m;
    }
    const size_t back = std::min(m, swa_window);
    size_t start = m - back;
    // 向下对齐到 4-token 分组边界，确保 IndexPool 尾部状态无需旧 token 键即可精确重建。
    start -= (start % hy41::Hy41Config::kIndexerCompressRatio);
    if (start >= prompt_len) {
        start = prompt_len - 1u;
    }
    return start;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// 连接 Hy41Engine 与 TieredKvCoordinator（可选 L2 主机内存分页缓存）的编解码器。
class Hy41KvCodec final : public kv_tier::IKvPageCodec {
public:
    Hy41KvCodec(hy41::Hy41Engine& engine, kv_tier::ModelCacheIdentity identity)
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
    hy41::Hy41Engine& engine_;
    kv_tier::ModelCacheIdentity identity_;
};

// Hy4.1-flash-INT4 实时 SM120 IEngineBackend 适配器：
// 接入 SessionPool、Scheduler、可选 L2 主机内存分页缓存、SigLIP2 视觉编码与 DFly2.1 无损投机解码。
class Hy41EngineBackend final : public IEngineBackend {
public:
    explicit Hy41EngineBackend(BackendConfig cfg = {});
    ~Hy41EngineBackend() override;

    Hy41EngineBackend(const Hy41EngineBackend&) = delete;
    Hy41EngineBackend& operator=(const Hy41EngineBackend&) = delete;

    const BackendConfig& config() const noexcept override { return cfg_; }
    const ModelSpec& model_spec() const noexcept override { return spec_; }
    size_t vocab_size() const noexcept override { return hy41::Hy41Config::kVocabSize; }
    std::vector<int32_t> default_stop_token_ids() const override {
        return default_stop_tokens_;
    }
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

    hy41::Hy41Engine& engine() { return *engine_; }
    const hy41::Hy41Engine& engine() const { return *engine_; }
    const ColdStartProfile& cold_start_profile() const noexcept { return cold_start_; }

    void set_stage_profile_enabled(bool enabled) override;
    void reset_stage_profile() override;
    std::optional<GenericStageProfileReport> generic_stage_profile_report() const override;

private:
    struct RequestState;
    struct Dfly2BatchCandidate;
    struct WorkerContext;

    void execute_write_plan_pages(const WritePlan& plan, cudaStream_t stream);
    void ensure_write_pages(WorkerContext& ctx,
                            RequestState& rs,
                            size_t start,
                            size_t needed_tokens,
                            const char* stage_label);
    void write_through_request(const std::shared_ptr<RequestState>& rs, bool include_tail_state);
    void push_emitted_token(const std::shared_ptr<RequestState>& rs,
                            int32_t tok_id,
                            bool from_draft,
                            bool& hit_eos);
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
    bool admit_single_request(WorkerContext& ctx, const std::shared_ptr<RequestState>& rs);
    void run_prefill_item(WorkerContext& ctx,
                          const std::shared_ptr<RequestState>& rs,
                          const ScheduledItem& item);
    void run_decode_item(WorkerContext& ctx,
                         const std::shared_ptr<RequestState>& rs,
                         const ScheduledItem& item,
                         size_t want_drafts);
    void run_decode_batch_ar(WorkerContext& ctx,
                             std::span<const std::shared_ptr<RequestState>> batch);
    void run_decode_batch_dfly2(WorkerContext& ctx,
                                std::span<const Dfly2BatchCandidate> batch);
    void worker_loop();

    BackendConfig cfg_;
    ModelSpec spec_;
    hy41::Hy41EngineConfig engine_cfg_;
    std::vector<int32_t> default_stop_tokens_{hy41::Hy41Config::kEosTokenId};
    bool adaptive_dfly2_enabled_ = true;
    SessionPoolConfig pool_cfg_{};
    BudgetSnapshot budget_{};
    ColdStartProfile cold_start_{};
    std::unique_ptr<hy41::Hy41Engine> engine_;
    std::unique_ptr<SessionPool> pool_;
    std::unique_ptr<kv_tier::TieredKvCoordinator> kv_tier_;
    Hy41SwaSlotManager swa_mgr_{};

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

    BackendMetrics metrics_{};
    uint64_t next_req_id_ = 1;
    SessionId last_session_id_ = kInvalidSession;

    std::thread worker_;
};

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
