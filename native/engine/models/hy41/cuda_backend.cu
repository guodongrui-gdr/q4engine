#include "engine/models/hy41/cuda_backend.hpp"
#include "engine/core/cuda_device.hpp"
#include "engine/core/generation_delivery.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include <cuda_runtime.h>
#endif

namespace q4::engine {

namespace {

std::atomic<int> g_hy41_explicit_kv_dtype{-1};

inline void set_err(std::string* error, std::string msg) {
    if (error != nullptr) {
        *error = std::move(msg);
    }
}

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

inline std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

inline hy41::Hy41KvDtype parse_hy41_kv_dtype(std::string_view raw) {
    const std::string_view sv = trim_ascii_ws(raw);
    if (ascii_iequals(sv, "fp8") || ascii_iequals(sv, "e4m3") || sv == "1") {
        return hy41::Hy41KvDtype::Fp8;
    }
    if (ascii_iequals(sv, "bf16") || sv == "0") {
        return hy41::Hy41KvDtype::Bf16;
    }
    throw std::invalid_argument("Hy41EngineBackend: unsupported kv_cache_dtype '" +
                                std::string(raw) + "' (expected 'bf16' or 'fp8')");
}

inline BudgetSnapshot hy41_backend_budget_from_engine_config(const hy41::Hy41EngineConfig& ec) {
    const hy41::Hy41EngineMemoryPlan plan = hy41::plan_hy41_engine_memory(ec);
    BudgetSnapshot snap{};
    snap.weights = WeightBudget{};
    snap.weights.dense_bf16_unaligned_bytes =
        plan.weights.bf16_pool_bytes + plan.weights.fp32_pool_bytes;
    snap.weights.dense_bf16_aligned_bytes =
        plan.weights.bf16_pool_bytes + plan.weights.fp32_pool_bytes;
    snap.weights.fp8_expert_weights_aligned_bytes =
        plan.weights.int4_packed_pool_bytes + plan.weights.fp8_weight_pool_bytes;
    snap.weights.ple_staging_device_bytes = plan.engram_staging_vram_bytes;
    snap.weights.ple_table_fp8_bytes = plan.engram_host_mmap_bytes;
    snap.weights.scratch_arena_bytes = plan.scratch_arena_bytes;
    snap.max_kv_pages = plan.max_kv_pages;
    snap.max_resident_states = plan.max_swa_slots;
    snap.kv_cache_bytes = plan.sparse_kv_pool_bytes + plan.indexpool_keys_pool_bytes;
    snap.resident_state_bytes = plan.swa_ring_pool_bytes + plan.slot_meta_vram_bytes;
    snap.cuda_graph_overhead_bytes = plan.dfly2_workspace_bytes;
    return snap;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

std::unique_ptr<IEngineBackend> create_hy41_engine_backend_impl(const BackendConfig& cfg,
                                                                std::string* error) {
    if (!hy41_cuda_backend_device_available(error)) {
        return nullptr;
    }
    try {
        return std::make_unique<Hy41EngineBackend>(cfg);
    } catch (const std::exception& e) {
        set_err(error, std::string("Hy41EngineBackend initialization failed: ") + e.what());
        return nullptr;
    } catch (...) {
        set_err(error, "Hy41EngineBackend initialization failed with unknown exception");
        return nullptr;
    }
}

inline SamplingConfig make_hy41_sampling_config(const GenerationRequest& req) noexcept {
    SamplingConfig sc{};
    const bool penalties = has_sampling_penalties(req);
    sc.temperature = (req.greedy && !penalties) ? 0.0f : static_cast<float>(req.temperature);
    sc.top_k = req.top_k > 0 ? static_cast<int>(req.top_k) : 0;
    sc.top_p = static_cast<float>(req.top_p);
    sc.min_p = 0.0f;
    sc.repetition_penalty = static_cast<float>(req.repetition_penalty);
    sc.frequency_penalty = static_cast<float>(req.frequency_penalty);
    sc.presence_penalty = static_cast<float>(req.presence_penalty);
    return sc;
}

inline SessionPoolConfig make_hy41_pool_config(const BackendConfig& cfg,
                                               const hy41::Hy41EngineConfig& ec) noexcept {
    SessionPoolConfig pc{};
    pc.max_pages = std::max<size_t>(ec.max_kv_pages, 2u);
    pc.max_state_slots = 0u;
    pc.page_tokens = hy41::kHy41PageTokens;
    pc.compress_ratio = 1u;
    pc.max_context_tokens = hy41::Hy41Config::kMaxContextTokens;
    pc.kv_page_bytes = hy41::hy41_total_kv_page_bytes(ec.kv_dtype);
    pc.resident_state_bytes = 0u;
    pc.vllm_align_tokens = hy41::kHy41PageTokens;
    pc.uses_resident_states = false;
    pc.max_seq_len = std::min<size_t>(cfg.max_seq_len, hy41::Hy41Config::kMaxContextTokens);
    pc.config_hash = cfg.config_hash;
    pc.enable_prefix_cache = true;
    pc.enable_resident_tail = true;
    pc.enable_checkpoints = false;
    return pc;
}

inline SchedulerConfig make_hy41_scheduler_config(const BackendConfig& cfg,
                                                  const hy41::Hy41EngineConfig& ec) {
    SchedulerConfig sc{};
    sc.max_batch_size = std::max<size_t>(ec.max_batch_size, 1u);
    const size_t safe_chunk = std::min<size_t>(
        hy41::kHy41SafePrefillChunk,
        ec.max_batched_tokens > 0 ? ec.max_batched_tokens : hy41::kHy41SafePrefillChunk);
    const size_t req_chunk = cfg.max_prefill_chunk > 0 ? cfg.max_prefill_chunk : safe_chunk;
    sc.max_batched_tokens = safe_chunk;
    sc.max_prefill_chunk = std::max<size_t>(1u, std::min<size_t>(req_chunk, safe_chunk));
    sc.max_prefill_chunk_with_decode = cfg.max_prefill_chunk_with_decode;
    sc.decode_steps_per_prefill_chunk = cfg.decode_steps_per_prefill_chunk;
    sc.decode_recent_grace_steps = cfg.decode_recent_grace_steps;
    sc.short_prefill_fast_tokens = cfg.short_prefill_fast_tokens;
    sc.short_prefill_first = cfg.short_prefill_first;
    sc.max_context_limit = hy41::Hy41Config::kMaxContextTokens;
    sc.max_seq_len = std::min<size_t>(cfg.max_seq_len, hy41::Hy41Config::kMaxContextTokens);
    sc.mtp_depth = 0u;
    return sc;
}

template <typename Delivery>
inline bool is_caller_cancelled(const std::shared_ptr<Delivery>& delivery) {
    std::lock_guard<std::mutex> lock(delivery->mu);
    return delivery->cancelled;
}

// 适配 CUDA Graph 化 DFly2.1 的自适应草稿槽位控制器：
// 前 4 步先以满槽位观察稳定接受率，避免早期 2 步抖动误降级；
// 接受率持续过低时进入 12 步普通解码冷却（本步计为第 1 步），结束后用 3 槽探测恢复。
size_t select_hy41_adaptive_dfly2_slots(Hy41AdaptiveDfly2State& st,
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
    if (st.steps_seen < 4) {
        return max_allowed_slots;
    }

    const double ema = st.ema_accept;
    size_t target = 0u;
    if (active_decode_batch_size <= 1u) {
        if (ema >= 0.25) {
            target = 7u;
        } else if (ema >= 0.16) {
            target = 4u;
        } else if (ema >= 0.10) {
            target = 2u;
        }
    } else if (active_decode_batch_size <= 4u) {
        if (ema >= 0.28) {
            target = 7u;
        } else if (ema >= 0.18) {
            target = 4u;
        } else if (ema >= 0.14) {
            target = 2u;
        }
    } else {
        if (ema >= 0.30) {
            target = 7u;
        } else if (ema >= 0.20) {
            target = 4u;
        } else if (ema >= 0.16) {
            target = 2u;
        }
    }

    if (target == 0u) {
        // 接受率持续偏低：进入 12 步普通解码冷却（本步计为第 1 步），结束后用 3 槽探测恢复。
        st.cooldown_ar_steps = 11;
        st.probe_after_cooldown = true;
        return 0u;
    }
    return std::min<size_t>(target, max_allowed_slots);
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// 静态自动注册器：链接 q4_engine_hy41_backend 时自动向 ModelBackendRegistry 注册 Hy41Flash。
struct Hy41CudaBackendAutoRegistrar {
    Hy41CudaBackendAutoRegistrar() noexcept {
        register_hy41_cuda_backend();
    }
};
const Hy41CudaBackendAutoRegistrar kHy41CudaBackendAutoRegistrar{};

} // namespace

// ============================================================================
// 纯 CPU 公共接口（Q4_CUDA=ON 与 Q4_CUDA=OFF 均编译）
// ============================================================================

void set_hy41_default_kv_dtype(hy41::Hy41KvDtype dt) noexcept {
    g_hy41_explicit_kv_dtype.store(static_cast<int>(dt), std::memory_order_release);
}

hy41::Hy41KvDtype hy41_default_kv_dtype() noexcept {
    const int explicit_val = g_hy41_explicit_kv_dtype.load(std::memory_order_acquire);
    if (explicit_val == static_cast<int>(hy41::Hy41KvDtype::Fp8)) {
        return hy41::Hy41KvDtype::Fp8;
    }
    if (explicit_val == static_cast<int>(hy41::Hy41KvDtype::Bf16)) {
        return hy41::Hy41KvDtype::Bf16;
    }
    if (const char* env_fp8 = std::getenv("Q4_HY41_KV_FP8");
        env_fp8 != nullptr && env_fp8[0] != '\0') {
        const std::string_view sv = trim_ascii_ws(env_fp8);
        if (sv == "1" || ascii_iequals(sv, "true") || ascii_iequals(sv, "on")) {
            return hy41::Hy41KvDtype::Fp8;
        }
        if (sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off")) {
            return hy41::Hy41KvDtype::Bf16;
        }
    }
    if (const char* env = std::getenv("Q4_HY41_KV_DTYPE"); env != nullptr && env[0] != '\0') {
        const std::string_view sv = trim_ascii_ws(env);
        if (ascii_iequals(sv, "fp8") || ascii_iequals(sv, "e4m3") || sv == "1") {
            return hy41::Hy41KvDtype::Fp8;
        }
        if (ascii_iequals(sv, "bf16") || sv == "0") {
            return hy41::Hy41KvDtype::Bf16;
        }
    }
    return hy41::Hy41KvDtype::Bf16;
}

bool hy41_adaptive_dfly2_enabled_from_env() noexcept {
    if (const char* env = std::getenv("Q4_HY41_ADAPTIVE_DFLY2");
        env != nullptr && env[0] != '\0') {
        const std::string_view sv = trim_ascii_ws(env);
        if (sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off")) {
            return false;
        }
    }
    return true;
}

hy41::Hy41EngineConfig to_hy41_engine_config(const BackendConfig& cfg) {
    hy41::Hy41EngineConfig ec{};
    ec.model_dir = cfg.model_dir;
    // 默认并发上限提升至 32，后续再按 KV 页容量和显存预算收敛。
    ec.max_batch_size = std::clamp<size_t>(cfg.max_batch_size, 1u, 32u);
    ec.max_batched_tokens = std::clamp<size_t>(
        cfg.max_batched_tokens > 0 ? cfg.max_batched_tokens : 1024u,
        64u, hy41::kHy41SafePrefillChunk);
    ec.max_kv_pages = std::max<size_t>(cfg.max_kv_pages, 2u);
    ec.max_swa_slots = ec.max_batch_size + 2u;
    ec.scratch_bytes =
        (cfg.scratch_arena_bytes == kDefaultScratchArenaBytes) ? 0u : cfg.scratch_arena_bytes;
    if (!cfg.kv_cache_dtype.empty()) {
        ec.kv_dtype = parse_hy41_kv_dtype(cfg.kv_cache_dtype);
    } else {
        ec.kv_dtype = hy41_default_kv_dtype();
    }
    ec.gpu_memory_utilization = cfg.gpu_memory_utilization;
    ec.max_kv_pages_explicit = cfg.max_kv_pages_explicit;
    ec.config_hash = cfg.config_hash;

    if (const char* env_df = std::getenv("Q4_HY41_DISABLE_DFLY2");
        env_df != nullptr && env_df[0] == '1' && env_df[1] == '\0') {
        ec.enable_dfly2_spec = false;
    }
    if (const char* env_graph = std::getenv("Q4_HY41_DISABLE_GRAPH");
        env_graph != nullptr && env_graph[0] == '1' && env_graph[1] == '\0') {
        ec.enable_cuda_graph = false;
    }
    if (const char* env_df_graph = std::getenv("Q4_HY41_DISABLE_DFLY2_GRAPH");
        env_df_graph != nullptr && env_df_graph[0] == '1' && env_df_graph[1] == '\0') {
        ec.enable_dfly2_graph = false;
    }
    if (!ec.enable_cuda_graph) {
        ec.enable_dfly2_graph = false;
    }
    if (cfg.dflash_block_size >= 2u && cfg.dflash_block_size <= hy41::Hy41Config::kDflyBlockSize) {
        ec.dfly2_draft_slots = cfg.dflash_block_size - 1u;
    }

    if (!cfg.dry_run && !is_cuda_visible_devices_empty()) {
        const DeviceProfile prof = get_device_profile();
        if (prof.valid && prof.total_vram_bytes > 0u) {
            ec.vram_capacity_bytes = prof.total_vram_bytes;
        }
    }

    if (cfg.gpu_memory_utilization != 0.0) {
        size_t total_b = ec.vram_capacity_bytes;
        size_t free_b = ec.vram_capacity_bytes;
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        if (!cfg.dry_run && !is_cuda_visible_devices_empty()) {
            Q4_CHECK(cudaMemGetInfo(&free_b, &total_b));
            ec.vram_capacity_bytes = total_b;
        }
#endif
        hy41::Hy41KvAutoSizeResult auto_res = hy41::resolve_hy41_auto_kv_pages(
            ec, total_b, free_b, cfg.gpu_memory_utilization, cfg.max_kv_pages_explicit);
        if (!auto_res.ok && ec.max_batch_size > 16u) {
            // 若高并发滑窗槽位挤占自动显存规划空间，回退至 16 并发保留 KV 页预算。
            ec.max_batch_size = 16u;
            ec.max_swa_slots = ec.max_batch_size + 2u;
            auto_res = hy41::resolve_hy41_auto_kv_pages(
                ec, total_b, free_b, cfg.gpu_memory_utilization, cfg.max_kv_pages_explicit);
        }
        if (!auto_res.ok) {
            throw std::runtime_error(auto_res.error);
        }
        ec.max_kv_pages = auto_res.resolved_max_kv_pages;
        if (ec.max_batch_size > 16u && ec.max_kv_pages < ec.max_batch_size) {
            ec.max_batch_size = std::max<size_t>(1u, ec.max_kv_pages);
            ec.max_swa_slots = ec.max_batch_size + 2u;
        }
    } else if (ec.max_batch_size > 16u) {
        // 固定 KV 页数时，按可用 KV 页数与总显存预算限制并发上限。
        if (ec.max_kv_pages < ec.max_batch_size) {
            ec.max_batch_size = std::max<size_t>(1u, ec.max_kv_pages);
            ec.max_swa_slots = ec.max_batch_size + 2u;
        }
        while (ec.max_batch_size > 16u && !hy41::plan_hy41_engine_memory(ec).fits_vram) {
            --ec.max_batch_size;
            ec.max_swa_slots = ec.max_batch_size + 2u;
        }
    }
    return ec;
}

BudgetSnapshot hy41_backend_budget_from_engine(const BackendConfig& cfg) {
    return hy41_backend_budget_from_engine_config(to_hy41_engine_config(cfg));
}

bool hy41_cuda_backend_device_available(std::string* error) noexcept {
    DeviceProfile prof{};
    std::string warning;
    const bool ok = probe_blackwell_device(error, &prof, &warning);
    if (ok && !warning.empty()) {
        std::fprintf(stderr, "Hy41EngineBackend warning: %s\n", warning.c_str());
    }
    return ok;
}

bool hy41_cuda_backend_registered() noexcept {
    try {
        const auto desc = ModelBackendRegistry::instance().find(ModelArchitecture::Hy41Flash);
        return desc.has_value() && static_cast<bool>(desc->create_cuda) &&
               static_cast<bool>(desc->estimate_budget);
    } catch (...) {
        return false;
    }
}

void register_hy41_cuda_backend() noexcept {
    try {
        ModelBackendDescriptor desc{};
        desc.arch = ModelArchitecture::Hy41Flash;
        desc.name = "hy_v4_flash";
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        desc.create_cuda = [](const BackendConfig& cfg,
                              const ModelSpec&,
                              std::string* error) -> std::unique_ptr<IEngineBackend> {
            return create_hy41_engine_backend_impl(cfg, error);
        };
#else
        desc.create_cuda = [](const BackendConfig&,
                              const ModelSpec&,
                              std::string* error) -> std::unique_ptr<IEngineBackend> {
            set_err(error, "Hy4.1 CUDA backend is not compiled in this CPU-only build");
            return nullptr;
        };
#endif
        desc.estimate_budget = [](const BackendConfig& cfg,
                                  const ModelSpec&) -> BudgetSnapshot {
            return hy41_backend_budget_from_engine(cfg);
        };
        ModelBackendRegistry::instance().register_backend(std::move(desc));
    } catch (...) {
        // 保持 noexcept 契约。
    }
}

bool is_hy41_cuda_backend(const IEngineBackend& backend) noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    return dynamic_cast<const Hy41EngineBackend*>(&backend) != nullptr;
#else
    (void)backend;
    return false;
#endif
}

std::optional<ColdStartProfile> get_hy41_backend_cold_start_profile(
    const IEngineBackend& backend) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (const auto* hb = dynamic_cast<const Hy41EngineBackend*>(&backend)) {
        return hb->cold_start_profile();
    }
#else
    (void)backend;
#endif
    return std::nullopt;
}

// ============================================================================
// 实时 SM120 Hy41EngineBackend 实现
// ============================================================================

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct Hy41EngineBackend::RequestState : detail::GenerationDelivery {
    GenerationRequest req{};
    uint64_t request_id = 0;
    uint64_t cfg_hash = 0;
    std::chrono::steady_clock::time_point t0{};
    bool penalties_active = false;
    SamplingConfig sampling{};
    RequestRng rng{std::nullopt};

    // 工作线程专用状态。
    SessionId sid = kInvalidSession;
    int32_t swa_slot = -1;
    std::vector<PageId> pages;
    uint64_t pages_exclusive_epoch = 0;
    hy41::Hy41PositionIds3D prompt_pos3d{};
    int32_t rope_delta = 0;
    CudaDeviceBuffer<__nv_bfloat16> vision_features{};
    size_t total_vision_tokens = 0;
    size_t consumed_vision_tokens = 0;

    bool first_token_recorded = false;
    std::chrono::steady_clock::time_point t_first_token{};
    std::optional<int32_t> pending_tok;
    int32_t last_tok_1 = hy41::Hy41Config::kEngramPadId;
    int32_t last_tok_2 = hy41::Hy41Config::kEngramPadId;
    size_t committed_pos = 0;
    size_t kv_tier_written_full_pages = 0;
    size_t kv_tier_last_tail_pos = 0;
    Hy41AdaptiveDfly2State dfly2_adaptive{};
};

struct Hy41EngineBackend::Dfly2BatchCandidate {
    std::shared_ptr<RequestState> request;
    uint8_t want_drafts = 0;
};

struct Hy41EngineBackend::WorkerContext {
    struct PendingDelivery {
        std::shared_ptr<RequestState> request;
        bool keep_cache = false;
        std::chrono::steady_clock::time_point generated_at{};
    };

    struct PenaltyDfly2Item {
        std::shared_ptr<RequestState> request;
        ScheduledItem item{};
        uint8_t want_drafts = 0;
    };

    Scheduler sched;
    ScheduleOutput step_out{};
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>> active_map;
    std::deque<std::shared_ptr<RequestState>> pending_admissions;
    std::vector<PendingDelivery> pending_deliveries;
    cudaStream_t stream = nullptr;

    // 每次有新会话通过前缀复用共享页时递增，用于安全跳过同页重复 prepare_write。
    uint64_t prefix_attach_epoch = 1;

    // 预分配复用缓冲区，避免稳态逐词解码步中产生堆内存分配。
    std::vector<std::shared_ptr<RequestState>> to_cancel;
    std::vector<Dfly2BatchCandidate> dfly2_batch;
    std::vector<PenaltyDfly2Item> dfly2_penalty_items;
    std::vector<std::shared_ptr<RequestState>> ar_batch;
    std::vector<std::shared_ptr<RequestState>> ready_reqs;
    std::vector<int32_t> anchor_tokens;
    std::vector<size_t> start_positions;
    std::vector<uint8_t> req_want_drafts;
    std::vector<hy41::Hy41DecodeBatchItem> ar_engine_items;
    std::vector<hy41::Hy41Dfly2BatchItem> dfly2_engine_items;
    std::vector<int32_t> emitted_tokens;
    std::vector<hy41::Hy41Engine::Dfly2StepOutcome> dfly2_outcomes;
    std::vector<int32_t> verified_kv_tokens;
    WritePlan write_plan{};
    std::string pool_err;

    WorkerContext(SchedulerConfig sc, cudaStream_t s)
        : sched(std::move(sc)), stream(s) {
        const size_t max_b = std::max<size_t>(sched.config().max_batch_size, 1u);
        step_out.items.reserve(max_b);
        to_cancel.reserve(max_b);
        dfly2_batch.reserve(max_b);
        dfly2_penalty_items.reserve(max_b);
        ar_batch.reserve(max_b);
        ready_reqs.reserve(max_b);
        anchor_tokens.reserve(max_b);
        start_positions.reserve(max_b);
        req_want_drafts.reserve(max_b);
        ar_engine_items.reserve(max_b);
        dfly2_engine_items.reserve(std::min<size_t>(max_b, hy41::kDfly2MaxBatchSize));
        emitted_tokens.reserve(max_b);
        dfly2_outcomes.reserve(std::min<size_t>(max_b, hy41::kDfly2MaxBatchSize));
        verified_kv_tokens.reserve(hy41::Hy41Config::kDflyBlockSize);
        write_plan.target_pages.reserve(64u);
    }
};

Hy41EngineBackend::Hy41EngineBackend(BackendConfig cfg)
    : cfg_(std::move(cfg)),
      spec_(resolve_model_spec(cfg_.model_dir,
                               cfg_.architecture.empty()
                                   ? std::string_view("hy_v4_flash")
                                   : std::string_view(cfg_.architecture))),
      engine_cfg_(to_hy41_engine_config(cfg_)),
      default_stop_tokens_{hy41::Hy41Config::kEosTokenId},
      adaptive_dfly2_enabled_(hy41_adaptive_dfly2_enabled_from_env()) {
    std::string dev_err;
    if (!hy41_cuda_backend_device_available(&dev_err)) {
        throw std::runtime_error(dev_err);
    }

    cfg_.dry_run = false;
    cfg_.max_kv_pages = engine_cfg_.max_kv_pages;
    spec_.vocab_size = hy41::Hy41Config::kVocabSize;
    spec_.eos_token_ids.assign(1u, hy41::Hy41Config::kEosTokenId);
    spec_.session_geometry.page_tokens = hy41::kHy41PageTokens;
    spec_.session_geometry.kv_page_bytes = hy41::hy41_total_kv_page_bytes(engine_cfg_.kv_dtype);
    spec_.session_geometry.uses_resident_states = false;
    spec_.session_geometry.max_context_tokens = hy41::Hy41Config::kMaxContextTokens;

    budget_ = hy41_backend_budget_from_engine_config(engine_cfg_);

    engine_ = std::make_unique<hy41::Hy41Engine>(engine_cfg_);
    engine_cfg_ = engine_->config();
    cfg_.max_kv_pages = engine_cfg_.max_kv_pages;
    budget_ = hy41_backend_budget_from_engine_config(engine_cfg_);
    cold_start_ = engine_->cold_start_profile();

    pool_cfg_ = make_hy41_pool_config(cfg_, engine_cfg_);
    pool_ = std::make_unique<SessionPool>(pool_cfg_);
    swa_mgr_.reset(engine_->memory_plan().max_swa_slots);

    std::fprintf(stderr,
                 "Hy41EngineBackend cold-start (%s, kv=%s, pages=%zu, swa_slots=%zu, vision=%s, engram=%s, dfly2=%s):\n%s\n",
                 engine_cfg_.model_dir.c_str(),
                 hy41::hy41_kv_dtype_name(engine_cfg_.kv_dtype),
                 engine_cfg_.max_kv_pages,
                 engine_->memory_plan().max_swa_slots,
                 engine_->has_vision() ? "on" : "off",
                 engine_->has_engram() ? "on" : "off",
                 engine_->has_dfly2() ? "on" : "off",
                 cold_start_.format_text().c_str());

    if (cfg_.kv_tier.enabled()) {
        kv_tier::ModelCacheIdentity ident{};
        ident.arch_name = "hy_v4_flash";
        ident.model_id = cfg_.model_id;
        ident.kv_dtype = (engine_cfg_.kv_dtype == hy41::Hy41KvDtype::Fp8)
                             ? "fp8_mla_swa512"
                             : "bf16_mla_swa512";
        ident.config_hash = pool_cfg_.config_hash;
        ident.page_tokens = static_cast<uint32_t>(hy41::kHy41PageTokens);
        ident.kv_page_bytes =
            static_cast<uint32_t>(engine_->serialized_kv_page_bytes(hy41::kHy41PageTokens));
        ident.state_bytes = static_cast<uint32_t>(
            engine_->serialized_swa_slot_bytes(hy41::Hy41Config::kSwaWindowSize));
        ident.extra_flags = engine_->has_dfly2() ? 1u : 0u;
        ident.prefill_tokens_per_sec = 4000.0;
        auto codec = std::make_shared<Hy41KvCodec>(*engine_, std::move(ident));
        kv_tier_ = std::make_unique<kv_tier::TieredKvCoordinator>(cfg_.kv_tier, std::move(codec));
    }

    metrics_.budget = budget_;
    {
        std::lock_guard<std::mutex> lock(mu_);
        worker_busy_ = true;
    }
    worker_ = std::thread([this]() { worker_loop(); });
}

Hy41EngineBackend::~Hy41EngineBackend() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
    if (engine_ != nullptr) {
        (void)cudaStreamSynchronize(engine_->primary_stream());
    }
    kv_tier_.reset();
}

BackendMetrics Hy41EngineBackend::metrics() const {
    std::lock_guard<std::mutex> lock(mu_);
    BackendMetrics out = metrics_;
    if (pool_ != nullptr) {
        out.session_stats = pool_->stats();
        out.session_capacity = pool_->capacity_snapshot();
    }
    out.budget = budget_;
    if (kv_tier_ != nullptr) {
        out.kv_tier_stats = kv_tier_->stats();
    }
    return out;
}

void Hy41EngineBackend::reset_session_cache() {
    std::unique_lock<std::mutex> lock(mu_);
    ++reset_waiters_;
    cv_.notify_all();
    idle_cv_.wait(lock, [&]() {
        return stop_ ||
               (!worker_busy_ && incoming_queue_.empty() && active_count_ == 0 &&
                inflight_enqueues_.load(std::memory_order_acquire) == 0);
    });
    if (!stop_) {
        if (engine_ != nullptr) {
            (void)cudaStreamSynchronize(engine_->primary_stream());
        }
        pool_ = std::make_unique<SessionPool>(pool_cfg_);
        swa_mgr_.reset(engine_->memory_plan().max_swa_slots);
        last_session_id_ = kInvalidSession;
        if (kv_tier_ != nullptr) {
            kv_tier_->clear();
        }
    }
    --reset_waiters_;
    cv_.notify_all();
}

void Hy41EngineBackend::set_stage_profile_enabled(bool enabled) {
    if (engine_ != nullptr) {
        engine_->set_stage_profile_enabled(enabled);
    }
}

void Hy41EngineBackend::reset_stage_profile() {
    if (engine_ != nullptr) {
        engine_->reset_stage_profile();
    }
}

std::optional<GenericStageProfileReport> Hy41EngineBackend::generic_stage_profile_report() const {
    if (engine_ == nullptr) return std::nullopt;
    return GenericStageProfileReport::from_basic(
        engine_->stage_profile_report(),
        StageProfileTextOptions{"Hy4.1 Stage Profile", /*tabular=*/false, 0u},
        StageProfileJsonOptions{
            /*stages_as_object=*/true,
            /*include_per_step_us=*/false,
            /*skip_zero_calls=*/false});
}

GenerationSummary Hy41EngineBackend::generate(const GenerationRequest& req,
                                              const TokenCallback& on_token) {
    if (req.prompt_ids.empty()) {
        throw std::invalid_argument("Hy41EngineBackend::generate: prompt_ids must not be empty");
    }
    for (int32_t tok : req.prompt_ids) {
        if (tok < 0 || static_cast<size_t>(tok) >= hy41::Hy41Config::kVocabSize) {
            throw std::out_of_range(
                "Hy41EngineBackend::generate: prompt token id out of vocab range [0, 120831]: " +
                std::to_string(tok));
        }
    }

    auto rs = std::make_shared<RequestState>();
    rs->req = req;
    rs->t0 = std::chrono::steady_clock::now();
    rs->has_callback = static_cast<bool>(on_token);
    rs->penalties_active = has_sampling_penalties(req);
    rs->sampling = make_hy41_sampling_config(req);
    rs->rng = RequestRng(req.seed);
    rs->summary.prompt_tokens = req.prompt_ids.size();

    if (req.is_cancelled && req.is_cancelled()) {
        rs->summary.finish_reason = "cancelled";
        return rs->summary;
    }

    inflight_enqueues_.fetch_add(1, std::memory_order_acq_rel);
    {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&]() { return stop_ || reset_waiters_ == 0; });
        if (stop_) {
            inflight_enqueues_.fetch_sub(1, std::memory_order_acq_rel);
            throw std::runtime_error("Hy41EngineBackend has been stopped");
        }
        rs->request_id = req.request_id != 0 ? req.request_id : next_req_id_++;
        rs->cfg_hash = req.config_hash != 0 ? req.config_hash : cfg_.config_hash;
        rs->summary.request_id = rs->request_id;
        incoming_queue_.push_back(rs);
        ++metrics_.requests_total;
        ++active_count_;
        metrics_.requests_active = active_count_;
    }
    inflight_enqueues_.fetch_sub(1, std::memory_order_acq_rel);
    cv_.notify_all();

    return rs->wait(req.is_cancelled, on_token, [this]() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            delivery_ready_ = true;
        }
        cv_.notify_all();
    });
}

void Hy41EngineBackend::execute_write_plan_pages(const WritePlan& plan, cudaStream_t stream) {
    for (const auto& cp : plan.page_copies) {
        if (cp.src_page != kInvalidPage && cp.dst_page != kInvalidPage &&
            cp.src_page != cp.dst_page) {
            const size_t valid = cp.valid_tokens > 0 ? cp.valid_tokens : hy41::kHy41PageTokens;
            engine_->copy_kv_page_async(cp.dst_page, cp.src_page, valid, stream);
        }
    }
}

void Hy41EngineBackend::ensure_write_pages(WorkerContext& ctx,
                                           RequestState& rs,
                                           size_t start,
                                           size_t needed_tokens,
                                           const char* stage_label) {
    constexpr size_t kPageTokens = hy41::kHy41PageTokens;
    const size_t write_end = start + needed_tokens;
    const size_t needed_pages =
        (write_end == 0u) ? 0u : ((write_end - 1u) / kPageTokens + 1u);

    // 稳态快速路径：待写入区间仍在当前已独占的未满尾页内，且期间没有新前缀附着共享页，
    // 直接复用已有页表，跳过 prepare_write 与页表数组拷贝。
    const bool same_partial_page =
        (start > 0u) && (needed_tokens > 0u) &&
        ((write_end - 1u) / kPageTokens == (start - 1u) / kPageTokens);
    if (same_partial_page &&
        rs.pages_exclusive_epoch == ctx.prefix_attach_epoch &&
        rs.pages.size() >= needed_pages &&
        !rs.pages.empty()) {
        return;
    }

    ctx.pool_err.clear();
    if (!pool_->prepare_write_into(rs.sid, write_end, ctx.write_plan, &ctx.pool_err)) {
        throw std::runtime_error(
            std::string("Hy41EngineBackend: prepare_write failed during ") +
            stage_label + ": " + ctx.pool_err);
    }
    execute_write_plan_pages(ctx.write_plan, ctx.stream);
    if (rs.pages != ctx.write_plan.target_pages) {
        rs.pages = ctx.write_plan.target_pages;
    }
    rs.pages_exclusive_epoch = ctx.prefix_attach_epoch;
}

void Hy41EngineBackend::write_through_request(const std::shared_ptr<RequestState>& rs,
                                              bool include_tail_state) {
    if (kv_tier_ == nullptr || !rs->req.commit_to_cache || !rs->req.images.empty() ||
        rs->sid == kInvalidSession) {
        return;
    }
    const auto view = pool_->inspect_session(rs->sid);
    if (!view.has_value() || view->committed_pos == 0) return;

    const auto pages = pool_->session_pages(rs->sid);
    const size_t full_pages = view->committed_pos / hy41::kHy41PageTokens;
    std::vector<int32_t> all_tokens = rs->req.prompt_ids;
    all_tokens.insert(all_tokens.end(), rs->summary.output_ids.begin(), rs->summary.output_ids.end());

    if (full_pages > rs->kv_tier_written_full_pages &&
        all_tokens.size() >= full_pages * hy41::kHy41PageTokens &&
        pages.size() >= full_pages) {
        kv_tier_->write_through_session_pages(
            all_tokens, pages, rs->kv_tier_written_full_pages, full_pages);
        rs->kv_tier_written_full_pages = full_pages;
    }

    if (include_tail_state && rs->swa_slot >= 0 &&
        view->committed_pos > rs->kv_tier_last_tail_pos &&
        all_tokens.size() >= view->committed_pos) {
        const size_t tail_len = view->committed_pos % hy41::kHy41PageTokens;
        const int32_t partial_page =
            (tail_len > 0u && pages.size() > full_pages) ? pages[full_pages] : kInvalidPage;
        const std::span<const int32_t> tok_span(all_tokens.data(), view->committed_pos);
        kv_tier::CacheKey last_full_key{};
        if (full_pages > 0u) {
            const auto keys = kv_tier::compute_page_key_chain(
                kv_tier_->model_fingerprint(), tok_span, hy41::kHy41PageTokens);
            if (keys.size() >= full_pages) {
                last_full_key = keys[full_pages - 1u];
            }
        }
        const auto tail_toks = (tail_len > 0u)
                                   ? tok_span.subspan(full_pages * hy41::kHy41PageTokens, tail_len)
                                   : std::span<const int32_t>{};
        if (kv_tier_->write_through_tail_state(
                rs->swa_slot, partial_page, view->committed_pos, last_full_key, tail_toks)) {
            rs->kv_tier_last_tail_pos = view->committed_pos;
        }
    }
}

void Hy41EngineBackend::push_emitted_token(const std::shared_ptr<RequestState>& rs,
                                           int32_t tok_id,
                                           bool from_draft,
                                           bool& hit_eos) {
    const auto now = std::chrono::steady_clock::now();
    if (!rs->first_token_recorded) {
        rs->first_token_recorded = true;
        rs->t_first_token = now;
        rs->summary.simulated_ttft_ms =
            std::chrono::duration<double, std::milli>(now - rs->t0).count();
    }
    hit_eos = is_generation_stop_token(rs->req, tok_id, default_stop_tokens_);

    GenerationToken gt{};
    gt.token_id = tok_id;
    gt.step_index = rs->summary.output_ids.size();
    gt.position = rs->req.prompt_ids.size() + gt.step_index;
    gt.from_mtp_draft = from_draft;
    gt.is_eos = hit_eos;

    rs->summary.output_ids.push_back(tok_id);
    rs->summary.completion_tokens = rs->summary.output_ids.size();
    ++rs->emitted;
    {
        std::lock_guard<std::mutex> lock(rs->mu);
        rs->token_queue.push_back(std::move(gt));
    }
    rs->cv.notify_one();
}

void Hy41EngineBackend::finish_request(const std::shared_ptr<RequestState>& rs,
                                       bool cancelled,
                                       bool keep_cache,
                                       std::exception_ptr err,
                                       std::chrono::steady_clock::time_point t_end) {
    if (rs->sid != kInvalidSession) {
        const auto view = pool_->inspect_session(rs->sid);
        const size_t committed = view.has_value() ? view->committed_pos : 0u;
        const bool can_keep = keep_cache && !cancelled && !err && rs->req.commit_to_cache &&
                              rs->req.images.empty();
        if (can_keep) {
            write_through_request(rs, /*include_tail_state=*/true);
            pool_->set_active(rs->sid, false);
            swa_mgr_.release_pin(rs->swa_slot, committed, /*keep_cached=*/true);
            last_session_id_ = rs->sid;
        } else {
            swa_mgr_.release_pin(rs->swa_slot, 0u, /*keep_cached=*/false);
            pool_->set_active(rs->sid, false);
            pool_->destroy_session(rs->sid);
            rs->sid = kInvalidSession;
        }
        rs->swa_slot = -1;
    }
    rs->vision_features.reset();

    rs->summary.session_id = rs->sid;
    rs->summary.wall_ms = std::chrono::duration<double, std::milli>(t_end - rs->t0).count();
    if (rs->first_token_recorded && rs->summary.output_ids.size() > 1u) {
        const double dec_ms =
            std::chrono::duration<double, std::milli>(t_end - rs->t_first_token).count();
        rs->summary.simulated_tpot_ms =
            dec_ms / static_cast<double>(rs->summary.output_ids.size() - 1u);
    }
    if (cancelled) {
        rs->summary.finish_reason = "cancelled";
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.prompt_tokens_total += rs->summary.prompt_tokens;
        metrics_.completion_tokens_total += rs->summary.completion_tokens;
        metrics_.dflash_drafted_tokens_total += rs->summary.dflash_drafted_tokens;
        metrics_.dflash_accepted_tokens_total += rs->summary.dflash_accepted_tokens;
        metrics_.dflash_verify_steps_total += rs->summary.dflash_verify_steps;
        if (active_count_ > 0) --active_count_;
        metrics_.requests_active = active_count_;
    }

    {
        std::lock_guard<std::mutex> lock(rs->mu);
        rs->error = std::move(err);
        rs->finished = true;
    }
    rs->cv.notify_all();
}

void Hy41EngineBackend::finalize_request(WorkerContext& ctx,
                                         const std::shared_ptr<RequestState>& rs,
                                         bool keep_cache,
                                         std::exception_ptr err) {
    const auto now = std::chrono::steady_clock::now();
    ctx.active_map.erase(rs->request_id);
    if (err || !rs->has_callback) {
        finish_request(rs, is_caller_cancelled(rs), keep_cache, std::move(err), now);
        return;
    }
    bool ready = false;
    bool cancelled = false;
    {
        std::lock_guard<std::mutex> lock(rs->mu);
        rs->awaiting_delivery = true;
        cancelled = rs->cancelled;
        ready = cancelled || (rs->delivered == rs->emitted);
    }
    if (ready) {
        finish_request(rs, cancelled, keep_cache, nullptr, now);
    } else {
        ctx.pending_deliveries.push_back({rs, keep_cache, now});
    }
}

void Hy41EngineBackend::drain_deliveries(WorkerContext& ctx, bool discard_cache) {
    size_t out = 0;
    for (size_t i = 0; i < ctx.pending_deliveries.size(); ++i) {
        auto& pd = ctx.pending_deliveries[i];
        bool done = false;
        bool cancelled = false;
        {
            std::lock_guard<std::mutex> lock(pd.request->mu);
            cancelled = pd.request->cancelled;
            done = cancelled || (pd.request->delivered == pd.request->emitted);
        }
        if (done) {
            finish_request(pd.request, cancelled, pd.keep_cache && !discard_cache, nullptr,
                           pd.generated_at);
        } else {
            if (out != i) ctx.pending_deliveries[out] = std::move(pd);
            ++out;
        }
    }
    ctx.pending_deliveries.resize(out);
}

bool Hy41EngineBackend::admit_single_request(WorkerContext& ctx,
                                             const std::shared_ptr<RequestState>& rs) {
    if (!swa_mgr_.has_available_slot()) {
        return false;
    }

    const size_t prompt_len = rs->req.prompt_ids.size();
    const bool has_images = !rs->req.images.empty();

    PrefixMatch match{};
    if (!has_images) {
        const SessionId hint =
            rs->req.session_id != kInvalidSession ? rs->req.session_id : last_session_id_;
        match = pool_->lookup_prefix(rs->req.prompt_ids, rs->cfg_hash, hint,
                                     /*record_stats=*/false);
    }

    // 显存 KV 准入水位保护：有活跃请求时，高水位下暂缓新请求准入，避免中途 KV 耗尽取消。
    if (cfg_.kv_admission_watermark > 0.0 && !ctx.active_map.empty()) {
        const SessionCapacitySnapshot cap = pool_->capacity_snapshot();
        const size_t total_prompt_pages =
            (prompt_len + hy41::kHy41PageTokens - 1u) / hy41::kHy41PageTokens;
        const size_t matched_pages = match.matched_tokens / hy41::kHy41PageTokens;
        const size_t needed_pages =
            (total_prompt_pages > matched_pages) ? (total_prompt_pages - matched_pages) : 1u;
        const size_t avail_pages = cap.free_pages + cap.reclaimable_idle_pages;
        const size_t watermark_pages = static_cast<size_t>(
            static_cast<double>(cap.max_pages) * cfg_.kv_admission_watermark);

        bool defer = false;
        if (needed_pages > avail_pages) {
            defer = true;
        } else if (needed_pages > 2u &&
                   (cap.active_or_pinned_pages + needed_pages > watermark_pages)) {
            defer = true;
        }
        if (defer) {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.kv_watermark_deferrals;
            return false;
        }
    }

    // 多模态图像请求先执行 SigLIP2 视觉编码并计算 3D M-RoPE 位置 ID。
    if (has_images) {
        std::vector<hy41::Hy41GridThw> grids;
        grids.reserve(rs->req.images.size());
        for (const auto& img : rs->req.images) {
            grids.push_back(hy41::Hy41GridThw{1u, img.grid_h, img.grid_w});
        }
        rs->prompt_pos3d = hy41::compute_hy41_3d_position_ids(
            rs->req.prompt_ids, {}, grids, {},
            static_cast<uint32_t>(hy41::Hy41Config::kVisionSpatialMergeSize));
        rs->rope_delta = rs->prompt_pos3d.rope_delta;
        rs->total_vision_tokens =
            engine_->encode_images(rs->req.images, rs->vision_features, ctx.stream);
        rs->consumed_vision_tokens = 0u;
    } else {
        rs->prompt_pos3d = hy41::compute_hy41_3d_position_ids(rs->req.prompt_ids);
        rs->rope_delta = rs->prompt_pos3d.rope_delta;
    }

    const SessionId sid = pool_->create_session(rs->cfg_hash);
    if (sid == kInvalidSession) {
        return false;
    }
    pool_->set_active(sid, true);
    if (!has_images) {
        pool_->record_prefix_match_stats(match);
    }

    ctx.pool_err.clear();
    size_t matched_tokens = 0u;
    if (match.matched_tokens > 0 && !has_images) {
        if (pool_->attach_prefix(sid, match, rs->req.prompt_ids, &ctx.pool_err)) {
            matched_tokens = match.matched_tokens;
            ++ctx.prefix_attach_epoch;
        }
    }

    const Hy41SwaAcquireResult swa =
        swa_mgr_.acquire(sid, match.source_session, matched_tokens);
    if (swa.slot < 0) {
        pool_->set_active(sid, false);
        pool_->destroy_session(sid);
        return false;
    }
    if (swa.copy_from_slot >= 0) {
        engine_->copy_swa_slot_async(swa.slot, swa.copy_from_slot, ctx.stream);
    }

    bool swa_reused = swa.swa_reused;
    // 若开启 L2 主机内存分页缓存且纯文本前缀有更长命中，则从主机内存读回显存页。
    if (kv_tier_ != nullptr && !has_images && matched_tokens < prompt_len) {
        const auto probe = kv_tier_->probe_prefix(
            rs->req.prompt_ids, matched_tokens, /*require_tail_state=*/false);
        if (probe.hit && probe.total_matched_tokens > matched_tokens) {
            ctx.pool_err.clear();
            if (pool_->prepare_write_into(
                    sid, probe.total_matched_tokens, ctx.write_plan, &ctx.pool_err)) {
                execute_write_plan_pages(ctx.write_plan, ctx.stream);
                const auto prom = kv_tier_->promote_prefix(
                    probe, rs->req.prompt_ids, ctx.write_plan.target_pages, swa.slot);
                if (prom.ok && prom.new_committed_tokens > matched_tokens) {
                    const std::span<const int32_t> newly_promoted(
                        rs->req.prompt_ids.data() + matched_tokens,
                        prom.new_committed_tokens - matched_tokens);
                    if (pool_->commit_tokens(sid, newly_promoted, std::nullopt, &ctx.pool_err)) {
                        matched_tokens = prom.new_committed_tokens;
                        if (prom.promoted_tail_state) {
                            swa_reused = true;
                        }
                    }
                }
            }
        }
    }

    const size_t prefill_start =
        hy41_compute_prefill_recompute_start(matched_tokens, prompt_len, swa_reused);
    if (prefill_start < matched_tokens) {
        (void)pool_->rollback(sid, prefill_start, &ctx.pool_err);
    }

    rs->sid = sid;
    rs->swa_slot = swa.slot;
    rs->committed_pos = prefill_start;
    rs->summary.prefix_match_kind = match.kind;
    rs->summary.prefix_matched_tokens = matched_tokens;
    rs->summary.prefill_recompute_tokens = prompt_len - prefill_start;

    if (prefill_start >= 1u) {
        rs->last_tok_1 = rs->req.prompt_ids[prefill_start - 1u];
    }
    if (prefill_start >= 2u) {
        rs->last_tok_2 = rs->req.prompt_ids[prefill_start - 2u];
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.prefix_hit_tokens_total += matched_tokens;
        if (match.kind == PrefixMatchKind::ExactResidentTail) {
            ++metrics_.resident_tail_hits_total;
        } else if (match.kind == PrefixMatchKind::AlignedPrefixHit) {
            ++metrics_.aligned_prefix_hits_total;
        } else {
            ++metrics_.prefix_misses_total;
        }
    }

    ctx.sched.enqueue(rs->request_id, sid, rs->req.prompt_ids, rs->req.max_tokens,
                      prefill_start, /*mtp_depth=*/0u);
    ctx.active_map.emplace(rs->request_id, rs);
    return true;
}

void Hy41EngineBackend::run_prefill_item(WorkerContext& ctx,
                                         const std::shared_ptr<RequestState>& rs,
                                         const ScheduledItem& item) {
    const size_t start = item.start_pos;
    const size_t count = item.num_tokens;
    const size_t end = start + count;
    const bool is_last_chunk = (end >= rs->req.prompt_ids.size());
    const bool need_emit = is_last_chunk && rs->req.max_tokens > 0u;

    ensure_write_pages(ctx, *rs, start, count, "prefill");

    const std::span<const int32_t> chunk_tokens(
        rs->req.prompt_ids.data() + start, count);
    const std::span<const int32_t> chunk_pt(
        rs->prompt_pos3d.pos_t.data() + start, count);
    const std::span<const int32_t> chunk_ph(
        rs->prompt_pos3d.pos_h.data() + start, count);
    const std::span<const int32_t> chunk_pw(
        rs->prompt_pos3d.pos_w.data() + start, count);

    size_t chunk_img_tokens = 0u;
    if (rs->total_vision_tokens > 0u) {
        for (int32_t tid : chunk_tokens) {
            if (tid == hy41::Hy41Config::kImagePadTokenId) {
                ++chunk_img_tokens;
            }
        }
    }

    hy41::Hy41SequenceForwardInput fin{};
    fin.token_ids = chunk_tokens;
    fin.pos_t = chunk_pt;
    fin.pos_h = chunk_ph;
    fin.pos_w = chunk_pw;
    fin.start_pos = static_cast<int32_t>(start);
    fin.prev_token_1 = rs->last_tok_1;
    fin.prev_token_2 = rs->last_tok_2;
    fin.swa_slot = rs->swa_slot;
    fin.page_table = rs->pages;
    if (rs->total_vision_tokens > 0u) {
        fin.vision_features_dev = rs->vision_features.data();
        fin.vision_feature_offset = rs->consumed_vision_tokens;
        fin.vision_feature_total = rs->total_vision_tokens;
    }
    fin.emit_all_tokens = false;
    fin.skip_lm_head = !need_emit;
    fin.sampling = rs->sampling;
    fin.uniform_u = rs->rng.next_uniform();
    if (rs->penalties_active) {
        fin.penalty_prompt_ids = rs->req.prompt_ids;
        fin.penalty_output_ids = rs->summary.output_ids;
    }

    ctx.emitted_tokens.clear();
    engine_->forward_sequence(fin, nullptr, need_emit ? &ctx.emitted_tokens : nullptr, ctx.stream);

    ctx.pool_err.clear();
    if (!pool_->commit_tokens(rs->sid, chunk_tokens, std::nullopt, &ctx.pool_err)) {
        throw std::runtime_error("Hy41EngineBackend: commit_tokens failed during prefill: " + ctx.pool_err);
    }
    swa_mgr_.update_committed_pos(rs->swa_slot, end);
    rs->committed_pos = end;
    rs->consumed_vision_tokens += chunk_img_tokens;
    if (count >= 2u) {
        rs->last_tok_2 = chunk_tokens[count - 2u];
        rs->last_tok_1 = chunk_tokens[count - 1u];
    } else if (count == 1u) {
        rs->last_tok_2 = rs->last_tok_1;
        rs->last_tok_1 = chunk_tokens[0];
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.prefill_tokens_total += count;
    }

    bool finished = false;
    if (need_emit && !ctx.emitted_tokens.empty()) {
        const int32_t first_tok = ctx.emitted_tokens[0];
        bool hit_eos = false;
        push_emitted_token(rs, first_tok, /*from_draft=*/false, hit_eos);
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.decode_tokens_total;
        }
        if (hit_eos) {
            rs->summary.finish_reason = "stop";
            finished = true;
        } else if (rs->summary.output_ids.size() >= rs->req.max_tokens) {
            rs->summary.finish_reason = "length";
            finished = true;
        } else {
            rs->pending_tok = first_tok;
        }
        ctx.sched.on_step_complete(rs->request_id, count, /*emitted_tokens=*/1u, finished);
    } else {
        if (is_last_chunk && rs->req.max_tokens == 0u) {
            rs->summary.finish_reason = "length";
            finished = true;
        }
        ctx.sched.on_step_complete(rs->request_id, count, /*emitted_tokens=*/0u, finished);
    }

    if (finished) {
        finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
    } else if (is_last_chunk) {
        // 视觉特征仅在预填充阶段使用，结束后即可释放显存。
        rs->vision_features.reset();
    }
}

void Hy41EngineBackend::run_decode_item(WorkerContext& ctx,
                                        const std::shared_ptr<RequestState>& rs,
                                        const ScheduledItem& item,
                                        size_t req_want_drafts) {
    (void)item;
    if (!rs->pending_tok.has_value()) {
        ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
        finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
        return;
    }

    const int32_t anchor_tok = *rs->pending_tok;
    const size_t remaining =
        rs->req.max_tokens > rs->summary.output_ids.size()
            ? (rs->req.max_tokens - rs->summary.output_ids.size())
            : 0u;
    if (remaining == 0u) {
        rs->summary.finish_reason = "length";
        ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
        finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
        return;
    }

    const size_t start = rs->committed_pos;
    const size_t max_ctx = pool_cfg_.max_seq_len;
    const bool can_dfly2 =
        engine_->has_dfly2() && engine_cfg_.enable_dfly2_spec &&
        req_want_drafts >= 1u &&
        remaining >= 2u &&
        (start + hy41::Hy41Config::kDflyBlockSize <= max_ctx);

    if (can_dfly2) {
        const size_t want_drafts = std::min<size_t>(
            std::min<size_t>(req_want_drafts, engine_cfg_.dfly2_draft_slots),
            remaining - 1u);
        const size_t max_step_tokens = want_drafts + 1u;

        ensure_write_pages(ctx, *rs, start, max_step_tokens, "DFly2");

        std::array<double, hy41::Hy41Config::kDflyNumDraftSlots> u_draft{};
        std::array<double, hy41::Hy41Config::kDflyNumDraftSlots> u_accept{};
        std::array<double, hy41::Hy41Config::kDflyBlockSize> u_sample{};
        for (size_t i = 0; i < want_drafts; ++i) {
            u_draft[i] = rs->rng.next_uniform();
            u_accept[i] = rs->rng.next_uniform();
        }
        for (size_t i = 0; i <= want_drafts; ++i) {
            u_sample[i] = rs->rng.next_uniform();
        }

        const auto outcome = engine_->step_dfly2_speculative(
            rs->swa_slot, rs->pages, anchor_tok,
            static_cast<int32_t>(start), rs->rope_delta,
            rs->last_tok_1, rs->last_tok_2,
            rs->sampling, rs->penalties_active,
            rs->req.prompt_ids, rs->summary.output_ids,
            std::span<const double>(u_draft.data(), want_drafts),
            std::span<const double>(u_accept.data(), want_drafts),
            std::span<const double>(u_sample.data(), want_drafts + 1u),
            want_drafts, ctx.stream);

        rs->summary.dflash_drafted_tokens += outcome.drafted;
        rs->summary.dflash_accepted_tokens += outcome.accepted;
        ++rs->summary.dflash_verify_steps;
        hy41_adaptive_dfly2_observe(rs->dfly2_adaptive, outcome.drafted, outcome.accepted);

        // 本步已合法写入 KV Cache 的 token 为 [anchor_tok, accepted drafts...] 共 accepted + 1 个。
        ctx.verified_kv_tokens.clear();
        ctx.verified_kv_tokens.push_back(anchor_tok);
        for (size_t i = 0; i < outcome.accepted; ++i) {
            ctx.verified_kv_tokens.push_back(outcome.verify.emitted_tokens[i]);
        }
        ctx.pool_err.clear();
        if (!pool_->commit_tokens(rs->sid, ctx.verified_kv_tokens, std::nullopt, &ctx.pool_err)) {
            throw std::runtime_error("Hy41EngineBackend: commit_tokens failed after DFly2: " + ctx.pool_err);
        }
        const size_t new_pos = start + ctx.verified_kv_tokens.size();
        const size_t keep_pages =
            (new_pos == 0u) ? 0u : ((new_pos - 1u) / hy41::kHy41PageTokens + 1u);
        if (rs->pages.size() > keep_pages) {
            (void)pool_->rollback(rs->sid, new_pos, &ctx.pool_err);
            rs->pages.resize(keep_pages);
        }
        swa_mgr_.update_committed_pos(rs->swa_slot, new_pos);
        rs->committed_pos = new_pos;
        if (ctx.verified_kv_tokens.size() >= 2u) {
            rs->last_tok_2 = ctx.verified_kv_tokens[ctx.verified_kv_tokens.size() - 2u];
            rs->last_tok_1 = ctx.verified_kv_tokens[ctx.verified_kv_tokens.size() - 1u];
        } else {
            rs->last_tok_2 = rs->last_tok_1;
            rs->last_tok_1 = ctx.verified_kv_tokens[0];
        }

        // 依次发出全部通过校验的 token（含末尾修正/奖励 token）。
        bool finished = false;
        size_t emitted_this_step = 0u;
        int32_t last_emitted = anchor_tok;
        for (size_t i = 0; i < outcome.verify.emitted_count; ++i) {
            const int32_t tok = outcome.verify.emitted_tokens[i];
            const bool from_draft = (i < outcome.accepted);
            bool hit_eos = false;
            push_emitted_token(rs, tok, from_draft, hit_eos);
            ++emitted_this_step;
            last_emitted = tok;
            if (hit_eos) {
                rs->summary.finish_reason = "stop";
                finished = true;
                break;
            }
            if (rs->summary.output_ids.size() >= rs->req.max_tokens) {
                rs->summary.finish_reason = "length";
                finished = true;
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            metrics_.decode_tokens_total += emitted_this_step;
        }
        rs->pending_tok = finished ? std::nullopt : std::optional<int32_t>(last_emitted);
        ctx.sched.on_step_complete(rs->request_id, ctx.verified_kv_tokens.size(),
                                   emitted_this_step, finished);
        if (finished) {
            finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
        }
        return;
    }

    // 普通逐词解码路径（单步 1 token）。
    ensure_write_pages(ctx, *rs, start, 1u, "decode");

    const std::array<int32_t, 1> tok_arr = {anchor_tok};
    const hy41::Hy41PositionIds3D dec_pos =
        hy41::compute_hy41_decode_position_ids(static_cast<int32_t>(start), 1u, rs->rope_delta);

    hy41::Hy41SequenceForwardInput fin{};
    fin.token_ids = tok_arr;
    fin.pos_t = dec_pos.pos_t;
    fin.pos_h = dec_pos.pos_h;
    fin.pos_w = dec_pos.pos_w;
    fin.start_pos = static_cast<int32_t>(start);
    fin.prev_token_1 = rs->last_tok_1;
    fin.prev_token_2 = rs->last_tok_2;
    fin.swa_slot = rs->swa_slot;
    fin.page_table = rs->pages;
    fin.emit_all_tokens = false;
    fin.skip_lm_head = false;
    fin.sampling = rs->sampling;
    fin.uniform_u = rs->rng.next_uniform();
    if (rs->penalties_active) {
        fin.penalty_prompt_ids = rs->req.prompt_ids;
        fin.penalty_output_ids = rs->summary.output_ids;
    }

    ctx.emitted_tokens.clear();
    engine_->forward_sequence(fin, nullptr, &ctx.emitted_tokens, ctx.stream);

    ctx.pool_err.clear();
    if (!pool_->commit_tokens(rs->sid, tok_arr, std::nullopt, &ctx.pool_err)) {
        throw std::runtime_error("Hy41EngineBackend: commit_tokens failed during decode: " + ctx.pool_err);
    }
    swa_mgr_.update_committed_pos(rs->swa_slot, start + 1u);
    rs->committed_pos = start + 1u;
    rs->last_tok_2 = rs->last_tok_1;
    rs->last_tok_1 = anchor_tok;

    const int32_t next_tok = ctx.emitted_tokens.empty() ? 0 : ctx.emitted_tokens[0];
    bool hit_eos = false;
    push_emitted_token(rs, next_tok, /*from_draft=*/false, hit_eos);
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++metrics_.decode_tokens_total;
    }

    bool finished = false;
    if (hit_eos) {
        rs->summary.finish_reason = "stop";
        finished = true;
    } else if (rs->summary.output_ids.size() >= rs->req.max_tokens) {
        rs->summary.finish_reason = "length";
        finished = true;
    } else {
        rs->pending_tok = next_tok;
    }

    ctx.sched.on_step_complete(rs->request_id, 1u, 1u, finished);
    if (finished) {
        finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
    }
}

void Hy41EngineBackend::run_decode_batch_ar(
    WorkerContext& ctx,
    std::span<const std::shared_ptr<RequestState>> batch) {
    if (batch.empty()) return;

    ctx.ready_reqs.clear();
    ctx.anchor_tokens.clear();
    ctx.start_positions.clear();
    ctx.ar_engine_items.clear();

    // 逐条准备 KV Cache 写入页；单条失败仅取消该请求，不影响同批其他请求。
    for (const auto& rs : batch) {
        if (!rs->pending_tok.has_value()) {
            ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
            finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
            continue;
        }
        if (rs->summary.output_ids.size() >= rs->req.max_tokens) {
            rs->summary.finish_reason = "length";
            ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
            finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
            continue;
        }

        const int32_t anchor_tok = *rs->pending_tok;
        const size_t start = rs->committed_pos;
        try {
            ensure_write_pages(ctx, *rs, start, 1u, "batched decode");
        } catch (...) {
            ctx.sched.cancel(rs->request_id);
            finalize_request(ctx, rs, /*keep_cache=*/false, std::current_exception());
            continue;
        }

        const int32_t pos_1d = static_cast<int32_t>(start) + rs->rope_delta;
        hy41::Hy41DecodeBatchItem bi{};
        bi.token_id = anchor_tok;
        bi.pos_t = pos_1d;
        bi.pos_h = pos_1d;
        bi.pos_w = pos_1d;
        bi.start_pos = static_cast<int32_t>(start);
        bi.prev_token_1 = rs->last_tok_1;
        bi.prev_token_2 = rs->last_tok_2;
        bi.swa_slot = rs->swa_slot;
        bi.page_table = rs->pages;
        bi.sampling = rs->sampling;
        bi.uniform_u = rs->rng.next_uniform();
        if (rs->penalties_active) {
            bi.penalty_prompt_ids = rs->req.prompt_ids;
            bi.penalty_output_ids = rs->summary.output_ids;
        }

        ctx.ready_reqs.push_back(rs);
        ctx.anchor_tokens.push_back(anchor_tok);
        ctx.start_positions.push_back(start);
        ctx.ar_engine_items.push_back(bi);
    }

    if (ctx.ready_reqs.empty()) return;

    ctx.emitted_tokens.clear();
    try {
        engine_->forward_decode_batch(ctx.ar_engine_items, ctx.emitted_tokens, ctx.stream);
        if (ctx.emitted_tokens.size() != ctx.ready_reqs.size()) {
            throw std::runtime_error(
                "Hy41EngineBackend: forward_decode_batch returned " +
                std::to_string(ctx.emitted_tokens.size()) + " tokens for batch size " +
                std::to_string(ctx.ready_reqs.size()));
        }
    } catch (...) {
        const std::exception_ptr err = std::current_exception();
        for (const auto& rs : ctx.ready_reqs) {
            ctx.sched.cancel(rs->request_id);
            finalize_request(ctx, rs, /*keep_cache=*/false, err);
        }
        ctx.ready_reqs.clear();
        return;
    }

    size_t total_emitted = 0u;
    for (size_t i = 0; i < ctx.ready_reqs.size(); ++i) {
        const auto& rs = ctx.ready_reqs[i];
        const int32_t anchor_tok = ctx.anchor_tokens[i];
        const size_t start = ctx.start_positions[i];
        try {
            const std::array<int32_t, 1> tok_arr = {anchor_tok};
            ctx.pool_err.clear();
            if (!pool_->commit_tokens(rs->sid, tok_arr, std::nullopt, &ctx.pool_err)) {
                throw std::runtime_error(
                    "Hy41EngineBackend: commit_tokens failed during batched decode: " + ctx.pool_err);
            }
            swa_mgr_.update_committed_pos(rs->swa_slot, start + 1u);
            rs->committed_pos = start + 1u;
            rs->last_tok_2 = rs->last_tok_1;
            rs->last_tok_1 = anchor_tok;

            const int32_t next_tok = ctx.emitted_tokens[i];
            bool hit_eos = false;
            push_emitted_token(rs, next_tok, /*from_draft=*/false, hit_eos);
            ++total_emitted;

            bool finished = false;
            if (hit_eos) {
                rs->summary.finish_reason = "stop";
                finished = true;
            } else if (rs->summary.output_ids.size() >= rs->req.max_tokens) {
                rs->summary.finish_reason = "length";
                finished = true;
            } else {
                rs->pending_tok = next_tok;
            }

            ctx.sched.on_step_complete(rs->request_id, 1u, 1u, finished);
            if (finished) {
                finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
            }
        } catch (...) {
            ctx.sched.cancel(rs->request_id);
            finalize_request(ctx, rs, /*keep_cache=*/false, std::current_exception());
        }
    }
    ctx.ready_reqs.clear();

    if (total_emitted > 0u) {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.decode_tokens_total += total_emitted;
    }
}

void Hy41EngineBackend::run_decode_batch_dfly2(
    WorkerContext& ctx,
    std::span<const Dfly2BatchCandidate> batch) {
    if (batch.empty()) return;

    ctx.ready_reqs.clear();
    ctx.anchor_tokens.clear();
    ctx.start_positions.clear();
    ctx.req_want_drafts.clear();
    ctx.dfly2_engine_items.clear();

    // 过滤已完成请求并计算本批统一最大草稿槽位数，合并异构草稿数为单次批量前向。
    size_t batch_max_slots = 0u;
    for (const auto& cand : batch) {
        const auto& rs = cand.request;
        if (!rs->pending_tok.has_value()) {
            ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
            finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
            continue;
        }
        if (rs->summary.output_ids.size() >= rs->req.max_tokens) {
            rs->summary.finish_reason = "length";
            ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
            finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
            continue;
        }
        const size_t req_slots = std::clamp<size_t>(
            cand.want_drafts, 1u, hy41::Hy41Config::kDflyNumDraftSlots);
        batch_max_slots = std::max(batch_max_slots, req_slots);
        ctx.ready_reqs.push_back(rs);
        ctx.req_want_drafts.push_back(static_cast<uint8_t>(req_slots));
    }

    if (ctx.ready_reqs.empty() || batch_max_slots == 0u) {
        ctx.ready_reqs.clear();
        return;
    }

    // 逐条按 batch_max_slots + 1 预留 KV Cache 写入页，保证统一批校验写入页表安全；
    // 单条失败仅取消该请求。
    const size_t max_step_tokens = batch_max_slots + 1u;
    size_t write_idx = 0u;
    for (size_t i = 0; i < ctx.ready_reqs.size(); ++i) {
        const auto& rs = ctx.ready_reqs[i];
        const uint8_t req_slots = ctx.req_want_drafts[i];
        const int32_t anchor_tok = *rs->pending_tok;
        const size_t start = rs->committed_pos;
        try {
            ensure_write_pages(ctx, *rs, start, max_step_tokens, "batched DFly2");
        } catch (...) {
            ctx.sched.cancel(rs->request_id);
            finalize_request(ctx, rs, /*keep_cache=*/false, std::current_exception());
            continue;
        }

        hy41::Hy41Dfly2BatchItem bi{};
        bi.swa_slot = rs->swa_slot;
        bi.page_table = rs->pages;
        bi.anchor_token_id = anchor_tok;
        bi.start_pos = static_cast<int32_t>(start);
        bi.rope_delta = rs->rope_delta;
        bi.prev_token_1 = rs->last_tok_1;
        bi.prev_token_2 = rs->last_tok_2;
        bi.sampling = rs->sampling;
        bi.want_drafts = req_slots;
        for (size_t k = 0; k < batch_max_slots; ++k) {
            if (k < req_slots) {
                bi.draft_uniforms[k] = rs->rng.next_uniform();
                bi.verify_u_accept[k] = rs->rng.next_uniform();
            } else {
                bi.draft_uniforms[k] = 0.5;
                bi.verify_u_accept[k] = 0.5;
            }
        }
        for (size_t k = 0; k <= batch_max_slots; ++k) {
            bi.verify_u_sample[k] = (k <= req_slots) ? rs->rng.next_uniform() : 0.5;
        }

        if (write_idx != i) {
            ctx.ready_reqs[write_idx] = ctx.ready_reqs[i];
            ctx.req_want_drafts[write_idx] = req_slots;
        }
        ++write_idx;
        ctx.anchor_tokens.push_back(anchor_tok);
        ctx.start_positions.push_back(start);
        ctx.dfly2_engine_items.push_back(bi);
    }
    ctx.ready_reqs.resize(write_idx);
    ctx.req_want_drafts.resize(write_idx);

    if (ctx.ready_reqs.empty()) return;

    ctx.dfly2_outcomes.clear();
    try {
        engine_->step_dfly2_speculative_batch(
            ctx.dfly2_engine_items, batch_max_slots, ctx.dfly2_outcomes, ctx.stream);
        if (ctx.dfly2_outcomes.size() != ctx.ready_reqs.size()) {
            throw std::runtime_error(
                "Hy41EngineBackend: step_dfly2_speculative_batch returned " +
                std::to_string(ctx.dfly2_outcomes.size()) + " outcomes for batch size " +
                std::to_string(ctx.ready_reqs.size()));
        }
    } catch (...) {
        const std::exception_ptr err = std::current_exception();
        for (const auto& rs : ctx.ready_reqs) {
            ctx.sched.cancel(rs->request_id);
            finalize_request(ctx, rs, /*keep_cache=*/false, err);
        }
        ctx.ready_reqs.clear();
        return;
    }

    size_t total_emitted = 0u;
    for (size_t i = 0; i < ctx.ready_reqs.size(); ++i) {
        const auto& rs = ctx.ready_reqs[i];
        const int32_t anchor_tok = ctx.anchor_tokens[i];
        const size_t start = ctx.start_positions[i];
        const size_t req_slots = ctx.req_want_drafts[i];
        const auto& outcome = ctx.dfly2_outcomes[i];
        try {
            const size_t drafted = std::min<size_t>(outcome.drafted, req_slots);
            const size_t accepted = std::min<size_t>(outcome.accepted, req_slots);
            const size_t emitted_count =
                std::min<size_t>(outcome.verify.emitted_count, accepted + 1u);

            rs->summary.dflash_drafted_tokens += drafted;
            rs->summary.dflash_accepted_tokens += accepted;
            ++rs->summary.dflash_verify_steps;
            hy41_adaptive_dfly2_observe(rs->dfly2_adaptive, drafted, accepted);

            // 本步已合法写入 KV Cache 的 token 为 [anchor_tok, accepted drafts...] 共 accepted + 1 个。
            ctx.verified_kv_tokens.clear();
            ctx.verified_kv_tokens.push_back(anchor_tok);
            for (size_t k = 0; k < accepted; ++k) {
                ctx.verified_kv_tokens.push_back(outcome.verify.emitted_tokens[k]);
            }
            ctx.pool_err.clear();
            if (!pool_->commit_tokens(rs->sid, ctx.verified_kv_tokens, std::nullopt, &ctx.pool_err)) {
                throw std::runtime_error(
                    "Hy41EngineBackend: commit_tokens failed after batched DFly2: " + ctx.pool_err);
            }
            const size_t new_pos = start + ctx.verified_kv_tokens.size();
            const size_t keep_pages =
                (new_pos == 0u) ? 0u : ((new_pos - 1u) / hy41::kHy41PageTokens + 1u);
            if (rs->pages.size() > keep_pages) {
                (void)pool_->rollback(rs->sid, new_pos, &ctx.pool_err);
                rs->pages.resize(keep_pages);
            }
            swa_mgr_.update_committed_pos(rs->swa_slot, new_pos);
            rs->committed_pos = new_pos;
            if (ctx.verified_kv_tokens.size() >= 2u) {
                rs->last_tok_2 = ctx.verified_kv_tokens[ctx.verified_kv_tokens.size() - 2u];
                rs->last_tok_1 = ctx.verified_kv_tokens[ctx.verified_kv_tokens.size() - 1u];
            } else {
                rs->last_tok_2 = rs->last_tok_1;
                rs->last_tok_1 = ctx.verified_kv_tokens[0];
            }

            // 依次发出全部通过校验的 token（含末尾修正/奖励 token）。
            bool finished = false;
            size_t emitted_this_step = 0u;
            int32_t last_emitted = anchor_tok;
            for (size_t k = 0; k < emitted_count; ++k) {
                const int32_t tok = outcome.verify.emitted_tokens[k];
                const bool from_draft = (k < accepted);
                bool hit_eos = false;
                push_emitted_token(rs, tok, from_draft, hit_eos);
                ++emitted_this_step;
                last_emitted = tok;
                if (hit_eos) {
                    rs->summary.finish_reason = "stop";
                    finished = true;
                    break;
                }
                if (rs->summary.output_ids.size() >= rs->req.max_tokens) {
                    rs->summary.finish_reason = "length";
                    finished = true;
                    break;
                }
            }
            total_emitted += emitted_this_step;
            rs->pending_tok = finished ? std::nullopt : std::optional<int32_t>(last_emitted);
            ctx.sched.on_step_complete(rs->request_id, ctx.verified_kv_tokens.size(),
                                       emitted_this_step, finished);
            if (finished) {
                finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
            }
        } catch (...) {
            ctx.sched.cancel(rs->request_id);
            finalize_request(ctx, rs, /*keep_cache=*/false, std::current_exception());
        }
    }
    ctx.ready_reqs.clear();

    if (total_emitted > 0u) {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.decode_tokens_total += total_emitted;
    }
}

void Hy41EngineBackend::worker_loop() {
    WorkerContext ctx(make_hy41_scheduler_config(cfg_, engine_cfg_), engine_->primary_stream());

    while (true) {
        // 1. 拉取新到达请求，空转时休眠等待唤醒。
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (ctx.active_map.empty() && ctx.pending_admissions.empty() &&
                ctx.pending_deliveries.empty() && incoming_queue_.empty()) {
                worker_busy_ = false;
                idle_cv_.notify_all();
                cv_.wait(lock, [&]() {
                    return stop_ || !incoming_queue_.empty() || delivery_ready_;
                });
                if (stop_ && incoming_queue_.empty()) {
                    break;
                }
                worker_busy_ = true;
            }
            delivery_ready_ = false;
            while (!incoming_queue_.empty()) {
                ctx.pending_admissions.push_back(std::move(incoming_queue_.front()));
                incoming_queue_.pop_front();
            }
        }

        drain_deliveries(ctx, /*discard_cache=*/false);

        // 2. 清理已取消的活跃请求。
        ctx.to_cancel.clear();
        for (const auto& [rid, rs] : ctx.active_map) {
            if (is_caller_cancelled(rs)) {
                ctx.to_cancel.push_back(rs);
            }
        }
        for (const auto& rs : ctx.to_cancel) {
            ctx.sched.cancel(rs->request_id);
            finalize_request(ctx, rs, /*keep_cache=*/false, nullptr);
        }
        ctx.to_cancel.clear();

        // 3. 准入待处理请求。
        while (!ctx.pending_admissions.empty()) {
            auto rs = ctx.pending_admissions.front();
            if (is_caller_cancelled(rs)) {
                ctx.pending_admissions.pop_front();
                finish_request(rs, /*cancelled=*/true, /*keep_cache=*/false, nullptr,
                               std::chrono::steady_clock::now());
                continue;
            }
            try {
                if (!admit_single_request(ctx, rs)) {
                    break;
                }
                ctx.pending_admissions.pop_front();
            } catch (...) {
                ctx.pending_admissions.pop_front();
                finish_request(rs, /*cancelled=*/false, /*keep_cache=*/false,
                               std::current_exception(), std::chrono::steady_clock::now());
            }
        }

        if (ctx.active_map.empty()) {
            if (stop_ && ctx.pending_deliveries.empty()) break;
            if (!ctx.pending_deliveries.empty()) {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait_for(lock, std::chrono::milliseconds(5), [&]() {
                    return stop_ || !incoming_queue_.empty() || delivery_ready_;
                });
            }
            continue;
        }

        // 4. 执行一个调度步。
        ctx.sched.schedule_step(ctx.step_out);
        if (ctx.step_out.items.empty()) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.scheduler_steps_total;
        }

        // 先处理本调度步中的所有预填充项，保持逐条独立异常隔离。
        for (const auto& item : ctx.step_out.items) {
            if (!item.is_prefill) continue;
            auto it = ctx.active_map.find(item.request_id);
            if (it == ctx.active_map.end()) continue;
            auto rs = it->second;
            ++rs->summary.scheduler_steps;
            try {
                run_prefill_item(ctx, rs, item);
            } catch (...) {
                ctx.sched.cancel(rs->request_id);
                finalize_request(ctx, rs, /*keep_cache=*/false, std::current_exception());
            }
        }

        // 收集本调度步中的所有逐词解码项，使用自适应控制器分配统一异构 DFly2.1 批次或普通批量解码。
        ctx.dfly2_batch.clear();
        ctx.dfly2_penalty_items.clear();
        ctx.ar_batch.clear();

        const bool dfly2_enabled =
            engine_->has_dfly2() && engine_cfg_.enable_dfly2_spec &&
            engine_cfg_.dfly2_draft_slots >= 1u;
        const size_t max_ctx = pool_cfg_.max_seq_len;
        const size_t active_decode_batch = ctx.step_out.decode_batch_size;
        const size_t cfg_max_slots = std::min<size_t>(
            engine_cfg_.dfly2_draft_slots, hy41::Hy41Config::kDflyNumDraftSlots);
        const size_t dfly2_max_batch = std::max<size_t>(
            1u, std::min<size_t>(hy41::kDfly2MaxBatchSize, engine_cfg_.max_batch_size));

        for (const auto& item : ctx.step_out.items) {
            if (item.is_prefill) continue;
            auto it = ctx.active_map.find(item.request_id);
            if (it == ctx.active_map.end()) continue;
            auto rs = it->second;
            ++rs->summary.scheduler_steps;

            if (!rs->pending_tok.has_value()) {
                ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
                finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
                continue;
            }
            const size_t remaining =
                rs->req.max_tokens > rs->summary.output_ids.size()
                    ? (rs->req.max_tokens - rs->summary.output_ids.size())
                    : 0u;
            if (remaining == 0u) {
                rs->summary.finish_reason = "length";
                ctx.sched.on_step_complete(rs->request_id, 0u, 0u, true);
                finalize_request(ctx, rs, /*keep_cache=*/true, nullptr);
                continue;
            }

            const size_t start = rs->committed_pos;
            const bool can_dfly2 =
                dfly2_enabled && remaining >= 2u &&
                (start + hy41::Hy41Config::kDflyBlockSize <= max_ctx);
            if (can_dfly2) {
                const size_t max_allowed = std::min<size_t>(cfg_max_slots, remaining - 1u);
                const size_t want_drafts = select_hy41_adaptive_dfly2_slots(
                    rs->dfly2_adaptive, active_decode_batch, max_allowed, adaptive_dfly2_enabled_);
                // 自适应模式下投机队列超过 8 条时，高收益请求继续组成下一批 DFly2.1 图形批处理，
                // 仅将低收益（槽位 < 4）的溢出请求转入普通解码以减少额外轮次。
                const bool spill_overflow_to_ar =
                    !rs->penalties_active && adaptive_dfly2_enabled_ &&
                    ctx.dfly2_batch.size() >= dfly2_max_batch && want_drafts < 4u;
                if (want_drafts == 0u || spill_overflow_to_ar) {
                    ctx.ar_batch.push_back(std::move(rs));
                } else if (rs->penalties_active) {
                    ctx.dfly2_penalty_items.push_back(
                        WorkerContext::PenaltyDfly2Item{
                            std::move(rs), item, static_cast<uint8_t>(want_drafts)});
                } else {
                    ctx.dfly2_batch.push_back(
                        Dfly2BatchCandidate{std::move(rs), static_cast<uint8_t>(want_drafts)});
                }
            } else {
                ctx.ar_batch.push_back(std::move(rs));
            }
        }

        // 1. 无惩罚 DFly2.1 投机解码：全部合并进统一异构批次执行。
        for (size_t off = 0; off < ctx.dfly2_batch.size(); off += dfly2_max_batch) {
            const size_t n = std::min(dfly2_max_batch, ctx.dfly2_batch.size() - off);
            run_decode_batch_dfly2(
                ctx, std::span<const Dfly2BatchCandidate>(ctx.dfly2_batch.data() + off, n));
        }
        ctx.dfly2_batch.clear();

        // 2. 启用采样惩罚的 DFly2.1 请求：逐条走原有路径，保留 CPU 双精度惩罚校验。
        for (const auto& entry : ctx.dfly2_penalty_items) {
            try {
                run_decode_item(ctx, entry.request, entry.item, entry.want_drafts);
            } catch (...) {
                ctx.sched.cancel(entry.request->request_id);
                finalize_request(ctx, entry.request, /*keep_cache=*/false, std::current_exception());
            }
        }
        ctx.dfly2_penalty_items.clear();

        // 3. 普通逐词解码：按最大并发批大小分批执行（覆盖单条与多条并发）。
        const size_t ar_max_batch = std::max<size_t>(1u, engine_cfg_.max_batch_size);
        for (size_t off = 0; off < ctx.ar_batch.size(); off += ar_max_batch) {
            const size_t n = std::min(ar_max_batch, ctx.ar_batch.size() - off);
            run_decode_batch_ar(
                ctx,
                std::span<const std::shared_ptr<RequestState>>(ctx.ar_batch.data() + off, n));
        }
        ctx.ar_batch.clear();
    }

    // 停机收尾：向所有未完成请求返回错误。
    const auto stop_err = std::make_exception_ptr(
        std::runtime_error("Hy41EngineBackend stopped while request was in flight"));
    for (auto& [_, rs] : ctx.active_map) {
        finish_request(rs, /*cancelled=*/true, /*keep_cache=*/false, stop_err,
                       std::chrono::steady_clock::now());
    }
    ctx.active_map.clear();
    for (auto& rs : ctx.pending_admissions) {
        finish_request(rs, /*cancelled=*/true, /*keep_cache=*/false, stop_err,
                       std::chrono::steady_clock::now());
    }
    ctx.pending_admissions.clear();
    for (auto& pd : ctx.pending_deliveries) {
        finish_request(pd.request, /*cancelled=*/true, /*keep_cache=*/false, nullptr,
                       pd.generated_at);
    }
    ctx.pending_deliveries.clear();
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
