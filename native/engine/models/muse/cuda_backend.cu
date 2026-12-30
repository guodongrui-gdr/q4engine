#include "engine/models/muse/cuda_backend.hpp"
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
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
#include "cuda.hpp"
#include <cuda_runtime.h>
#endif

namespace q4::engine {

namespace detail {
void set_muse_mixed_prefill_max_kv_len_hint(int32_t max_kv_len) noexcept;
} // namespace detail

namespace {

// -1 => unset (defer to Q4_MUSE_KV_DTYPE env fallback); 0 => Bf16; 1 => Nvfp4.
std::atomic<int> g_muse_explicit_kv_dtype{-1};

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

inline MuseGlobalKvDtype parse_muse_global_kv_dtype(std::string_view raw) {
    const std::string_view sv = trim_ascii_ws(raw);
    if (ascii_iequals(sv, "nvfp4") || ascii_iequals(sv, "fp4") || sv == "1") {
        return MuseGlobalKvDtype::Nvfp4;
    }
    if (ascii_iequals(sv, "bf16") || sv == "0") {
        return MuseGlobalKvDtype::Bf16;
    }
    throw std::invalid_argument("MuseEngineBackend: unsupported kv_cache_dtype '" +
                                std::string(raw) + "' (expected 'bf16' or 'nvfp4')");
}

inline BudgetSnapshot muse_backend_budget_from_engine_config(const MuseEngineConfig& ec) {
    const MuseEngineMemoryPlan plan = plan_muse_engine_memory(ec);
    BudgetSnapshot snap{};
    snap.weights = WeightBudget{};
    snap.weights.dense_bf16_unaligned_bytes = plan.weight_vram_bytes;
    snap.weights.dense_bf16_aligned_bytes = plan.weights_total_vram_bytes;
    snap.weights.scratch_arena_bytes = plan.scratch_arena_bytes;
    snap.max_kv_pages = plan.max_kv_pages;
    snap.max_resident_states = plan.max_swa_slots;
    snap.kv_cache_bytes = plan.global_kv_pool_bytes + plan.dflash_kv_cache_bytes;
    snap.resident_state_bytes = plan.swa_ring_pool_bytes;
    const size_t dflash_non_kv =
        plan.dflash_total_vram_bytes >= plan.dflash_kv_cache_bytes
            ? (plan.dflash_total_vram_bytes - plan.dflash_kv_cache_bytes)
            : (plan.dflash_weights_bytes + plan.dflash_workspace_bytes);
    snap.cuda_graph_overhead_bytes = plan.cuda_graphs_total_bytes + dflash_non_kv;
    snap.draft_bytes = plan.dflash_kv_cache_bytes + dflash_non_kv;
    return snap;
}

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

inline constexpr size_t kMuseBackendMaxPrefillChunk = 8192;
inline constexpr int kMuseDecodeTopK = 64;

// Controls whether penalty-free stochastic requests can join mixed prefill+decode
// steps via fused top-K projection (enabled by default; set Q4_MUSE_MIXED_TOPK=0 to disable).
inline bool muse_mixed_topk_enabled() noexcept {
    const char* env = std::getenv("Q4_MUSE_MIXED_TOPK");
    if (env == nullptr || env[0] == '\0') {
        return true;
    }
    const std::string_view sv = trim_ascii_ws(env);
    if (sv == "0" || ascii_iequals(sv, "false") || ascii_iequals(sv, "off") ||
        ascii_iequals(sv, "no")) {
        return false;
    }
    return true;
}

std::unique_ptr<IEngineBackend> create_muse_engine_backend_impl(const BackendConfig& cfg,
                                                                std::string* error) {
    if (!muse_cuda_backend_device_available(error)) {
        return nullptr;
    }
    try {
        return std::make_unique<MuseEngineBackend>(cfg);
    } catch (const std::exception& e) {
        set_err(error, std::string("MuseEngineBackend initialization failed: ") + e.what());
        return nullptr;
    } catch (...) {
        set_err(error, "MuseEngineBackend initialization failed with unknown exception");
        return nullptr;
    }
}

inline MuseSamplingOptions make_muse_sampling_options(const GenerationRequest& req) noexcept {
    const bool penalties = muse_has_sampling_penalties(req);
    MuseSamplingOptions opts{};
    opts.greedy = (req.greedy || req.temperature <= 0.0) && !penalties;
    opts.temperature = static_cast<float>(req.temperature);
    opts.top_k = req.top_k > 0 ? static_cast<int>(req.top_k) : 0;
    opts.top_p = static_cast<float>(req.top_p);
    opts.min_p = 0.0f;
    opts.repetition_penalty = static_cast<float>(req.repetition_penalty);
    opts.frequency_penalty = static_cast<float>(req.frequency_penalty);
    opts.presence_penalty = static_cast<float>(req.presence_penalty);
    return opts;
}

inline SessionPoolConfig make_muse_pool_config(const BackendConfig& cfg,
                                               const MuseEngineConfig& ec) noexcept {
    SessionPoolConfig pc{};
    pc.max_pages = std::max<size_t>(ec.max_kv_pages, 2u); // match physical planner floor
    pc.max_state_slots = 0u;
    pc.page_tokens = kMusePageTokens;
    pc.compress_ratio = 1u;
    pc.max_context_tokens = kMuseMaxContextTokens;
    pc.kv_page_bytes = muse_global_kv_page_bytes(ec.global_kv_dtype);
    pc.resident_state_bytes = 0u;
    pc.vllm_align_tokens = kMusePageTokens;
    pc.uses_resident_states = false;
    pc.max_seq_len = std::min<size_t>(cfg.max_seq_len, kMuseMaxContextTokens);
    pc.config_hash = cfg.config_hash;
    pc.enable_prefix_cache = true;
    pc.enable_resident_tail = true;
    pc.enable_checkpoints = false;
    return pc;
}

inline SchedulerConfig make_muse_scheduler_config(const BackendConfig& cfg,
                                                  const MuseEngineConfig& ec,
                                                  const std::vector<size_t>& buckets) {
    SchedulerConfig sc{};
    sc.max_batch_size = std::max<size_t>(ec.max_batch_size, 1u);
    const size_t raw_batched =
        ec.max_batched_tokens > 0 ? ec.max_batched_tokens : kMuseBackendMaxPrefillChunk;
    const size_t capped_batched =
        std::max<size_t>(1u, std::min<size_t>(raw_batched, kMuseBackendMaxPrefillChunk));
    // The default 2048-token chunk keeps Norm and GateUpSwiGLU in 96 MiB L2.
    // Q4_MUSE_PREFILL_CHUNK_4K=1 permits a single 4096-token chunk at start_pos=0.
    const char* env_4k = std::getenv("Q4_MUSE_PREFILL_CHUNK_4K");
    const bool allow_4k_chunk0 = (env_4k != nullptr && env_4k[0] == '1' && env_4k[1] == '\0');
    const size_t safe_swa_cap = allow_4k_chunk0
                                    ? kMuseSwaRingCapacity
                                    : (kMuseSwaRingCapacity - kMuseSlidingWindow); // 2048
    const size_t raw_chunk =
        cfg.max_prefill_chunk > 0 ? cfg.max_prefill_chunk : capped_batched;
    sc.max_batched_tokens = capped_batched;
    sc.allow_mixed_steps = cfg.enable_mixed_batch;
    sc.max_prefill_chunk = std::max<size_t>(
        1u, std::min<size_t>({raw_chunk, capped_batched, safe_swa_cap}));
    sc.max_prefill_chunk_with_decode = cfg.max_prefill_chunk_with_decode;
    sc.decode_steps_per_prefill_chunk = cfg.decode_steps_per_prefill_chunk;
    sc.decode_recent_grace_steps = cfg.decode_recent_grace_steps;
    sc.short_prefill_fast_tokens = cfg.short_prefill_fast_tokens;
    sc.short_prefill_first = cfg.short_prefill_first;
    sc.max_context_limit = kMuseMaxContextTokens;
    sc.max_seq_len = std::min<size_t>(cfg.max_seq_len, kMuseMaxContextTokens);
    sc.mtp_depth = 0u;
    if (!buckets.empty()) {
        sc.cuda_graph_buckets = buckets;
    }
    return sc;
}

inline int32_t argmax_from_topk_row(const float* vals, const int32_t* ids, int k) noexcept {
    int32_t best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    bool found = false;
    for (int i = 0; i < k; ++i) {
        const int32_t id = ids[i];
        const float v = vals[i];
        if (id < 0 || !std::isfinite(v)) continue;
        if (!found || v > best_val || (v == best_val && id < best_id)) {
            found = true;
            best_val = v;
            best_id = id;
        }
    }
    return best_id;
}

inline void stage_page_table_row(int32_t* h,
                                 size_t off,
                                 size_t pitch,
                                 const PageId* pages,
                                 size_t n,
                                 size_t& width,
                                 size_t& words) {
    if (n == 0 || n > pitch) {
        throw std::runtime_error("MuseEngineBackend: invalid page table row");
    }
    if (width != n || !std::equal(pages, pages + n, h + off)) {
        std::copy_n(pages, n, h + off);
        words = std::max(words, off + n);
    }
    width = n;
}

template <typename Delivery>
inline bool is_caller_cancelled(const std::shared_ptr<Delivery>& delivery) {
    std::lock_guard<std::mutex> lock(delivery->mu);
    return delivery->cancelled;
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

// Static auto-registrar so whole-archive linkage of q4_engine_muse_backend automatically
// registers ModelArchitecture::MuseGlimmer in ModelBackendRegistry.
struct MuseCudaBackendAutoRegistrar {
    MuseCudaBackendAutoRegistrar() noexcept {
        register_muse_cuda_backend();
    }
};
const MuseCudaBackendAutoRegistrar kMuseCudaBackendAutoRegistrar{};

} // namespace

// ============================================================================
// Pure-CPU Public APIs (always compiled under Q4_CUDA=ON and Q4_CUDA=OFF)
// ============================================================================

void set_muse_default_global_kv_dtype(MuseGlobalKvDtype dt) noexcept {
    g_muse_explicit_kv_dtype.store(static_cast<int>(dt), std::memory_order_release);
}

MuseGlobalKvDtype muse_default_global_kv_dtype() noexcept {
    const int explicit_val = g_muse_explicit_kv_dtype.load(std::memory_order_acquire);
    if (explicit_val == static_cast<int>(MuseGlobalKvDtype::Nvfp4)) {
        return MuseGlobalKvDtype::Nvfp4;
    }
    if (explicit_val == static_cast<int>(MuseGlobalKvDtype::Bf16)) {
        return MuseGlobalKvDtype::Bf16;
    }
    const char* env = std::getenv("Q4_MUSE_KV_DTYPE");
    if (env != nullptr && env[0] != '\0') {
        const std::string_view sv(env);
        if (ascii_iequals(sv, "nvfp4") || ascii_iequals(sv, "fp4") || sv == "1") {
            return MuseGlobalKvDtype::Nvfp4;
        }
        if (ascii_iequals(sv, "bf16") || sv == "0") {
            return MuseGlobalKvDtype::Bf16;
        }
    }
    return MuseGlobalKvDtype::Bf16;
}

MuseEngineConfig to_muse_engine_config(const BackendConfig& cfg) {
    MuseEngineConfig ec{};
    ec.model_dir = cfg.model_dir;
    ec.dflash_model_dir = cfg.dflash_model_dir;
    ec.dflash_block_size =
        cfg.dflash_block_size > 0 ? cfg.dflash_block_size : kMuseDFlashMaxBlockSize;
    ec.max_batch_size = std::max<size_t>(cfg.max_batch_size, 1u);
    ec.max_batched_tokens = std::max<size_t>(cfg.max_batched_tokens, 1u);
    ec.max_kv_pages = cfg.max_kv_pages;
    ec.max_swa_slots = ec.max_batch_size + 2u;
    ec.scratch_bytes =
        (cfg.scratch_arena_bytes == kDefaultScratchArenaBytes) ? 0u : cfg.scratch_arena_bytes;
    if (!cfg.kv_cache_dtype.empty()) {
        ec.global_kv_dtype = parse_muse_global_kv_dtype(cfg.kv_cache_dtype);
    } else {
        ec.global_kv_dtype = muse_default_global_kv_dtype();
    }
    ec.enable_cuda_graphs = cfg.enable_cuda_graphs;
    ec.gpu_memory_utilization = cfg.gpu_memory_utilization;
    ec.max_kv_pages_explicit = cfg.max_kv_pages_explicit;
    ec.config_hash = cfg.config_hash;

    if (!cfg.dry_run && !is_cuda_visible_devices_empty()) {
        const DeviceProfile prof = get_device_profile();
        if (prof.valid && prof.total_vram_bytes > 0u) {
            ec.vram_capacity_bytes = prof.total_vram_bytes;
        }
    }

    if (const char* w4a4_env = std::getenv("Q4_MUSE_USE_W4A4_MLP")) {
        if (w4a4_env[0] == '0' && w4a4_env[1] == '\0') {
            ec.use_w4a4_mlp = false;
        } else if (w4a4_env[0] == '1' && w4a4_env[1] == '\0') {
            ec.use_w4a4_mlp = true;
        }
    }
    ec.w4a4_min_m = muse_resolve_w4a4_min_m(ec.w4a4_min_m);

    if (cfg.gpu_memory_utilization != 0.0) {
        size_t total_b = ec.vram_capacity_bytes;
        size_t free_b = ec.vram_capacity_bytes;
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        if (!cfg.dry_run && !is_cuda_visible_devices_empty()) {
            Q4_CHECK(cudaMemGetInfo(&free_b, &total_b));
            ec.vram_capacity_bytes = total_b;
        }
#endif
        const MuseKvAutoSizeResult auto_res = resolve_muse_auto_kv_pages(
            ec, total_b, free_b, cfg.gpu_memory_utilization, cfg.max_kv_pages_explicit);
        if (!auto_res.ok) {
            throw std::runtime_error(auto_res.error);
        }
        ec.max_kv_pages = auto_res.resolved_max_kv_pages;
        if (!cfg.dry_run) {
            const double total_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
            const double free_gib = static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
            const double kv_gib =
                static_cast<double>(auto_res.kv_cache_bytes) / (1024.0 * 1024.0 * 1024.0);
            const double cap_mtok =
                static_cast<double>(auto_res.resolved_max_kv_pages * kMusePageTokens) / 1.0e6;
            std::fprintf(stderr,
                         "MuseEngine auto KV cache: gpu_mem_util=%.2f kv=%s total=%.2fGiB "
                         "free=%.2fGiB -> max_kv_pages=%zu (~%.2fM tok, %.2fGiB KV%s)\n",
                         cfg.gpu_memory_utilization,
                         muse_global_kv_dtype_name(ec.global_kv_dtype),
                         total_gib,
                         free_gib,
                         auto_res.resolved_max_kv_pages,
                         cap_mtok,
                         kv_gib,
                         auto_res.capped_by_explicit ? ", capped_by_explicit" : "");
        }
    }
    return ec;
}

BudgetSnapshot muse_backend_budget_from_engine(const BackendConfig& cfg) {
    return muse_backend_budget_from_engine_config(to_muse_engine_config(cfg));
}

bool muse_cuda_backend_device_available(std::string* error) noexcept {
    DeviceProfile prof{};
    std::string warning;
    const bool ok = probe_blackwell_device(error, &prof, &warning);
    if (ok && !warning.empty()) {
        std::fprintf(stderr, "MuseEngineBackend warning: %s\n", warning.c_str());
    }
    return ok;
}

bool muse_cuda_backend_registered() noexcept {
    try {
        const auto desc = ModelBackendRegistry::instance().find(ModelArchitecture::MuseGlimmer);
        return desc.has_value() && static_cast<bool>(desc->create_cuda) &&
               static_cast<bool>(desc->estimate_budget);
    } catch (...) {
        return false;
    }
}

void register_muse_cuda_backend() noexcept {
    try {
        ModelBackendDescriptor desc{};
        desc.arch = ModelArchitecture::MuseGlimmer;
        desc.name = "muse_glimmer";
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
        desc.create_cuda = [](const BackendConfig& cfg,
                              const ModelSpec&,
                              std::string* error) -> std::unique_ptr<IEngineBackend> {
            return create_muse_engine_backend_impl(cfg, error);
        };
#else
        desc.create_cuda = [](const BackendConfig&,
                              const ModelSpec&,
                              std::string* error) -> std::unique_ptr<IEngineBackend> {
            set_err(error, "Muse CUDA backend is not compiled in this CPU-only build");
            return nullptr;
        };
#endif
        desc.estimate_budget = [](const BackendConfig& cfg,
                                  const ModelSpec&) -> BudgetSnapshot {
            return muse_backend_budget_from_engine(cfg);
        };
        ModelBackendRegistry::instance().register_backend(std::move(desc));
    } catch (...) {
        // Keep noexcept contract.
    }
}

bool is_muse_cuda_backend(const IEngineBackend& backend) noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    return dynamic_cast<const MuseEngineBackend*>(&backend) != nullptr;
#else
    (void)backend;
    return false;
#endif
}

bool set_muse_backend_stage_profile_enabled(IEngineBackend& backend, bool enabled) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (auto* mb = dynamic_cast<MuseEngineBackend*>(&backend)) {
        mb->set_stage_profile_enabled(enabled);
        return true;
    }
#else
    (void)backend;
    (void)enabled;
#endif
    return false;
}

std::optional<ColdStartProfile> get_muse_backend_cold_start_profile(
    const IEngineBackend& backend) {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (const auto* mb = dynamic_cast<const MuseEngineBackend*>(&backend)) {
        return mb->cold_start_profile();
    }
#else
    (void)backend;
#endif
    return std::nullopt;
}

uint64_t get_muse_backend_extra_graph_bucket_hits(const IEngineBackend& backend,
                                                  size_t bucket) noexcept {
#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)
    if (const auto* mb = dynamic_cast<const MuseEngineBackend*>(&backend)) {
        return mb->extra_graph_bucket_hits(bucket);
    }
#else
    (void)backend;
    (void)bucket;
#endif
    return 0u;
}

// ============================================================================
// Live SM120 MuseEngineBackend Implementation
// ============================================================================

#if defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

struct MuseEngineBackend::RequestState : detail::GenerationDelivery {
    GenerationRequest req{};
    uint64_t request_id = 0;
    uint64_t cfg_hash = 0;
    std::chrono::steady_clock::time_point t0{};
    bool penalties_active = false;
    MuseSamplingOptions base_sampling{};
    bool use_greedy = true;

    // Worker-only state.
    SessionId sid = kInvalidSession;
    int32_t swa_slot = -1;
    std::vector<PageId> pages;
    bool first_token_recorded = false;
    std::chrono::steady_clock::time_point t_first_token{};
    std::optional<int32_t> pending_tok;
    uint64_t draft_epoch = 0;
    size_t draft_lane = 0;
    size_t draft_pos = 0;
    int32_t draft_slot = -1;
    int32_t draft_anchor = -1;
    bool draft_stochastic = false;
    size_t next_decode_pos = 0;
    size_t verify_limit = 0;
    size_t kv_tier_written_full_pages = 0;
    size_t kv_tier_last_tail_pos = 0;
    MuseRequestRng rng{std::nullopt};
};

// Persistent worker-thread state encapsulating scheduler, active/pending queues,
// and async delivery tail. Owned exclusively by worker_loop().
struct MuseEngineBackend::WorkerContext {
    // A verifier can enqueue its whole last block before the caller rejects
    // the first token. Never block the worker on a callback (it may itself
    // call generate or reset). Keep the tail evictable and out of lookups.
    struct PendingDelivery {
        std::shared_ptr<RequestState> request;
        bool keep_cache = false;
        std::chrono::steady_clock::time_point generated_at{};
    };

    Scheduler sched;
    ScheduleOutput step_out{};
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>> active_map;
    std::deque<std::shared_ptr<RequestState>> pending_admissions;
    std::vector<PendingDelivery> pending_deliveries;
    cudaStream_t stream = nullptr;
    bool has_dflash = false;
    size_t dflash_block_size = 0;
    size_t dflash_k = 0;

    WorkerContext(SchedulerConfig sc, cudaStream_t s, bool dflash, size_t df_blk)
        : sched(std::move(sc)),
          stream(s),
          has_dflash(dflash),
          dflash_block_size(dflash ? df_blk : 0u),
          dflash_k((dflash && df_blk > 1u) ? (df_blk - 1u) : 0u) {}
};

MuseEngineBackend::MuseEngineBackend(BackendConfig cfg)
    : cfg_(std::move(cfg)),
      spec_(resolve_model_spec(cfg_.model_dir,
                               cfg_.architecture.empty()
                                   ? std::string_view("muse_glimmer")
                                   : std::string_view(cfg_.architecture))),
      engine_cfg_(to_muse_engine_config(cfg_)) {
    if (cfg_.dflash_enabled() &&
        (engine_cfg_.dflash_block_size < 2u ||
         engine_cfg_.dflash_block_size > kMuseDFlashMaxBlockSize)) {
        throw std::invalid_argument("MuseEngineBackend: dflash_block_size must be in [2, 16]");
    }
    std::string dev_err;
    if (!muse_cuda_backend_device_available(&dev_err)) {
        throw std::runtime_error(dev_err);
    }

    cfg_.dry_run = false;
    spec_.session_geometry.page_tokens = kMusePageTokens;
    spec_.session_geometry.uses_resident_states = false;
    spec_.session_geometry.max_context_tokens = kMuseMaxContextTokens;

    engine_ = std::make_unique<MuseEngine>(engine_cfg_);
    cold_start_ = engine_->cold_start_profile();
    initialize_runtime();

    std::fprintf(stderr,
                 "MuseEngineBackend cold-start (%s, kv=%s, pages=%zu, swa_slots=%zu, dflash=%s):\n%s\n",
                 engine_cfg_.model_dir.c_str(),
                 muse_global_kv_dtype_name(engine_cfg_.global_kv_dtype),
                 engine_cfg_.max_kv_pages,
                 engine_cfg_.max_swa_slots,
                 cfg_.speculation_enabled ? "on" : "off",
                 cold_start_.format_text().c_str());
    start_worker();
}

void MuseEngineBackend::initialize_runtime() {
    engine_cfg_ = engine_->config();
    cfg_.max_kv_pages = engine_->memory_plan().max_kv_pages;
    cfg_.max_batch_size = engine_cfg_.max_batch_size;
    cfg_.kv_cache_dtype = muse_global_kv_dtype_name(engine_cfg_.global_kv_dtype);
    cfg_.speculation_enabled = cfg_.speculation_enabled && engine_->has_dflash2();
    spec_.session_geometry.kv_page_bytes = muse_global_kv_page_bytes(engine_cfg_.global_kv_dtype);
    budget_ = muse_backend_budget_from_engine_config(engine_cfg_);
    effective_graph_buckets_ = effective_muse_cuda_graph_buckets(engine_cfg_);
    pool_cfg_ = make_muse_pool_config(cfg_, engine_cfg_);
    pool_ = std::make_unique<SessionPool>(pool_cfg_);

    try {
        allocate_step_buffers();
        init_swa_slots_locked();
        allocate_pad_session_locked();
        if (cfg_.kv_tier.enabled()) {
            kv_tier::ModelCacheIdentity ident{};
            ident.arch_name = "muse_glimmer";
            ident.model_id = cfg_.model_id;
            ident.kv_dtype = (engine_cfg_.global_kv_dtype == MuseGlobalKvDtype::Nvfp4)
                                 ? "nvfp4_global_swa2048"
                                 : "bf16_global_swa2048";
            ident.config_hash = pool_cfg_.config_hash;
            ident.page_tokens = static_cast<uint32_t>(kMusePageTokens);
            ident.kv_page_bytes =
                static_cast<uint32_t>(engine_->serialized_kv_page_bytes(kMusePageTokens));
            ident.state_bytes =
                static_cast<uint32_t>(engine_->serialized_swa_slot_bytes(kMuseSlidingWindow));
            // Disabling speculation skips draft KV updates even when draft weights are resident.
            ident.extra_flags = cfg_.speculation_enabled ? 1u : 0u;
            ident.prefill_tokens_per_sec = 9000.0;
            auto codec = std::make_shared<MuseKvCodec>(*engine_, std::move(ident));
            kv_tier_ = std::make_unique<kv_tier::TieredKvCoordinator>(
                cfg_.kv_tier, std::move(codec));
        }
    } catch (...) {
        kv_tier_.reset();
        destroy_pad_session_locked();
        throw;
    }

    metrics_.budget = budget_;
}

void MuseEngineBackend::start_worker() {
    // Construct the scheduler here so failure can be handled by the reconfiguration caller.
    auto ctx = std::make_unique<WorkerContext>(
        make_muse_scheduler_config(cfg_, engine_cfg_, effective_graph_buckets_),
        engine_->primary_stream(), cfg_.speculation_enabled, engine_->dflash_block_size());
    std::lock_guard lock(mu_);
    worker_ = std::thread([this, ctx = std::move(ctx)]() { worker_loop(*ctx); });
    worker_busy_ = true;
    stop_ = false;
}

void MuseEngineBackend::reconfigure(const BackendConfig& next) {
    if (next.model_dir != cfg_.model_dir || next.dflash_model_dir != cfg_.dflash_model_dir ||
        next.dry_run || (next.speculation_enabled && !engine_->has_dflash2()) ||
        (!engine_->has_dflash2() && next.dflash_block_size != cfg_.dflash_block_size)) {
        throw std::invalid_argument("Muse update requires the same resident model and draft");
    }
    const BackendConfig previous = cfg_;
    const MuseEngineConfig previous_engine = engine_cfg_;
    auto updated = previous_engine;
    updated.max_batch_size = next.max_batch_size;
    updated.max_batched_tokens = next.max_batched_tokens;
    updated.max_kv_pages = next.max_kv_pages;
    updated.global_kv_dtype = parse_muse_global_kv_dtype(next.kv_cache_dtype);
    updated.enable_cuda_graphs = next.enable_cuda_graphs;
    updated.gpu_memory_utilization = next.gpu_memory_utilization;
    updated.max_kv_pages_explicit = next.max_kv_pages_explicit;
    updated.scratch_bytes =
        (next.scratch_arena_bytes == kDefaultScratchArenaBytes) ? 0u : next.scratch_arena_bytes;
    updated.dflash_block_size =
        next.dflash_block_size > 0 ? next.dflash_block_size : kMuseDFlashMaxBlockSize;
    if (engine_->has_dflash2() &&
        (updated.dflash_block_size < 2u || updated.dflash_block_size > kMuseDFlashMaxBlockSize)) {
        throw std::invalid_argument("Muse dflash_block_size is out of range");
    }
    if (!updated.max_batch_size || updated.max_batch_size > 64u || updated.max_kv_pages < 2u ||
        updated.max_kv_pages > updated.vram_capacity_bytes / muse_global_kv_page_bytes(updated.global_kv_dtype)) {
        throw std::invalid_argument("Muse batch size or KV capacity is out of range");
    }
    updated.max_swa_slots = updated.max_batch_size + 2u;
    const bool rebuild = updated.max_batch_size != previous_engine.max_batch_size ||
                         updated.max_batched_tokens != previous_engine.max_batched_tokens ||
                         updated.max_kv_pages != previous_engine.max_kv_pages ||
                         updated.global_kv_dtype != previous_engine.global_kv_dtype ||
                         updated.enable_cuda_graphs != previous_engine.enable_cuda_graphs ||
                         updated.scratch_bytes != previous_engine.scratch_bytes ||
                         updated.dflash_block_size != previous_engine.dflash_block_size ||
                         next.speculation_enabled != previous.speculation_enabled ||
                         next.max_seq_len != previous.max_seq_len;
    if (rebuild) {
        const auto plan = plan_muse_engine_memory(updated);
        const size_t current_bytes = engine_->memory_plan().total_vram_bytes;
        size_t free_bytes = 0, total_bytes = 0;
        Q4_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (!plan.fits_vram || (plan.total_vram_bytes > current_bytes &&
                               plan.total_vram_bytes - current_bytes > free_bytes)) {
            throw std::invalid_argument("Muse runtime exceeds available GPU memory");
        }
    }

    {
        std::unique_lock lock(mu_);
        idle_cv_.wait(lock, [&] {
            return stop_ || (!worker_busy_ && active_count_ == 0 && incoming_queue_.empty());
        });
        if (stop_) throw std::runtime_error("Muse worker is unavailable");
        stop_ = true;
    }
    cv_.notify_all();
    worker_.join();

    // Scheduler-only changes preserve sessions. Structural changes invalidate both
    // the cached prefixes and the CUDA graphs referencing the old device buffers.
    auto apply = [&](const BackendConfig& config, const MuseEngineConfig& engine_config) {
        cfg_ = config;
        if (rebuild) {
            if (kv_tier_) {
                kv_tier_->flush_pending_writes();
                kv_tier_->clear();
                kv_tier_.reset();
            }
            Q4_CHECK(cudaStreamSynchronize(engine_->primary_stream()));
            destroy_pad_session_locked();
            pool_.reset();
            last_session_id_ = kInvalidSession;
            host_buf_ = {};
            step_buf_ = {};
            bucket_staged_lanes_ = 0;
            df_width_.fill(0u);
            df_lane_owner_.fill(0u);
            ++df_epoch_;
            captured_buckets_.clear();
            bucket_capture_failed_.clear();
            captured_topk_buckets_.clear();
            topk_bucket_capture_failed_.clear();
            engine_->reconfigure_runtime(engine_config);
            initialize_runtime();
        }
        start_worker();
    };
    try {
        apply(next, updated);
    } catch (...) {
        // No second copy of the weights or KV pools is needed. Rollback also
        // discards a partially allocated runtime and restores resolved page counts.
        (void)cudaGetLastError();
        try {
            apply(previous, previous_engine);
        } catch (...) {
            // start_worker only clears stop_ after thread construction succeeds.
            throw std::runtime_error("Muse runtime update and rollback failed, worker stopped");
        }
        throw;
    }
}

MuseEngineBackend::~MuseEngineBackend() {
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
    destroy_pad_session_locked();
    // host_buf_, step_buf_, pool_, and engine_ are released via RAII in reverse member order.
}

void MuseEngineBackend::allocate_step_buffers() {
    const size_t max_toks = std::max<size_t>(
        1u, std::min<size_t>(kMuseBackendMaxPrefillChunk,
                             engine_cfg_.max_batched_tokens > 0
                                 ? engine_cfg_.max_batched_tokens
                                 : kMuseBackendMaxPrefillChunk));
    size_t max_batch = std::max<size_t>(1u, engine_cfg_.max_batch_size);
    for (size_t b : effective_graph_buckets_) {
        max_batch = std::max(max_batch, b);
    }
    const size_t alloc_batch = std::max<size_t>(2u, max_batch);
    const size_t max_pages = kMuseMaxPagesPerSeq;
    const size_t max_host_toks = std::max<size_t>(
        max_toks,
        std::max<size_t>(alloc_batch, kMuseDFlashMaxVerifyBatch * kMuseDFlashMaxBlockSize));
    auto align16 = [](size_t n) noexcept -> size_t { return (n + 15u) & ~size_t{15u}; };
    // Size token_ids so mixed prefill+decode steps can pack all 9 int32 metadata arrays
    // into a single contiguous pinned-host -> device H2D transfer without extra allocations.
    const size_t mixed_slab_words =
        3u * align16(max_host_toks) + 5u * align16(alloc_batch + 1u) + alloc_batch * max_pages;

    step_buf_.token_ids.allocate(mixed_slab_words);
    step_buf_.positions.allocate(max_host_toks);
    step_buf_.seq_ids.allocate(max_host_toks);
    step_buf_.swa_slot_ids.allocate(alloc_batch);
    step_buf_.cu_seqlens_q.allocate(alloc_batch + 1u);
    step_buf_.prefill_cu_seqlens_q.allocate(alloc_batch + 1u);
    step_buf_.emit_token_indices.allocate(alloc_batch);
    step_buf_.seq_lens.allocate(alloc_batch);
    step_buf_.block_table.allocate(alloc_batch * max_pages);
    step_buf_.out_token_ids.allocate(alloc_batch);
    step_buf_.out_topk_vals.allocate(alloc_batch * kMuseDecodeTopK);
    step_buf_.out_topk_ids.allocate(alloc_batch * kMuseDecodeTopK);

    if (engine_ != nullptr && engine_->has_dflash2()) {
        step_buf_.df_prefill_hidden.allocate(max_toks * kMuseDFlashTargetAuxDim);
    }

    const auto& gio = engine_->decode_graph_io();
    const size_t ar_words = (5u + gio.max_pages) * gio.max_batch;
    host_buf_.ar_input.allocate(ar_words);
    std::fill_n(host_buf_.ar_input.get(), ar_words, 0);
    ar_width_.assign(gio.max_batch, 0u);

    host_buf_.token_ids.allocate(mixed_slab_words);
    host_buf_.positions.allocate(max_host_toks);
    host_buf_.seq_ids.allocate(max_host_toks);
    host_buf_.swa_slot_ids.allocate(alloc_batch);
    host_buf_.cu_seqlens_q.allocate(alloc_batch + 1u);
    host_buf_.prefill_cu_seqlens_q.allocate(alloc_batch + 1u);
    host_buf_.emit_token_indices.allocate(alloc_batch);
    host_buf_.seq_lens.allocate(alloc_batch);
    host_buf_.block_table.allocate(alloc_batch * max_pages);
    host_buf_.out_token_ids.allocate(alloc_batch);
    host_buf_.out_topk_vals.allocate(alloc_batch * kMuseDecodeTopK);
    host_buf_.out_topk_ids.allocate(alloc_batch * kMuseDecodeTopK);

    if (engine_ != nullptr && engine_->has_dflash2()) {
        const auto& vio = engine_->dflash_verify_io();
        const size_t df_words =
            (static_cast<size_t>(kMuseW2Columns) + vio.max_pages) * vio.max_batch;
        host_buf_.df_input.allocate(df_words);
        std::fill_n(host_buf_.df_input.get(), df_words, 0);
        host_buf_.df_counts.allocate(vio.max_batch);
        host_buf_.df_results.allocate(vio.max_batch);
        const auto sl = muse_dflash_stoch_slab_layout(vio.max_batch, vio.block_size);
        host_buf_.df_stoch_slab.allocate(sl.total_bytes);
        std::memset(host_buf_.df_stoch_slab.get(), 0, sl.total_bytes);
        std::byte* hsb = host_buf_.df_stoch_slab.get();
        host_buf_.df_u_accept = reinterpret_cast<double*>(hsb + sl.off_u_accept);
        host_buf_.df_u_sample = reinterpret_cast<double*>(hsb + sl.off_u_sample);
        host_buf_.df_selector_uniforms = reinterpret_cast<double*>(hsb + sl.off_selector_uniforms);
        host_buf_.df_seed_selector_uniforms =
            reinterpret_cast<double*>(hsb + sl.off_seed_selector_uniforms);
        host_buf_.df_temperatures = reinterpret_cast<float*>(hsb + sl.off_temperatures);
        host_buf_.df_top_ks = reinterpret_cast<int32_t*>(hsb + sl.off_top_ks);
        host_buf_.df_target_top_ps = reinterpret_cast<float*>(hsb + sl.off_target_top_ps);
        host_buf_.df_top_ps = reinterpret_cast<float*>(hsb + sl.off_top_ps);
        df_valid_start_.assign(engine_->memory_plan().max_swa_slots, 0);
        host_buf_.df_draft_tokens.allocate(kMuseDFlashMaxVerifyBatch * kMuseDFlashMaxDraftLen);
        host_buf_.df_cand_ids.allocate(kMuseDFlashMaxVerifyBatch * kMuseDFlashMaxDraftLen *
                                       kMuseDFlashSelectorTopK);
        host_buf_.df_draft_probs.allocate(kMuseDFlashMaxVerifyBatch * kMuseDFlashMaxDraftLen *
                                          kMuseDFlashSelectorTopK);
        host_buf_.df_verify_tokens_out.allocate(kMuseDFlashMaxVerifyBatch *
                                                kMuseDFlashMaxBlockSize);
        host_buf_.df_verify_topk_vals.allocate(kMuseDFlashMaxVerifyBatch *
                                               kMuseDFlashMaxBlockSize * kMuseDecodeTopK);
        host_buf_.df_verify_topk_ids.allocate(kMuseDFlashMaxVerifyBatch *
                                              kMuseDFlashMaxBlockSize * kMuseDecodeTopK);
    }
}

void MuseEngineBackend::ensure_eager_logits_buffer() {
    if (!step_buf_.eager_logits) {
        step_buf_.eager_logits.allocate(kMuseVocabSize);
    }
}

void MuseEngineBackend::ensure_penalty_buffers(size_t prompt_need, size_t output_need) {
    if (prompt_need > step_buf_.prompt_ids_i32.size()) {
        step_buf_.prompt_ids_i32.reset();
        step_buf_.prompt_ids_i32.allocate(std::max<size_t>(prompt_need, 256u));
    }
    if (output_need > step_buf_.output_ids_i32.size()) {
        step_buf_.output_ids_i32.reset();
        step_buf_.output_ids_i32.allocate(std::max<size_t>(output_need, 256u));
    }
}

void MuseEngineBackend::init_swa_slots_locked() {
    const size_t total = std::max<size_t>(engine_cfg_.max_swa_slots, 2u);
    swa_mgr_.reset(total);
    pad_swa_slot_ = swa_mgr_.pad_slot();
}

void MuseEngineBackend::allocate_pad_session_locked() {
    if (pool_ == nullptr) return;
    const SessionId sid = pool_->create_session(cfg_.config_hash);
    if (sid == kInvalidSession) {
        throw std::runtime_error("MuseEngineBackend: failed to create permanent pad session");
    }
    pool_->set_active(sid, true);
    pool_->set_pinned(sid, true);
    try {
        std::string pool_err;
        auto wp = pool_->prepare_write(sid, 1u, &pool_err);
        if (!wp.has_value() || wp->target_pages.empty()) {
            throw std::runtime_error(
                "MuseEngineBackend: failed to allocate pad session page: " + pool_err);
        }
        pad_session_id_ = sid;
        pad_page_id_ = wp->target_pages[0];
    } catch (...) {
        pool_->set_pinned(sid, false);
        pool_->set_active(sid, false);
        pool_->destroy_session(sid);
        throw;
    }
}

void MuseEngineBackend::destroy_pad_session_locked() noexcept {
    if (pool_ != nullptr && pad_session_id_ != kInvalidSession) {
        pool_->set_pinned(pad_session_id_, false);
        pool_->set_active(pad_session_id_, false);
        pool_->destroy_session(pad_session_id_);
    }
    pad_session_id_ = kInvalidSession;
    pad_page_id_ = kInvalidPage;
}

MuseSwaAcquireResult MuseEngineBackend::acquire_swa_slot_locked(SessionId sid,
                                                                SessionId preferred_src_sid,
                                                                size_t matched_tokens) {
    return swa_mgr_.acquire(sid, preferred_src_sid, matched_tokens);
}

void MuseEngineBackend::release_swa_slot_pin_locked(int32_t slot,
                                                    size_t committed_pos,
                                                    bool keep_cached) {
    swa_mgr_.release_pin(slot, committed_pos, keep_cached);
}

void MuseEngineBackend::invalidate_swa_slot_for_session_locked(SessionId sid) {
    swa_mgr_.invalidate_session(sid);
}

void MuseEngineBackend::execute_write_plan_pages(const WritePlan& plan, cudaStream_t stream) {
    for (const auto& cp : plan.page_copies) {
        if (cp.src_page != kInvalidPage && cp.dst_page != kInvalidPage &&
            cp.src_page != cp.dst_page) {
            const size_t valid = cp.valid_tokens > 0 ? cp.valid_tokens : kMusePageTokens;
            engine_->copy_kv_page_async(cp.dst_page, cp.src_page, valid, stream);
        }
    }
}

bool MuseEngineBackend::ensure_decode_graph_bucket(size_t bucket,
                                                   bool topk_mode,
                                                   cudaStream_t stream) {
    if (!cfg_.enable_cuda_graphs || bucket == 0) {
        return false;
    }
    auto& cap_set = topk_mode ? captured_topk_buckets_ : captured_buckets_;
    auto& fail_set = topk_mode ? topk_bucket_capture_failed_ : bucket_capture_failed_;
    if (cap_set.count(bucket) > 0 && engine_->has_decode_graph(bucket, topk_mode)) {
        return true;
    }
    if (fail_set.count(bucket) > 0) {
        return false;
    }
    if (engine_->has_decode_graph(bucket, topk_mode)) {
        cap_set.insert(bucket);
        return true;
    }

    // Stage safe pure-pad inputs into fixed decode graph I/O before capture so any internal
    // warmup inside capture_decode_graph touches ONLY pad_swa_slot_ and pad_page_id_.
    const MuseDecodeGraphIO& gio = engine_->decode_graph_io();
    if (bucket > gio.max_batch || gio.max_pages == 0 || pad_page_id_ == kInvalidPage ||
        pad_swa_slot_ < 0) {
        fail_set.insert(bucket);
        return false;
    }
    bucket_staged_lanes_ = 0; // pad warmup overwrites the shared standard-decode input buffer
    for (size_t b = 0; b < bucket; ++b) {
        host_buf_.token_ids.get()[b] = 0;
        host_buf_.positions.get()[b] = 0;
        host_buf_.seq_ids.get()[b] = static_cast<int32_t>(b);
        host_buf_.swa_slot_ids.get()[b] = pad_swa_slot_;
        host_buf_.seq_lens.get()[b] = 1;
        host_buf_.block_table.get()[b] = pad_page_id_;
    }
    Q4_CHECK(cudaMemcpyAsync(gio.token_ids, host_buf_.token_ids.get(),
                             bucket * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(gio.positions, host_buf_.positions.get(),
                             bucket * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(gio.seq_ids, host_buf_.seq_ids.get(),
                             bucket * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(gio.swa_slot_ids, host_buf_.swa_slot_ids.get(),
                             bucket * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpyAsync(gio.seq_lens, host_buf_.seq_lens.get(),
                             bucket * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CHECK(cudaMemcpy2DAsync(gio.block_table,
                               gio.max_pages * sizeof(int32_t),
                               host_buf_.block_table.get(),
                               sizeof(int32_t),
                               sizeof(int32_t),
                               bucket,
                               cudaMemcpyHostToDevice,
                               stream));
    Q4_CHECK(cudaStreamSynchronize(stream));

    const bool ok = engine_->capture_decode_graph(bucket, topk_mode, kMuseDecodeTopK);
    if (ok) {
        cap_set.insert(bucket);
        return true;
    }
    fail_set.insert(bucket);
    return false;
}

void MuseEngineBackend::record_graph_bucket_locked(size_t bucket) {
    if (bucket == 0) {
        ++metrics_.eager_fallback_hits;
        return;
    }
    for (size_t i = 0; i < kDefaultCudaGraphBuckets.size(); ++i) {
        if (kDefaultCudaGraphBuckets[i] == bucket) {
            ++metrics_.cuda_graph_bucket_hits[i];
            return;
        }
    }
    if (bucket == 48u) {
        ++bucket_48_hits_;
        return;
    }
    if (bucket == 64u) {
        ++bucket_64_hits_;
        return;
    }
    ++metrics_.eager_fallback_hits;
}

uint64_t MuseEngineBackend::extra_graph_bucket_hits(size_t bucket) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (bucket == 48u) return bucket_48_hits_;
    if (bucket == 64u) return bucket_64_hits_;
    return 0u;
}

template <typename Fn>
decltype(auto) MuseEngineBackend::with_worker_paused(Fn&& fn) const {
    using R = decltype(fn());
    std::unique_lock<std::mutex> lock(mu_);
    if (engine_ == nullptr) {
        if constexpr (std::is_void_v<R>) return;
        else return R{};
    }
    ++pause_waiters_;
    struct PauseGuard {
        size_t& waiters;
        std::condition_variable& cv;
        ~PauseGuard() {
            if (waiters > 0) --waiters;
            cv.notify_all();
        }
    } guard{pause_waiters_, cv_};
    cv_.notify_all();
    idle_cv_.wait(lock, [&]() { return !worker_busy_ || worker_paused_ || stop_; });
    if (stop_) {
        if constexpr (std::is_void_v<R>) return;
        else return R{};
    }
    Q4_CHECK(cudaStreamSynchronize(engine_->primary_stream()));
    return fn();
}

void MuseEngineBackend::set_stage_profile_enabled(bool enabled) {
    with_worker_paused([&]() { engine_->set_stage_profile_enabled(enabled); });
}

void MuseEngineBackend::reset_stage_profile() {
    with_worker_paused([&]() { engine_->reset_stage_profile(); });
}

std::optional<GenericStageProfileReport> MuseEngineBackend::generic_stage_profile_report() const {
    return GenericStageProfileReport::from_basic(
        stage_profile_report(),
        StageProfileTextOptions{"Muse Stage Profile", /*tabular=*/false, 0u},
        StageProfileJsonOptions{
            /*stages_as_object=*/true,
            /*include_per_step_us=*/false,
            /*skip_zero_calls=*/false});
}

MuseStageProfileReport MuseEngineBackend::stage_profile_report() const {
    return with_worker_paused([&]() { return engine_->stage_profile_report(); });
}

BackendMetrics MuseEngineBackend::metrics() const {
    std::lock_guard<std::mutex> lock(mu_);
    BackendMetrics out = metrics_;
    if (pool_ != nullptr) {
        out.session_stats = pool_->stats();
        out.session_capacity = pool_->capacity_snapshot();
    }
    if (kv_tier_ != nullptr) {
        out.kv_tier_stats = kv_tier_->stats();
    }
    out.budget = budget_;
    return out;
}

void MuseEngineBackend::reset_session_cache() {
    std::unique_lock<std::mutex> lock(mu_);
    if (engine_ == nullptr || pool_ == nullptr) return;
    ++reset_waiters_;
    struct ResetGuard {
        size_t& waiters;
        std::condition_variable& cv;
        ~ResetGuard() {
            if (waiters > 0) --waiters;
            cv.notify_all();
        }
    } guard{reset_waiters_, cv_};
    cv_.notify_all();
    // Admissions pause during reset. Queued requests will use the new pool.
    idle_cv_.wait(lock, [&]() { return (!worker_busy_ && active_count_ == 0) || stop_; });
    if (stop_) return;

    Q4_CHECK(cudaStreamSynchronize(engine_->primary_stream()));
    if (kv_tier_ != nullptr) {
        kv_tier_->flush_pending_writes();
        kv_tier_->clear();
    }
    bucket_staged_lanes_ = 0;
    df_width_.fill(0u);
    df_lane_owner_.fill(0u);
    std::fill(df_valid_start_.begin(), df_valid_start_.end(), 0);
    ++df_epoch_;
    destroy_pad_session_locked();
    pool_ = std::make_unique<SessionPool>(pool_cfg_);
    init_swa_slots_locked();
    allocate_pad_session_locked();
    last_session_id_ = kInvalidSession;
    metrics_ = BackendMetrics{};
    metrics_.budget = budget_;
    bucket_48_hits_ = 0;
    bucket_64_hits_ = 0;
}

// ============================================================================
// Worker Loop Phase Helpers
// ============================================================================

void MuseEngineBackend::mark_dflash_draft(RequestState& r, size_t lane, bool stoch) noexcept {
    r.draft_epoch = df_epoch_;
    r.draft_lane = lane;
    r.draft_pos = r.next_decode_pos;
    r.draft_slot = r.swa_slot;
    r.draft_anchor = *r.pending_tok;
    r.draft_stochastic = stoch;
}

void MuseEngineBackend::push_emitted_token(const std::shared_ptr<RequestState>& rs,
                                           int32_t tok_id,
                                           bool from_draft,
                                           bool& hit_eos) {
    const size_t step_idx = rs->emitted;
    const size_t pos = rs->req.prompt_ids.size() + step_idx;
    const bool eos = is_generation_stop_token(rs->req, tok_id, spec_.eos_token_ids);
    if (!rs->first_token_recorded) {
        rs->first_token_recorded = true;
        rs->t_first_token = std::chrono::steady_clock::now();
        rs->summary.simulated_ttft_ms =
            std::chrono::duration<double, std::milli>(rs->t_first_token - rs->t0).count();
    }

    GenerationToken gt{};
    gt.token_id = tok_id;
    gt.text = deterministic_token_piece(tok_id, step_idx);
    gt.step_index = step_idx;
    gt.position = pos;
    gt.from_mtp_draft = from_draft;
    gt.is_eos = eos;

    rs->summary.output_ids.push_back(tok_id);
    rs->summary.text += gt.text;
    ++rs->emitted;
    if (eos) {
        hit_eos = true;
        rs->summary.finish_reason = "stop";
    }
    if (!rs->has_callback) return;
    {
        std::lock_guard<std::mutex> lock(rs->mu);
        if (rs->cancelled) return;
        rs->token_queue.push_back(std::move(gt));
    }
    rs->cv.notify_one();
}

void MuseEngineBackend::write_through_request(const std::shared_ptr<RequestState>& rs,
                                              bool include_tail_state) {
    const bool any_wt =
        (cfg_.kv_tier.l2_capacity_gb > 0.0 && cfg_.kv_tier.l2_write_through) ||
        (cfg_.kv_tier.enable_l3_local_ssd && cfg_.kv_tier.l3_capacity_gb > 0.0 &&
         !cfg_.kv_tier.l3_ssd_dir.empty()) ||
        (!cfg_.kv_tier.l4_endpoint.empty() && cfg_.kv_tier.l4_write_through);
    if (!kv_tier_ || !kv_tier_->enabled() || !any_wt) return;
    if (rs->sid == kInvalidSession || !rs->req.commit_to_cache ||
        rs->cfg_hash != pool_cfg_.config_hash || is_caller_cancelled(rs)) {
        return;
    }

    const auto view = pool_->inspect_session(rs->sid);
    if (!view.has_value() || view->committed_pos == 0u) return;
    const size_t committed_pos = view->committed_pos;
    const std::vector<int32_t> tokens = pool_->session_tokens(rs->sid);
    const std::vector<PageId> pages = pool_->session_pages(rs->sid);
    if (tokens.size() < committed_pos) return;
    const auto tok_span = std::span<const int32_t>(tokens.data(), committed_pos);

    const size_t full_pages = committed_pos / kMusePageTokens;
    const size_t required_pages = (committed_pos + kMusePageTokens - 1u) / kMusePageTokens;
    if (pages.size() < required_pages) return;

    if (full_pages > rs->kv_tier_written_full_pages) {
        kv_tier_->write_through_session_pages(
            tok_span,
            std::span<const int32_t>(pages.data(), pages.size()),
            rs->kv_tier_written_full_pages,
            full_pages);
        rs->kv_tier_written_full_pages = full_pages;
    }

    if (include_tail_state && rs->swa_slot >= 0 && committed_pos != rs->kv_tier_last_tail_pos) {
        kv_tier::CacheKey last_full_key{};
        if (full_pages > 0u) {
            const auto keys = kv_tier::compute_page_key_chain(
                kv_tier_->model_fingerprint(), tok_span, kMusePageTokens);
            if (keys.size() >= full_pages) {
                last_full_key = keys[full_pages - 1u];
            }
        }
        const size_t tail_len = committed_pos % kMusePageTokens;
        const int32_t partial_page_id =
            (tail_len > 0u && full_pages < pages.size()) ? pages[full_pages] : kInvalidPage;
        const auto tail_span =
            tail_len > 0u ? tok_span.subspan(full_pages * kMusePageTokens, tail_len)
                          : std::span<const int32_t>{};
        if (kv_tier_->write_through_tail_state(
                rs->swa_slot, partial_page_id, committed_pos, last_full_key, tail_span)) {
            rs->kv_tier_last_tail_pos = committed_pos;
        }
    }
}

void MuseEngineBackend::finish_request(const std::shared_ptr<RequestState>& rs,
                                       bool cancelled,
                                       bool keep_cache,
                                       std::exception_ptr err,
                                       std::chrono::steady_clock::time_point t_end) {
    if (cancelled) {
        if (rs->has_callback) {
            std::lock_guard<std::mutex> lock(rs->mu);
            const size_t limit = std::min(rs->delivered, rs->summary.output_ids.size());
            if (rs->summary.output_ids.size() > limit) {
                rs->summary.output_ids.resize(limit);
                rs->summary.text.clear();
                for (size_t i = 0; i < limit; ++i) {
                    rs->summary.text +=
                        deterministic_token_piece(rs->summary.output_ids[i], i);
                }
            }
        }
        rs->summary.finish_reason = "cancelled";
    } else if (rs->summary.finish_reason.empty()) {
        rs->summary.finish_reason = "length";
    }
    rs->summary.completion_tokens = rs->summary.output_ids.size();
    rs->summary.wall_ms = std::chrono::duration<double, std::milli>(t_end - rs->t0).count();
    if (rs->first_token_recorded && rs->summary.completion_tokens > 1u) {
        const double gen_ms =
            std::chrono::duration<double, std::milli>(t_end - rs->t_first_token).count();
        rs->summary.simulated_tpot_ms =
            gen_ms / static_cast<double>(rs->summary.completion_tokens - 1u);
    } else {
        rs->summary.simulated_tpot_ms = 0.0;
    }

    const bool retain = keep_cache && rs->req.commit_to_cache && !cancelled && !err &&
                        rs->sid != kInvalidSession;
    if (rs->sid != kInvalidSession) {
        if (rs->swa_slot >= 0) {
            const auto* se = swa_mgr_.entry(rs->swa_slot);
            if (se == nullptr || se->owner_session != rs->sid) {
                rs->swa_slot = -1;
            }
        }
        const auto view = pool_->inspect_session(rs->sid);
        const size_t committed_pos = view.has_value() ? view->committed_pos : 0u;
        if (retain && committed_pos > 0) {
            // Trim any uncommitted trailing pages (e.g., DFlash2 pre-allocated tail) via O(1) rollback.
            std::string rb_err;
            (void)pool_->rollback(rs->sid, committed_pos, &rb_err);
            write_through_request(rs, /*include_tail_state=*/true);
            pool_->set_active(rs->sid, false);
            pool_->set_pinned(rs->sid, false);
            if (rs->swa_slot >= 0) {
                release_swa_slot_pin_locked(rs->swa_slot, committed_pos, /*keep_cached=*/true);
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                last_session_id_ = rs->sid;
            }
        } else {
            if (rs->swa_slot >= 0) {
                release_swa_slot_pin_locked(rs->swa_slot, 0u, /*keep_cached=*/false);
            }
            invalidate_swa_slot_for_session_locked(rs->sid);
            pool_->set_pinned(rs->sid, false);
            pool_->set_active(rs->sid, false);
            pool_->destroy_session(rs->sid);
        }
        rs->sid = kInvalidSession;
        rs->swa_slot = -1;
    } else if (rs->swa_slot >= 0) {
        release_swa_slot_pin_locked(rs->swa_slot, 0u, /*keep_cached=*/false);
        rs->swa_slot = -1;
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (metrics_.requests_active > 0) --metrics_.requests_active;
        if (!err) {
            metrics_.completion_tokens_total += rs->summary.completion_tokens;
        }
    }
    {
        std::lock_guard<std::mutex> lock(rs->mu);
        if (err) rs->error = err;
        rs->finished = true;
    }
    rs->cv.notify_all();
}

void MuseEngineBackend::finalize_request(WorkerContext& ctx,
                                         const std::shared_ptr<RequestState>& rs,
                                         bool keep_cache,
                                         std::exception_ptr err) {
    const auto generated_at = std::chrono::steady_clock::now();
    bool cancelled = is_caller_cancelled(rs);
    if (rs->has_callback && !cancelled && !err) {
        std::lock_guard<std::mutex> lock(rs->mu);
        cancelled = rs->cancelled;
        if (!cancelled && rs->delivered < rs->emitted) {
            ctx.pending_deliveries.push_back({rs, keep_cache, generated_at});
            rs->awaiting_delivery = true;
            if (rs->sid != kInvalidSession) {
                (void)pool_->set_awaiting_delivery(rs->sid, true);
                if (rs->swa_slot >= 0) {
                    const auto view = pool_->inspect_session(rs->sid);
                    const size_t committed_pos = view.has_value() ? view->committed_pos : 0u;
                    release_swa_slot_pin_locked(
                        rs->swa_slot, committed_pos,
                        /*keep_cached=*/keep_cache && rs->req.commit_to_cache &&
                            committed_pos > 0);
                }
            }
            return;
        }
    }
    finish_request(rs, cancelled, keep_cache, err, generated_at);
}

void MuseEngineBackend::drain_deliveries(WorkerContext& ctx, bool discard_cache) {
    for (size_t i = 0; i < ctx.pending_deliveries.size();) {
        const auto& pending = ctx.pending_deliveries[i];
        const auto& rs = pending.request;
        bool cancelled = false;
        {
            std::lock_guard<std::mutex> lock(rs->mu);
            cancelled = rs->cancelled;
            if (!discard_cache && !cancelled && rs->delivered < rs->emitted) {
                ++i;
                continue;
            }
        }
        const bool publish = !discard_cache && !cancelled && pending.keep_cache &&
                             rs->req.commit_to_cache && rs->sid != kInvalidSession &&
                             pool_->set_awaiting_delivery(rs->sid, false);
        finish_request(rs, cancelled, publish, nullptr, pending.generated_at);
        if (i + 1u != ctx.pending_deliveries.size()) {
            ctx.pending_deliveries[i] = std::move(ctx.pending_deliveries.back());
        }
        ctx.pending_deliveries.pop_back();
    }
}

void MuseEngineBackend::retire_active_request(WorkerContext& ctx,
                                              const std::shared_ptr<RequestState>& rs,
                                              bool keep_cache,
                                              std::exception_ptr err) {
    // Keep the request reachable by the worker's exception handler until
    // finalization has either finished it or transferred it to delivery.
    const auto id = rs->request_id;
    finalize_request(ctx, rs, keep_cache, err);
    ctx.active_map.erase(id);
    {
        std::lock_guard<std::mutex> lock(mu_);
        active_count_ = ctx.active_map.size() + ctx.pending_deliveries.size();
    }
}

bool MuseEngineBackend::wait_and_dequeue_incoming(WorkerContext& ctx) {
    std::unique_lock<std::mutex> lock(mu_);
    while (true) {
        const bool discard_cache = stop_ || reset_waiters_ > 0;
        if (delivery_ready_ || (discard_cache && !ctx.pending_deliveries.empty())) {
            delivery_ready_ = false;
            worker_busy_ = true;
            lock.unlock();
            drain_deliveries(ctx, discard_cache);
            lock.lock();
            continue;
        }
        if (pause_waiters_ > 0 && !stop_) {
            worker_paused_ = true;
            worker_busy_ = false;
            active_count_ = ctx.active_map.size() + ctx.pending_admissions.size() +
                            ctx.pending_deliveries.size();
            idle_cv_.notify_all();
            cv_.wait(lock, [&]() { return pause_waiters_ == 0 || stop_; });
            worker_paused_ = false;
            continue;
        }
        if (stop_) {
            worker_busy_ = false;
            active_count_ = 0;
            idle_cv_.notify_all();
            return false;
        }
        const bool nothing_in_flight =
            ctx.active_map.empty() && ctx.pending_admissions.empty();
        if (nothing_in_flight && reset_waiters_ > 0) {
            worker_busy_ = false;
            active_count_ = 0;
            idle_cv_.notify_all();
            cv_.wait(lock, [&]() { return reset_waiters_ == 0 || stop_; });
            if (!stop_) {
                ctx.sched.reset();
            }
            continue;
        }
        if (nothing_in_flight && incoming_queue_.empty()) {
            worker_busy_ = false;
            active_count_ = ctx.pending_deliveries.size();
            idle_cv_.notify_all();
            cv_.wait(lock, [&]() {
                return stop_ || delivery_ready_ || pause_waiters_ > 0 ||
                       reset_waiters_ > 0 || !incoming_queue_.empty();
            });
            continue;
        }
        worker_busy_ = true;
        break;
    }

    if (reset_waiters_ == 0) {
        while (!incoming_queue_.empty()) {
            ctx.pending_admissions.push_back(std::move(incoming_queue_.front()));
            incoming_queue_.pop_front();
        }
        // Coalesce simultaneous arrivals on idle wakeup. A single caller has
        // no other inflight enqueues to wait for.
        if (ctx.active_map.empty() && !ctx.pending_admissions.empty() &&
            pause_waiters_ == 0 &&
            ctx.pending_admissions.size() < engine_cfg_.max_batch_size &&
            inflight_enqueues_.load(std::memory_order_acquire) > 0) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::microseconds(250);
            while (!stop_ && pause_waiters_ == 0 && reset_waiters_ == 0 &&
                   ctx.pending_admissions.size() < engine_cfg_.max_batch_size &&
                   inflight_enqueues_.load(std::memory_order_acquire) > 0) {
                while (!incoming_queue_.empty()) {
                    ctx.pending_admissions.push_back(std::move(incoming_queue_.front()));
                    incoming_queue_.pop_front();
                }
                if (ctx.pending_admissions.size() >= engine_cfg_.max_batch_size ||
                    inflight_enqueues_.load(std::memory_order_acquire) == 0) {
                    break;
                }
                if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
                    break;
                }
            }
            while (!incoming_queue_.empty()) {
                ctx.pending_admissions.push_back(std::move(incoming_queue_.front()));
                incoming_queue_.pop_front();
            }
        }
    }
    return true;
}

bool MuseEngineBackend::admit_single_request(WorkerContext& ctx,
                                             const std::shared_ptr<RequestState>& rs) {
    if (is_caller_cancelled(rs)) {
        finalize_request(ctx, rs, false, nullptr);
        return true;
    }
    // A queued request may span a live watermark change. Decide its reservation
    // at admission and keep the same verification limit through its last token.
    const double watermark = cfg_.live_watermark ? cfg_.admission_watermark() : 0.0;
    rs->verify_limit = pool_cfg_.max_seq_len;
    if (watermark > 0.0) {
        const size_t needed = muse_request_kv_pages(rs->req);
        if (!muse_can_admit_kv(pool_cfg_.max_pages, 0, needed, watermark)) {
            finalize_request(ctx, rs, false, std::make_exception_ptr(std::invalid_argument(
                "prompt_ids + max_tokens exceeds available Muse KV pages")));
            return true;
        }
        size_t active_pages = 0;
        for (const auto& [_, active] : ctx.active_map) {
            active_pages += muse_request_kv_pages(active->req);
        }
        if (!muse_can_admit_kv(pool_cfg_.max_pages, active_pages, needed, watermark)) {
            std::lock_guard lock(mu_);
            ++metrics_.kv_watermark_deferrals;
            return false;
        }
        rs->verify_limit = std::min(rs->verify_limit, needed * kMusePageTokens);
    }
    rs->summary.queue_wait_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - rs->t0).count();
    SessionId preferred_sid = rs->req.session_id;
    if (preferred_sid == kInvalidSession) {
        std::lock_guard<std::mutex> lock(mu_);
        preferred_sid = last_session_id_;
    }

    const PrefixMatch match =
        pool_->lookup_prefix(rs->req.prompt_ids, rs->cfg_hash, preferred_sid);

    SessionId sid = pool_->create_session(rs->cfg_hash);
    if (sid == kInvalidSession) {
        throw std::runtime_error("MuseEngineBackend: SessionPool failed to create session");
    }
    pool_->set_active(sid, true);

    const MuseSwaAcquireResult swa_acq =
        acquire_swa_slot_locked(sid, match.source_session, match.matched_tokens);
    if (swa_acq.slot < 0) {
        // All SWA slots currently pinned — keep request queued until a slot frees up.
        pool_->set_active(sid, false);
        pool_->destroy_session(sid);
        return false;
    }

    rs->sid = sid;
    rs->swa_slot = swa_acq.slot;

    if (match.matched_tokens > 0) {
        std::string attach_err;
        if (!pool_->attach_prefix(sid, match, rs->req.prompt_ids, &attach_err)) {
            // Prefix match raced or became stale; fall back cleanly to cold prefill.
            release_swa_slot_pin_locked(rs->swa_slot, 0u, false);
            const MuseSwaAcquireResult cold_acq =
                acquire_swa_slot_locked(sid, kInvalidSession, 0u);
            if (cold_acq.slot < 0) {
                pool_->set_active(sid, false);
                pool_->destroy_session(sid);
                rs->sid = kInvalidSession;
                rs->swa_slot = -1;
                return false;
            }
            rs->swa_slot = cold_acq.slot;
        }
    }

    const auto view_after_attach = pool_->inspect_session(sid);
    const size_t attached_tokens =
        view_after_attach.has_value() ? view_after_attach->committed_pos : 0u;
    bool l1_swa_reused =
        swa_acq.swa_reused && (attached_tokens == match.matched_tokens) &&
        (attached_tokens > 0);
    size_t committed_tokens = attached_tokens;
    bool effective_swa_reused = l1_swa_reused;
    bool swa_promoted_from_tier = false;
    PrefixMatchKind effective_match_kind = match.kind;

    // Admission promotion from unified L2/L4 Tiered KV/State Cache.
    // Muse requires >= 1 token left to forward to emit the first logit, so probe up to
    // prompt_ids.size() - 1.
    const size_t probe_len =
        (rs->req.prompt_ids.size() > 1u) ? (rs->req.prompt_ids.size() - 1u) : 0u;
    if (kv_tier_ && kv_tier_->enabled() && rs->cfg_hash == pool_cfg_.config_hash &&
        attached_tokens < probe_len) {
        const auto probe_span =
            std::span<const int32_t>(rs->req.prompt_ids).subspan(0u, probe_len);
        const auto probe = kv_tier_->probe_prefix(
            probe_span, attached_tokens, /*require_tail_state=*/false);
        if (probe.hit && probe.total_matched_tokens > attached_tokens) {
            const size_t l1_precomputed = muse_compute_swa_recompute_start(
                attached_tokens, rs->req.prompt_ids.size(), l1_swa_reused, kMuseSlidingWindow);
            const size_t tier_precomputed = muse_compute_swa_recompute_start(
                probe.total_matched_tokens, rs->req.prompt_ids.size(),
                probe.has_tail_state, kMuseSlidingWindow);
            if (tier_precomputed > l1_precomputed) {
                std::string wp_err;
                auto wp = pool_->prepare_write(sid, probe.total_matched_tokens, &wp_err);
                if (wp.has_value()) {
                    execute_write_plan_pages(*wp, ctx.stream);
                    if (!wp->page_copies.empty()) {
                        Q4_CHECK(cudaStreamSynchronize(ctx.stream));
                    }
                    const auto prom = kv_tier_->promote_prefix(
                        probe,
                        probe_span,
                        std::span<const int32_t>(wp->target_pages.data(),
                                                 wp->target_pages.size()),
                        rs->swa_slot);
                    if (prom.ok && prom.new_committed_tokens > attached_tokens &&
                        prom.new_committed_tokens <= probe_len) {
                        const auto delta_span = probe_span.subspan(
                            attached_tokens, prom.new_committed_tokens - attached_tokens);
                        std::string commit_err;
                        if (pool_->commit_tokens(sid, delta_span, std::nullopt, &commit_err)) {
                            committed_tokens = prom.new_committed_tokens;
                            l1_swa_reused = false;
                            if (prom.promoted_tail_state) {
                                swa_mgr_.update_committed_pos(rs->swa_slot, committed_tokens);
                                effective_swa_reused = true;
                                swa_promoted_from_tier = true;
                            } else {
                                effective_swa_reused = false;
                            }
                            if (effective_match_kind == PrefixMatchKind::Miss) {
                                effective_match_kind =
                                    prom.promoted_tail_state
                                        ? PrefixMatchKind::ExactResidentTail
                                        : PrefixMatchKind::AlignedPrefixHit;
                            }
                        } else {
                            std::string rb_err;
                            (void)pool_->rollback(sid, attached_tokens, &rb_err);
                            if (probe.has_tail_state) {
                                l1_swa_reused = false;
                                effective_swa_reused = false;
                                swa_mgr_.update_committed_pos(rs->swa_slot, 0u);
                            }
                        }
                    } else {
                        std::string rb_err;
                        (void)pool_->rollback(sid, attached_tokens, &rb_err);
                        if (probe.has_tail_state) {
                            l1_swa_reused = false;
                            effective_swa_reused = false;
                            swa_mgr_.update_committed_pos(rs->swa_slot, 0u);
                        }
                    }
                }
            }
        }
    }

    if (l1_swa_reused && swa_acq.copy_from_slot >= 0) {
        engine_->copy_swa_slot_async(rs->swa_slot, swa_acq.copy_from_slot, ctx.stream);
    }
    if (ctx.has_dflash && l1_swa_reused && swa_acq.copy_from_slot >= 0) {
        df_valid_start_[static_cast<size_t>(rs->swa_slot)] =
            df_valid_start_[static_cast<size_t>(swa_acq.copy_from_slot)];
    }
    if (ctx.has_dflash && !l1_swa_reused) {
        engine_->dflash_reset_slot(rs->swa_slot, ctx.stream);
    }

    const size_t precomputed = muse_compute_swa_recompute_start(
        committed_tokens, rs->req.prompt_ids.size(), effective_swa_reused, kMuseSlidingWindow);
    if (precomputed < committed_tokens) {
        std::string rb_err;
        if (!pool_->rollback(sid, precomputed, &rb_err)) {
            throw std::runtime_error("MuseEngineBackend: SessionPool rollback failed: " +
                                     rb_err);
        }
        swa_mgr_.update_committed_pos(rs->swa_slot, precomputed);
    }
    if (ctx.has_dflash) {
        auto& lo = df_valid_start_[static_cast<size_t>(rs->swa_slot)];
        lo = l1_swa_reused ? std::min(lo, static_cast<int32_t>(precomputed))
                           : static_cast<int32_t>(precomputed);
    }

    rs->kv_tier_written_full_pages = precomputed / kMusePageTokens;
    rs->kv_tier_last_tail_pos = swa_promoted_from_tier ? precomputed : 0u;
    rs->pages = pool_->session_pages(sid);
    rs->summary.request_id = rs->request_id;
    rs->summary.session_id = sid;
    rs->summary.prompt_tokens = rs->req.prompt_ids.size();
    rs->summary.prefix_match_kind = effective_match_kind;
    rs->summary.prefix_matched_tokens = precomputed;
    rs->summary.prefill_recompute_tokens = rs->req.prompt_ids.size() - precomputed;
    rs->summary.aligned_vllm_recompute_tokens = match.aligned_vllm_recompute_tokens;
    rs->summary.resident_tail_saved_tokens =
        effective_swa_reused
            ? (swa_promoted_from_tier ? (precomputed % kMusePageTokens)
                                      : match.resident_tail_saved_tokens)
            : 0u;

    {
        std::lock_guard<std::mutex> lock(mu_);
        metrics_.prompt_tokens_total += rs->summary.prompt_tokens;
        metrics_.prefix_hit_tokens_total += precomputed;
        metrics_.total_tokens_saved_by_tail += rs->summary.resident_tail_saved_tokens;
        switch (effective_match_kind) {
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

    const size_t sched_max_new = std::max<size_t>(rs->req.max_tokens, 1u);
    trace_admission(rs->req, rs->summary);
    const ScheduleStatus st = ctx.sched.enqueue(
        rs->request_id, sid, rs->req.prompt_ids, sched_max_new, precomputed,
        size_t{0}, RequestPriority::Normal, 0, rs->req.progress);
    if (st != ScheduleStatus::Ok) {
        throw std::runtime_error("MuseEngineBackend: Scheduler::enqueue rejected request");
    }

    ctx.active_map.emplace(rs->request_id, rs);
    {
        std::lock_guard<std::mutex> lock(mu_);
        active_count_ = ctx.active_map.size();
    }
    return true;
}

void MuseEngineBackend::admit_pending_requests(WorkerContext& ctx) {
    // The batch can stay full for many steps. A disconnected caller
    // should not have to wait for a free SWA slot just to be cancelled.
    std::erase_if(ctx.pending_admissions, [&](const auto& rs) {
        if (!is_caller_cancelled(rs)) return false;
        finalize_request(ctx, rs, false, nullptr);
        return true;
    });
    while (!ctx.pending_admissions.empty() &&
           ctx.active_map.size() < engine_cfg_.max_batch_size) {
        auto rs = ctx.pending_admissions.front();
        try {
            if (!admit_single_request(ctx, rs)) {
                break; // Retry after active requests release KV pages or SWA slots.
            }
            ctx.pending_admissions.pop_front();
        } catch (...) {
            finalize_request(ctx, rs, false, std::current_exception());
            ctx.pending_admissions.pop_front();
        }
    }
}

void MuseEngineBackend::reap_cancelled_requests(WorkerContext& ctx) {
    for (auto it = ctx.active_map.begin(); it != ctx.active_map.end();) {
        if (is_caller_cancelled(it->second)) {
            auto rs = it->second;
            ctx.sched.cancel(rs->request_id);
            it = ctx.active_map.erase(it);
            finalize_request(ctx, rs, false, nullptr);
            {
                std::lock_guard<std::mutex> lock(mu_);
                active_count_ = ctx.active_map.size() + ctx.pending_deliveries.size();
            }
        } else {
            ++it;
        }
    }
}

bool MuseEngineBackend::can_run_mixed_step(const WorkerContext& ctx,
                                           const std::vector<ScheduledItem>& dec_items,
                                           const std::vector<ScheduledItem>& pf_items) const {
    if (!cfg_.enable_mixed_batch || ctx.has_dflash || pf_items.empty() || dec_items.empty()) {
        return false;
    }
    const bool allow_topk = muse_mixed_topk_enabled();
    auto supports_mixed_emit = [&](const RequestState& rs) noexcept -> bool {
        if (rs.penalties_active) {
            return false;
        }
        if (rs.use_greedy) {
            return true;
        }
        return allow_topk && rs.base_sampling.top_k <= kMuseDecodeTopK;
    };
    for (const auto& item : dec_items) {
        const auto& rs = ctx.active_map.at(item.request_id);
        if (!rs->pending_tok.has_value() || !supports_mixed_emit(*rs)) {
            return false;
        }
    }
    for (const auto& item : pf_items) {
        const auto& rs = ctx.active_map.at(item.request_id);
        if (item.num_tokens > muse_safe_swa_prefill_chunk(item.start_pos) ||
            (item.is_last_prefill_chunk && rs->req.max_tokens > 0 &&
             !supports_mixed_emit(*rs))) {
            return false;
        }
    }
    return true;
}

void MuseEngineBackend::run_mixed_step(WorkerContext& ctx,
                                       const std::vector<ScheduledItem>& dec_items,
                                       const std::vector<ScheduledItem>& pf_items) {
    const cudaStream_t stream = ctx.stream;
    const size_t B_d = dec_items.size();
    const size_t B_p = pf_items.size();
    const size_t B = B_d + B_p;
    size_t max_pages_used = 1u;
    int32_t decode_max_kv_len = 1;
    int32_t prefill_max_kv_len = 1;

    std::vector<std::shared_ptr<RequestState>> dec_states;
    dec_states.reserve(B_d);
    for (const auto& item : dec_items) {
        const auto& rs = ctx.active_map.at(item.request_id);
        std::string wp_err;
        auto wp = pool_->prepare_write(rs->sid, rs->next_decode_pos + 1u, &wp_err);
        if (!wp.has_value()) {
            throw std::runtime_error("MuseEngineBackend mixed decode prepare_write failed: " +
                                     wp_err);
        }
        execute_write_plan_pages(*wp, stream);
        rs->pages = wp->target_pages;
        max_pages_used = std::max<size_t>(max_pages_used, rs->pages.size());
        decode_max_kv_len = std::max<int32_t>(
            decode_max_kv_len, static_cast<int32_t>(rs->next_decode_pos + 1u));
        dec_states.push_back(rs);
    }

    std::vector<std::shared_ptr<RequestState>> pf_states;
    pf_states.reserve(B_p);
    size_t pf_total_tokens = 0;
    size_t max_prefill_q_len = 0;
    for (const auto& item : pf_items) {
        const auto& rs = ctx.active_map.at(item.request_id);
        const size_t end_pos = item.start_pos + item.num_tokens;
        std::string wp_err;
        auto wp = pool_->prepare_write(rs->sid, end_pos, &wp_err);
        if (!wp.has_value()) {
            throw std::runtime_error("MuseEngineBackend mixed prefill prepare_write failed: " +
                                     wp_err);
        }
        execute_write_plan_pages(*wp, stream);
        rs->pages = wp->target_pages;
        max_pages_used = std::max<size_t>(max_pages_used, rs->pages.size());
        prefill_max_kv_len =
            std::max<int32_t>(prefill_max_kv_len, static_cast<int32_t>(end_pos));
        pf_states.push_back(rs);
        pf_total_tokens += item.num_tokens;
        max_prefill_q_len = std::max(max_prefill_q_len, item.num_tokens);
    }

    const size_t total_tokens = B_d + pf_total_tokens;
    std::vector<int32_t> emit_to_dec;
    std::vector<int32_t> emit_to_pf;
    emit_to_dec.reserve(B);
    emit_to_pf.reserve(B);
    bool need_topk = false;

    auto align16 = [](size_t n) noexcept -> size_t { return (n + 15u) & ~size_t{15u}; };
    const size_t off_tokens = 0u;
    const size_t off_pos = off_tokens + align16(total_tokens);
    const size_t off_seq = off_pos + align16(total_tokens);
    const size_t off_swa = off_seq + align16(total_tokens);
    const size_t off_cu = off_swa + align16(B);
    const size_t off_pf_cu = off_cu + align16(B + 1u);
    const size_t off_lens = off_pf_cu + align16(B_p + 1u);
    const size_t off_emit = off_lens + align16(B);
    const size_t off_bt = off_emit + align16(B);
    const size_t slab_words = off_bt + B * max_pages_used;
    const bool use_coalesced_h2d =
        (slab_words <= host_buf_.token_ids.size() && slab_words <= step_buf_.token_ids.size());

    int32_t* h_tokens =
        use_coalesced_h2d ? (host_buf_.token_ids.get() + off_tokens) : host_buf_.token_ids.get();
    int32_t* h_pos =
        use_coalesced_h2d ? (host_buf_.token_ids.get() + off_pos) : host_buf_.positions.get();
    int32_t* h_seq =
        use_coalesced_h2d ? (host_buf_.token_ids.get() + off_seq) : host_buf_.seq_ids.get();
    int32_t* h_swa =
        use_coalesced_h2d ? (host_buf_.token_ids.get() + off_swa) : host_buf_.swa_slot_ids.get();
    int32_t* h_cu =
        use_coalesced_h2d ? (host_buf_.token_ids.get() + off_cu) : host_buf_.cu_seqlens_q.get();
    int32_t* h_pf_cu = use_coalesced_h2d
                           ? (host_buf_.token_ids.get() + off_pf_cu)
                           : host_buf_.prefill_cu_seqlens_q.get();
    int32_t* h_lens =
        use_coalesced_h2d ? (host_buf_.token_ids.get() + off_lens) : host_buf_.seq_lens.get();
    int32_t* h_emit = use_coalesced_h2d
                          ? (host_buf_.token_ids.get() + off_emit)
                          : host_buf_.emit_token_indices.get();
    int32_t* h_bt =
        use_coalesced_h2d ? (host_buf_.token_ids.get() + off_bt) : host_buf_.block_table.get();

    h_cu[0] = 0;
    for (size_t d = 0; d < B_d; ++d) {
        const auto& rs = dec_states[d];
        h_tokens[d] = *rs->pending_tok;
        h_pos[d] = static_cast<int32_t>(rs->next_decode_pos);
        h_seq[d] = static_cast<int32_t>(d);
        h_swa[d] = rs->swa_slot;
        h_lens[d] = static_cast<int32_t>(rs->next_decode_pos + 1u);
        h_cu[d + 1u] = static_cast<int32_t>(d + 1u);
        int32_t* bt_row = h_bt + d * max_pages_used;
        const size_t copy_p = std::min(rs->pages.size(), max_pages_used);
        if (copy_p > 0) std::copy_n(rs->pages.data(), copy_p, bt_row);
        for (size_t p = copy_p; p < max_pages_used; ++p) bt_row[p] = pad_page_id_;
        h_emit[emit_to_dec.size()] = static_cast<int32_t>(d);
        emit_to_dec.push_back(static_cast<int32_t>(d));
        emit_to_pf.push_back(-1);
        if (!rs->use_greedy) {
            need_topk = true;
        }
    }

    h_pf_cu[0] = 0;
    size_t tok_off = B_d;
    size_t pf_tok_off = 0;
    for (size_t p = 0; p < B_p; ++p) {
        const auto& item = pf_items[p];
        const auto& rs = pf_states[p];
        const size_t s_idx = B_d + p;
        for (size_t j = 0; j < item.num_tokens; ++j) {
            const size_t pos = item.start_pos + j;
            h_tokens[tok_off + j] = rs->req.prompt_ids[pos];
            h_pos[tok_off + j] = static_cast<int32_t>(pos);
            h_seq[tok_off + j] = static_cast<int32_t>(s_idx);
        }
        h_swa[s_idx] = rs->swa_slot;
        h_lens[s_idx] = static_cast<int32_t>(item.start_pos + item.num_tokens);
        int32_t* bt_row = h_bt + s_idx * max_pages_used;
        const size_t copy_p = std::min(rs->pages.size(), max_pages_used);
        if (copy_p > 0) std::copy_n(rs->pages.data(), copy_p, bt_row);
        for (size_t k = copy_p; k < max_pages_used; ++k) bt_row[k] = pad_page_id_;
        tok_off += item.num_tokens;
        pf_tok_off += item.num_tokens;
        h_cu[s_idx + 1u] = static_cast<int32_t>(tok_off);
        h_pf_cu[p + 1u] = static_cast<int32_t>(pf_tok_off);
        if (item.is_last_prefill_chunk && rs->req.max_tokens > 0) {
            h_emit[emit_to_dec.size()] = static_cast<int32_t>(tok_off - 1u);
            emit_to_dec.push_back(-1);
            emit_to_pf.push_back(static_cast<int32_t>(p));
            if (!rs->use_greedy) {
                need_topk = true;
            }
        }
    }

    const size_t num_emit = emit_to_dec.size();
    MuseForwardInputs in{};
    if (use_coalesced_h2d) {
        int32_t* d_slab = step_buf_.token_ids.get();
        Q4_CHECK(cudaMemcpyAsync(d_slab, host_buf_.token_ids.get(),
                                 slab_words * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        in.token_ids = d_slab + off_tokens;
        in.positions = d_slab + off_pos;
        in.seq_ids = d_slab + off_seq;
        in.swa_slot_ids = d_slab + off_swa;
        in.cu_seqlens_q = d_slab + off_cu;
        in.prefill_cu_seqlens_q = d_slab + off_pf_cu;
        in.seq_lens = d_slab + off_lens;
        in.emit_token_indices = d_slab + off_emit;
        in.block_table = d_slab + off_bt;
    } else {
        Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(), host_buf_.token_ids.get(),
                                 total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                 total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                 total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.swa_slot_ids.get(), host_buf_.swa_slot_ids.get(),
                                 B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(), host_buf_.cu_seqlens_q.get(),
                                 (B + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.prefill_cu_seqlens_q.get(),
                                 host_buf_.prefill_cu_seqlens_q.get(),
                                 (B_p + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                 B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                                 B * max_pages_used * sizeof(int32_t), cudaMemcpyHostToDevice,
                                 stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.emit_token_indices.get(),
                                 host_buf_.emit_token_indices.get(),
                                 num_emit * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        in.token_ids = step_buf_.token_ids.get();
        in.positions = step_buf_.positions.get();
        in.seq_ids = step_buf_.seq_ids.get();
        in.swa_slot_ids = step_buf_.swa_slot_ids.get();
        in.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
        in.prefill_cu_seqlens_q = step_buf_.prefill_cu_seqlens_q.get();
        in.seq_lens = step_buf_.seq_lens.get();
        in.emit_token_indices = step_buf_.emit_token_indices.get();
        in.block_table = step_buf_.block_table.get();
    }

    in.num_seqs = static_cast<int>(B);
    in.total_tokens = static_cast<int>(total_tokens);
    in.max_pages = static_cast<int>(max_pages_used);
    in.max_kv_len = decode_max_kv_len;
    in.num_emit_seqs = static_cast<int>(num_emit);
    in.num_decode_seqs = static_cast<int>(B_d);
    in.num_prefill_seqs = static_cast<int>(B_p);
    in.max_prefill_q_len = static_cast<int>(max_prefill_q_len);

    struct MixedPrefillKvHintGuard {
        explicit MixedPrefillKvHintGuard(int32_t pf_max_kv) noexcept {
            detail::set_muse_mixed_prefill_max_kv_len_hint(pf_max_kv);
        }
        ~MixedPrefillKvHintGuard() noexcept {
            detail::set_muse_mixed_prefill_max_kv_len_hint(0);
        }
    } pf_kv_hint_guard(prefill_max_kv_len);

    if (need_topk) {
        engine_->forward_mixed_topk(in, step_buf_.out_topk_vals.get(),
                                    step_buf_.out_topk_ids.get(), kMuseDecodeTopK, stream);
        Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_vals.get(), step_buf_.out_topk_vals.get(),
                                 num_emit * kMuseDecodeTopK * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_ids.get(), step_buf_.out_topk_ids.get(),
                                 num_emit * kMuseDecodeTopK * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
    } else {
        engine_->forward_mixed(in, nullptr, step_buf_.out_token_ids.get(), stream);
        Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), step_buf_.out_token_ids.get(),
                                 num_emit * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    Q4_CHECK(cudaStreamSynchronize(stream));

    {
        std::lock_guard<std::mutex> lock(mu_);
        ++metrics_.mixed_batch_steps_total;
        metrics_.mixed_batch_decode_tokens_total += B_d;
        metrics_.mixed_batch_prefill_tokens_total += pf_total_tokens;
        metrics_.prefill_tokens_total += pf_total_tokens;
        record_graph_bucket_locked(0u);
    }

    auto resolve_emitted_token = [&](size_t emit_idx, RequestState& rs) -> int32_t {
        if (!need_topk) {
            return host_buf_.out_token_ids.get()[emit_idx];
        }
        const float* v_row = host_buf_.out_topk_vals.get() + emit_idx * kMuseDecodeTopK;
        const int32_t* id_row = host_buf_.out_topk_ids.get() + emit_idx * kMuseDecodeTopK;
        if (rs.use_greedy) {
            return argmax_from_topk_row(v_row, id_row, kMuseDecodeTopK);
        }
        return muse_sample_from_topk_cpu(
            std::span<const float>(v_row, kMuseDecodeTopK),
            std::span<const int32_t>(id_row, kMuseDecodeTopK),
            rs.base_sampling.temperature,
            rs.base_sampling.top_k,
            rs.base_sampling.top_p,
            rs.rng.next_uniform());
    };

    // Process decode lanes.
    for (size_t d = 0; d < B_d; ++d) {
        const auto& rs = dec_states[d];
        const int32_t forwarded_tok = *rs->pending_tok;
        std::string c_err;
        if (!pool_->commit_tokens(rs->sid, std::span<const int32_t>(&forwarded_tok, 1u),
                                  std::nullopt, &c_err)) {
            throw std::runtime_error("MuseEngineBackend mixed decode commit_tokens failed: " +
                                     c_err);
        }
        rs->next_decode_pos += 1u;
        if (ctx.has_dflash) {
            df_valid_start_[static_cast<size_t>(rs->swa_slot)] =
                static_cast<int32_t>(rs->next_decode_pos);
        }
        swa_mgr_.update_committed_pos(rs->swa_slot, rs->next_decode_pos);

        const int32_t next_tok = resolve_emitted_token(d, *rs);
        bool hit_eos = false;
        push_emitted_token(rs, next_tok, /*from_draft=*/false, hit_eos);
        rs->pending_tok = next_tok;
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.decode_tokens_total;
        }
        const bool done = hit_eos || rs->emitted >= rs->req.max_tokens || is_caller_cancelled(rs);
        ctx.sched.on_step_complete(rs->request_id, 1u, 1u, done);
        if (done) {
            retire_active_request(ctx, rs, !is_caller_cancelled(rs), nullptr);
        }
    }

    // Process prefill lanes.
    std::vector<int32_t> pf_emitted_tok(B_p, -1);
    std::vector<uint8_t> pf_has_emitted(B_p, 0u);
    for (size_t e = B_d; e < num_emit; ++e) {
        const int32_t p_idx = emit_to_pf[e];
        if (p_idx >= 0) {
            pf_emitted_tok[static_cast<size_t>(p_idx)] =
                resolve_emitted_token(e, *pf_states[static_cast<size_t>(p_idx)]);
            pf_has_emitted[static_cast<size_t>(p_idx)] = 1u;
        }
    }
    for (size_t p = 0; p < B_p; ++p) {
        const auto& item = pf_items[p];
        const auto& rs = pf_states[p];
        const auto chunk_span =
            std::span<const int32_t>(rs->req.prompt_ids).subspan(item.start_pos, item.num_tokens);
        std::string c_err;
        if (!pool_->commit_tokens(rs->sid, chunk_span, std::nullopt, &c_err)) {
            throw std::runtime_error("MuseEngineBackend mixed prefill commit_tokens failed: " +
                                     c_err);
        }
        swa_mgr_.update_committed_pos(rs->swa_slot, item.start_pos + item.num_tokens);
        bool done = false;
        bool hit_eos = false;
        if (item.is_last_prefill_chunk) {
            rs->next_decode_pos = rs->req.prompt_ids.size();
            if (rs->req.max_tokens == 0) {
                done = true;
            } else if (pf_has_emitted[p]) {
                const int32_t tok = pf_emitted_tok[p];
                push_emitted_token(rs, tok, /*from_draft=*/false, hit_eos);
                rs->pending_tok = tok;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    ++metrics_.decode_tokens_total;
                }
                if (hit_eos || rs->emitted >= rs->req.max_tokens || is_caller_cancelled(rs)) {
                    done = true;
                }
            }
        }
        ctx.sched.on_step_complete(rs->request_id, item.num_tokens, 0u, done);
        if (done) {
            retire_active_request(ctx, rs, !is_caller_cancelled(rs), nullptr);
        } else if (item.is_last_prefill_chunk) {
            write_through_request(rs, /*include_tail_state=*/true);
        }
    }
}

void MuseEngineBackend::run_prefill_group(WorkerContext& ctx,
                                          const std::vector<ScheduledItem>& orig_items,
                                          bool eager_single) {
    if (orig_items.empty()) return;
    const cudaStream_t stream = ctx.stream;

    // Build SWA-safe sub-waves (1 single wave when all items fit muse_safe_swa_prefill_chunk,
    // e.g. full M=4096 cold prefill at start_pos==0!).
    std::vector<size_t> item_pos(orig_items.size());
    std::vector<size_t> item_rem(orig_items.size());
    std::vector<bool> item_done(orig_items.size(), false);
    for (size_t i = 0; i < orig_items.size(); ++i) {
        item_pos[i] = orig_items[i].start_pos;
        item_rem[i] = orig_items[i].num_tokens;
    }

    size_t sub_waves = 0;
    std::vector<std::shared_ptr<RequestState>> last_seq_states;
    size_t last_num_emit = 0;
    bool last_used_topk = false;

    while (true) {
        std::vector<ScheduledItem> items;
        std::vector<size_t> orig_indices;
        items.reserve(orig_items.size());
        orig_indices.reserve(orig_items.size());
        for (size_t i = 0; i < orig_items.size(); ++i) {
            if (item_rem[i] == 0) continue;
            const size_t safe_cap = muse_safe_swa_prefill_chunk(item_pos[i]);
            const size_t take = std::min(item_rem[i], safe_cap);
            ScheduledItem sub = orig_items[i];
            sub.start_pos = item_pos[i];
            sub.num_tokens = take;
            sub.is_last_prefill_chunk =
                orig_items[i].is_last_prefill_chunk && (take == item_rem[i]);
            items.push_back(sub);
            orig_indices.push_back(i);
            item_pos[i] += take;
            item_rem[i] -= take;
        }
        if (items.empty()) break;
        ++sub_waves;

        const size_t num_seqs = items.size();
        size_t total_tokens = 0;
        size_t max_prefill_q_len = 0;
        size_t max_pages_used = 1u;
        int32_t max_kv_len = 1;

        std::vector<std::shared_ptr<RequestState>> seq_states;
        seq_states.reserve(num_seqs);
        std::vector<size_t> active_sub_idx;
        active_sub_idx.reserve(num_seqs);
        std::vector<size_t> emit_to_item;
        emit_to_item.reserve(num_seqs);

        host_buf_.cu_seqlens_q.get()[0] = 0;
        for (size_t i = 0; i < num_seqs; ++i) {
            const auto& item = items[i];
            auto it = ctx.active_map.find(item.request_id);
            if (it == ctx.active_map.end()) continue;
            const auto& rs = it->second;
            const size_t end_pos = item.start_pos + item.num_tokens;
            std::string wp_err;
            auto wp = pool_->prepare_write(rs->sid, end_pos, &wp_err);
            if (!wp.has_value()) {
                throw std::runtime_error("MuseEngineBackend prefill prepare_write failed: " +
                                         wp_err);
            }
            execute_write_plan_pages(*wp, stream);
            rs->pages = wp->target_pages;
            max_pages_used = std::max<size_t>(max_pages_used, rs->pages.size());
            max_kv_len = std::max<int32_t>(max_kv_len, static_cast<int32_t>(end_pos));
            seq_states.push_back(rs);
            active_sub_idx.push_back(i);
            total_tokens += item.num_tokens;
            max_prefill_q_len = std::max(max_prefill_q_len, item.num_tokens);
        }
        if (seq_states.empty()) continue;

        const size_t actual_seqs = seq_states.size();
        size_t tok_off = 0;
        bool need_topk = false;
        for (size_t i = 0; i < actual_seqs; ++i) {
            const auto& item = items[active_sub_idx[i]];
            const auto& rs = seq_states[i];
            for (size_t j = 0; j < item.num_tokens; ++j) {
                const size_t pos = item.start_pos + j;
                host_buf_.token_ids.get()[tok_off + j] = rs->req.prompt_ids[pos];
                host_buf_.positions.get()[tok_off + j] = static_cast<int32_t>(pos);
                host_buf_.seq_ids.get()[tok_off + j] = static_cast<int32_t>(i);
            }
            host_buf_.swa_slot_ids.get()[i] = rs->swa_slot;
            host_buf_.seq_lens.get()[i] = static_cast<int32_t>(item.start_pos + item.num_tokens);
            int32_t* bt_row = host_buf_.block_table.get() + i * max_pages_used;
            const size_t copy_p = std::min(rs->pages.size(), max_pages_used);
            if (copy_p > 0) {
                std::copy_n(rs->pages.data(), copy_p, bt_row);
            }
            for (size_t p = copy_p; p < max_pages_used; ++p) {
                bt_row[p] = pad_page_id_;
            }
            tok_off += item.num_tokens;
            host_buf_.cu_seqlens_q.get()[i + 1u] = static_cast<int32_t>(tok_off);
            if (item.is_last_prefill_chunk && rs->req.max_tokens > 0) {
                host_buf_.emit_token_indices.get()[emit_to_item.size()] =
                    static_cast<int32_t>(tok_off - 1u);
                emit_to_item.push_back(i);
                if (!eager_single && !rs->use_greedy) {
                    need_topk = true;
                }
            }
        }

        const size_t num_emit = emit_to_item.size();
        Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(), host_buf_.token_ids.get(),
                                 total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                 total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                 total_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.swa_slot_ids.get(), host_buf_.swa_slot_ids.get(),
                                 actual_seqs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(), host_buf_.cu_seqlens_q.get(),
                                 (actual_seqs + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                 stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                 actual_seqs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                                 actual_seqs * max_pages_used * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
        if (num_emit > 0) {
            Q4_CHECK(cudaMemcpyAsync(step_buf_.emit_token_indices.get(),
                                     host_buf_.emit_token_indices.get(),
                                     num_emit * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }

        MuseForwardInputs in{};
        in.token_ids = step_buf_.token_ids.get();
        in.positions = step_buf_.positions.get();
        in.seq_ids = step_buf_.seq_ids.get();
        in.swa_slot_ids = step_buf_.swa_slot_ids.get();
        in.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
        in.seq_lens = step_buf_.seq_lens.get();
        in.block_table = step_buf_.block_table.get();
        in.emit_token_indices = num_emit > 0 ? step_buf_.emit_token_indices.get() : nullptr;
        in.num_seqs = static_cast<int>(actual_seqs);
        in.total_tokens = static_cast<int>(total_tokens);
        in.max_prefill_q_len = static_cast<int>(max_prefill_q_len);
        in.max_pages = static_cast<int>(max_pages_used);
        in.max_kv_len = max_kv_len;
        in.num_emit_seqs = static_cast<int>(num_emit);
        if (ctx.has_dflash && step_buf_.df_prefill_hidden) {
            in.dflash_target_hidden_out = step_buf_.df_prefill_hidden.get();
        }

        if (need_topk && num_emit > 0) {
            engine_->forward_prefill_topk(in, step_buf_.out_topk_vals.get(),
                                          step_buf_.out_topk_ids.get(), kMuseDecodeTopK, stream);
        } else {
            nv_bfloat16* logits_out = nullptr;
            int32_t* tok_out = num_emit > 0 ? step_buf_.out_token_ids.get() : nullptr;
            if (eager_single && actual_seqs == 1u && num_emit == 1u) {
                const auto& rs = seq_states[0];
                ensure_eager_logits_buffer();
                logits_out = step_buf_.eager_logits.get();
                in.sampling = rs->base_sampling;
                in.sampling.uniform_u = rs->rng.next_uniform();
                if (rs->penalties_active && !rs->req.prompt_ids.empty()) {
                    ensure_penalty_buffers(rs->req.prompt_ids.size(), 0u);
                    Q4_CHECK(cudaMemcpyAsync(step_buf_.prompt_ids_i32.get(),
                                             rs->req.prompt_ids.data(),
                                             rs->req.prompt_ids.size() * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, stream));
                    in.prompt_ids_i32 = step_buf_.prompt_ids_i32.get();
                    in.prompt_len = static_cast<int>(rs->req.prompt_ids.size());
                }
            }
            engine_->forward_prefill(in, logits_out, tok_out, stream);
        }

        if (ctx.has_dflash && step_buf_.df_prefill_hidden) {
            for (size_t i = 0; i < actual_seqs; ++i) {
                const auto& item = items[active_sub_idx[i]];
                const auto& rs = seq_states[i];
                const size_t start_row = static_cast<size_t>(host_buf_.cu_seqlens_q.get()[i]);
                engine_->dflash_commit_context(
                    rs->swa_slot,
                    step_buf_.df_prefill_hidden.get() + start_row * kMuseDFlashTargetAuxDim,
                    static_cast<int32_t>(item.num_tokens),
                    static_cast<int32_t>(item.start_pos),
                    stream);
            }
        }

        if (num_emit > 0) {
            if (need_topk) {
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_vals.get(),
                                         step_buf_.out_topk_vals.get(),
                                         num_emit * kMuseDecodeTopK * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_ids.get(),
                                         step_buf_.out_topk_ids.get(),
                                         num_emit * kMuseDecodeTopK * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
            } else {
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(),
                                         step_buf_.out_token_ids.get(),
                                         num_emit * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
            }
        }
        Q4_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> emitted_tok_for_seq(actual_seqs, -1);
        std::vector<uint8_t> has_emitted_tok(actual_seqs, 0u);
        for (size_t e = 0; e < num_emit; ++e) {
            const size_t seq_i = emit_to_item[e];
            if (need_topk) {
                const auto& rs = seq_states[seq_i];
                const float* v_row = host_buf_.out_topk_vals.get() + e * kMuseDecodeTopK;
                const int32_t* id_row = host_buf_.out_topk_ids.get() + e * kMuseDecodeTopK;
                emitted_tok_for_seq[seq_i] =
                    rs->use_greedy
                        ? argmax_from_topk_row(v_row, id_row, kMuseDecodeTopK)
                        : muse_sample_from_topk_cpu(
                              std::span<const float>(v_row, kMuseDecodeTopK),
                              std::span<const int32_t>(id_row, kMuseDecodeTopK),
                              rs->base_sampling.temperature,
                              rs->base_sampling.top_k,
                              rs->base_sampling.top_p,
                              rs->rng.next_uniform());
            } else {
                emitted_tok_for_seq[seq_i] = host_buf_.out_token_ids.get()[e];
            }
            has_emitted_tok[seq_i] = 1u;
        }

        for (size_t i = 0; i < actual_seqs; ++i) {
            const size_t sub_i = active_sub_idx[i];
            const auto& item = items[sub_i];
            const auto& rs = seq_states[i];
            const auto chunk_span =
                std::span<const int32_t>(rs->req.prompt_ids).subspan(item.start_pos, item.num_tokens);
            std::string c_err;
            if (!pool_->commit_tokens(rs->sid, chunk_span, std::nullopt, &c_err)) {
                throw std::runtime_error("MuseEngineBackend prefill commit_tokens failed: " +
                                         c_err);
            }
            swa_mgr_.update_committed_pos(rs->swa_slot, item.start_pos + item.num_tokens);
            {
                std::lock_guard<std::mutex> lock(mu_);
                metrics_.prefill_tokens_total += item.num_tokens;
            }

            bool done = false;
            bool hit_eos = false;
            if (item.is_last_prefill_chunk) {
                rs->next_decode_pos = rs->req.prompt_ids.size();
                if (rs->req.max_tokens == 0) {
                    done = true;
                } else if (has_emitted_tok[i]) {
                    const int32_t tok = emitted_tok_for_seq[i];
                    push_emitted_token(rs, tok, /*from_draft=*/false, hit_eos);
                    rs->pending_tok = tok;
                    {
                        std::lock_guard<std::mutex> lock(mu_);
                        ++metrics_.decode_tokens_total;
                    }
                    if (hit_eos || rs->emitted >= rs->req.max_tokens || is_caller_cancelled(rs)) {
                        done = true;
                    }
                }
            }
            if (done) {
                item_done[orig_indices[sub_i]] = true;
            }
        }

        last_seq_states = std::move(seq_states);
        last_num_emit = num_emit;
        last_used_topk = need_topk;
    }

    // Report completed original scheduler items once after all safe sub-chunks finish.
    for (size_t i = 0; i < orig_items.size(); ++i) {
        const auto& orig = orig_items[i];
        auto it = ctx.active_map.find(orig.request_id);
        if (it == ctx.active_map.end()) continue;
        const auto rs = it->second;
        const bool done = item_done[i];
        ctx.sched.on_step_complete(rs->request_id, orig.num_tokens, 0u, done);
        if (done) {
            retire_active_request(ctx, rs, !is_caller_cancelled(rs), nullptr);
        } else if (orig.is_last_prefill_chunk) {
            write_through_request(rs, /*include_tail_state=*/true);
        }
    }

    // Opportunistic post-prefill seed for clean DFlash2 groups (greedy OR stochastic!):
    // eliminates the extra bootstrap seed=true draft_block on the first step!
    const size_t actual_seqs = last_seq_states.size();
    if (ctx.has_dflash && sub_waves == 1u && !eager_single &&
        actual_seqs > 0 && actual_seqs <= kMuseDFlashMaxVerifyBatch &&
        last_num_emit == actual_seqs && ctx.active_map.size() == actual_seqs &&
        std::all_of(last_seq_states.begin(), last_seq_states.end(), [&](const auto& r) {
            return r->sid != kInvalidSession && r->pending_tok.has_value() &&
                   !r->penalties_active &&
                   (r->use_greedy || r->base_sampling.top_k <= kMuseDecodeTopK) &&
                   df_valid_start_[static_cast<size_t>(r->swa_slot)] == 0 &&
                   muse_dflash_can_use_spec_decode(
                       true, ctx.dflash_block_size, false,
                       r->req.max_tokens > r->emitted ? (r->req.max_tokens - r->emitted) : 0u,
                       r->next_decode_pos, r->verify_limit);
        })) {
        const auto& vio = engine_->dflash_verify_io();
        ++df_epoch_;
        df_lane_owner_.fill(0u);
        if (!last_used_topk) {
            // All-greedy: zero extra H2D — uses already-resident step_buf_.out_token_ids!
            engine_->dflash_draft_step(
                step_buf_.swa_slot_ids.get(),
                step_buf_.out_token_ids.get(),
                step_buf_.seq_lens.get(),
                static_cast<int32_t>(actual_seqs),
                vio.next_draft_tokens_dev,
                nullptr, nullptr, stream);
            for (size_t b = 0; b < actual_seqs; ++b) {
                mark_dflash_draft(*last_seq_states[b], b, /*stoch=*/false);
                df_lane_owner_[b] = last_seq_states[b]->request_id;
            }
        } else {
            // Penalty-free stochastic: stage sampled anchors + contiguous stochastic buffer!
            for (size_t b = 0; b < actual_seqs; ++b) {
                const auto& rs = last_seq_states[b];
                host_buf_.out_token_ids.get()[b] = *rs->pending_tok;
                host_buf_.df_temperatures[b] =
                    rs->use_greedy ? 0.0f : rs->base_sampling.temperature;
                host_buf_.df_top_ps[b] = 1.0f;
                for (size_t e = 0; e < ctx.dflash_k; ++e) {
                    host_buf_.df_seed_selector_uniforms[b * ctx.dflash_k + e] =
                        rs->rng.next_uniform();
                }
            }
            Q4_CHECK(cudaMemcpyAsync(vio.anchor_dev, host_buf_.out_token_ids.get(),
                                     actual_seqs * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(vio.stoch_slab, host_buf_.df_stoch_slab.get(),
                                     vio.stoch_slab_bytes,
                                     cudaMemcpyHostToDevice, stream));
            engine_->dflash_draft_step(
                step_buf_.swa_slot_ids.get(),
                vio.anchor_dev,
                step_buf_.seq_lens.get(),
                static_cast<int32_t>(actual_seqs),
                vio.next_draft_tokens_dev,
                vio.next_cand_ids_dev,
                vio.next_draft_probs_dev,
                stream,
                nullptr,
                vio.temperatures_dev,
                vio.top_ps_dev,
                vio.seed_selector_uniforms_dev);
            for (size_t b = 0; b < actual_seqs; ++b) {
                mark_dflash_draft(*last_seq_states[b], b, /*stoch=*/true);
                df_lane_owner_[b] = last_seq_states[b]->request_id;
            }
        }
    }
}

void MuseEngineBackend::run_prefill_step(WorkerContext& ctx,
                                         const std::vector<ScheduledItem>& pf_items) {
    std::vector<ScheduledItem> batched_pf;
    std::vector<ScheduledItem> eager_pf;
    batched_pf.reserve(pf_items.size());
    for (const auto& item : pf_items) {
        const auto& rs = ctx.active_map.at(item.request_id);
        const bool needs_eager =
            item.is_last_prefill_chunk && rs->req.max_tokens > 0 &&
            (rs->penalties_active ||
             (!rs->use_greedy && rs->base_sampling.top_k > kMuseDecodeTopK));
        if (needs_eager) {
            eager_pf.push_back(item);
        } else {
            batched_pf.push_back(item);
        }
    }
    if (!batched_pf.empty()) {
        run_prefill_group(ctx, batched_pf, /*eager_single=*/false);
    }
    for (const auto& item : eager_pf) {
        run_prefill_group(ctx, std::vector<ScheduledItem>{item}, /*eager_single=*/true);
    }
}

void MuseEngineBackend::run_ar_decode_step(WorkerContext& ctx,
                                           const std::vector<ScheduledItem>& dec_items) {
    if (dec_items.empty()) return;
    const cudaStream_t stream = ctx.stream;
    std::vector<std::shared_ptr<RequestState>> fast_states;
    std::vector<std::shared_ptr<RequestState>> penalty_states;
    fast_states.reserve(dec_items.size());
    for (const auto& item : dec_items) {
        auto it = ctx.active_map.find(item.request_id);
        if (it == ctx.active_map.end()) continue;
        const auto& rs = it->second;
        rs->draft_epoch = 0;
        if (rs->penalties_active ||
            (!rs->use_greedy && rs->base_sampling.top_k > kMuseDecodeTopK)) {
            penalty_states.push_back(rs);
        } else {
            fast_states.push_back(rs);
        }
    }

    // 1. Penalty-free batch: CUDA Graph (greedy topk_mode=false OR stochastic topk_mode=true).
    if (!fast_states.empty()) {
        const size_t B = fast_states.size();
        bool need_topk = false;
        size_t max_pages_used = 1u;
        int32_t max_kv_len = 1;
        for (const auto& rs : fast_states) {
            if (!rs->use_greedy) need_topk = true;
            std::string wp_err;
            auto wp = pool_->prepare_write(rs->sid, rs->next_decode_pos + 1u, &wp_err);
            if (!wp.has_value()) {
                throw std::runtime_error("MuseEngineBackend decode prepare_write failed: " +
                                         wp_err);
            }
            execute_write_plan_pages(*wp, stream);
            rs->pages = wp->target_pages;
            max_pages_used = std::max<size_t>(max_pages_used, rs->pages.size());
            max_kv_len =
                std::max<int32_t>(max_kv_len, static_cast<int32_t>(rs->next_decode_pos + 1u));
        }

        const MuseDecodeGraphIO& gio = engine_->decode_graph_io();
        const size_t bucket =
            cfg_.enable_cuda_graphs
                ? select_muse_decode_graph_bucket(B, effective_graph_buckets_)
                : 0u;
        const bool use_graph =
            (bucket > 0 && bucket <= gio.max_batch && max_pages_used <= gio.max_pages &&
             ensure_decode_graph_bucket(bucket, need_topk, stream));

        if (use_graph) {
            const size_t N = gio.max_batch;
            const size_t P = gio.max_pages;
            int32_t* h = host_buf_.ar_input.get();
            size_t words = 4u * N + bucket;
            const size_t valid = bucket_staged_lanes_;
            bucket_staged_lanes_ = 0;
            for (size_t b = 0; b < bucket; ++b) {
                const RequestState* r = (b < B) ? fast_states[b].get() : nullptr;
                h[b] = r ? *r->pending_tok : 0;
                h[N + b] = r ? static_cast<int32_t>(r->next_decode_pos) : 0;
                h[2u * N + b] = static_cast<int32_t>(b);
                h[3u * N + b] = r ? r->swa_slot : pad_swa_slot_;
                h[4u * N + b] = h[N + b] + 1;
                if (b >= valid) ar_width_[b] = 0u;
                stage_page_table_row(h, 5u * N + b * P, P,
                                     r ? r->pages.data() : &pad_page_id_,
                                     r ? r->pages.size() : 1u,
                                     ar_width_[b], words);
            }
            Q4_CHECK(cudaMemcpyAsync(gio.input_slab, h, words * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));

            engine_->launch_decode_graph(bucket, need_topk, stream);

            if (!need_topk) {
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), gio.out_token_ids,
                                         B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            } else {
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_vals.get(), gio.out_topk_vals,
                                         B * kMuseDecodeTopK * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_ids.get(), gio.out_topk_ids,
                                         B * kMuseDecodeTopK * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
            }
            Q4_CHECK(cudaStreamSynchronize(stream));
            bucket_staged_lanes_ = bucket;
            {
                std::lock_guard<std::mutex> lock(mu_);
                record_graph_bucket_locked(bucket);
            }
            for (const auto& rs : fast_states) {
                rs->summary.last_cuda_graph_bucket = bucket;
            }
        } else {
            // Eager penalty-free fallback.
            host_buf_.cu_seqlens_q.get()[0] = 0;
            for (size_t b = 0; b < B; ++b) {
                const auto& rs = fast_states[b];
                host_buf_.token_ids.get()[b] = *rs->pending_tok;
                host_buf_.positions.get()[b] = static_cast<int32_t>(rs->next_decode_pos);
                host_buf_.seq_ids.get()[b] = static_cast<int32_t>(b);
                host_buf_.swa_slot_ids.get()[b] = rs->swa_slot;
                host_buf_.seq_lens.get()[b] = static_cast<int32_t>(rs->next_decode_pos + 1u);
                host_buf_.cu_seqlens_q.get()[b + 1u] = static_cast<int32_t>(b + 1u);
                int32_t* bt_row = host_buf_.block_table.get() + b * max_pages_used;
                const size_t copy_p = std::min(rs->pages.size(), max_pages_used);
                if (copy_p > 0) std::copy_n(rs->pages.data(), copy_p, bt_row);
                for (size_t p = copy_p; p < max_pages_used; ++p) bt_row[p] = pad_page_id_;
            }
            Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(), host_buf_.token_ids.get(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.swa_slot_ids.get(), host_buf_.swa_slot_ids.get(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(), host_buf_.cu_seqlens_q.get(),
                                     (B + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                     B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                                     B * max_pages_used * sizeof(int32_t), cudaMemcpyHostToDevice,
                                     stream));

            MuseForwardInputs in{};
            in.token_ids = step_buf_.token_ids.get();
            in.positions = step_buf_.positions.get();
            in.seq_ids = step_buf_.seq_ids.get();
            in.swa_slot_ids = step_buf_.swa_slot_ids.get();
            in.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
            in.seq_lens = step_buf_.seq_lens.get();
            in.block_table = step_buf_.block_table.get();
            in.num_seqs = static_cast<int>(B);
            in.total_tokens = static_cast<int>(B);
            in.max_pages = static_cast<int>(max_pages_used);
            in.max_kv_len = max_kv_len;
            in.num_emit_seqs = static_cast<int>(B);

            if (!need_topk) {
                engine_->forward_decode(in, nullptr, step_buf_.out_token_ids.get(), stream);
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(),
                                         step_buf_.out_token_ids.get(), B * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
            } else {
                engine_->forward_decode_topk(in, step_buf_.out_topk_vals.get(),
                                             step_buf_.out_topk_ids.get(), kMuseDecodeTopK, stream);
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_vals.get(),
                                         step_buf_.out_topk_vals.get(),
                                         B * kMuseDecodeTopK * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
                Q4_CHECK(cudaMemcpyAsync(host_buf_.out_topk_ids.get(),
                                         step_buf_.out_topk_ids.get(),
                                         B * kMuseDecodeTopK * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
            }
            Q4_CHECK(cudaStreamSynchronize(stream));
            {
                std::lock_guard<std::mutex> lock(mu_);
                record_graph_bucket_locked(0u);
            }
            for (const auto& rs : fast_states) {
                rs->summary.last_cuda_graph_bucket = 0u;
            }
        }

        for (size_t b = 0; b < B; ++b) {
            const auto& rs = fast_states[b];
            const int32_t forwarded_tok = *rs->pending_tok;
            std::string c_err;
            if (!pool_->commit_tokens(rs->sid, std::span<const int32_t>(&forwarded_tok, 1u),
                                      std::nullopt, &c_err)) {
                throw std::runtime_error("MuseEngineBackend decode commit_tokens failed: " +
                                         c_err);
            }
            rs->next_decode_pos += 1u;
            if (ctx.has_dflash) {
                df_valid_start_[static_cast<size_t>(rs->swa_slot)] =
                    static_cast<int32_t>(rs->next_decode_pos);
            }
            swa_mgr_.update_committed_pos(rs->swa_slot, rs->next_decode_pos);

            int32_t next_tok = 0;
            if (!need_topk) {
                next_tok = host_buf_.out_token_ids.get()[b];
            } else {
                const float* v_row = host_buf_.out_topk_vals.get() + b * kMuseDecodeTopK;
                const int32_t* id_row = host_buf_.out_topk_ids.get() + b * kMuseDecodeTopK;
                if (rs->use_greedy) {
                    next_tok = argmax_from_topk_row(v_row, id_row, kMuseDecodeTopK);
                } else {
                    next_tok = muse_sample_from_topk_cpu(
                        std::span<const float>(v_row, kMuseDecodeTopK),
                        std::span<const int32_t>(id_row, kMuseDecodeTopK),
                        rs->base_sampling.temperature,
                        rs->base_sampling.top_k,
                        rs->base_sampling.top_p,
                        rs->rng.next_uniform());
                }
            }

            bool hit_eos = false;
            push_emitted_token(rs, next_tok, /*from_draft=*/false, hit_eos);
            rs->pending_tok = next_tok;
            {
                std::lock_guard<std::mutex> lock(mu_);
                ++metrics_.decode_tokens_total;
            }
            const bool done =
                hit_eos || rs->emitted >= rs->req.max_tokens || is_caller_cancelled(rs);
            ctx.sched.on_step_complete(rs->request_id, 1u, 1u, done);
            if (done) {
                retire_active_request(ctx, rs, !is_caller_cancelled(rs), nullptr);
            }
        }
    }

    // 2. Penalty-active requests: eager full-logits forward_decode (exact penalties).
    for (const auto& rs : penalty_states) {
        std::string wp_err;
        auto wp = pool_->prepare_write(rs->sid, rs->next_decode_pos + 1u, &wp_err);
        if (!wp.has_value()) {
            throw std::runtime_error("MuseEngineBackend penalty decode prepare_write failed: " +
                                     wp_err);
        }
        execute_write_plan_pages(*wp, stream);
        rs->pages = wp->target_pages;
        const size_t n_pages = std::max<size_t>(1u, rs->pages.size());

        ensure_eager_logits_buffer();
        ensure_penalty_buffers(rs->req.prompt_ids.size(), rs->summary.output_ids.size());

        host_buf_.token_ids.get()[0] = *rs->pending_tok;
        host_buf_.positions.get()[0] = static_cast<int32_t>(rs->next_decode_pos);
        host_buf_.seq_ids.get()[0] = 0;
        host_buf_.swa_slot_ids.get()[0] = rs->swa_slot;
        host_buf_.cu_seqlens_q.get()[0] = 0;
        host_buf_.cu_seqlens_q.get()[1] = 1;
        host_buf_.seq_lens.get()[0] = static_cast<int32_t>(rs->next_decode_pos + 1u);
        if (!rs->pages.empty()) {
            std::copy_n(rs->pages.data(), rs->pages.size(), host_buf_.block_table.get());
        } else {
            host_buf_.block_table.get()[0] = pad_page_id_;
        }

        Q4_CHECK(cudaMemcpyAsync(step_buf_.token_ids.get(), host_buf_.token_ids.get(),
                                 sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.positions.get(), host_buf_.positions.get(),
                                 sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_ids.get(), host_buf_.seq_ids.get(),
                                 sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.swa_slot_ids.get(), host_buf_.swa_slot_ids.get(),
                                 sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.cu_seqlens_q.get(), host_buf_.cu_seqlens_q.get(),
                                 2u * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.seq_lens.get(), host_buf_.seq_lens.get(),
                                 sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CHECK(cudaMemcpyAsync(step_buf_.block_table.get(), host_buf_.block_table.get(),
                                 n_pages * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!rs->req.prompt_ids.empty()) {
            Q4_CHECK(cudaMemcpyAsync(step_buf_.prompt_ids_i32.get(),
                                     rs->req.prompt_ids.data(),
                                     rs->req.prompt_ids.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
        }
        if (!rs->summary.output_ids.empty()) {
            Q4_CHECK(cudaMemcpyAsync(step_buf_.output_ids_i32.get(),
                                     rs->summary.output_ids.data(),
                                     rs->summary.output_ids.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
        }

        MuseForwardInputs in{};
        in.token_ids = step_buf_.token_ids.get();
        in.positions = step_buf_.positions.get();
        in.seq_ids = step_buf_.seq_ids.get();
        in.swa_slot_ids = step_buf_.swa_slot_ids.get();
        in.cu_seqlens_q = step_buf_.cu_seqlens_q.get();
        in.seq_lens = step_buf_.seq_lens.get();
        in.block_table = step_buf_.block_table.get();
        in.prompt_ids_i32 =
            rs->req.prompt_ids.empty() ? nullptr : step_buf_.prompt_ids_i32.get();
        in.prompt_len = static_cast<int>(rs->req.prompt_ids.size());
        in.output_ids_i32 =
            rs->summary.output_ids.empty() ? nullptr : step_buf_.output_ids_i32.get();
        in.output_len = static_cast<int>(rs->summary.output_ids.size());
        in.num_seqs = 1;
        in.total_tokens = 1;
        in.max_pages = static_cast<int>(n_pages);
        in.max_kv_len = static_cast<int>(rs->next_decode_pos + 1u);
        in.num_emit_seqs = 1;
        in.sampling = rs->base_sampling;
        in.sampling.uniform_u = rs->rng.next_uniform();

        engine_->forward_decode(
            in, step_buf_.eager_logits.get(), step_buf_.out_token_ids.get(), stream);
        Q4_CHECK(cudaMemcpyAsync(host_buf_.out_token_ids.get(), step_buf_.out_token_ids.get(),
                                 sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CHECK(cudaStreamSynchronize(stream));
        {
            std::lock_guard<std::mutex> lock(mu_);
            record_graph_bucket_locked(0u);
        }
        rs->summary.last_cuda_graph_bucket = 0u;

        const int32_t forwarded_tok = *rs->pending_tok;
        std::string c_err;
        if (!pool_->commit_tokens(rs->sid, std::span<const int32_t>(&forwarded_tok, 1u),
                                  std::nullopt, &c_err)) {
            throw std::runtime_error(
                "MuseEngineBackend penalty decode commit_tokens failed: " + c_err);
        }
        rs->next_decode_pos += 1u;
        if (ctx.has_dflash) {
            df_valid_start_[static_cast<size_t>(rs->swa_slot)] =
                static_cast<int32_t>(rs->next_decode_pos);
        }
        swa_mgr_.update_committed_pos(rs->swa_slot, rs->next_decode_pos);

        const int32_t next_tok = host_buf_.out_token_ids.get()[0];
        bool hit_eos = false;
        push_emitted_token(rs, next_tok, /*from_draft=*/false, hit_eos);
        rs->pending_tok = next_tok;
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++metrics_.decode_tokens_total;
        }
        const bool done =
            hit_eos || rs->emitted >= rs->req.max_tokens || is_caller_cancelled(rs);
        ctx.sched.on_step_complete(rs->request_id, 1u, 1u, done);
        if (done) {
            retire_active_request(ctx, rs, !is_caller_cancelled(rs), nullptr);
        }
    }
}

void MuseEngineBackend::run_dflash_verify_step(
    WorkerContext& ctx,
    const std::vector<std::shared_ptr<RequestState>>& df_states) {
    if (df_states.empty()) return;
    const cudaStream_t stream = ctx.stream;
    const size_t live_count = df_states.size();
    const size_t blk = ctx.dflash_block_size;
    const size_t K = ctx.dflash_k;
    const auto& vio = engine_->dflash_verify_io();
    const size_t V = vio.max_batch;
    const size_t P = vio.max_pages;
    if (live_count > V || blk != vio.block_size) {
        throw std::runtime_error("MuseEngineBackend: DFlashVerifyIO slab shape mismatch");
    }

    // 1. Stable-lane slot assignment into fine-grained verify buckets {1, 2, 3, 4, 6, 8}
    //    with ZERO-seed GPU draft-slot compaction on shrink transitions (8->6->4->3->2->1)!
    bool stochastic_mode = false;
    for (const auto& rs : df_states) {
        if (!rs->use_greedy) {
            stochastic_mode = true;
            break;
        }
    }

    std::array<std::shared_ptr<RequestState>, kMuseDFlashMaxVerifyBatch> slot_states{};
    std::vector<std::shared_ptr<RequestState>> unassigned;
    unassigned.reserve(live_count);
    size_t max_occupied_lane = 0u;
    bool any_kept = false;
    for (const auto& rs : df_states) {
        bool placed = false;
        for (size_t b = 0; b < V; ++b) {
            if (df_lane_owner_[b] == rs->request_id && !slot_states[b]) {
                slot_states[b] = rs;
                max_occupied_lane = std::max(max_occupied_lane, b);
                any_kept = true;
                placed = true;
                break;
            }
        }
        if (!placed) unassigned.push_back(rs);
    }

    const size_t min_bucket = select_muse_dflash_verify_bucket(live_count);
    const size_t keep_bucket =
        any_kept ? std::max(min_bucket, select_muse_dflash_verify_bucket(max_occupied_lane + 1u))
                 : min_bucket;

    size_t B = keep_bucket;
    if (keep_bucket > min_bucket) {
        // Compact once when live_count crosses down into a smaller verify bucket
        // (e.g. 8->6->4->3->2->1), preserving ascending old-lane order and copying
        // resident GPU draft slots without reseeding.
        std::array<std::shared_ptr<RequestState>, kMuseDFlashMaxVerifyBatch> compacted{};
        size_t out_idx = 0u;
        for (size_t old_b = 0; old_b < V; ++old_b) {
            if (slot_states[old_b]) {
                compacted[out_idx++] = std::move(slot_states[old_b]);
            }
        }
        for (auto& rs : unassigned) {
            compacted[out_idx++] = std::move(rs);
        }
        slot_states = std::move(compacted);
        B = min_bucket;

        bool can_gpu_compact = true;
        bool any_moved = false;
        uint32_t src_packed = 0xFFFFFFFFu;
        for (size_t b = 0; b < B; ++b) {
            const auto& rs = slot_states[b];
            if (!rs) continue;
            const bool has_valid_draft =
                (rs->draft_epoch == df_epoch_ &&
                 rs->draft_slot == rs->swa_slot &&
                 rs->draft_pos == rs->next_decode_pos &&
                 rs->draft_anchor == *rs->pending_tok &&
                 rs->draft_stochastic == stochastic_mode &&
                 rs->draft_lane < V);
            if (!has_valid_draft) {
                can_gpu_compact = false;
                break;
            }
            if (rs->draft_lane != b) any_moved = true;
            src_packed = (src_packed & ~(0xFu << (b * 4u))) |
                         (static_cast<uint32_t>(rs->draft_lane & 0xFu) << (b * 4u));
        }
        if (can_gpu_compact && any_moved) {
            engine_->compact_dflash_draft_slots(
                src_packed, static_cast<int32_t>(B), stochastic_mode, stream);
            for (size_t b = 0; b < B; ++b) {
                if (slot_states[b]) slot_states[b]->draft_lane = b;
            }
        }
    } else {
        // Place newly admitted requests into the lowest free slots in [0..B-1].
        size_t next_free = 0u;
        for (const auto& rs : unassigned) {
            while (next_free < B && slot_states[next_free] != nullptr) ++next_free;
            if (next_free >= B) {
                throw std::runtime_error("MuseEngineBackend: DFlash lane assignment overflow");
            }
            slot_states[next_free++] = rs;
        }
    }
    df_lane_owner_.fill(0u);
    for (size_t b = 0; b < B; ++b) {
        if (slot_states[b]) df_lane_owner_[b] = slot_states[b]->request_id;
    }

    // 2. Stage verify + draft inputs and launch combined verify+draft pipeline.
    bool seed = false;
    bool long_stops = false;
    int32_t* h = host_buf_.df_input.get();
    size_t words = static_cast<size_t>(kMuseW2Columns) * V;
    const int32_t defaults[] = {kEndOfTextTokenId, kImEndTokenId};

    for (size_t b = 0; b < B; ++b) {
        const auto& rs = slot_states[b];
        if (!rs) {
            // Safe pad lane: remaining=0 disables Draft KV scatter & host emission!
            h[b] = 0;
            h[V + b] = pad_swa_slot_;
            h[2u * V + b] = 0;
            h[3u * V + b] = 0;
            h[4u * V + b] = 0;
            h[5u * V + b] = 0;
            stage_page_table_row(h, static_cast<size_t>(kMuseW2Columns) * V + b * P, P,
                                 &pad_page_id_, 1u, df_width_[b], words);
            continue;
        }
        std::string wp_err;
        auto wp = pool_->prepare_write(rs->sid, rs->next_decode_pos + blk, &wp_err);
        if (!wp.has_value()) {
            throw std::runtime_error("MuseEngineBackend DFlash prepare_write failed: " +
                                     wp_err);
        }
        execute_write_plan_pages(*wp, stream);
        rs->pages = wp->target_pages;

        h[b] = static_cast<int32_t>(rs->next_decode_pos);
        h[V + b] = rs->swa_slot;
        h[2u * V + b] = *rs->pending_tok;
        h[3u * V + b] = df_valid_start_[static_cast<size_t>(rs->swa_slot)];
        h[4u * V + b] = static_cast<int32_t>(std::min<size_t>(
            blk, rs->req.max_tokens > rs->emitted ? (rs->req.max_tokens - rs->emitted) : 0u));
        std::span<const int32_t> stops(rs->req.stop_token_ids);
        if (stops.empty()) stops = std::span<const int32_t>(spec_.eos_token_ids);
        if (stops.empty()) stops = std::span<const int32_t>(defaults);
        if (stops.size() > static_cast<size_t>(kMuseW2Stops)) {
            long_stops = true;
            h[5u * V + b] = 0;
        } else {
            h[5u * V + b] = static_cast<int32_t>(stops.size());
            std::copy(stops.begin(), stops.end(),
                      h + 6u * V + b * static_cast<size_t>(kMuseW2Stops));
        }
        stage_page_table_row(h, static_cast<size_t>(kMuseW2Columns) * V + b * P, P,
                             rs->pages.data(), rs->pages.size(), df_width_[b], words);
    }
    // Check seed AFTER GPU compaction has updated draft_lane.
    for (size_t b = 0; b < B; ++b) {
        const auto& rs = slot_states[b];
        if (!rs) continue;
        seed |= (rs->draft_epoch != df_epoch_ || rs->draft_lane != b ||
                 rs->draft_slot != rs->swa_slot || rs->draft_pos != rs->next_decode_pos ||
                 rs->draft_anchor != *rs->pending_tok ||
                 rs->draft_stochastic != stochastic_mode);
    }

    const bool cpu_verify = long_stops;
    ++df_epoch_;

    Q4_CHECK(cudaMemcpyAsync(vio.input_slab, h, words * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream));

    if (stochastic_mode) {
        for (size_t b = 0; b < B; ++b) {
            const auto& rs = slot_states[b];
            if (!rs) {
                host_buf_.df_temperatures[b] = 0.0f;
                host_buf_.df_top_ks[b] = 1;
                host_buf_.df_target_top_ps[b] = 1.0f;
                host_buf_.df_top_ps[b] = 1.0f;
                if (seed || cpu_verify) {
                    for (size_t e = 0; e < K; ++e) {
                        host_buf_.df_seed_selector_uniforms[b * K + e] = 0.5;
                    }
                }
                if (!cpu_verify) {
                    for (size_t e = 0; e < K; ++e) host_buf_.df_u_accept[b * K + e] = 0.5;
                    for (size_t e = 0; e < blk; ++e) host_buf_.df_u_sample[b * blk + e] = 0.5;
                }
                for (size_t e = 0; e < K; ++e) host_buf_.df_selector_uniforms[b * K + e] = 0.5;
                continue;
            }
            host_buf_.df_temperatures[b] = rs->use_greedy ? 0.0f : rs->base_sampling.temperature;
            host_buf_.df_top_ks[b] = rs->use_greedy ? 1 : rs->base_sampling.top_k;
            host_buf_.df_target_top_ps[b] = rs->use_greedy ? 1.0f : rs->base_sampling.top_p;
            host_buf_.df_top_ps[b] = 1.0f;
            if (seed || cpu_verify) {
                for (size_t e = 0; e < K; ++e) {
                    host_buf_.df_seed_selector_uniforms[b * K + e] = rs->rng.next_uniform();
                }
            }
            if (!cpu_verify) {
                for (size_t e = 0; e < K; ++e) {
                    host_buf_.df_u_accept[b * K + e] = rs->rng.next_uniform();
                }
                for (size_t e = 0; e < blk; ++e) {
                    host_buf_.df_u_sample[b * blk + e] = rs->rng.next_uniform();
                }
            }
            for (size_t e = 0; e < K; ++e) {
                host_buf_.df_selector_uniforms[b * K + e] = rs->rng.next_uniform();
            }
        }
        // Single coalesced H2D transfer for all stochastic controls (~4 KiB)!
        Q4_CHECK(cudaMemcpyAsync(vio.stoch_slab, host_buf_.df_stoch_slab.get(),
                                 vio.stoch_slab_bytes, cudaMemcpyHostToDevice, stream));
    }

    engine_->forward_dflash_verify_and_draft(
        static_cast<int32_t>(B), cpu_verify, stochastic_mode, seed);

    if (!cpu_verify) {
        Q4_CHECK(cudaMemcpyAsync(host_buf_.df_results.get(), vio.out_verify_dev,
                                 B * sizeof(MuseDFlashVerifySeqOutput),
                                 cudaMemcpyDeviceToHost, stream));
    } else {
        Q4_CHECK(cudaMemcpyAsync(host_buf_.df_draft_tokens.get(), vio.draft_tokens_dev,
                                 B * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        if (stochastic_mode) {
            const size_t n = B * K * kMuseDFlashSelectorTopK;
            Q4_CHECK(cudaMemcpyAsync(host_buf_.df_cand_ids.get(), vio.next_cand_ids_dev,
                                     n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            Q4_CHECK(cudaMemcpyAsync(host_buf_.df_draft_probs.get(), vio.next_draft_probs_dev,
                                     n * sizeof(float), cudaMemcpyDeviceToHost, stream));
            Q4_CHECK(cudaMemcpyAsync(host_buf_.df_verify_topk_vals.get(),
                                     vio.target_topk_vals_out,
                                     B * blk * kMuseDecodeTopK * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
            Q4_CHECK(cudaMemcpyAsync(host_buf_.df_verify_topk_ids.get(),
                                     vio.target_topk_ids_out,
                                     B * blk * kMuseDecodeTopK * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
        } else {
            Q4_CHECK(cudaMemcpyAsync(host_buf_.df_verify_tokens_out.get(),
                                     vio.target_tokens_out,
                                     B * blk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
    }
    Q4_CHECK(cudaStreamSynchronize(stream));

    // 3. Commit verified tokens & O(1) rollback for live lanes only.
    std::array<int32_t, kMuseDFlashMaxBlockSize> greedy_argmax_buf{};
    std::array<double, kMuseDFlashMaxDraftLen> u_accept_buf{};
    std::array<double, kMuseDFlashMaxBlockSize> u_sample_buf{};
    std::array<int32_t, kMuseDFlashMaxBlockSize> forwarded_commit_buf{};

    for (size_t b = 0; b < B; ++b) {
        const auto& rs = slot_states[b];
        if (!rs) {
            if (cpu_verify) host_buf_.df_counts.get()[b] = 0;
            continue;
        }
        const size_t old_pos = rs->next_decode_pos;
        const std::span<const int32_t> drafts_span(host_buf_.df_draft_tokens.get() + b * K, K);

        MuseDFlashVerifySeqOutput vr{};
        if (!cpu_verify) {
            vr = host_buf_.df_results.get()[b];
        } else if (rs->use_greedy) {
            if (!stochastic_mode) {
                const std::span<const int32_t> target_span(
                    host_buf_.df_verify_tokens_out.get() + b * blk, blk);
                vr = muse_dflash_verify_greedy_cpu(drafts_span, target_span);
            } else {
                for (size_t t = 0; t < blk; ++t) {
                    const size_t off = (b * blk + t) * kMuseDecodeTopK;
                    greedy_argmax_buf[t] = argmax_from_topk_row(
                        host_buf_.df_verify_topk_vals.get() + off,
                        host_buf_.df_verify_topk_ids.get() + off,
                        kMuseDecodeTopK);
                }
                vr = muse_dflash_verify_greedy_cpu(
                    drafts_span, std::span<const int32_t>(greedy_argmax_buf.data(), blk));
            }
        } else {
            for (size_t i = 0; i < K; ++i) u_accept_buf[i] = rs->rng.next_uniform();
            for (size_t i = 0; i < blk; ++i) u_sample_buf[i] = rs->rng.next_uniform();
            const size_t topk_off = b * blk * kMuseDecodeTopK;
            const size_t cand_off = b * K * kMuseDFlashSelectorTopK;
            vr = muse_dflash_verify_stochastic_cpu(
                std::span<const float>(host_buf_.df_verify_topk_vals.get() + topk_off,
                                       blk * kMuseDecodeTopK),
                std::span<const int32_t>(host_buf_.df_verify_topk_ids.get() + topk_off,
                                         blk * kMuseDecodeTopK),
                drafts_span,
                std::span<const int32_t>(host_buf_.df_cand_ids.get() + cand_off,
                                         K * kMuseDFlashSelectorTopK),
                std::span<const float>(host_buf_.df_draft_probs.get() + cand_off,
                                       K * kMuseDFlashSelectorTopK),
                rs->base_sampling.temperature,
                rs->base_sampling.top_k,
                rs->base_sampling.top_p,
                std::span<const double>(u_accept_buf.data(), K),
                std::span<const double>(u_sample_buf.data(), blk),
                kMuseDecodeTopK);
        }

        if (vr.drafted != static_cast<int32_t>(K) || vr.accepted < 0 ||
            vr.accepted > static_cast<int32_t>(K) ||
            vr.emitted_token != vr.committed_tokens[vr.accepted]) {
            throw std::runtime_error("MuseEngineBackend: invalid DFlash2 verify output");
        }
        const size_t accepted = static_cast<size_t>(vr.accepted);
        const size_t n_commit_full = accepted + 1u;

        size_t emitted_now = 0;
        bool hit_eos = false;
        bool cancelled = is_caller_cancelled(rs);
        for (size_t i = 0; i < n_commit_full && rs->emitted < rs->req.max_tokens && !cancelled;
             ++i) {
            const int32_t tok = vr.committed_tokens[i];
            const bool from_draft = (i < accepted);
            push_emitted_token(rs, tok, from_draft, hit_eos);
            ++emitted_now;
            if (hit_eos) break;
            cancelled = is_caller_cancelled(rs);
        }

        const bool done = hit_eos || rs->emitted >= rs->req.max_tokens || cancelled;
        size_t kv_commit_len = 0;
        forwarded_commit_buf[kv_commit_len++] = *rs->pending_tok;
        const size_t forwarded_drafts_to_commit =
            done ? std::min<size_t>(emitted_now, accepted) : accepted;
        for (size_t i = 0; i < forwarded_drafts_to_commit; ++i) {
            forwarded_commit_buf[kv_commit_len++] = vr.committed_tokens[i];
        }

        std::string c_err;
        if (!pool_->commit_tokens(
                rs->sid,
                std::span<const int32_t>(forwarded_commit_buf.data(), kv_commit_len),
                std::nullopt, &c_err)) {
            throw std::runtime_error("MuseEngineBackend DFlash commit_tokens failed: " + c_err);
        }
        rs->next_decode_pos = old_pos + kv_commit_len;
        swa_mgr_.update_committed_pos(rs->swa_slot, rs->next_decode_pos);

        if (cpu_verify) {
            host_buf_.df_counts.get()[b] = static_cast<int32_t>(kv_commit_len);
        }
        if (!done) {
            rs->pending_tok = vr.emitted_token;
            if (!cpu_verify) {
                mark_dflash_draft(*rs, b, stochastic_mode);
            }
        } else {
            df_lane_owner_[b] = 0u;
        }

        rs->summary.dflash_drafted_tokens += K;
        rs->summary.dflash_accepted_tokens += accepted;
        rs->summary.dflash_verify_steps += 1u;
        rs->summary.mtp_drafted_tokens += K;
        rs->summary.mtp_accepted_tokens += accepted;
        rs->summary.mtp_rejected_tokens += (K - accepted);
        trace_verification(rs->req, rs->summary);
        {
            std::lock_guard<std::mutex> lock(mu_);
            metrics_.dflash_drafted_tokens_total += K;
            metrics_.dflash_accepted_tokens_total += accepted;
            metrics_.dflash_verify_steps_total += 1u;
            metrics_.mtp_drafted_tokens_total += K;
            metrics_.mtp_accepted_tokens_total += accepted;
            metrics_.mtp_rejected_tokens_total += (K - accepted);
            metrics_.decode_tokens_total += emitted_now;
        }

        ctx.sched.on_step_complete(rs->request_id, emitted_now, emitted_now, done);
        if (done) {
            retire_active_request(ctx, rs, !cancelled, nullptr);
        }
    }
    if (cpu_verify) {
        Q4_CHECK(cudaMemcpyAsync(vio.scatter_count_dev, host_buf_.df_counts.get(),
                                 B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        engine_->scatter_dflash_verified(static_cast<int32_t>(B));
    }
}

void MuseEngineBackend::dispatch_decode_step(WorkerContext& ctx,
                                             const std::vector<ScheduledItem>& dec_items) {
    if (dec_items.empty()) return;
    if (!ctx.has_dflash) {
        run_ar_decode_step(ctx, dec_items);
        return;
    }

    std::vector<std::shared_ptr<RequestState>> df_batch;
    std::vector<ScheduledItem> ar_fallback;
    df_batch.reserve(std::min<size_t>(dec_items.size(), kMuseDFlashMaxVerifyBatch));
    for (const auto& item : dec_items) {
        auto it = ctx.active_map.find(item.request_id);
        if (it == ctx.active_map.end()) continue;
        const auto& rs = it->second;
        const size_t remaining =
            rs->req.max_tokens > rs->emitted ? (rs->req.max_tokens - rs->emitted) : 0u;
        const bool eligible =
            df_batch.size() < kMuseDFlashMaxVerifyBatch &&
            rs->pending_tok.has_value() &&
            (rs->use_greedy || rs->base_sampling.top_k <= kMuseDecodeTopK) &&
            muse_dflash_can_use_spec_decode(true,
                                            ctx.dflash_block_size,
                                            rs->penalties_active,
                                            remaining,
                                            rs->next_decode_pos,
                                            rs->verify_limit);
        if (eligible) {
            df_batch.push_back(rs);
        } else {
            ar_fallback.push_back(item);
        }
    }
    if (!df_batch.empty()) {
        run_dflash_verify_step(ctx, df_batch);
    }
    if (!ar_fallback.empty()) {
        run_ar_decode_step(ctx, ar_fallback);
    }
}

void MuseEngineBackend::fail_all_on_worker_error(WorkerContext& ctx,
                                                 std::exception_ptr err) noexcept {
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
            finalize_request(ctx, rs, false, err);
        } catch (...) {
            std::lock_guard<std::mutex> lock(rs->mu);
            rs->error = err;
            rs->finished = true;
            rs->cv.notify_all();
        }
    };
    for (auto& kv : ctx.active_map) {
        safe_fail(kv.second);
    }
    ctx.active_map.clear();
    for (const auto& rs : ctx.pending_admissions) {
        safe_fail(rs);
    }
    ctx.pending_admissions.clear();
    for (const auto& rs : pending_drain) {
        safe_fail(rs);
    }
    for (const auto& pending : ctx.pending_deliveries) {
        safe_fail(pending.request);
    }
    ctx.pending_deliveries.clear();
    idle_cv_.notify_all();
}

void MuseEngineBackend::worker_loop(WorkerContext& ctx) {
    try {
        while (true) {
            // 1. Wait for work / handle queue full rejection (排队过满时暂时拒收), pause, reset, and stop.
            if (!wait_and_dequeue_incoming(ctx)) {
                return;
            }

            // 2. Admit queued requests up to max_batch_size & available SWA slots.
            admit_pending_requests(ctx);

            // 3. Cancel any active requests whose caller dropped out.
            reap_cancelled_requests(ctx);

            if (ctx.active_map.empty()) {
                continue;
            }

            // 4. Schedule next continuous-batching step.
            ctx.sched.schedule_step(ctx.step_out);
            if (ctx.step_out.items.empty()) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                ++metrics_.scheduler_steps_total;
            }

            std::vector<ScheduledItem> pf_items;
            std::vector<ScheduledItem> dec_items;
            pf_items.reserve(ctx.step_out.items.size());
            dec_items.reserve(ctx.step_out.items.size());
            for (const auto& item : ctx.step_out.items) {
                auto it = ctx.active_map.find(item.request_id);
                if (it == ctx.active_map.end()) continue;
                ++it->second->summary.scheduler_steps;
                if (item.is_prefill) {
                    pf_items.push_back(item);
                } else {
                    dec_items.push_back(item);
                }
            }

            // 5. Unified mixed prefill + decode fast path.
            if (can_run_mixed_step(ctx, dec_items, pf_items)) {
                run_mixed_step(ctx, dec_items, pf_items);
                continue;
            }

            // 6. Prefill items (batched greedy/top-64 stochastic + eager single for penalties/top_k>64).
            if (!pf_items.empty()) {
                run_prefill_step(ctx, pf_items);
            }

            // 7. Decode items: DFlash2-16 speculative verify (B=1..8) + CUDA Graph AR decode.
            if (!dec_items.empty()) {
                dispatch_decode_step(ctx, dec_items);
            }
        }
    } catch (...) {
        fail_all_on_worker_error(ctx, std::current_exception());
    }
}

GenerationSummary MuseEngineBackend::generate(const GenerationRequest& req,
                                              const TokenCallback& on_token) {
    const auto t0 = std::chrono::steady_clock::now();
    if (req.prompt_ids.empty()) {
        throw std::invalid_argument("GenerationRequest::prompt_ids must not be empty");
    }
    const size_t max_len = std::min<size_t>(cfg_.max_seq_len, kMuseMaxContextTokens);
    if (req.prompt_ids.size() > max_len ||
        req.max_tokens > max_len - req.prompt_ids.size()) {
        throw std::invalid_argument("prompt_ids + max_tokens exceeds max_seq_len");
    }

    if (req.is_cancelled && req.is_cancelled()) {
        GenerationSummary out{};
        out.request_id = req.request_id;
        out.prompt_tokens = req.prompt_ids.size();
        out.finish_reason = "cancelled";
        return out;
    }

    struct InflightEnqueueGuard {
        std::atomic<size_t>* counter = nullptr;
        std::condition_variable* cv = nullptr;
        ~InflightEnqueueGuard() {
            if (counter != nullptr) {
                counter->fetch_sub(1u, std::memory_order_acq_rel);
                if (cv != nullptr) {
                    cv->notify_one();
                }
            }
        }
    };
    inflight_enqueues_.fetch_add(1u, std::memory_order_acq_rel);
    InflightEnqueueGuard enqueue_guard{&inflight_enqueues_, &cv_};

    auto rs = std::make_shared<RequestState>();
    rs->req = req;
    rs->req.is_cancelled = {}; // The probe belongs exclusively to the caller thread.
    rs->has_callback = on_token || req.is_cancelled;
    rs->cfg_hash = req.config_hash != 0 ? req.config_hash : cfg_.config_hash;
    rs->t0 = t0;
    rs->penalties_active = muse_has_sampling_penalties(req);
    rs->base_sampling = make_muse_sampling_options(req);
    rs->use_greedy = rs->base_sampling.greedy;
    rs->rng = MuseRequestRng(req.seed);

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (engine_ == nullptr || stop_) {
            throw std::runtime_error("MuseEngineBackend is not initialized");
        }
        rs->request_id = req.request_id != 0 ? req.request_id : next_req_id_++;
        rs->summary.request_id = rs->request_id;
        rs->summary.prompt_tokens = req.prompt_ids.size();
        incoming_queue_.push_back(rs);
        ++metrics_.requests_total;
        ++metrics_.requests_active;
        inflight_enqueues_.fetch_sub(1u, std::memory_order_acq_rel);
        enqueue_guard.counter = nullptr;
    }
    cv_.notify_one();

    return rs->wait(req.is_cancelled, on_token, [this] {
        {
            std::lock_guard<std::mutex> lock(mu_);
            delivery_ready_ = true;
        }
        cv_.notify_one();
    });
}

#endif // defined(__CUDACC__) || defined(Q4_ENGINE_WITH_CUDA)

} // namespace q4::engine
