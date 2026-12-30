#pragma once

#include "engine/core/kv_tier/types.hpp"
#include "engine/core/model_registry.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/core/request_trace.hpp"
#include "engine/core/scheduler.hpp"
#include "engine/core/server.hpp"
#include "engine/core/session.hpp"
#include "engine/core/stage_profiler.hpp"
#include "engine/core/weight_budget.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace q4::engine {

// Provided by models/qwen4 (libq4_engine_weights); keeps core/ decoupled from Qwen4 headers.
extern WeightBudget calculate_weight_budget(const LoadOptions& opts);

// Default HTTP bind port for q4_serve.
inline constexpr uint16_t kDefaultServePort = 31004;
inline constexpr size_t kDefaultMaxKvPages = 512;
inline constexpr size_t kDefaultMaxResidentStates = 64;
inline constexpr size_t kDefaultScratchArenaBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr size_t kDefaultGraphBucketOverheadBytes =
    kDefaultCudaGraphBuckets.size() * 8ULL * 1024ULL * 1024ULL; // 80 MiB conservative (10 buckets x 8 MiB)
inline constexpr size_t kGpu96GbBytes = 96ULL * 1024ULL * 1024ULL * 1024ULL;

inline std::string_view prefix_match_kind_name(PrefixMatchKind kind) noexcept {
    switch (kind) {
        case PrefixMatchKind::Miss: return "miss";
        case PrefixMatchKind::AlignedPrefixHit: return "aligned_prefix_hit";
        case PrefixMatchKind::CheckpointStateHit: return "checkpoint_state_hit";
        case PrefixMatchKind::ExactResidentTail: return "exact_resident_tail";
    }
    return "unknown";
}

inline bool parse_csv_token_ids(std::string_view csv,
                                std::vector<int32_t>& out,
                                std::string& error,
                                size_t vocab_size = kVocab) {
    out.clear();
    if (csv.empty()) {
        error = "token id list must not be empty";
        return false;
    }
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        std::string_view item = comma == std::string_view::npos
                                    ? csv.substr(pos)
                                    : csv.substr(pos, comma - pos);
        while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) {
            item.remove_prefix(1);
        }
        while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) {
            item.remove_suffix(1);
        }
        if (item.empty()) {
            error = "empty entry in --ids list";
            return false;
        }
        int64_t val = 0;
        bool neg = false;
        size_t i = 0;
        if (item[0] == '-') {
            neg = true;
            i = 1;
        } else if (item[0] == '+') {
            i = 1;
        }
        if (i >= item.size()) {
            error = "invalid integer in --ids: " + std::string(item);
            return false;
        }
        for (; i < item.size(); ++i) {
            const char c = item[i];
            if (c < '0' || c > '9') {
                error = "invalid integer in --ids: " + std::string(item);
                return false;
            }
            const int digit = c - '0';
            if (val > (std::numeric_limits<int64_t>::max() - digit) / 10) {
                error = "integer overflow in --ids: " + std::string(item);
                return false;
            }
            val = val * 10 + digit;
        }
        if (neg) val = -val;
        if (val < 0 || static_cast<uint64_t>(val) >= vocab_size) {
            error = "token id out of vocab range [0, " + std::to_string(vocab_size - 1) +
                    "]: " + std::to_string(val);
            return false;
        }
        out.push_back(static_cast<int32_t>(val));
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) {
        error = "token id list must not be empty";
        return false;
    }
    return true;
}

// Prefix-preserving deterministic UTF-8 byte -> token ID encoder for serving without
// a bundled BPE tokenizer. Identical text prefixes always map to identical token prefixes.
inline std::vector<int32_t> encode_text_prefix_preserving(std::string_view text) {
    std::vector<int32_t> ids;
    ids.reserve(text.size() + 1);
    if (text.empty()) {
        ids.push_back(1);
        return ids;
    }
    for (unsigned char b : text) {
        ids.push_back(static_cast<int32_t>(b) + 3);
    }
    return ids;
}

inline std::string format_error_envelope_json(std::string_view type,
                                              std::string_view code,
                                              std::string_view message,
                                              int exit_code) {
    std::ostringstream os;
    os << "{\"error\":{"
       << "\"type\":\"" << json_escape(type) << "\""
       << ",\"code\":\"" << json_escape(code) << "\""
       << ",\"message\":\"" << json_escape(message) << "\""
       << ",\"exit_code\":" << exit_code
       << "}}";
    return os.str();
}

struct LatencyPercentiles {
    size_t count = 0;
    double mean = 0.0;
    double min = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
};

inline double percentile_from_sorted(const std::vector<double>& sorted, double pct) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    const double clamped = std::clamp(pct, 0.0, 100.0);
    const double rank = (clamped / 100.0) * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    const size_t hi = static_cast<size_t>(std::ceil(rank));
    const double frac = rank - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

inline LatencyPercentiles compute_latency_percentiles(std::vector<double> values) {
    LatencyPercentiles out{};
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](double v) { return !std::isfinite(v); }),
                 values.end());
    if (values.empty()) return out;
    std::sort(values.begin(), values.end());
    double sum = 0.0;
    for (double v : values) sum += v;
    out.count = values.size();
    out.mean = sum / static_cast<double>(values.size());
    out.min = values.front();
    out.p50 = percentile_from_sorted(values, 50.0);
    out.p95 = percentile_from_sorted(values, 95.0);
    out.p99 = percentile_from_sorted(values, 99.0);
    out.max = values.back();
    return out;
}

inline std::string deterministic_token_piece(int32_t token_id, size_t step_index) {
    static constexpr std::array<std::string_view, 16> kPieces = {
        "the", " model", " runs", " fast", " with", " exact", " tail", " cache",
        " on", " SM120", " FP8", " sparse", " GDN", " QSA", " MoE", "."
    };
    const size_t idx = (static_cast<size_t>(token_id) + step_index) % kPieces.size();
    return std::string(kPieces[idx]);
}

inline void apply_kv_model_revision_from_env(kv_tier::KvTierConfig& cfg) {
    if (const char* revision = std::getenv("Q4_KV_MODEL_REVISION"); revision && *revision) {
        cfg.model_revision = revision;
    }
}

struct BackendConfig {
    std::string model_dir;
    std::string index_path;
    std::string model_id = "Qwen4-35B-A3B-FP8";
    std::string architecture; // empty => auto-detect from <model_dir>/config.json
    std::string kv_cache_dtype; // empty => model default (e.g. "bf16", "nvfp4")
    bool dry_run = true;
    size_t max_batch_size = 32;
    size_t max_batched_tokens = 8192;
    size_t max_prefill_chunk = 8192;
    size_t max_prefill_chunk_with_decode = 0;
    size_t decode_steps_per_prefill_chunk = 0;
    size_t decode_recent_grace_steps = 0;
    size_t short_prefill_fast_tokens = 512;
    bool short_prefill_first = false;
    bool force_ple_on_cpu = false;
    bool enable_lpm_admission = true;
    size_t prefix_coalesce_min_tokens = 4096;
    double kv_admission_watermark = 0.0; // 0 => disabled; (0..1] => defer large cold prefills above cap
    size_t max_kv_pages = kDefaultMaxKvPages;
    bool max_kv_pages_explicit = false;
    double gpu_memory_utilization = 0.0; // 0 => fixed max_kv_pages; [0.10..0.98] => auto-size KV cache
    size_t max_resident_states = kDefaultMaxResidentStates;
    size_t scratch_arena_bytes = kDefaultScratchArenaBytes;
    size_t ple_max_staging_tokens = 8192;
    size_t mtp_depth = 0; // 0..kMaxMtpDepth
    std::string dflash_model_dir;
    size_t dflash_block_size = 8; // DFlash2 block size (1 anchor + 7 drafts = 8 verify steps)
    size_t max_seq_len = SessionGeometry::kMaxContextTokens;
    bool enable_cuda_graphs = true;
    bool prewarm_small_graphs = false;
    bool enable_mixed_batch = true;
    bool enable_tree_mtp = true;
    bool enable_mixed_mtp = true;
    bool enable_tool_spec = true;
    size_t adaptive_mtp_max_depth = 5;
    bool load_experts = true;
    uint64_t config_hash = 0;
    kv_tier::KvTierConfig kv_tier{};

    bool speculation_enabled = true;
    // Shared with the serving controller. Workers sample this once per admission step.
    std::shared_ptr<std::atomic<double>> live_watermark{};
    double admission_watermark() const noexcept {
        return live_watermark ? live_watermark->load(std::memory_order_relaxed)
                              : kv_admission_watermark;
    }

    bool dflash_enabled() const noexcept { return !dflash_model_dir.empty(); }
};

struct BudgetSnapshot {
    WeightBudget weights{};
    size_t max_kv_pages = 0;
    size_t max_resident_states = 0;
    size_t kv_cache_bytes = 0;
    size_t resident_state_bytes = 0;
    size_t cuda_graph_overhead_bytes = 0;
    // These subsets are already included in the totals. Some backends only report aggregates.
    std::optional<size_t> draft_bytes;
    std::optional<size_t> gdn_recurrent_state_bytes;

    size_t total_vram_bytes() const noexcept {
        return weights.total_vram_bytes() + kv_cache_bytes +
               resident_state_bytes + cuda_graph_overhead_bytes;
    }
    size_t total_host_ram_bytes() const noexcept {
        return weights.total_host_ram_bytes();
    }
    int64_t headroom_96gb_bytes() const noexcept {
        const size_t total = total_vram_bytes();
        if (total <= kGpu96GbBytes) {
            return static_cast<int64_t>(kGpu96GbBytes - total);
        }
        return -static_cast<int64_t>(total - kGpu96GbBytes);
    }
    bool fits_96gb() const noexcept {
        return total_vram_bytes() <= kGpu96GbBytes;
    }
};

inline BudgetSnapshot compute_budget_snapshot(const BackendConfig& cfg,
                                              const ModelSpec& spec) {
    if (auto desc = ModelBackendRegistry::instance().find(spec.arch);
        desc.has_value() && desc->estimate_budget) {
        return desc->estimate_budget(cfg, spec);
    }

    const SessionGeometrySpec& geom = spec.session_geometry;
    BudgetSnapshot snap{};

    if (spec.arch == ModelArchitecture::Qwen4Moe) {
        LoadOptions lo{};
        lo.ple_max_staging_tokens = cfg.ple_max_staging_tokens;
        lo.scratch_arena_bytes = cfg.scratch_arena_bytes;
        lo.load_experts = cfg.load_experts;
        snap.weights = calculate_weight_budget(lo);
    } else {
        snap.weights = WeightBudget{};
        snap.weights.dense_bf16_unaligned_bytes = spec.estimated_weight_vram_bytes;
        snap.weights.dense_bf16_aligned_bytes = spec.estimated_weight_vram_bytes;
        snap.weights.scratch_arena_bytes = cfg.scratch_arena_bytes;
    }

    snap.max_resident_states = geom.uses_resident_states ? cfg.max_resident_states : 0;
    snap.resident_state_bytes = geom.uses_resident_states
                                    ? cfg.max_resident_states * geom.resident_state_bytes
                                    : 0;
    snap.cuda_graph_overhead_bytes = cfg.enable_cuda_graphs
                                         ? kDefaultGraphBucketOverheadBytes
                                         : 0;
    size_t resolved_pages = cfg.max_kv_pages;
    if (cfg.gpu_memory_utilization != 0.0) {
        if (!std::isfinite(cfg.gpu_memory_utilization) ||
            cfg.gpu_memory_utilization < 0.10 ||
            cfg.gpu_memory_utilization > 0.98) {
            throw std::invalid_argument("gpu_memory_utilization must be in [0.10, 0.98]");
        }
        constexpr size_t kReserve = 4ULL * 1024ULL * 1024ULL * 1024ULL;
        const size_t target = static_cast<size_t>(
            static_cast<double>(kGpu96GbBytes) * cfg.gpu_memory_utilization);
        const size_t fixed = snap.weights.total_vram_bytes() + snap.resident_state_bytes +
                             snap.cuda_graph_overhead_bytes + kReserve;
        size_t pages = (target > fixed && geom.kv_page_bytes > 0)
                           ? (target - fixed) / geom.kv_page_bytes
                           : 0u;
        if (cfg.max_kv_pages_explicit && cfg.max_kv_pages > 0 && pages > cfg.max_kv_pages) {
            pages = cfg.max_kv_pages;
        }
        if (pages < 2u) {
            throw std::runtime_error(
                "insufficient budget for dry-run auto KV cache sizing (< 2 pages)");
        }
        resolved_pages = pages;
    }
    snap.max_kv_pages = resolved_pages;
    snap.kv_cache_bytes = resolved_pages * geom.kv_page_bytes;
    return snap;
}

inline BudgetSnapshot compute_budget_snapshot(const BackendConfig& cfg) {
    const ModelSpec spec = resolve_model_spec(cfg.model_dir, cfg.architecture);
    return compute_budget_snapshot(cfg, spec);
}

inline std::string format_budget_text(const BudgetSnapshot& b,
                                      std::string_view model_label = "Qwen4-35B-A3B-FP8") {
    const auto gib = [](size_t bytes) {
        return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    };
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "VRAM & Host RAM Budget (" << model_label << "):\n"
       << "  dense_bf16_aligned:   " << gib(b.weights.dense_bf16_aligned_bytes) << " GiB ("
       << b.weights.dense_bf16_aligned_bytes << " B)\n"
       << "  fp8_expert_weights:   " << gib(b.weights.fp8_expert_weights_aligned_bytes) << " GiB ("
       << b.weights.fp8_expert_weights_aligned_bytes << " B)\n"
       << "  fp32_expert_scales:   " << gib(b.weights.fp32_expert_scales_aligned_bytes) << " GiB ("
       << b.weights.fp32_expert_scales_aligned_bytes << " B)\n"
       << "  ple_staging_device:   " << gib(b.weights.ple_staging_device_bytes) << " GiB ("
       << b.weights.ple_staging_device_bytes << " B)\n"
       << "  scratch_arena:        " << gib(b.weights.scratch_arena_bytes) << " GiB ("
       << b.weights.scratch_arena_bytes << " B)\n"
       << "  kv_cache (" << b.max_kv_pages << " pages): " << gib(b.kv_cache_bytes) << " GiB ("
       << b.kv_cache_bytes << " B)\n"
       << "  resident_states (" << b.max_resident_states << "): "
       << gib(b.resident_state_bytes) << " GiB (" << b.resident_state_bytes << " B)\n"
       << "  cuda_graph_overhead:  " << gib(b.cuda_graph_overhead_bytes) << " GiB ("
       << b.cuda_graph_overhead_bytes << " B)\n"
       << "  total_vram:           " << gib(b.total_vram_bytes()) << " GiB ("
       << b.total_vram_bytes() << " B)\n"
       << "  headroom_vs_96gb:     "
       << (static_cast<double>(b.headroom_96gb_bytes()) / (1024.0 * 1024.0 * 1024.0))
       << " GiB (" << b.headroom_96gb_bytes() << " B)\n"
       << "  host_ple_table_fp8:   " << gib(b.weights.ple_table_fp8_bytes) << " GiB ("
       << b.weights.ple_table_fp8_bytes << " B)\n"
       << "  host_ram_budget:      " << gib(b.total_host_ram_bytes()) << " GiB ("
       << b.total_host_ram_bytes() << " B)\n";
    return os.str();
}

inline std::string format_budget_json(const BudgetSnapshot& b) {
    std::ostringstream os;
    os << "{"
       << "\"dense_bf16_aligned_bytes\":" << b.weights.dense_bf16_aligned_bytes
       << ",\"fp8_expert_weights_bytes\":" << b.weights.fp8_expert_weights_aligned_bytes
       << ",\"fp32_expert_scales_bytes\":" << b.weights.fp32_expert_scales_aligned_bytes
       << ",\"ple_staging_device_bytes\":" << b.weights.ple_staging_device_bytes
       << ",\"scratch_arena_bytes\":" << b.weights.scratch_arena_bytes
       << ",\"max_kv_pages\":" << b.max_kv_pages
       << ",\"kv_cache_bytes\":" << b.kv_cache_bytes
       << ",\"max_resident_states\":" << b.max_resident_states
       << ",\"resident_state_bytes\":" << b.resident_state_bytes
       << ",\"cuda_graph_overhead_bytes\":" << b.cuda_graph_overhead_bytes
       << ",\"total_vram_weights_bytes\":" << b.weights.total_vram_weights_bytes()
       << ",\"total_vram_bytes\":" << b.total_vram_bytes()
       << ",\"headroom_96gb_bytes\":" << b.headroom_96gb_bytes()
       << ",\"fits_96gb\":" << (b.fits_96gb() ? "true" : "false")
       << ",\"ple_table_fp8_bytes\":" << b.weights.ple_table_fp8_bytes
       << ",\"total_host_ram_bytes\":" << b.total_host_ram_bytes()
       << "}";
    return os.str();
}

inline constexpr int32_t kEndOfTextTokenId = 248044;
inline constexpr int32_t kImEndTokenId = 248046;

// 单张预处理后的多模态图像输入，供视觉编码器直接消费。
struct MultimodalImageInput {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t merged_h = 0;
    uint32_t merged_w = 0;
    size_t num_image_tokens = 0;
    std::vector<float> patch_pixels;
};

struct GenerationRequest {
    uint64_t request_id = 0;
    SessionId session_id = kInvalidSession;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> stop_token_ids;
    size_t max_tokens = 16;
    bool greedy = true;
    double temperature = 0.0;
    int64_t top_k = -1;
    double top_p = 1.0;
    double repetition_penalty = 1.0;
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    std::optional<int64_t> seed;
    size_t mtp_depth = 0; // 0..kMaxMtpDepth
    bool commit_to_cache = true;
    uint64_t config_hash = 0;
    // Poll between scheduler steps, including before the first token. Invoke
    // serially with on_token and only during generate() (HTTP request lifetime).
    std::function<bool()> is_cancelled{};
    std::vector<MultimodalImageInput> images{};
    std::shared_ptr<RequestProgress> progress{};
};

inline bool is_generation_stop_token(const GenerationRequest& req,
                                      int32_t tok_id,
                                      std::span<const int32_t> default_stops = {}) noexcept {
    if (req.stop_token_ids.empty()) {
        if (!default_stops.empty()) {
            return std::find(default_stops.begin(), default_stops.end(), tok_id) !=
                   default_stops.end();
        }
        return tok_id == kEndOfTextTokenId || tok_id == kImEndTokenId;
    }
    return std::find(req.stop_token_ids.begin(), req.stop_token_ids.end(), tok_id) !=
           req.stop_token_ids.end();
}

struct GenerationToken {
    int32_t token_id = 0;
    std::string text;
    size_t step_index = 0;
    size_t position = 0;
    bool from_mtp_draft = false;
    bool is_eos = false;
};

struct GenerationSummary {
    uint64_t request_id = 0;
    SessionId session_id = kInvalidSession;
    std::vector<int32_t> output_ids;
    std::string text;
    std::string finish_reason = "length";
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    size_t prefix_matched_tokens = 0;
    size_t prefill_recompute_tokens = 0;
    size_t aligned_vllm_recompute_tokens = 0;
    size_t resident_tail_saved_tokens = 0;
    PrefixMatchKind prefix_match_kind = PrefixMatchKind::Miss;
    size_t mtp_drafted_tokens = 0;
    size_t mtp_accepted_tokens = 0;
    size_t mtp_rejected_tokens = 0;
    size_t dflash_drafted_tokens = 0;
    size_t dflash_accepted_tokens = 0;
    size_t dflash_verify_steps = 0;
    size_t scheduler_steps = 0;
    size_t last_cuda_graph_bucket = 0;
    double simulated_ttft_ms = 0.0;
    double simulated_tpot_ms = 0.0;
    double wall_ms = 0.0;
    std::optional<double> queue_wait_ms{};
    std::optional<double> first_step_ms{};
    std::optional<double> first_token_callback_ms{};
    size_t indexpool_score_rounds = 0;
    size_t scratch_peak_bytes = 0;
};

inline void trace_admission(const GenerationRequest& req, const GenerationSummary& sum) {
    if (req.progress) {
        req.progress->admitted(sum.queue_wait_ms.value_or(0), sum.prefix_matched_tokens,
                               sum.prefill_recompute_tokens);
    }
}

inline void trace_verification(const GenerationRequest& req, const GenerationSummary& sum) {
    if (req.progress) {
        // Some backends also include DFlash2 in their MTP counters.
        req.progress->verified(std::max(sum.mtp_drafted_tokens, sum.dflash_drafted_tokens),
                               std::max(sum.mtp_accepted_tokens, sum.dflash_accepted_tokens));
    }
}

struct BackendMetrics {
    uint64_t requests_total = 0;
    uint64_t requests_active = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t completion_tokens_total = 0;
    uint64_t prefix_hit_tokens_total = 0;
    uint64_t resident_tail_hits_total = 0;
    uint64_t aligned_prefix_hits_total = 0;
    uint64_t prefix_misses_total = 0;
    uint64_t total_tokens_saved_by_tail = 0;
    uint64_t mtp_drafted_tokens_total = 0;
    uint64_t mtp_accepted_tokens_total = 0;
    uint64_t mtp_rejected_tokens_total = 0;
    uint64_t dflash_drafted_tokens_total = 0;
    uint64_t dflash_accepted_tokens_total = 0;
    uint64_t dflash_verify_steps_total = 0;
    uint64_t scheduler_steps_total = 0;
    uint64_t prefill_tokens_total = 0;
    uint64_t decode_tokens_total = 0;
    std::array<uint64_t, kDefaultCudaGraphBuckets.size()> cuda_graph_bucket_hits{};
    uint64_t eager_fallback_hits = 0;
    uint64_t prefix_coalesce_deferrals = 0;
    uint64_t kv_watermark_deferrals = 0;
    size_t admission_waiting_requests = 0;
    size_t mixed_batch_steps_total = 0;
    size_t mixed_batch_decode_tokens_total = 0;
    size_t mixed_batch_prefill_tokens_total = 0;
    size_t tree_mtp_steps_total = 0;
    size_t tree_mtp_branch_b_wins_total = 0;
    size_t spec_tool_hits_total = 0;
    size_t mixed_mtp_steps_total = 0;
    SessionStats session_stats{};
    SessionCapacitySnapshot session_capacity{};
    SchedulerStats scheduler_stats{};
    BudgetSnapshot budget{};
    kv_tier::KvTierStats kv_tier_stats{};
};

// HTTP usage is recorded at request completion. Backend counters also advance
// while a long prompt or streaming response is still in progress.
inline void append_backend_progress_prometheus(std::ostringstream& os, const BackendMetrics& bm) {
    os << "# HELP q4engine_backend_prefill_tokens_total Prefill tokens processed by the backend.\n"
       << "# TYPE q4engine_backend_prefill_tokens_total counter\n"
       << "q4engine_backend_prefill_tokens_total " << bm.prefill_tokens_total << "\n"
       << "# HELP q4engine_backend_decode_tokens_total Decode tokens emitted by the backend.\n"
       << "# TYPE q4engine_backend_decode_tokens_total counter\n"
       << "q4engine_backend_decode_tokens_total " << bm.decode_tokens_total << "\n";
}

inline void append_kv_tier_metrics_prometheus(std::ostringstream& os,
                                              const kv_tier::KvTierStats& kv) {
    os << "# HELP q4engine_kv_tier_enabled Whether unified L2/L4 KV/State cache tiering is enabled.\n"
       << "# TYPE q4engine_kv_tier_enabled gauge\n"
       << "q4engine_kv_tier_enabled " << (kv.enabled ? 1 : 0) << "\n"
       << "# HELP q4engine_kv_tier_l2_capacity_bytes Configured L2 host RAM KV/State cache capacity in bytes.\n"
       << "# TYPE q4engine_kv_tier_l2_capacity_bytes gauge\n"
       << "q4engine_kv_tier_l2_capacity_bytes " << kv.l2.capacity_bytes << "\n"
       << "# HELP q4engine_kv_tier_l2_used_bytes Used L2 host RAM KV/State cache bytes.\n"
       << "# TYPE q4engine_kv_tier_l2_used_bytes gauge\n"
       << "q4engine_kv_tier_l2_used_bytes " << kv.l2.used_bytes << "\n"
       << "# HELP q4engine_kv_tier_l2_entries Number of cached entries in L2 host RAM tier.\n"
       << "# TYPE q4engine_kv_tier_l2_entries gauge\n"
       << "q4engine_kv_tier_l2_entries " << kv.l2.entry_count << "\n"
       << "# HELP q4engine_kv_tier_l2_hits_total Total L2 host RAM cache get hits.\n"
       << "# TYPE q4engine_kv_tier_l2_hits_total counter\n"
       << "q4engine_kv_tier_l2_hits_total " << kv.l2.get_hits << "\n"
       << "# HELP q4engine_kv_tier_l2_misses_total Total L2 host RAM cache get misses.\n"
       << "# TYPE q4engine_kv_tier_l2_misses_total counter\n"
       << "q4engine_kv_tier_l2_misses_total " << kv.l2.get_misses << "\n"
       << "# HELP q4engine_kv_tier_l2_evictions_total Total L2 host RAM cache evictions.\n"
       << "# TYPE q4engine_kv_tier_l2_evictions_total counter\n"
       << "q4engine_kv_tier_l2_evictions_total " << kv.l2.evictions << "\n"
       << "# HELP q4engine_kv_tier_l4_enabled Whether L4 remote LAN SSD cache tier is enabled.\n"
       << "# TYPE q4engine_kv_tier_l4_enabled gauge\n"
       << "q4engine_kv_tier_l4_enabled " << (kv.l4.enabled ? 1 : 0) << "\n"
       << "# HELP q4engine_kv_tier_l4_circuit_open Whether L4 remote LAN cache circuit breaker is open.\n"
       << "# TYPE q4engine_kv_tier_l4_circuit_open gauge\n"
       << "q4engine_kv_tier_l4_circuit_open " << (kv.l4.circuit_open ? 1 : 0) << "\n"
       << "# HELP q4engine_kv_tier_l4_hits_total Total L4 remote LAN cache get hits.\n"
       << "# TYPE q4engine_kv_tier_l4_hits_total counter\n"
       << "q4engine_kv_tier_l4_hits_total " << kv.l4.get_hits << "\n"
       << "# HELP q4engine_kv_tier_l4_io_errors_total Total L4 remote LAN cache I/O errors.\n"
       << "# TYPE q4engine_kv_tier_l4_io_errors_total counter\n"
       << "q4engine_kv_tier_l4_io_errors_total " << kv.l4.io_errors << "\n"
       << "# HELP q4engine_kv_tier_promote_hits_total Total tiered KV/State promotion hits.\n"
       << "# TYPE q4engine_kv_tier_promote_hits_total counter\n"
       << "q4engine_kv_tier_promote_hits_total " << kv.promote_hits << "\n"
       << "# HELP q4engine_kv_tier_promote_tokens_total Total tokens recovered via tiered KV/State promotion.\n"
       << "# TYPE q4engine_kv_tier_promote_tokens_total counter\n"
       << "q4engine_kv_tier_promote_tokens_total " << kv.promote_tokens << "\n"
       << "# HELP q4engine_kv_tier_promote_bytes_total Total bytes promoted from lower KV/State tiers.\n"
       << "# TYPE q4engine_kv_tier_promote_bytes_total counter\n"
       << "q4engine_kv_tier_promote_bytes_total " << kv.promote_bytes << "\n"
       << "# HELP q4engine_kv_tier_promote_cost_skips_total Total promotions skipped by cost-aware gate.\n"
       << "# TYPE q4engine_kv_tier_promote_cost_skips_total counter\n"
       << "q4engine_kv_tier_promote_cost_skips_total " << kv.promote_cost_skips << "\n"
       << "# HELP q4engine_kv_tier_promote_crc_errors_total Total CRC/envelope verification failures during promotion.\n"
       << "# TYPE q4engine_kv_tier_promote_crc_errors_total counter\n"
       << "q4engine_kv_tier_promote_crc_errors_total " << kv.promote_crc_errors << "\n"
       << "# HELP q4engine_kv_tier_pending_writes Writes being exported, queued or processed.\n"
       << "# TYPE q4engine_kv_tier_pending_writes gauge\n"
       << "q4engine_kv_tier_pending_writes " << kv.pending_writes << "\n"
       << "# HELP q4engine_kv_tier_pending_bytes Serialized bytes reserved by pending writes.\n"
       << "# TYPE q4engine_kv_tier_pending_bytes gauge\n"
       << "q4engine_kv_tier_pending_bytes " << kv.pending_bytes << "\n"
       << "# HELP q4engine_kv_tier_tail_index_bytes Estimated bytes occupied by tail lookup hints.\n"
       << "# TYPE q4engine_kv_tier_tail_index_bytes gauge\n"
       << "q4engine_kv_tier_tail_index_bytes " << kv.tail_index_bytes << "\n"
       << "# HELP q4engine_kv_tier_tail_index_evictions_total Tail lookup hints evicted.\n"
       << "# TYPE q4engine_kv_tier_tail_index_evictions_total counter\n"
       << "q4engine_kv_tier_tail_index_evictions_total " << kv.tail_index_evictions << "\n"
       << "# HELP q4engine_kv_tier_write_through_completed_total Total async write-through operations completed.\n"
       << "# TYPE q4engine_kv_tier_write_through_completed_total counter\n"
       << "q4engine_kv_tier_write_through_completed_total " << kv.write_through_completed << "\n"
       << "# HELP q4engine_kv_tier_write_through_dropped_total Total async write-through operations dropped.\n"
       << "# TYPE q4engine_kv_tier_write_through_dropped_total counter\n"
       << "q4engine_kv_tier_write_through_dropped_total " << kv.write_through_dropped << "\n"
       << "# HELP q4engine_kv_tier_write_through_bytes_total Total bytes written through asynchronously.\n"
       << "# TYPE q4engine_kv_tier_write_through_bytes_total counter\n"
       << "q4engine_kv_tier_write_through_bytes_total " << kv.write_through_bytes << "\n";
}

class IEngineBackend {
public:
    using TokenCallback = std::function<bool(const GenerationToken&)>;

    virtual ~IEngineBackend() = default;
    virtual const BackendConfig& config() const noexcept = 0;
    virtual const ModelSpec& model_spec() const noexcept {
        static const ModelSpec kDefault = ModelSpec::qwen4_35b_a3b_fp8();
        return kDefault;
    }
    virtual size_t vocab_size() const noexcept { return model_spec().vocab_size; }
    virtual std::vector<int32_t> default_stop_token_ids() const {
        return model_spec().eos_token_ids;
    }
    virtual bool is_dry_run() const noexcept = 0;
    virtual bool is_ready() const noexcept = 0;
    virtual BudgetSnapshot budget() const = 0;
    virtual BackendMetrics metrics() const = 0;
    virtual GenerationSummary generate(const GenerationRequest& req,
                                       const TokenCallback& on_token = {}) = 0;
    virtual void reset_session_cache() = 0;

    // Some weight placements are fixed after startup. Other backends can use
    // their registered, model-specific budget estimator.
    virtual std::optional<BudgetSnapshot> resident_budget(const BackendConfig&) const {
        return std::nullopt;
    }
    // Called only after draining all users, including metrics readers. Keep the
    // resident weights. On failure restore the previous runtime or fail closed.
    virtual void reconfigure(const BackendConfig&) {
        throw std::invalid_argument("This backend requires a restart");
    }

    // Optional model-agnostic stage micro-profiling interface.
    virtual void set_stage_profile_enabled(bool /*enabled*/) {}
    virtual void reset_stage_profile() {}
    virtual std::optional<GenericStageProfileReport> generic_stage_profile_report() const {
        return std::nullopt;
    }

    // Optional model-specific Prometheus metrics appended to /metrics.
    virtual std::string extra_prometheus_metrics() const { return {}; }
};

// A single Hy4.1 request can use at most the resolved KV pool, even when
// the model supports a longer context. Other sessions may temporarily share it.
inline size_t hy41_serving_context_limit(const IEngineBackend& backend) {
    const auto& spec = backend.model_spec();
    const size_t limit = std::min({spec.max_position_embeddings,
                                   spec.session_geometry.max_context_tokens,
                                   backend.config().max_seq_len});
    const size_t page_tokens = spec.session_geometry.page_tokens;
    const size_t pages = backend.budget().max_kv_pages;
    return page_tokens && pages > limit / page_tokens ? limit : pages * page_tokens;
}

template <typename Request>
inline void check_serve_prompt(const IEngineBackend& backend, const Request& req,
                               size_t prompt_tokens, std::optional<double> tokenize_ms = {}) {
    req.log_prompt_tokens = prompt_tokens;
    if (req.progress) req.progress->tokenized(prompt_tokens, tokenize_ms);
    if (backend.model_spec().arch != ModelArchitecture::Hy41Flash) return;
    const size_t limit = hy41_serving_context_limit(backend);
    if (prompt_tokens > limit || req.max_tokens > limit - prompt_tokens) {
        throw std::invalid_argument(
            "Context length exceeded. The server supports up to " + std::to_string(limit) +
            " tokens. The prompt uses " + std::to_string(prompt_tokens) +
            " tokens and max_tokens is " + std::to_string(req.max_tokens) +
            ". Shorten the prompt or reduce max_tokens.");
    }
}

// Count tokens at the backend callback, before the tokenizer can merge pieces
// into a single SSE event. The final result accounts for interrupted delivery.
inline GenerationSummary generate_for_server(
    IEngineBackend& backend, GenerationRequest& req,
    const std::shared_ptr<RequestProgress>& progress,
    const IEngineBackend::TokenCallback& callback,
    const std::function<bool()>& on_generated_token = {}) {
    if (!progress && !on_generated_token) return backend.generate(req, callback);
    req.progress = progress;
    if (progress) progress->submitted();
    return backend.generate(req, [&](const GenerationToken& token) {
        if (progress) progress->token();
        if (on_generated_token && !on_generated_token()) return false;
        return !callback || callback(token);
    });
}

// Deterministic CPU-only backend simulating exact WeightBudget + SessionPool +
// Scheduler + MtpController behavior with zero GPU/CUDA calls.
class DryRunBackend final : public IEngineBackend {
public:
    explicit DryRunBackend(BackendConfig cfg = {})
        : DryRunBackend(cfg, resolve_model_spec(cfg.model_dir, cfg.architecture)) {}

    DryRunBackend(BackendConfig cfg, ModelSpec spec)
        : cfg_(std::move(cfg)),
          spec_(std::move(spec)),
          budget_(compute_budget_snapshot(cfg_, spec_)) {
        cfg_.max_kv_pages = budget_.max_kv_pages;
        pool_ = std::make_unique<SessionPool>(make_pool_config(cfg_, spec_));
        scheduler_ = Scheduler(make_scheduler_config(cfg_, spec_));
        if (cfg_.mtp_depth > kMaxMtpDepth) {
            throw std::invalid_argument(
                "mtp_depth must be in [0, " + std::to_string(kMaxMtpDepth) + "]");
        }
        if (cfg_.dflash_enabled() && cfg_.mtp_depth > 0) {
            throw std::invalid_argument(
                "dflash_model_dir and mtp_depth > 0 are mutually exclusive");
        }
        if (cfg_.dflash_enabled() && (cfg_.dflash_block_size < 2 || cfg_.dflash_block_size > 16)) {
            throw std::invalid_argument("dflash_block_size must be in [2, 16]");
        }
        metrics_.budget = budget_;
        metrics_.kv_tier_stats.enabled = cfg_.kv_tier.enabled();
        metrics_.kv_tier_stats.l2.kind = kv_tier::TierKind::L2HostRam;
        metrics_.kv_tier_stats.l2.enabled = cfg_.kv_tier.l2_capacity_bytes() > 0;
        metrics_.kv_tier_stats.l2.capacity_bytes = cfg_.kv_tier.l2_capacity_bytes();
        metrics_.kv_tier_stats.l3.kind = kv_tier::TierKind::L3LocalSsd;
        metrics_.kv_tier_stats.l4.kind = kv_tier::TierKind::L4RemoteLan;
        metrics_.kv_tier_stats.l4.enabled = !cfg_.kv_tier.l4_endpoint.empty();
    }

    const BackendConfig& config() const noexcept override { return cfg_; }
    const ModelSpec& model_spec() const noexcept override { return spec_; }
    bool is_dry_run() const noexcept override { return true; }
    bool is_ready() const noexcept override { return true; }
    BudgetSnapshot budget() const override { return budget_; }

    BackendMetrics metrics() const override {
        std::lock_guard<std::mutex> lock(mu_);
        BackendMetrics out = metrics_;
        out.session_stats = pool_->stats();
        out.session_capacity = pool_->capacity_snapshot();
        out.scheduler_stats = scheduler_.stats();
        out.budget = budget_;
        out.kv_tier_stats.enabled = cfg_.kv_tier.enabled();
        out.kv_tier_stats.l2.kind = kv_tier::TierKind::L2HostRam;
        out.kv_tier_stats.l2.enabled = cfg_.kv_tier.l2_capacity_bytes() > 0;
        out.kv_tier_stats.l2.capacity_bytes = cfg_.kv_tier.l2_capacity_bytes();
        out.kv_tier_stats.l3.kind = kv_tier::TierKind::L3LocalSsd;
        out.kv_tier_stats.l4.kind = kv_tier::TierKind::L4RemoteLan;
        out.kv_tier_stats.l4.enabled = !cfg_.kv_tier.l4_endpoint.empty();
        return out;
    }

    void reconfigure(const BackendConfig& next) override {
        DryRunBackend replacement(next, spec_);
        std::scoped_lock lock(generation_mu_, mu_);
        cfg_ = std::move(replacement.cfg_);
        budget_ = replacement.budget_;
        pool_ = std::move(replacement.pool_);
        scheduler_ = std::move(replacement.scheduler_);
        last_session_id_ = kInvalidSession;
        metrics_.budget = budget_;
    }

    void reset_session_cache() override {
        std::lock_guard<std::mutex> generation_lock(generation_mu_);
        std::lock_guard<std::mutex> lock(mu_);
        pool_ = std::make_unique<SessionPool>(make_pool_config(cfg_, spec_));
        scheduler_ = Scheduler(make_scheduler_config(cfg_, spec_));
        last_session_id_ = kInvalidSession;
        metrics_ = BackendMetrics{};
        metrics_.budget = budget_;
        metrics_.kv_tier_stats.enabled = cfg_.kv_tier.enabled();
        metrics_.kv_tier_stats.l2.kind = kv_tier::TierKind::L2HostRam;
        metrics_.kv_tier_stats.l2.enabled = cfg_.kv_tier.l2_capacity_bytes() > 0;
        metrics_.kv_tier_stats.l2.capacity_bytes = cfg_.kv_tier.l2_capacity_bytes();
        metrics_.kv_tier_stats.l3.kind = kv_tier::TierKind::L3LocalSsd;
        metrics_.kv_tier_stats.l4.kind = kv_tier::TierKind::L4RemoteLan;
        metrics_.kv_tier_stats.l4.enabled = !cfg_.kv_tier.l4_endpoint.empty();
    }

    // Deterministic batch decode simulation helper for bench sweeps (runs Scheduler +
    // CUDA Graph bucket selection for B concurrent active decode sequences).
    struct BatchSweepResult {
        size_t batch_size = 0;
        size_t decode_steps = 0;
        size_t total_decode_tokens = 0;
        size_t cuda_graph_bucket = 0;
        uint64_t bucket_hits = 0;
        double simulated_ttft_ms = 0.0;
        double simulated_tpot_ms = 0.0;
        double tokens_per_sec = 0.0;
    };

    BatchSweepResult simulate_decode_batch(size_t batch_size,
                                           size_t decode_steps,
                                           size_t prompt_len = 128) {
        std::lock_guard<std::mutex> lock(mu_);
        BatchSweepResult res{};
        res.batch_size = batch_size;
        res.decode_steps = decode_steps;
        if (batch_size == 0 || decode_steps == 0) {
            return res;
        }
        Scheduler local_sched(make_scheduler_config(cfg_, spec_));
        std::vector<int32_t> prompt(std::max<size_t>(1, prompt_len), 11);
        for (size_t i = 0; i < batch_size; ++i) {
            // Mark prompt as already prefilled so every step is a pure decode step.
            const uint64_t rid = next_req_id_++;
            local_sched.enqueue(rid,
                                static_cast<SessionId>(i + 1),
                                prompt,
                                decode_steps,
                                prompt.size(),
                                cfg_.speculation_enabled ? cfg_.mtp_depth : 0);
        }
        ScheduleOutput step_out;
        for (size_t s = 0; s < decode_steps; ++s) {
            local_sched.schedule_step(step_out);
            if (step_out.items.empty()) break;
            if (step_out.cuda_graph_bucket != 0) {
                res.cuda_graph_bucket = step_out.cuda_graph_bucket;
                ++res.bucket_hits;
            }
            record_graph_bucket_locked(step_out.cuda_graph_bucket);
            ++metrics_.scheduler_steps_total;
            for (const auto& item : step_out.items) {
                local_sched.on_step_complete(item.request_id, item.num_tokens, item.num_tokens, false);
                res.total_decode_tokens += item.num_tokens;
                metrics_.decode_tokens_total += item.num_tokens;
            }
        }
        // Conservative SM120 analytic cost model (dry-run only, clearly marked simulated).
        res.simulated_tpot_ms = 2.8 + 0.19 * static_cast<double>(batch_size);
        res.simulated_ttft_ms = 6.0 + 0.012 * static_cast<double>(prompt_len);
        const double total_s = (res.simulated_tpot_ms * static_cast<double>(decode_steps)) / 1000.0;
        res.tokens_per_sec = total_s > 0.0 ? static_cast<double>(res.total_decode_tokens) / total_s : 0.0;
        return res;
    }

    GenerationSummary generate(const GenerationRequest& req,
                               const TokenCallback& on_token = {}) override {
        const auto t0 = std::chrono::steady_clock::now();
        if (req.prompt_ids.empty()) {
            throw std::invalid_argument("GenerationRequest::prompt_ids must not be empty");
        }
        if (req.mtp_depth > kMaxMtpDepth) {
            throw std::invalid_argument(
                "GenerationRequest::mtp_depth must be in [0, " + std::to_string(kMaxMtpDepth) + "]");
        }

        const uint64_t cfg_hash = req.config_hash != 0 ? req.config_hash : cfg_.config_hash;

        // A single generation owns the scheduler and session pool until cleanup.
        // While running user code, allow metrics() to inspect a consistent snapshot.
        std::lock_guard<std::mutex> generation_lock(generation_mu_);
        std::unique_lock<std::mutex> lock(mu_);
        auto invoke_callback = [&lock](const auto& callback, const auto&... args) {
            struct Relock {
                std::unique_lock<std::mutex>& lock;
                ~Relock() { lock.lock(); }
            };
            lock.unlock();
            Relock relock{lock};
            return callback(args...);
        };
        auto cancelled = [&] { return req.is_cancelled && invoke_callback(req.is_cancelled); };
        const uint64_t rid = req.request_id != 0 ? req.request_id : next_req_id_++;
        ++metrics_.requests_total;
        ++metrics_.requests_active;

        struct ActiveGuard {
            uint64_t& active;
            ~ActiveGuard() {
                if (active > 0) --active;
            }
        } guard{metrics_.requests_active};

        GenerationSummary summary{};
        summary.request_id = rid;
        summary.prompt_tokens = req.prompt_ids.size();
        if (req.progress) {
            summary.queue_wait_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        if (cancelled()) {
            summary.finish_reason = "cancelled";
            return summary;
        }

        const SessionId preferred =
            req.session_id != kInvalidSession ? req.session_id : last_session_id_;
        const PrefixMatch match = pool_->lookup_prefix(req.prompt_ids, cfg_hash, preferred);

        summary.prefix_match_kind = match.kind;
        summary.prefix_matched_tokens = match.matched_tokens;
        summary.prefill_recompute_tokens = match.recompute_tokens;
        summary.aligned_vllm_recompute_tokens = match.aligned_vllm_recompute_tokens;
        summary.resident_tail_saved_tokens = match.resident_tail_saved_tokens;
        trace_admission(req, summary);

        metrics_.prompt_tokens_total += summary.prompt_tokens;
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

        // Dry-run only commits prompt tokens. A complete resident hit can borrow
        // the original session without copying its tokens or allocating a state.
        const bool reuse = match.kind == PrefixMatchKind::ExactResidentTail &&
                           match.matched_tokens == req.prompt_ids.size();
        const SessionId sid = reuse ? match.source_session : pool_->create_session(cfg_hash);
        if (sid == kInvalidSession) {
            throw std::runtime_error("DryRunBackend: failed to create session");
        }
        summary.session_id = sid;

        // Cancellation and exceptions must both release the scheduler entry
        // and all private session resources, including an attached prefix.
        struct SessionGuard {
            SessionPool& pool;
            Scheduler& scheduler;
            SessionId sid;
            uint64_t rid;
            bool keep = false;
            bool enqueued = false;
            ~SessionGuard() {
                if (enqueued) scheduler.cancel(rid);
                if (keep) pool.set_active(sid, false);
                else pool.destroy_session(sid);
            }
        } session{*pool_, scheduler_, sid, rid, reuse};
        pool_->set_active(sid, true);

        std::string pool_err;
        if (!reuse && match.matched_tokens > 0) {
            if (!pool_->attach_prefix(sid, match, req.prompt_ids, &pool_err)) {
                throw std::runtime_error("DryRunBackend: attach_prefix failed: " + pool_err);
            }
        }

        // Schedule chunked prefill + decode via Scheduler.
        const size_t precomputed = match.matched_tokens;
        if (!reuse && req.prompt_ids.size() <= cfg_.max_seq_len &&
            req.max_tokens <= cfg_.max_seq_len - req.prompt_ids.size()) {
            if (!pool_->prepare_write(sid, req.prompt_ids.size(), &pool_err).has_value()) {
                throw std::runtime_error("DryRunBackend: prepare_write failed: " + pool_err);
            }
        }

        const uint64_t seed_mix = compute_prompt_seed(req);
        const size_t mtp_depth = cfg_.speculation_enabled ? req.mtp_depth : 0;
        MtpController mtp(mtp_depth, cfg_.max_seq_len);
        mtp.reset(req.prompt_ids.size());

        ScheduleOutput step_out;
        size_t emitted = 0;
        bool prefill_done = precomputed >= req.prompt_ids.size();
        bool client_cancelled = false;
        bool hit_eos = false;

        if (req.max_tokens > 0 || !prefill_done) {
            const ScheduleStatus st = scheduler_.enqueue(
                rid, sid, req.prompt_ids, req.max_tokens, precomputed, mtp_depth,
                RequestPriority::Normal, 0, req.progress);
            if (st != ScheduleStatus::Ok) {
                throw std::runtime_error("DryRunBackend: scheduler enqueue rejected request");
            }
            session.enqueued = true;
        }

        while (emitted < req.max_tokens || !prefill_done) {
            if (cancelled()) {
                client_cancelled = true;
                break;
            }
            scheduler_.schedule_step(step_out);
            if (step_out.items.empty()) {
                throw std::runtime_error("DryRunBackend: scheduler made no progress");
            }

            ++summary.scheduler_steps;
            ++metrics_.scheduler_steps_total;
            summary.last_cuda_graph_bucket = step_out.cuda_graph_bucket;
            record_graph_bucket_locked(step_out.cuda_graph_bucket);

            for (const auto& item : step_out.items) {
                if (item.request_id != rid) continue;
                if (item.is_prefill) {
                    metrics_.prefill_tokens_total += item.num_tokens;
                    const bool done_after_prefill =
                        (req.max_tokens == 0 && item.is_last_prefill_chunk);
                    scheduler_.on_step_complete(rid, item.num_tokens, 0, done_after_prefill);
                    if (item.is_last_prefill_chunk) {
                        prefill_done = true;
                    }
                    continue;
                }

                // Decode step (with optional DFlash2 or MTP depth 0..kMaxMtpDepth simulation).
                const size_t remaining = req.max_tokens - emitted;
                const size_t dflash_draft_cap =
                    cfg_.speculation_enabled && cfg_.dflash_enabled() && cfg_.dflash_block_size > 1
                        ? (cfg_.dflash_block_size - 1u)
                        : 0u;
                const size_t dflash_draft_count =
                    std::min(dflash_draft_cap, remaining > 0 ? remaining - 1u : 0u);
                const size_t draft_count = std::min(mtp_depth, remaining > 0 ? remaining - 1 : 0);

                if (dflash_draft_count > 0) {
                    const size_t accepted = (summary.scheduler_steps % 3 == 0 && dflash_draft_count > 1)
                                                ? (dflash_draft_count - 1u)
                                                : dflash_draft_count;
                    const size_t rejected = dflash_draft_count - accepted;
                    summary.dflash_drafted_tokens += dflash_draft_count;
                    summary.dflash_accepted_tokens += accepted;
                    summary.dflash_verify_steps += 1u;
                    summary.mtp_drafted_tokens += dflash_draft_count;
                    summary.mtp_accepted_tokens += accepted;
                    summary.mtp_rejected_tokens += rejected;
                    trace_verification(req, summary);
                    metrics_.dflash_drafted_tokens_total += dflash_draft_count;
                    metrics_.dflash_accepted_tokens_total += accepted;
                    metrics_.dflash_verify_steps_total += 1u;
                    metrics_.mtp_drafted_tokens_total += dflash_draft_count;
                    metrics_.mtp_accepted_tokens_total += accepted;
                    metrics_.mtp_rejected_tokens_total += rejected;

                    size_t committed_this_step = 0;
                    const size_t n_commit = accepted + 1u;
                    for (size_t i = 0; i < n_commit && emitted < req.max_tokens; ++i) {
                        const int32_t tok_id =
                            sample_deterministic_token(seed_mix, emitted, req, spec_.vocab_size);
                        const bool from_draft = i < accepted;
                        const bool tok_is_eos =
                            is_generation_stop_token(req, tok_id, spec_.eos_token_ids);
                        GenerationToken gt{};
                        gt.token_id = tok_id;
                        gt.text = deterministic_token_piece(tok_id, emitted);
                        gt.step_index = emitted;
                        gt.position = req.prompt_ids.size() + emitted;
                        gt.from_mtp_draft = from_draft;
                        gt.is_eos = tok_is_eos;

                        summary.output_ids.push_back(tok_id);
                        summary.text += gt.text;
                        ++emitted;
                        ++committed_this_step;
                        if (on_token && !invoke_callback(on_token, gt)) {
                            client_cancelled = true;
                            break;
                        }
                        if (tok_is_eos) {
                            hit_eos = true;
                            break;
                        }
                    }
                    metrics_.decode_tokens_total += committed_this_step;
                    scheduler_.on_step_complete(
                        rid,
                        committed_this_step,
                        committed_this_step,
                        client_cancelled || hit_eos || emitted >= req.max_tokens);
                } else if (draft_count > 0 && mtp.begin_draft()) {
                    std::vector<int32_t> targets;
                    targets.reserve(draft_count);
                    struct ScratchSlots {
                        SessionPool& pool;
                        std::array<StateSlotId, kMaxMtpDepth> slots{};
                        size_t count = 0;
                        void clear() {
                            while (count) pool.release_scratch_state_slot(slots[--count]);
                        }
                        ~ScratchSlots() { clear(); }
                    } scratch{*pool_};
                    for (size_t d = 0; d < draft_count; ++d) {
                        const int32_t target_tok =
                            sample_deterministic_token(seed_mix, emitted + d, req, spec_.vocab_size);
                        // Deterministic mismatch on last draft of every 3rd step to exercise rollback.
                        const bool force_mismatch =
                            (d + 1 == draft_count) && ((summary.scheduler_steps % 3) == 0);
                        const int32_t draft_tok =
                            force_mismatch
                                ? ((target_tok + 1) % static_cast<int32_t>(std::max<size_t>(spec_.vocab_size, 1)))
                                : target_tok;
                        StateSlotId slot = pool_->allocate_scratch_state_slot();
                        if (slot != kInvalidStateSlot) scratch.slots[scratch.count++] = slot;
                        mtp.push_draft_token(draft_tok, slot);
                        targets.push_back(target_tok);
                    }
                    mtp.begin_verify();
                    const int32_t bonus_tok =
                        sample_deterministic_token(seed_mix, emitted + draft_count, req, spec_.vocab_size);
                    auto vr = mtp.resolve_verify(targets, bonus_tok);
                    scratch.clear();
                    if (!vr.has_value()) {
                        throw std::runtime_error("DryRunBackend: MTP verify failed");
                    }
                    summary.mtp_drafted_tokens += vr->drafted;
                    summary.mtp_accepted_tokens += vr->accepted;
                    summary.mtp_rejected_tokens += vr->rejected;
                    trace_verification(req, summary);
                    metrics_.mtp_drafted_tokens_total += vr->drafted;
                    metrics_.mtp_accepted_tokens_total += vr->accepted;
                    metrics_.mtp_rejected_tokens_total += vr->rejected;

                    size_t committed_this_step = 0;
                    for (size_t i = 0; i < vr->committed_tokens.size() && emitted < req.max_tokens; ++i) {
                        const int32_t tok_id = vr->committed_tokens[i];
                        const bool from_draft = i < vr->accepted;
                        const bool tok_is_eos =
                            is_generation_stop_token(req, tok_id, spec_.eos_token_ids);
                        GenerationToken gt{};
                        gt.token_id = tok_id;
                        gt.text = deterministic_token_piece(tok_id, emitted);
                        gt.step_index = emitted;
                        gt.position = req.prompt_ids.size() + emitted;
                        gt.from_mtp_draft = from_draft;
                        gt.is_eos = tok_is_eos;

                        summary.output_ids.push_back(tok_id);
                        summary.text += gt.text;
                        ++emitted;
                        ++committed_this_step;
                        if (on_token && !invoke_callback(on_token, gt)) {
                            client_cancelled = true;
                            break;
                        }
                        if (tok_is_eos) {
                            hit_eos = true;
                            break;
                        }
                    }
                    metrics_.decode_tokens_total += committed_this_step;
                    scheduler_.on_step_complete(
                        rid,
                        committed_this_step,
                        committed_this_step,
                        client_cancelled || hit_eos || emitted >= req.max_tokens);
                } else {
                    const int32_t tok_id =
                        sample_deterministic_token(seed_mix, emitted, req, spec_.vocab_size);
                    const bool tok_is_eos =
                        is_generation_stop_token(req, tok_id, spec_.eos_token_ids);
                    GenerationToken gt{};
                    gt.token_id = tok_id;
                    gt.text = deterministic_token_piece(tok_id, emitted);
                    gt.step_index = emitted;
                    gt.position = req.prompt_ids.size() + emitted;
                    gt.from_mtp_draft = false;
                    gt.is_eos = tok_is_eos;

                    summary.output_ids.push_back(tok_id);
                    summary.text += gt.text;
                    ++emitted;
                    ++metrics_.decode_tokens_total;
                    if (on_token && !invoke_callback(on_token, gt)) {
                        client_cancelled = true;
                    } else if (tok_is_eos) {
                        hit_eos = true;
                    }
                    scheduler_.on_step_complete(
                        rid, 1, 1, client_cancelled || hit_eos || emitted >= req.max_tokens);
                }
            }
            if (client_cancelled || hit_eos) break;
        }

        // The final step and a prefill-only full hit have no next scheduler poll.
        if (!client_cancelled && cancelled()) client_cancelled = true;
        summary.completion_tokens = summary.output_ids.size();
        summary.finish_reason = client_cancelled ? "cancelled" : (hit_eos ? "stop" : "length");
        metrics_.completion_tokens_total += summary.completion_tokens;

        if (req.commit_to_cache && !client_cancelled) {
            // Full pages survive destroy_session in the prefix cache. Publish
            // only after successful generation, never during a partial prefill.
            if (req.prompt_ids.size() > precomputed) {
                const auto tail = std::span<const int32_t>(req.prompt_ids).subspan(precomputed);
                if (!pool_->commit_tokens(sid, tail, std::nullopt, &pool_err)) {
                    throw std::runtime_error("DryRunBackend: commit prompt failed: " + pool_err);
                }
            }
            // Keep session resident tail reusable for subsequent requests with matching prefix.
            last_session_id_ = sid;
            session.keep = true;
        }

        // Conservative SM120 analytic latency model (dry-run only).
        summary.simulated_ttft_ms =
            6.0 + 0.012 * static_cast<double>(summary.prefill_recompute_tokens);
        summary.simulated_tpot_ms = summary.completion_tokens > 0
                                        ? (2.99 / (1.0 + 0.35 * static_cast<double>(mtp_depth)))
                                        : 0.0;
        const auto t1 = std::chrono::steady_clock::now();
        summary.wall_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        return summary;
    }

private:
    static SessionPoolConfig make_pool_config(const BackendConfig& cfg,
                                              const ModelSpec& spec) {
        const SessionGeometrySpec& geom = spec.session_geometry;
        SessionPoolConfig pc{};
        pc.max_pages = std::max<size_t>(cfg.max_kv_pages, 16);
        pc.max_state_slots = geom.uses_resident_states
                                 ? std::max<size_t>(cfg.max_resident_states, 8)
                                 : 0;
        pc.page_tokens = geom.page_tokens;
        pc.compress_ratio = geom.compress_ratio;
        pc.max_context_tokens = std::max(geom.max_context_tokens, cfg.max_seq_len);
        pc.kv_page_bytes = geom.kv_page_bytes;
        pc.resident_state_bytes = geom.resident_state_bytes;
        pc.vllm_align_tokens = geom.vllm_align_tokens;
        pc.uses_resident_states = geom.uses_resident_states;
        pc.max_seq_len = std::min(cfg.max_seq_len, pc.max_context_tokens);
        pc.config_hash = cfg.config_hash;
        pc.enable_prefix_cache = true;
        pc.enable_resident_tail = true;
        pc.enable_checkpoints = geom.uses_resident_states;
        return pc;
    }

    static SchedulerConfig make_scheduler_config(const BackendConfig& cfg,
                                                 const ModelSpec& spec) {
        SchedulerConfig sc{};
        sc.allow_mixed_steps = cfg.enable_mixed_batch;
        sc.max_batch_size = std::max<size_t>(cfg.max_batch_size, 1);
        sc.max_batched_tokens = std::max<size_t>(cfg.max_batched_tokens, 64);
        sc.max_prefill_chunk = std::max<size_t>(cfg.max_prefill_chunk, 64);
        sc.max_prefill_chunk_with_decode = cfg.max_prefill_chunk_with_decode;
        sc.decode_steps_per_prefill_chunk = cfg.decode_steps_per_prefill_chunk;
        sc.decode_recent_grace_steps = cfg.decode_recent_grace_steps;
        sc.short_prefill_fast_tokens = cfg.short_prefill_fast_tokens;
        sc.short_prefill_first = cfg.short_prefill_first;
        sc.max_context_limit = std::max<size_t>(
            SessionGeometry::kMaxContextTokens, spec.session_geometry.max_context_tokens);
        sc.max_seq_len = std::min(cfg.max_seq_len, sc.max_context_limit);
        sc.mtp_depth = cfg.speculation_enabled ? std::min<size_t>(cfg.mtp_depth, kMaxMtpDepth) : 0;
        return sc;
    }

    static uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint64_t compute_prompt_seed(const GenerationRequest& req) noexcept {
        uint64_t h = SessionPool::hash_block(0x51464134ULL, req.config_hash, req.prompt_ids);
        if (req.seed.has_value()) {
            h ^= splitmix64(static_cast<uint64_t>(*req.seed));
        }
        return h;
    }

    static int32_t sample_deterministic_token(uint64_t prompt_seed,
                                              size_t step,
                                              const GenerationRequest& req,
                                              size_t vocab_size = kVocab) noexcept {
        uint64_t h = splitmix64(prompt_seed ^ (static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL));
        if (!req.greedy && req.temperature > 0.0) {
            const uint64_t temp_bits =
                static_cast<uint64_t>(std::llround(req.temperature * 1000.0));
            const uint64_t topk_bits = req.top_k > 0 ? static_cast<uint64_t>(req.top_k) : 0ULL;
            const uint64_t topp_bits =
                static_cast<uint64_t>(std::llround(req.top_p * 1000.0));
            h = splitmix64(h ^ (temp_bits << 16) ^ (topk_bits << 32) ^ topp_bits);
        }
        const size_t safe_vocab = std::max<size_t>(vocab_size, 2);
        // Keep generated IDs in a readable mid-vocab range (avoid special token 0).
        const uint64_t span = req.top_k > 0
                                  ? static_cast<uint64_t>(std::min<int64_t>(req.top_k, static_cast<int64_t>(safe_vocab - 1)))
                                  : static_cast<uint64_t>(safe_vocab - 1);
        return static_cast<int32_t>(1 + (h % std::max<uint64_t>(span, 1)));
    }

    void record_graph_bucket_locked(size_t bucket) {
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
        ++metrics_.eager_fallback_hits;
    }

    BackendConfig cfg_;
    ModelSpec spec_;
    BudgetSnapshot budget_;
    std::mutex generation_mu_;  // Held across callbacks, always acquired before mu_.
    mutable std::mutex mu_;
    std::unique_ptr<SessionPool> pool_;
    Scheduler scheduler_;
    BackendMetrics metrics_{};
    uint64_t next_req_id_ = 1;
    SessionId last_session_id_ = kInvalidSession;
};

// Compile-time optional CUDA backend factory hook.
// When built CPU-only, Q4_ENGINE_LINK_CUDA is undefined and create_engine_backend()
// cleanly returns DryRunBackend (when dry_run=true) or reports an error without hard-failing.
using CudaBackendFactory =
    std::unique_ptr<IEngineBackend> (*)(const BackendConfig& cfg, std::string* error);

namespace detail {
inline std::atomic<CudaBackendFactory>& cuda_backend_factory_slot() noexcept {
    static std::atomic<CudaBackendFactory> fn{nullptr};
    return fn;
}
} // namespace detail

inline CudaBackendFactory registered_cuda_backend_factory() noexcept {
    return detail::cuda_backend_factory_slot().load(std::memory_order_acquire);
}

inline void register_cuda_backend_factory(CudaBackendFactory fn) noexcept {
    detail::cuda_backend_factory_slot().store(fn, std::memory_order_release);
}

#ifdef Q4_ENGINE_LINK_CUDA
extern std::unique_ptr<IEngineBackend> create_cuda_engine_backend(
    const BackendConfig& cfg, std::string* error) __attribute__((weak));
#endif

inline std::unique_ptr<IEngineBackend> create_engine_backend(const BackendConfig& cfg,
                                                             std::string* error = nullptr) {
    const ModelSpec spec = resolve_model_spec(cfg.model_dir, cfg.architecture);
    if (cfg.dry_run) {
        return std::make_unique<DryRunBackend>(cfg, spec);
    }
    if (cfg.model_dir.empty()) {
        if (error != nullptr) {
            *error = "missing model directory: pass --model <dir> or set Q4_MODEL_DIR";
        }
        return nullptr;
    }
    if (auto desc = ModelBackendRegistry::instance().find(spec.arch);
        desc.has_value() && desc->create_cuda &&
        (spec.arch != ModelArchitecture::Qwen4Moe || registered_cuda_backend_factory() == nullptr)) {
        return desc->create_cuda(cfg, spec, error);
    }
    if (auto fn = registered_cuda_backend_factory(); fn != nullptr) {
        return fn(cfg, error);
    }
#ifdef Q4_ENGINE_LINK_CUDA
    if (spec.arch == ModelArchitecture::Qwen4Moe && create_cuda_engine_backend != nullptr) {
        return create_cuda_engine_backend(cfg, error);
    }
#endif
    if (error != nullptr) {
        if (spec.arch == ModelArchitecture::Qwen4Moe) {
            *error = "CUDA backend is not linked in this CPU-only build; pass --dry-run "
                     "or link with -DQ4_ENGINE_LINK_CUDA and a Q4Engine factory";
        } else {
            const auto names = ModelBackendRegistry::instance().registered_names();
            std::string reg_list;
            for (size_t i = 0; i < names.size(); ++i) {
                if (i > 0) reg_list += ", ";
                reg_list += names[i];
            }
            if (reg_list.empty()) reg_list = "(none)";
            *error = "no CUDA backend registered for architecture '" + spec.model_type +
                     "' (registered: " + reg_list +
                     "); pass --dry-run to simulate or register a plugin in ModelBackendRegistry";
        }
    }
    return nullptr;
}

inline std::string format_backend_metrics_prometheus(
    const BackendMetrics& bm,
    bool is_dry_run,
    std::optional<uint64_t> extra_graph_bucket_64_hits = std::nullopt,
    bool include_kv_page_aliases = true) {
    const size_t kv_total =
        bm.session_stats.max_pages > 0 ? bm.session_stats.max_pages : bm.budget.max_kv_pages;
    const size_t state_total = bm.session_stats.max_state_slots > 0
                                   ? bm.session_stats.max_state_slots
                                   : bm.budget.max_resident_states;
    std::ostringstream os;
    os << "# HELP q4engine_tokens_saved_by_tail_total Tokens saved vs 2176-aligned prefix recompute.\n"
       << "# TYPE q4engine_tokens_saved_by_tail_total counter\n"
       << "q4engine_tokens_saved_by_tail_total " << bm.total_tokens_saved_by_tail << "\n";
    if (include_kv_page_aliases) {
        os << "# HELP q4engine_kv_pages_used Currently used QSA KV pages.\n"
           << "# TYPE q4engine_kv_pages_used gauge\n"
           << "q4engine_kv_pages_used " << bm.session_stats.used_pages << "\n"
           << "# HELP q4engine_kv_pages_total Total QSA KV pages capacity.\n"
           << "# TYPE q4engine_kv_pages_total gauge\n"
           << "q4engine_kv_pages_total " << kv_total << "\n";
    }
    os << "# HELP q4engine_session_used_pages Currently used QSA KV pages.\n"
       << "# TYPE q4engine_session_used_pages gauge\n"
       << "q4engine_session_used_pages " << bm.session_stats.used_pages << "\n"
       << "# HELP q4engine_kv_pages_reclaimable_idle Idle cached QSA KV pages reclaimable via LRU.\n"
       << "# TYPE q4engine_kv_pages_reclaimable_idle gauge\n"
       << "q4engine_kv_pages_reclaimable_idle " << bm.session_capacity.reclaimable_idle_pages << "\n";
    if (include_kv_page_aliases) {
        os << "# HELP q4engine_resident_states_used Currently used resident GDN/Conv/PLE state slots.\n"
           << "# TYPE q4engine_resident_states_used gauge\n"
           << "q4engine_resident_states_used " << bm.session_stats.used_state_slots << "\n"
           << "# HELP q4engine_resident_states_total Total resident GDN/Conv/PLE state slots capacity.\n"
           << "# TYPE q4engine_resident_states_total gauge\n"
           << "q4engine_resident_states_total " << state_total << "\n";
    }
    os << "# HELP q4engine_session_used_state_slots Currently used resident GDN/Conv/PLE state slots.\n"
       << "# TYPE q4engine_session_used_state_slots gauge\n"
       << "q4engine_session_used_state_slots " << bm.session_stats.used_state_slots << "\n"
       << "# HELP q4engine_session_prefix_hits_total Total prefix/tail cache hits.\n"
       << "# TYPE q4engine_session_prefix_hits_total counter\n"
       << "q4engine_session_prefix_hits_total " << bm.session_stats.prefix_hits << "\n"
       << "# HELP q4engine_session_prefix_tokens_matched_total Total tokens matched from prefix/tail cache.\n"
       << "# TYPE q4engine_session_prefix_tokens_matched_total counter\n"
       << "q4engine_session_prefix_tokens_matched_total " << bm.session_stats.prefix_tokens_matched << "\n"
       << "# HELP q4engine_session_prefix_evictions_total Total prefix-cached KV pages evicted.\n"
       << "# TYPE q4engine_session_prefix_evictions_total counter\n"
       << "q4engine_session_prefix_evictions_total " << bm.session_stats.prefix_evictions << "\n"
       << "# HELP q4engine_session_idle_state_evictions_total Total idle resident state slots evicted.\n"
       << "# TYPE q4engine_session_idle_state_evictions_total counter\n"
       << "q4engine_session_idle_state_evictions_total " << bm.session_stats.idle_state_evictions << "\n"
       << "# HELP q4engine_session_idle_page_evictions_total Total idle KV pages evicted.\n"
       << "# TYPE q4engine_session_idle_page_evictions_total counter\n"
       << "q4engine_session_idle_page_evictions_total " << bm.session_stats.idle_page_evictions << "\n"
       << "# HELP q4engine_admission_waiting_requests Requests waiting for backend admission.\n"
       << "# TYPE q4engine_admission_waiting_requests gauge\n"
       << "q4engine_admission_waiting_requests " << bm.admission_waiting_requests << "\n"
       << "# HELP q4engine_scheduler_waiting_requests Requests in the Prefill queue.\n"
       << "# TYPE q4engine_scheduler_waiting_requests gauge\n"
       << "q4engine_scheduler_waiting_requests " << bm.scheduler_stats.waiting_requests << "\n"
       << "# HELP q4engine_scheduler_active_requests Requests active in scheduler.\n"
       << "# TYPE q4engine_scheduler_active_requests gauge\n"
       << "q4engine_scheduler_active_requests " << bm.scheduler_stats.active_requests << "\n"
       << "# HELP q4engine_scheduler_steps_total Total scheduler steps executed.\n"
       << "# TYPE q4engine_scheduler_steps_total counter\n"
       << "q4engine_scheduler_steps_total " << bm.scheduler_steps_total << "\n"
       << "# HELP q4engine_mixed_batch_steps_total Total unified mixed prefill+decode steps executed.\n"
       << "# TYPE q4engine_mixed_batch_steps_total counter\n"
       << "q4engine_mixed_batch_steps_total " << bm.mixed_batch_steps_total << "\n"
       << "# HELP q4engine_mixed_batch_decode_tokens_total Total decode tokens executed in unified mixed steps.\n"
       << "# TYPE q4engine_mixed_batch_decode_tokens_total counter\n"
       << "q4engine_mixed_batch_decode_tokens_total " << bm.mixed_batch_decode_tokens_total << "\n"
       << "# HELP q4engine_mixed_batch_prefill_tokens_total Total prefill tokens executed in unified mixed steps.\n"
       << "# TYPE q4engine_mixed_batch_prefill_tokens_total counter\n"
       << "q4engine_mixed_batch_prefill_tokens_total " << bm.mixed_batch_prefill_tokens_total << "\n"
       << "# HELP q4engine_tree_mtp_steps_total Total 2-branch tree MTP verify steps executed.\n"
       << "# TYPE q4engine_tree_mtp_steps_total counter\n"
       << "q4engine_tree_mtp_steps_total " << bm.tree_mtp_steps_total << "\n"
       << "# HELP q4engine_tree_mtp_branch_b_wins_total Total 2-branch tree MTP steps where branch B won.\n"
       << "# TYPE q4engine_tree_mtp_branch_b_wins_total counter\n"
       << "q4engine_tree_mtp_branch_b_wins_total " << bm.tree_mtp_branch_b_wins_total << "\n"
       << "# HELP q4engine_spec_tool_hits_total Total tool-template speculative draft hits.\n"
       << "# TYPE q4engine_spec_tool_hits_total counter\n"
       << "q4engine_spec_tool_hits_total " << bm.spec_tool_hits_total << "\n"
       << "# HELP q4engine_mixed_mtp_steps_total Total mixed-batch MTP verification steps executed.\n"
       << "# TYPE q4engine_mixed_mtp_steps_total counter\n"
       << "q4engine_mixed_mtp_steps_total " << bm.mixed_mtp_steps_total << "\n"
       << "# HELP q4engine_dflash_drafted_tokens_total Total DFlash2 speculative tokens drafted.\n"
       << "# TYPE q4engine_dflash_drafted_tokens_total counter\n"
       << "q4engine_dflash_drafted_tokens_total " << bm.dflash_drafted_tokens_total << "\n"
       << "# HELP q4engine_dflash_accepted_tokens_total Total DFlash2 speculative tokens accepted.\n"
       << "# TYPE q4engine_dflash_accepted_tokens_total counter\n"
       << "q4engine_dflash_accepted_tokens_total " << bm.dflash_accepted_tokens_total << "\n"
       << "# HELP q4engine_dflash_verify_steps_total Total DFlash2 verify steps executed.\n"
       << "# TYPE q4engine_dflash_verify_steps_total counter\n"
       << "q4engine_dflash_verify_steps_total " << bm.dflash_verify_steps_total << "\n"
       << "# HELP q4engine_scheduler_deadline_aging_promotions_total Total scheduler anti-starvation deadline aging promotions.\n"
       << "# TYPE q4engine_scheduler_deadline_aging_promotions_total counter\n"
       << "q4engine_scheduler_deadline_aging_promotions_total " << bm.scheduler_stats.deadline_aging_promotions << "\n"
       << "# HELP q4engine_scheduler_rejected_backpressure_total Total requests rejected by scheduler backpressure queue cap.\n"
       << "# TYPE q4engine_scheduler_rejected_backpressure_total counter\n"
       << "q4engine_scheduler_rejected_backpressure_total " << bm.scheduler_stats.total_rejected_backpressure << "\n"
       << "# HELP q4engine_scheduler_prefill_chunks_throttled_total Total prefill chunks throttled to protect active decode.\n"
       << "# TYPE q4engine_scheduler_prefill_chunks_throttled_total counter\n"
       << "q4engine_scheduler_prefill_chunks_throttled_total " << bm.scheduler_stats.prefill_chunks_throttled_for_decode << "\n"
       << "# HELP q4engine_scheduler_decode_cadence_deferrals_total Total prefill chunks deferred by decode-only cadence cooldown.\n"
       << "# TYPE q4engine_scheduler_decode_cadence_deferrals_total counter\n"
       << "q4engine_scheduler_decode_cadence_deferrals_total " << bm.scheduler_stats.decode_cadence_prefill_deferrals << "\n"
       << "# HELP q4engine_scheduler_short_prefill_fast_lane_hits_total Total short prefills scheduled via the fast lane.\n"
       << "# TYPE q4engine_scheduler_short_prefill_fast_lane_hits_total counter\n"
       << "q4engine_scheduler_short_prefill_fast_lane_hits_total " << bm.scheduler_stats.short_prefill_fast_lane_hits << "\n"
       << "# HELP q4engine_admission_prefix_coalesce_deferrals_total Total duplicate large cold prefills deferred for prefix coalescing.\n"
       << "# TYPE q4engine_admission_prefix_coalesce_deferrals_total counter\n"
       << "q4engine_admission_prefix_coalesce_deferrals_total " << bm.prefix_coalesce_deferrals << "\n"
       << "# HELP q4engine_admission_kv_watermark_deferrals_total Total large cold prefills deferred by KV admission watermark.\n"
       << "# TYPE q4engine_admission_kv_watermark_deferrals_total counter\n"
       << "q4engine_admission_kv_watermark_deferrals_total " << bm.kv_watermark_deferrals << "\n"
       << "# HELP q4engine_vram_budget_bytes Total planned VRAM budget in bytes.\n"
       << "# TYPE q4engine_vram_budget_bytes gauge\n"
       << "q4engine_vram_budget_bytes " << bm.budget.total_vram_bytes() << "\n"
       << "# HELP q4engine_dry_run Whether backend is running in dry-run simulation mode.\n"
       << "# TYPE q4engine_dry_run gauge\n"
       << "q4engine_dry_run " << (is_dry_run ? 1 : 0) << "\n";
    append_backend_progress_prometheus(os, bm);
    append_kv_tier_metrics_prometheus(os, bm.kv_tier_stats);
    os << "# HELP q4engine_cuda_graph_bucket_hits_total Total CUDA Graph replay hits by batch bucket.\n"
       << "# TYPE q4engine_cuda_graph_bucket_hits_total counter\n";
    for (size_t i = 0; i < kDefaultCudaGraphBuckets.size(); ++i) {
        os << "q4engine_cuda_graph_bucket_hits_total{bucket=\""
           << kDefaultCudaGraphBuckets[i] << "\"} "
           << bm.cuda_graph_bucket_hits[i] << "\n";
    }
    if (extra_graph_bucket_64_hits.has_value()) {
        os << "q4engine_cuda_graph_bucket_hits_total{bucket=\"64\"} "
           << *extra_graph_bucket_64_hits << "\n";
    }
    return os.str();
}

// Wire HttpServer OpenAI-compatible endpoints to an IEngineBackend instance.
inline void wire_serve_handlers(HttpServer& server, IEngineBackend& backend) {
    server.set_health_provider([&backend]() -> bool {
        return backend.is_ready();
    });

    server.set_completion_handler(
        [&server, &backend](const CompletionRequest& req,
                   const HttpServer::StreamCallback& on_delta) -> GenerationResult {
            GenerationRequest greq{};
            greq.prompt_ids = encode_text_prefix_preserving(req.prompt);
            check_serve_prompt(backend, req, greq.prompt_ids.size());
            greq.max_tokens = req.max_tokens;
            greq.temperature = req.sampling.temperature;
            greq.greedy = req.sampling.temperature <= 0.0;
            greq.top_k = req.sampling.top_k;
            greq.top_p = req.sampling.top_p;
            greq.repetition_penalty = req.sampling.repetition_penalty;
            greq.frequency_penalty = req.sampling.frequency_penalty;
            greq.presence_penalty = req.sampling.presence_penalty;
            greq.seed = req.sampling.seed;
            greq.mtp_depth = backend.config().mtp_depth;
            greq.is_cancelled = req.is_cancelled;

            GenerationSummary sum{};
            if (req.is_cancelled && req.is_cancelled()) {
                sum.prompt_tokens = greq.prompt_ids.size();
                sum.finish_reason = "cancelled";
            } else {
                sum = generate_for_server(
                    backend, greq, req.progress,
                    on_delta ? IEngineBackend::TokenCallback(
                                   [&req, &on_delta](const GenerationToken& tok) -> bool {
                                       if (req.is_cancelled && req.is_cancelled()) {
                                           return false;
                                       }
                                       return on_delta(tok.text);
                                   })
                             : (req.is_cancelled
                                    ? IEngineBackend::TokenCallback(
                                          [&req](const GenerationToken&) -> bool {
                                              return !req.is_cancelled();
                                          })
                                    : IEngineBackend::TokenCallback{}));
            }

            server.record_prefix_hits(
                static_cast<uint64_t>(sum.prefix_matched_tokens),
                sum.prefix_match_kind == PrefixMatchKind::ExactResidentTail ? 1ULL : 0ULL);
            server.record_mtp_stats(
                static_cast<uint64_t>(sum.mtp_accepted_tokens),
                static_cast<uint64_t>(sum.mtp_rejected_tokens));

            GenerationResult out{};
            out.id = "cmpl-" + std::to_string(sum.request_id);
            out.queue_wait_ms = sum.queue_wait_ms;
            out.text = std::move(sum.text);
            out.finish_reason = std::move(sum.finish_reason);
            out.prompt_tokens = sum.prompt_tokens;
            out.completion_tokens = sum.completion_tokens;
            return out;
        });

    server.set_chat_completion_handler(
        [&server, &backend](const ChatCompletionRequest& req,
                   const HttpServer::StreamCallback& on_delta) -> GenerationResult {
            std::string flattened;
            for (const auto& m : req.messages) {
                flattened += m.role;
                flattened += ": ";
                flattened += m.content;
                flattened += "\n";
            }
            GenerationRequest greq{};
            greq.prompt_ids = encode_text_prefix_preserving(flattened);
            check_serve_prompt(backend, req, greq.prompt_ids.size());
            greq.max_tokens = req.max_tokens;
            greq.temperature = req.sampling.temperature;
            greq.greedy = req.sampling.temperature <= 0.0;
            greq.top_k = req.sampling.top_k;
            greq.top_p = req.sampling.top_p;
            greq.repetition_penalty = req.sampling.repetition_penalty;
            greq.frequency_penalty = req.sampling.frequency_penalty;
            greq.presence_penalty = req.sampling.presence_penalty;
            greq.seed = req.sampling.seed;
            greq.mtp_depth = backend.config().mtp_depth;
            greq.is_cancelled = req.is_cancelled;

            GenerationSummary sum{};
            if (req.is_cancelled && req.is_cancelled()) {
                sum.prompt_tokens = greq.prompt_ids.size();
                sum.finish_reason = "cancelled";
            } else {
                sum = generate_for_server(
                    backend, greq, req.progress,
                    on_delta ? IEngineBackend::TokenCallback(
                                   [&req, &on_delta](const GenerationToken& tok) -> bool {
                                       if (req.is_cancelled && req.is_cancelled()) {
                                           return false;
                                       }
                                       return on_delta(tok.text);
                                   })
                             : (req.is_cancelled
                                    ? IEngineBackend::TokenCallback(
                                          [&req](const GenerationToken&) -> bool {
                                              return !req.is_cancelled();
                                          })
                                    : IEngineBackend::TokenCallback{}),
                    req.on_generated_token);
            }

            server.record_prefix_hits(
                static_cast<uint64_t>(sum.prefix_matched_tokens),
                sum.prefix_match_kind == PrefixMatchKind::ExactResidentTail ? 1ULL : 0ULL);
            server.record_mtp_stats(
                static_cast<uint64_t>(sum.mtp_accepted_tokens),
                static_cast<uint64_t>(sum.mtp_rejected_tokens));

            GenerationResult out{};
            out.id = "chatcmpl-" + std::to_string(sum.request_id);
            out.queue_wait_ms = sum.queue_wait_ms;
            out.text = std::move(sum.text);
            out.finish_reason = std::move(sum.finish_reason);
            out.prompt_tokens = sum.prompt_tokens;
            out.completion_tokens = sum.completion_tokens;
            return out;
        });

    server.set_metrics_provider([&server, &backend]() -> std::string {
        return server.format_metrics_prometheus() +
               format_backend_metrics_prometheus(backend.metrics(), backend.is_dry_run());
    });
}

} // namespace q4::engine
