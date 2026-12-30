#pragma once

#include "engine/apps/common_cli.hpp"
#include "engine/core/app_backend.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/stage_profiler.hpp"
#include "engine/tokenizer/tokenizer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4::engine::bench {

inline constexpr std::string_view kBenchVersion = Q4_PROJECT_VERSION;

inline constexpr std::array<std::pair<const char*, size_t>, 5> kCoreColdCases = {{
    {"4K", 4096},
    {"16K", 16384},
    {"32K", 32768},
    {"64K", 65536},
    {"128K", 131072},
}};

inline constexpr std::array<std::pair<const char*, size_t>, 3> kCoreIncCases = {{
    {"32K+512", 32768},
    {"128K+512", 131072},
    {"512K+512", 524288},
}};

enum class BenchMode {
    All,
    Cold,
    Incremental,
    Decode,
    MtpReal,
    HybridSpec,
    MultiConcurrencySoak,
    MixedTemp,
    Muse,
    Hy41,
    GptOss,
};

struct ColdCase {
    std::string name;
    size_t prompt_tokens = 0;
};

struct IncrementalCase {
    std::string name;
    size_t base_tokens = 0;
    size_t append_tokens = 0;
};

struct BenchOptions {
    std::optional<int64_t> seed;
    std::optional<size_t> repeat;
    std::optional<size_t> warmup;
    BenchMode mode = BenchMode::All;
    bool dry_run = false;
    bool json = false;
    bool profile_stages = false;
    bool allow_tie_mismatch = false;
    bool batches_explicit = false;
    bool model_dir_explicit = false;
    bool index_path_explicit = false;
    bool kv_cache_dtype_explicit = false;
    bool max_kv_pages_explicit = false;
    std::string kv_cache_dtype = "bf16";
    size_t mtp_depth = 0;
    std::string dflash_model_dir;
    bool dflash_model_dir_explicit = false;
    size_t dflash_block_size = 8;
    bool mode_requires_dflash = false;
    bool mixed_temperature = false;
    size_t decode_steps = 16;
    std::vector<size_t> batches = {1, 2, 4, 8, 16, 32};
    std::vector<size_t> cold_lens;
    std::vector<size_t> inc_history_lens;
    std::vector<size_t> inc_append_lens;
    std::vector<IncrementalCase> inc_cases;
    size_t prompt_len = 128;
    std::string prompt_preset = "synthetic"; // synthetic | real (for --mode muse)
    size_t warmup_steps = 4;
    double temperature = 0.0;
    double top_p = 1.0;
    int64_t top_k = -1;
    size_t max_kv_pages = kDefaultMaxKvPages;
    size_t max_resident_states = kDefaultMaxResidentStates;
    size_t scratch_bytes = kDefaultScratchArenaBytes;
    cli_common::KvTierCliOptions kv_tier;
    std::string model_dir;
    std::string index_path;
    std::string architecture;
    bool version = false;
    bool help = false;

    bool mixed_greedy_lane(size_t lane) const noexcept {
        return mixed_temperature && lane % 2 == 0;
    }
};

struct ColdEntry {
    std::string name;
    size_t prompt_tokens = 0;
    size_t recompute_tokens = 0;
    double tokens_per_sec = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    size_t cuda_graph_bucket = 0;
    bool simulated = true;
};

struct IncrementalEntry {
    std::string name;
    size_t base_tokens = 0;
    size_t append_tokens = 0;
    size_t matched_tokens = 0;
    size_t recompute_tokens = 0;
    size_t aligned_vllm_recompute_tokens = 0;
    size_t resident_tail_saved_tokens = 0;
    std::string prefix_match_kind;
    double tokens_per_sec = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double warm_ms = 0.0;
    size_t output_tokens = 0;
    uint64_t output_hash = 0;
    std::string finish_reason;
    size_t indexpool_score_rounds = 0;
    size_t scratch_peak_bytes = 0;
    size_t repeat_index = 0;
    bool simulated = true;
};

struct SkippedIncrementalEntry {
    std::string name;
    size_t base_tokens = 0;
    size_t append_tokens = 0;
    size_t required_pages = 0;
    size_t usable_pages = 0;
    std::string reason;
};

struct DecodeEntry {
    std::vector<uint64_t> output_hashes;
    size_t batch_size = 0;
    size_t decode_steps = 0;
    size_t total_decode_tokens = 0;
    double tokens_per_sec = 0.0;
    double per_req_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double ttft_ms = 0.0;
    double ttft_p50_ms = 0.0;
    double ttft_p95_ms = 0.0;
    double ttft_p99_ms = 0.0;
    double tpot_ms = 0.0;
    double tpot_p50_ms = 0.0;
    double tpot_p95_ms = 0.0;
    double tpot_p99_ms = 0.0;
    double wall_ms = 0.0;
    size_t cuda_graph_bucket = 0;
    uint64_t cuda_graph_bucket_hits = 0;
    size_t mtp_drafted = 0;
    size_t mtp_accepted = 0;
    double mtp_accept_rate = 0.0;
    bool simulated = true;
};

struct LabeledStageProfile {
    std::string label;
    GenericStageProfileReport report{};
};

// Model-agnostic RAII scope driving IEngineBackend's virtual stage profiling interface.
class StageProfileScope {
public:
    StageProfileScope(IEngineBackend& b, bool enable) : backend_(b) {
        if (enable && !backend_.is_dry_run()) {
            backend_.reset_stage_profile();
            backend_.set_stage_profile_enabled(true);
            active_ = true;
        }
    }

    ~StageProfileScope() {
        if (active_) {
            backend_.set_stage_profile_enabled(false);
            active_ = false;
        }
    }

    StageProfileScope(const StageProfileScope&) = delete;
    StageProfileScope& operator=(const StageProfileScope&) = delete;

    bool active() const noexcept { return active_; }

    std::optional<LabeledStageProfile> finish_labeled(std::string label) {
        if (!active_) {
            return std::nullopt;
        }
        backend_.set_stage_profile_enabled(false);
        active_ = false;
        auto rep = backend_.generic_stage_profile_report();
        if (!rep.has_value()) {
            return std::nullopt;
        }
        return LabeledStageProfile{std::move(label), std::move(*rep)};
    }

private:
    IEngineBackend& backend_;
    bool active_ = false;
};

struct BenchReport {
    std::string mode = "all";
    std::string model_label = "Qwen4-35B-A3B-FP8";
    bool dry_run = true;
    bool profile_stages = false;
    std::optional<size_t> repeat;
    size_t mtp_depth = 0;
    std::string dflash_model;
    size_t dflash_block_size = 8;
    std::string kv_cache_dtype = "bf16";
    size_t max_kv_pages = 0;
    size_t usable_kv_pages = 0;
    size_t page_tokens = 0;
    size_t scratch_bytes = 0;
    size_t inc_cases_configured = 0;
    BudgetSnapshot budget{};
    std::vector<ColdEntry> cold_prefill;
    std::vector<IncrementalEntry> incremental_prefill;
    std::vector<SkippedIncrementalEntry> skipped_incremental_prefill;
    std::vector<DecodeEntry> decode_sweep;
    LatencyPercentiles decode_ttft_percentiles{};
    LatencyPercentiles decode_tpot_percentiles{};
    std::array<uint64_t, kDefaultCudaGraphBuckets.size()> cuda_graph_bucket_hits{};
    uint64_t cuda_graph_bucket_64_hits = 0;
    cli_common::CompactGraphHits compact_hits{};
    uint64_t eager_fallback_hits = 0;
    size_t total_resident_tail_saved_tokens = 0;
    size_t total_aligned_vllm_recompute_tokens = 0;
    size_t total_recompute_tokens = 0;
    uint64_t total_simulated_requests = 0;
    std::vector<LabeledStageProfile> stage_profiles;
};

// FNV-1a over all emitted IDs, including the first token, in uint32 little-endian order.
constexpr uint64_t output_ids_fnv1a64(std::span<const int32_t> ids) noexcept {
    uint64_t hash = 14695981039346656037ULL;
    for (int32_t id : ids) {
        for (unsigned shift = 0; shift < 32; shift += 8) {
            hash ^= (static_cast<uint32_t>(id) >> shift) & 0xffu;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}
static_assert(output_ids_fnv1a64(std::array<int32_t, 2>{1, 248319}) == 0x4fb375f4ff16bdb3ULL);

void apply_common_backend_config(BackendConfig& bcfg, const BenchOptions& opts);
std::string_view mode_name(BenchMode m) noexcept;
std::string format_token_len(size_t tokens);
bool parse_token_len_arg(std::string_view raw, size_t& out, std::string& err, const char* flag);
bool parse_token_lens_csv(const char* raw,
                          std::vector<size_t>& out,
                          std::string& err,
                          const char* flag);
bool parse_inc_cases_csv(const char* raw, std::vector<IncrementalCase>& out, std::string& err);
std::vector<ColdCase> resolve_cold_cases(const BenchOptions& opts);
std::vector<IncrementalCase> resolve_incremental_cases(const BenchOptions& opts);
bool parse_batches_arg(const char* raw, std::vector<size_t>& out, std::string& err);
bool parse_bench_args(int argc, char** argv, BenchOptions& opts, std::string& err);
void print_usage(std::ostream& os);
void emit_bench_error(bool json_mode,
                      std::string_view code,
                      std::string_view message,
                      int exit_code,
                      bool show_usage = false);

std::vector<int32_t> make_synthetic_prompt(size_t count, int32_t seed);
size_t match_cuda_graph_bucket(size_t batch_size,
                               size_t max_batch_size,
                               size_t& out_index) noexcept;
size_t count_double_comma(std::string_view text) noexcept;
std::string decode_i32_tokens(const BpeTokenizer& tok, const std::vector<int32_t>& ids);
std::string sampling_parameter_json(double value);
std::string format_percentiles_json(const LatencyPercentiles& p);
void append_id_hashes_json(std::ostream& os,
                           const std::vector<uint64_t>& hashes,
                           const char* field = "output_ids_fnv1a64");
void append_run_config_json(std::ostream& os, size_t warmup_steps);
void append_stage_profiles_json(std::ostringstream& os,
                                bool profile_stages,
                                const std::vector<LabeledStageProfile>& profiles);
void append_stage_profiles_text(std::ostringstream& os,
                                bool profile_stages,
                                bool dry_run,
                                const std::vector<LabeledStageProfile>& profiles);

// Core suites (bench_suite_core.cpp)
BenchReport run_dry_run_bench(const BenchOptions& opts);
BenchReport run_live_bench(IEngineBackend& backend,
                           const BackendConfig& bcfg,
                           const BenchOptions& opts);
std::string format_report_json(const BenchReport& r, const BenchOptions& opts);
std::string format_report_text(const BenchReport& r);
bool run_multi_concurrency_soak_mode(const BenchOptions& opts,
                                     std::string& out_report,
                                     bool& out_passed,
                                     std::string& err);
bool run_mixed_temp_mode(const BenchOptions& opts,
                         std::string& out_report,
                         bool& out_passed,
                         std::string& err);

// Speculative suites (bench_suite_spec.cpp)
bool run_mtp_real_mode(const BenchOptions& opts,
                       std::string& out_report,
                       bool& out_passed,
                       std::string& err);
bool run_hybrid_spec_mode(const BenchOptions& opts,
                          std::string& out_report,
                          bool& out_passed,
                          std::string& err);

// Muse Glimmer suite (bench_suite_muse.cpp)
bool run_muse_mode(const BenchOptions& opts,
                   std::string& out_report,
                   bool& out_passed,
                   std::string& err);

// Hy4.1-flash-INT4 text + multimodal suite (bench_suite_hy41.cpp)
bool run_hy41_mode(const BenchOptions& opts,
                   std::string& out_report,
                   bool& out_passed,
                   std::string& err);

// gpt-oss MXFP4 MoE suite (bench_suite_gptoss.cpp)
bool run_gptoss_mode(const BenchOptions& opts,
                     std::string& out_report,
                     bool& out_passed,
                     std::string& err);

} // namespace q4::engine::bench
