#include "engine/apps/bench_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

namespace q4::engine::bench {

namespace {

std::string trim_trailing_ws(std::string s) {
    while (!s.empty() &&
           (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

} // namespace

void apply_common_backend_config(BackendConfig& bcfg, const BenchOptions& opts) {
    bcfg.model_dir = opts.model_dir;
    bcfg.index_path = opts.index_path;
    bcfg.architecture = opts.architecture;
    if (opts.kv_cache_dtype_explicit) {
        bcfg.kv_cache_dtype = opts.kv_cache_dtype;
    }
    cli_common::copy_kv_tier_cli_options(bcfg.kv_tier, opts.kv_tier);
    apply_kv_model_revision_from_env(bcfg.kv_tier);
}

std::string_view mode_name(BenchMode m) noexcept {
    switch (m) {
        case BenchMode::All: return "all";
        case BenchMode::Cold: return "cold";
        case BenchMode::Incremental: return "incremental";
        case BenchMode::Decode: return "decode";
        case BenchMode::MtpReal: return "mtp-real";
        case BenchMode::HybridSpec: return "hybrid-spec";
        case BenchMode::MultiConcurrencySoak: return "multi-concurrency-soak";
        case BenchMode::MixedTemp: return "mixed-temp";
        case BenchMode::Muse: return "muse";
        case BenchMode::Hy41: return "hy41";
        case BenchMode::GptOss: return "gptoss";
    }
    return "all";
}

std::string format_token_len(size_t tokens) {
    constexpr size_t kMiB = 1024ULL * 1024ULL;
    constexpr size_t kKiB = 1024ULL;
    if (tokens >= kMiB && tokens % kMiB == 0) {
        return std::to_string(tokens / kMiB) + "M";
    }
    if (tokens >= kKiB && tokens % kKiB == 0) {
        return std::to_string(tokens / kKiB) + "K";
    }
    return std::to_string(tokens);
}

bool parse_token_len_arg(std::string_view raw, size_t& out, std::string& err, const char* flag) {
    while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t')) {
        raw.remove_prefix(1);
    }
    while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t')) {
        raw.remove_suffix(1);
    }
    if (raw.empty()) {
        err = std::string("empty token length in ") + flag;
        return false;
    }
    size_t mult = 1;
    std::string_view digits = raw;
    const char last = raw.back();
    if (last == 'K' || last == 'k') {
        mult = 1024ULL;
        digits.remove_suffix(1);
    } else if (last == 'M' || last == 'm') {
        mult = 1024ULL * 1024ULL;
        digits.remove_suffix(1);
    }
    if (digits.empty()) {
        err = std::string("invalid token length in ") + flag + ": " + std::string(raw);
        return false;
    }
    std::string digits_str(digits);
    size_t base = 0;
    if (!cli_common::parse_size_arg(digits_str.c_str(), base, err, flag)) {
        return false;
    }
    if (base == 0) {
        err = std::string(flag) + " entries must be >= 1: " + std::string(raw);
        return false;
    }
    if (base > std::numeric_limits<size_t>::max() / mult) {
        err = std::string("token length overflow in ") + flag + ": " + std::string(raw);
        return false;
    }
    out = base * mult;
    return true;
}

bool parse_token_lens_csv(const char* raw,
                          std::vector<size_t>& out,
                          std::string& err,
                          const char* flag) {
    out.clear();
    if (raw == nullptr || raw[0] == '\0') {
        err = std::string("invalid ") + flag + ": must be a non-empty comma-separated list";
        return false;
    }
    const std::string_view csv(raw);
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string_view item = comma == std::string_view::npos
                                          ? csv.substr(pos)
                                          : csv.substr(pos, comma - pos);
        size_t val = 0;
        if (!parse_token_len_arg(item, val, err, flag)) {
            return false;
        }
        out.push_back(val);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) {
        err = std::string("invalid ") + flag + ": must not be empty";
        return false;
    }
    return true;
}

bool parse_inc_cases_csv(const char* raw, std::vector<IncrementalCase>& out, std::string& err) {
    out.clear();
    if (raw == nullptr || raw[0] == '\0') {
        err = "invalid --inc-cases: must be a non-empty comma-separated list of history+append pairs";
        return false;
    }
    const std::string_view csv(raw);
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
            err = std::string("empty entry in --inc-cases: ") + raw;
            return false;
        }
        const size_t plus = item.find('+');
        if (plus == std::string_view::npos || item.find('+', plus + 1) != std::string_view::npos) {
            err = std::string("invalid --inc-cases entry (expected history+append): ") +
                  std::string(item);
            return false;
        }
        size_t base_tokens = 0;
        size_t append_tokens = 0;
        if (!parse_token_len_arg(item.substr(0, plus), base_tokens, err, "--inc-cases") ||
            !parse_token_len_arg(item.substr(plus + 1), append_tokens, err, "--inc-cases")) {
            return false;
        }
        if (base_tokens > std::numeric_limits<size_t>::max() - append_tokens) {
            err = std::string("token length overflow in --inc-cases: ") + std::string(item);
            return false;
        }
        IncrementalCase c{};
        c.name = format_token_len(base_tokens) + "+" + format_token_len(append_tokens);
        c.base_tokens = base_tokens;
        c.append_tokens = append_tokens;
        out.push_back(std::move(c));
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) {
        err = "invalid --inc-cases: must not be empty";
        return false;
    }
    return true;
}

std::vector<ColdCase> resolve_cold_cases(const BenchOptions& opts) {
    std::vector<ColdCase> out;
    if (!opts.cold_lens.empty()) {
        out.reserve(opts.cold_lens.size());
        for (size_t len : opts.cold_lens) {
            out.push_back(ColdCase{format_token_len(len), len});
        }
        return out;
    }
    out.reserve(kCoreColdCases.size());
    for (const auto& c : kCoreColdCases) {
        out.push_back(ColdCase{c.first, c.second});
    }
    return out;
}

std::vector<IncrementalCase> resolve_incremental_cases(const BenchOptions& opts) {
    if (!opts.inc_cases.empty()) {
        return opts.inc_cases;
    }
    if (opts.inc_history_lens.empty() && opts.inc_append_lens.empty()) {
        std::vector<IncrementalCase> defaults;
        defaults.reserve(kCoreIncCases.size());
        for (const auto& c : kCoreIncCases) {
            defaults.push_back(IncrementalCase{c.first, c.second, 512u});
        }
        return defaults;
    }
    std::vector<size_t> histories = opts.inc_history_lens;
    if (histories.empty()) {
        histories = {32768u, 131072u, 524288u};
    }
    std::vector<size_t> appends = opts.inc_append_lens;
    if (appends.empty()) {
        appends = {512u};
    }
    std::vector<IncrementalCase> out;
    out.reserve(histories.size() * appends.size());
    for (size_t h : histories) {
        for (size_t a : appends) {
            out.push_back(IncrementalCase{
                format_token_len(h) + "+" + format_token_len(a), h, a});
        }
    }
    return out;
}

bool parse_batches_arg(const char* raw, std::vector<size_t>& out, std::string& err) {
    out.clear();
    if (raw == nullptr || raw[0] == '\0') {
        err = "invalid --batches: must be a non-empty comma-separated list of positive integers";
        return false;
    }
    const std::string_view csv(raw);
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
            err = std::string("empty entry in --batches: ") + raw;
            return false;
        }
        std::string item_str(item);
        size_t val = 0;
        if (!cli_common::parse_size_arg(item_str.c_str(), val, err, "--batches")) {
            return false;
        }
        if (val == 0) {
            err = std::string("--batches entries must be >= 1: ") + item_str;
            return false;
        }
        out.push_back(val);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) {
        err = "invalid --batches: must not be empty";
        return false;
    }
    return true;
}

bool parse_bench_args(int argc, char** argv, BenchOptions& opts, std::string& err) {
    using cli_common::consume_flag_value;
    using cli_common::parse_double_arg;
    using cli_common::parse_i64_arg;
    using cli_common::parse_size_arg;
    using cli_common::reject_inline_value;
    using cli_common::split_cli_arg;

    for (int i = 1; i < argc; ++i) {
        const auto split = split_cli_arg(argv[i]);
        const std::string_view arg = split.flag;
        auto need_val = [&]() -> const char* {
            return consume_flag_value(split, i, argc, argv, err);
        };

        if (arg == "-h" || arg == "--help") {
            if (!reject_inline_value(split, err)) return false;
            opts.help = true;
            return true;
        } else if (arg == "-V" || arg == "--version") {
            if (!reject_inline_value(split, err)) return false;
            opts.version = true;
        } else if (arg == "--dry-run") {
            if (!reject_inline_value(split, err)) return false;
            opts.dry_run = true;
        } else if (arg == "--json") {
            if (!reject_inline_value(split, err)) return false;
            opts.json = true;
        } else if (arg == "--profile-stages") {
            if (!reject_inline_value(split, err)) return false;
            opts.profile_stages = true;
        } else if (arg == "--allow-tie-mismatch") {
            if (!reject_inline_value(split, err)) return false;
            opts.allow_tie_mismatch = true;
        } else if (arg == "--mode") {
            const char* v = need_val();
            if (!v) return false;
            const std::string_view ms = v;
            opts.mode_requires_dflash = (ms == "dflash-real");
            if (ms == "all") opts.mode = BenchMode::All;
            else if (ms == "cold") opts.mode = BenchMode::Cold;
            else if (ms == "incremental") opts.mode = BenchMode::Incremental;
            else if (ms == "decode") opts.mode = BenchMode::Decode;
            else if (ms == "mtp-real" || ms == "dflash-real") opts.mode = BenchMode::MtpReal;
            else if (ms == "hybrid-spec") opts.mode = BenchMode::HybridSpec;
            else if (ms == "multi-concurrency-soak") opts.mode = BenchMode::MultiConcurrencySoak;
            else if (ms == "mixed-temp") opts.mode = BenchMode::MixedTemp;
            else if (ms == "muse") opts.mode = BenchMode::Muse;
            else if (ms == "hy41") opts.mode = BenchMode::Hy41;
            else if (ms == "gptoss") opts.mode = BenchMode::GptOss;
            else {
                err = "invalid --mode: " + std::string(ms) +
                      " (expected all|cold|incremental|decode|mtp-real|dflash-real|hybrid-spec|multi-concurrency-soak|mixed-temp|muse|hy41|gptoss)";
                return false;
            }
        } else if (arg == "--mtp-depth") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.mtp_depth, err, "--mtp-depth")) return false;
            if (opts.mtp_depth > kMaxMtpDepth) {
                err = "--mtp-depth must be in [0, " + std::to_string(kMaxMtpDepth) + "]";
                return false;
            }
        } else if (arg == "--dflash-model") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--dflash-model path must not be empty";
                return false;
            }
            opts.dflash_model_dir = v;
            opts.dflash_model_dir_explicit = true;
        } else if (arg == "--dflash-block-size") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.dflash_block_size, err, "--dflash-block-size")) return false;
            if (opts.dflash_block_size < 2 || opts.dflash_block_size > 16) {
                err = "--dflash-block-size must be in [2, 16]";
                return false;
            }
        } else if (arg == "--kv-cache-dtype") {
            const char* v = need_val();
            if (!v) return false;
            const std::string_view sv(v);
            if (sv == "fp8") {
                opts.kv_cache_dtype = "fp8";
                opts.kv_cache_dtype_explicit = true;
            } else {
                bool is_nvfp4 = false;
                if (!cli_common::parse_kv_cache_dtype(v, is_nvfp4, err)) return false;
                opts.kv_cache_dtype = is_nvfp4 ? "nvfp4" : "bf16";
                opts.kv_cache_dtype_explicit = true;
            }
        } else if (arg == "--seed") {
            const char* v = need_val();
            if (!v) return false;
            int64_t seed = 0;
            if (!parse_i64_arg(v, seed, err, "--seed")) return false;
            if (seed < 0) {
                err = "--seed must be nonnegative";
                return false;
            }
            opts.seed = seed;
        } else if (arg == "--warmup") {
            const char* v = need_val();
            if (!v) return false;
            size_t waves = 0;
            if (!parse_size_arg(v, waves, err, "--warmup")) return false;
            if (waves > 1000) {
                err = "--warmup must be in [0, 1000]";
                return false;
            }
            opts.warmup = waves;
        } else if (arg == "--repeat") {
            const char* v = need_val();
            if (!v) return false;
            size_t repeat = 0;
            if (!parse_size_arg(v, repeat, err, "--repeat")) return false;
            if (repeat == 0 || repeat > 1000) {
                err = "--repeat must be in [1, 1000]";
                return false;
            }
            opts.repeat = repeat;
        } else if (arg == "--decode-steps") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.decode_steps, err, "--decode-steps")) return false;
            if (opts.decode_steps == 0) {
                err = "--decode-steps must be >= 1";
                return false;
            }
        } else if (arg == "--batches") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_batches_arg(v, opts.batches, err)) return false;
            opts.batches_explicit = true;
        } else if (arg == "--inc-history-lens") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_token_lens_csv(v, opts.inc_history_lens, err, "--inc-history-lens")) {
                return false;
            }
        } else if (arg == "--inc-append-lens") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_token_lens_csv(v, opts.inc_append_lens, err, "--inc-append-lens")) {
                return false;
            }
        } else if (arg == "--inc-cases") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_inc_cases_csv(v, opts.inc_cases, err)) {
                return false;
            }
        } else if (arg == "--cold-lens") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_token_lens_csv(v, opts.cold_lens, err, "--cold-lens")) {
                return false;
            }
        } else if (arg == "--prompt-len") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.prompt_len, err, "--prompt-len")) return false;
            if (opts.prompt_len == 0) {
                err = "--prompt-len must be >= 1";
                return false;
            }
        } else if (arg == "--prompt-preset") {
            const char* v = need_val();
            if (!v) return false;
            std::string p(v);
            if (p != "synthetic" && p != "real") {
                err = "invalid --prompt-preset: " + p + " (expected synthetic|real)";
                return false;
            }
            opts.prompt_preset = std::move(p);
        } else if (arg == "--warmup-steps") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.warmup_steps, err, "--warmup-steps")) return false;
        } else if (arg == "--mixed-temperature") {
            if (!reject_inline_value(split, err)) return false;
            opts.mixed_temperature = true;
        } else if (arg == "--temperature") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_double_arg(v, opts.temperature, err, "--temperature")) return false;
            if (opts.temperature < 0.0) {
                err = "--temperature must be >= 0";
                return false;
            }
        } else if (arg == "--top-p") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_double_arg(v, opts.top_p, err, "--top-p")) return false;
            if (opts.top_p <= 0.0 || opts.top_p > 1.0) {
                err = "--top-p must be in (0, 1]";
                return false;
            }
        } else if (arg == "--top-k") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_i64_arg(v, opts.top_k, err, "--top-k")) return false;
            if (opts.top_k < -1) {
                err = "--top-k must be >= -1";
                return false;
            }
        } else if (arg == "--max-kv-pages") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_kv_pages, err, "--max-kv-pages")) return false;
            opts.max_kv_pages_explicit = true;
        } else if (arg == "--max-resident-states") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_resident_states, err, "--max-resident-states")) {
                return false;
            }
        } else if (arg == "--scratch-bytes") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.scratch_bytes, err, "--scratch-bytes")) return false;
        } else if (arg == "--model") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--model path must not be empty";
                return false;
            }
            opts.model_dir = v;
            opts.model_dir_explicit = true;
        } else if (arg == "--index") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--index path must not be empty";
                return false;
            }
            opts.index_path = v;
            opts.index_path_explicit = true;
        } else if (arg == "--arch") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--arch must not be empty";
                return false;
            }
            opts.architecture = v;
        } else {
            const auto kv_res =
                cli_common::apply_kv_tier_cli_flag(split, i, argc, argv, opts.kv_tier, err);
            if (kv_res == cli_common::KvTierFlagResult::Consumed) {
                continue;
            }
            if (kv_res == cli_common::KvTierFlagResult::Error) {
                return false;
            }
            err = "unknown argument: " + std::string(argv[i]);
            return false;
        }
    }
    if (opts.version) {
        return true;
    }
    if (!opts.model_dir_explicit &&
        opts.mode != BenchMode::Muse && opts.mode != BenchMode::Hy41 &&
        opts.mode != BenchMode::GptOss) {
        if (const char* env_model = std::getenv("Q4_MODEL_DIR");
            env_model != nullptr && env_model[0] != '\0') {
            opts.model_dir = env_model;
            opts.model_dir_explicit = true;
        }
    }
    if (!opts.index_path_explicit) {
        if (const char* env_index = std::getenv("Q4_WEIGHTS_INDEX");
            env_index != nullptr && env_index[0] != '\0') {
            opts.index_path = env_index;
            opts.index_path_explicit = true;
        }
    }
    bool dflash_model_from_env = false;
    if (!opts.dflash_model_dir_explicit &&
        opts.mode != BenchMode::Muse && opts.mode != BenchMode::Hy41 &&
        opts.mode != BenchMode::GptOss &&
        opts.mtp_depth == 0) {
        if (const char* env_dflash = std::getenv("Q4_DFLASH_MODEL_DIR");
            env_dflash != nullptr && env_dflash[0] != '\0') {
            opts.dflash_model_dir = env_dflash;
            opts.dflash_model_dir_explicit = true;
            dflash_model_from_env = true;
        }
    }
    if (dflash_model_from_env && (!opts.model_dir.empty() || !opts.architecture.empty())) {
        const ModelSpec spec = resolve_model_spec(opts.model_dir, opts.architecture);
        if (spec.arch == ModelArchitecture::Hy41Flash ||
            spec.arch == ModelArchitecture::MuseGlimmer ||
            spec.arch == ModelArchitecture::GptOss) {
            // Do not inherit Q4_DFLASH_MODEL_DIR into Hy4.1, Muse, or gpt-oss unless explicitly passed.
            opts.dflash_model_dir.clear();
            opts.dflash_model_dir_explicit = false;
        }
    }
    if (!opts.inc_cases.empty() &&
        (!opts.inc_history_lens.empty() || !opts.inc_append_lens.empty())) {
        err = "--inc-cases is mutually exclusive with --inc-history-lens and --inc-append-lens";
        return false;
    }
    if (!opts.inc_history_lens.empty() || !opts.inc_append_lens.empty()) {
        const std::vector<size_t> default_histories = {32768u, 131072u, 524288u};
        const std::vector<size_t> default_appends = {512u};
        const auto& hs = opts.inc_history_lens.empty() ? default_histories : opts.inc_history_lens;
        const auto& as = opts.inc_append_lens.empty() ? default_appends : opts.inc_append_lens;
        for (size_t h : hs) {
            for (size_t a : as) {
                if (h > std::numeric_limits<size_t>::max() - a) {
                    err = "incremental history + append token length overflow";
                    return false;
                }
            }
        }
    }
    if ((opts.seed || opts.warmup) && opts.mode != BenchMode::MtpReal) {
        err = "--seed and --warmup require --mode mtp-real or dflash-real";
        return false;
    }
    if (opts.repeat && opts.mode != BenchMode::MtpReal && opts.mode != BenchMode::Incremental) {
        err = "--repeat requires --mode mtp-real, dflash-real, or incremental";
        return false;
    }
    if (opts.mode == BenchMode::MtpReal && !opts.batches_explicit) {
        opts.batches = {1, 4, 8, 16};
    }
    if (opts.mixed_temperature &&
        (!opts.mode_requires_dflash || opts.temperature <= 0.0 ||
         std::find(opts.batches.begin(), opts.batches.end(), 1) != opts.batches.end())) {
        err = "--mixed-temperature requires --mode dflash-real, --temperature > 0 and all --batches >= 2";
        return false;
    }
    if (opts.seed) {
        const auto max_lane = static_cast<size_t>(std::numeric_limits<int64_t>::max() - *opts.seed);
        for (size_t batch : opts.batches) {
            if (batch - 1 > max_lane) {
                err = "--seed plus lane exceeds int64 range";
                return false;
            }
        }
    }
    if (!opts.dflash_model_dir.empty() && opts.mtp_depth > 0) {
        err = "--dflash-model and --mtp-depth > 0 are mutually exclusive";
        return false;
    }
    if (opts.mode_requires_dflash && opts.dflash_model_dir.empty()) {
        err = "--mode dflash-real requires --dflash-model <path> or Q4_DFLASH_MODEL_DIR";
        return false;
    }
    if (!opts.dry_run && opts.model_dir.empty() &&
        opts.mode != BenchMode::Muse && opts.mode != BenchMode::Hy41 &&
        opts.mode != BenchMode::GptOss) {
        err = "missing model directory: pass --model <dir> or set Q4_MODEL_DIR";
        return false;
    }
    if (opts.kv_cache_dtype_explicit && opts.kv_cache_dtype == "fp8" &&
        opts.mode != BenchMode::Hy41) {
        const ModelSpec spec = resolve_model_spec(opts.model_dir, opts.architecture);
        if (spec.arch != ModelArchitecture::Hy41Flash) {
            err = "--kv-cache-dtype must be bf16 or nvfp4 (got fp8)";
            return false;
        }
    }
    return true;
}

void print_usage(std::ostream& os) {
    const BenchOptions def{};
    os << "Usage: q4_bench [options]\n"
       << "  --dry-run                     Run CPU-only simulation sweep (no GPU)\n"
       << "  --mode <all|cold|incremental|decode|mtp-real|dflash-real|hybrid-spec|multi-concurrency-soak|mixed-temp|muse|hy41|gptoss>\n"
       << "                                Benchmark suite selection (default: all; dflash-real aliases mtp-real with --dflash-model)\n"
       << "  --json                        Emit JSON report (and JSON error envelopes on failure)\n"
       << "  --profile-stages              Collect per-stage CUDA-Event micro-profile breakdown (live CUDA mode)\n"
       << "  --seed <N>                    Nonnegative int64 base + lane, reused across mtp-real/dflash-real trials\n"
       << "  --warmup <N>                  Untimed full trials per shape per phase in mtp-real/dflash-real (0..1000)\n"
       << "                                Replaces the default two-token trial, independent of --warmup-steps\n"
       << "  --repeat <N>                  Timed repetitions per case in mtp-real/dflash-real/incremental (1..1000, default 1)\n"
       << "  --allow-tie-mismatch          Allow benign BF16 tie flips in mtp-real/hybrid-spec (strict prompts & repeated \",,\" still fail)\n"
       << "  --mtp-depth <0.." << kMaxMtpDepth << ">            MTP speculative draft depth (default: " << def.mtp_depth << ")\n"
       << "  --dflash-model <path>         DFlash2 speculative drafter directory (or Q4_DFLASH_MODEL_DIR; mutually exclusive with --mtp-depth > 0)\n"
       << "  --dflash-block-size <2..16>   DFlash2 speculative block size (default: " << def.dflash_block_size << ")\n"
       << "  --kv-cache-dtype <bf16|nvfp4|fp8> Global KV cache dtype (nvfp4 for Muse, fp8 for Hy4.1; default: " << def.kv_cache_dtype << ")\n"
       << "  --decode-steps <N>            Decode steps per concurrency point (default: " << def.decode_steps << ")\n"
       << "  --batches <csv>               Batch sizes for decode/soak sweep (default: 1,2,4,8,16,32; mtp-real/dflash-real: 1,4,8,16; hy41: 1,2,4; gptoss: 1,2,4,8,16,32,64)\n"
       << "  --cold-lens <csv>             Custom prompt lengths for cold prefill (supports K/M suffixes, e.g. 132096,175104,147456)\n"
       << "  --inc-history-lens <csv>      History lengths for incremental prefill (supports K/M suffixes, e.g. 64K,128K,256K,512K)\n"
       << "  --inc-append-lens <csv>       Append lengths for incremental prefill (supports K/M suffixes; Cartesian product with --inc-history-lens)\n"
       << "  --inc-cases <csv>             Explicit history+append pairs for incremental prefill (e.g. 128K+1K,174080+1K; mutually exclusive with --inc-history-lens/--inc-append-lens)\n"
       << "  --prompt-len <N>              Prompt length for decode sweep (default: " << def.prompt_len << ")\n"
       << "  --prompt-preset <P>           Decode prompt preset for --mode muse: synthetic|real (default: " << def.prompt_preset << ")\n"
       << "  --warmup-steps <N>            Warmup decode steps before timed suites (default: " << def.warmup_steps << ")\n"
       << "  --mixed-temperature           dflash-real only, --temperature > 0, batches >= 2. Even lanes greedy, odd lanes sample\n"
       << "  --temperature <float>         Sampling temperature >= 0 for mtp-real/dflash-real/hybrid-spec/multi-concurrency-soak (default: 0.0)\n"
       << "  --top-p <float>               Top-p nucleus in (0,1] for mtp-real/dflash-real/hybrid-spec/multi-concurrency-soak (default: 1.0)\n"
       << "  --top-k <int>                 Top-k filter for mtp-real/dflash-real/hybrid-spec/multi-concurrency-soak, -1 disables (default: " << def.top_k << ")\n"
       << "  --max-kv-pages <N>            Planned KV cache pages (default: " << kDefaultMaxKvPages << ")\n"
       << "  --max-resident-states <N>     Planned resident GDN/Conv/PLE slots (default: " << kDefaultMaxResidentStates << ")\n"
       << "  --scratch-bytes <N>           Scratch arena bytes (default: " << kDefaultScratchArenaBytes << ")\n"
       << "  --l2-kv-cache-gb <float>      L2 Host RAM KV/State cache GiB in [0.0, 1024.0] (default: 0.0, disabled)\n"
       << "  --l2-staging-mb <N>           L2 staging buffer MiB in [16, 4096] (default: " << def.kv_tier.l2_staging_mb << ")\n"
       << "  --l2-write-through            Enable async L2 write-through (default: on)\n"
       << "  --no-l2-write-through         Disable async L2 write-through\n"
       << "  --l4-kv-endpoint <host:port>  Optional L4 remote LAN SSD node endpoint (default: disabled)\n"
       << "  --l4-bandwidth-mbps <float>   L4 LAN bandwidth MB/s in (0.0, 100000.0] (default: 100.0)\n"
       << "  --model <path>                Model directory (required unless --dry-run; or Q4_MODEL_DIR env var)\n"
       << "  --index <path>                Optional weights index TSV (or Q4_WEIGHTS_INDEX). Auto-detect safetensors by default.\n"
       << "  --arch <name>                 Model architecture override (default: auto-detect from config.json)\n"
       << "  -V, --version                 Show version information and exit\n"
       << "  -h, --help                    Show this help message\n";
}

void emit_bench_error(bool json_mode,
                      std::string_view code,
                      std::string_view message,
                      int exit_code,
                      bool show_usage) {
    if (json_mode) {
        std::cerr << format_error_envelope_json("q4_bench_error", code, message, exit_code)
                  << "\n"
                  << std::flush;
    } else {
        std::cerr << "q4_bench error: " << message << "\n";
        if (show_usage) {
            print_usage(std::cerr);
        }
        std::cerr.flush();
    }
}

std::vector<int32_t> make_synthetic_prompt(size_t count, int32_t seed) {
    std::vector<int32_t> out;
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = static_cast<int32_t>(1 + ((i * 131u + static_cast<size_t>(seed)) % 4096u));
    }
    return out;
}

size_t match_cuda_graph_bucket(size_t batch_size,
                               size_t max_batch_size,
                               size_t& out_index) noexcept {
    out_index = kDefaultCudaGraphBuckets.size();
    for (size_t i = 0; i < kDefaultCudaGraphBuckets.size(); ++i) {
        if (kDefaultCudaGraphBuckets[i] >= batch_size) {
            out_index = i;
            return kDefaultCudaGraphBuckets[i];
        }
    }
    if (batch_size > 32 && batch_size <= 48 && max_batch_size >= 48) {
        return 48;
    }
    if (batch_size > 48 && batch_size <= 64 && max_batch_size >= 64) {
        return 64;
    }
    return 0;
}

size_t count_double_comma(std::string_view text) noexcept {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = text.find(",,", pos)) != std::string_view::npos) {
        ++count;
        pos += 2;
    }
    return count;
}

std::string decode_i32_tokens(const BpeTokenizer& tok, const std::vector<int32_t>& ids) {
    if (!tok.is_loaded()) return {};
    std::vector<int64_t> ids64;
    ids64.reserve(ids.size());
    for (int32_t id : ids) ids64.push_back(static_cast<int64_t>(id));
    return tok.decode(ids64, /*skip_special_tokens=*/true);
}

std::string sampling_parameter_json(double value) {
    std::ostringstream out;
    if (std::round(value * 1000.0) / 1000.0 == value) {
        out << std::fixed << std::setprecision(3);
    } else {
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
    }
    out << value;
    return out.str();
}

std::string format_percentiles_json(const LatencyPercentiles& p) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{\"mean\":" << p.mean
       << ",\"p50\":" << p.p50
       << ",\"p95\":" << p.p95
       << ",\"p99\":" << p.p99
       << ",\"min\":" << p.min
       << ",\"max\":" << p.max
       << "}";
    return os.str();
}

void append_id_hashes_json(std::ostream& os,
                           const std::vector<uint64_t>& hashes,
                           const char* field) {
    os << ",\"" << field << "\":[" << std::hex << std::setfill('0');
    for (size_t i = 0; i < hashes.size(); ++i) {
        if (i) os << ",";
        os << '"' << std::setw(16) << hashes[i] << '"';
    }
    os << std::dec << std::setfill(' ') << "]";
}

void append_run_config_json(std::ostream& os, size_t warmup_steps) {
    os << ",\"warmup_steps\":" << warmup_steps;
    kv_tier::KvTierConfig tier{};
    apply_kv_model_revision_from_env(tier);
    if (!tier.model_revision.empty()) {
        os << ",\"kv_model_revision\":\"" << json_escape(tier.model_revision) << "\"";
    }
}

void append_stage_profiles_json(std::ostringstream& os,
                                bool profile_stages,
                                const std::vector<LabeledStageProfile>& profiles) {
    if (!profile_stages && profiles.empty()) {
        return;
    }
    os << ",\"stage_profiles\":[";
    for (size_t i = 0; i < profiles.size(); ++i) {
        if (i > 0) os << ",";
        std::string pjson = trim_trailing_ws(profiles[i].report.format_json());
        if (pjson.empty()) pjson = "{}";
        os << "{\"label\":\"" << json_escape(profiles[i].label)
           << "\",\"profile\":" << pjson << "}";
    }
    os << "]";
}

void append_stage_profiles_text(std::ostringstream& os,
                                bool profile_stages,
                                bool dry_run,
                                const std::vector<LabeledStageProfile>& profiles) {
    if (!profile_stages && profiles.empty()) {
        return;
    }
    if (profiles.empty()) {
        os << "Stage Profiles: "
           << (dry_run ? "(stage profiling requires live CUDA backend)\n"
                       : "(no stage profile samples collected)\n");
        return;
    }
    os << "Stage Profiles:\n";
    for (const auto& sp : profiles) {
        os << "  [" << sp.label << "]\n";
        const std::string txt = sp.report.format_text();
        os << txt;
        if (!txt.empty() && txt.back() != '\n') {
            os << "\n";
        }
    }
}

} // namespace q4::engine::bench
