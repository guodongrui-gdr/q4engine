#include "engine/apps/bench_common.hpp"
#include "engine/models/gptoss/config.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef Q4_ENGINE_LINK_CUDA
namespace q4::engine {
bool set_gptoss_backend_stage_profile_enabled(IEngineBackend& backend, bool enabled)
    __attribute__((weak));
} // namespace q4::engine
#endif

namespace q4::engine::bench {

namespace {

// Toggle per-stage timing on the gpt-oss CUDA backend when the hook is linked.
bool try_set_gptoss_stage_profile_enabled(IEngineBackend& backend, bool enabled) noexcept {
#ifdef Q4_ENGINE_LINK_CUDA
    if (::q4::engine::set_gptoss_backend_stage_profile_enabled != nullptr) {
        return ::q4::engine::set_gptoss_backend_stage_profile_enabled(backend, enabled);
    }
#else
    (void)backend;
    (void)enabled;
#endif
    return false;
}

class GptOssStageProfileGuard {
public:
    GptOssStageProfileGuard(IEngineBackend& backend, bool enable) : backend_(backend) {
        if (enable && !backend_.is_dry_run()) {
            backend_.reset_stage_profile();
            active_ = try_set_gptoss_stage_profile_enabled(backend_, true);
        }
    }

    ~GptOssStageProfileGuard() {
        if (active_) {
            (void)try_set_gptoss_stage_profile_enabled(backend_, false);
            active_ = false;
        }
    }

    GptOssStageProfileGuard(const GptOssStageProfileGuard&) = delete;
    GptOssStageProfileGuard& operator=(const GptOssStageProfileGuard&) = delete;

    std::optional<LabeledStageProfile> finish_labeled(std::string label) {
        if (!active_) {
            return std::nullopt;
        }
        (void)try_set_gptoss_stage_profile_enabled(backend_, false);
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

struct GptOssDecodeEntry {
    std::vector<uint64_t> output_hashes;
    size_t batch_size = 0;
    size_t decode_steps = 0;
    size_t total_decode_tokens = 0;
    double wall_ms = 0.0;
    double tokens_per_sec = 0.0;
    double decode_tok_s = 0.0;
    double per_req_tok_s = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    size_t cuda_graph_bucket = 0;
    uint64_t cuda_graph_bucket_hits = 0;
    bool simulated = false;
};

struct GptOssBenchReport {
    bool dry_run = false;
    bool profile_stages = false;
    std::string model_dir;
    std::string kv_cache_dtype = "bf16";
    size_t page_tokens = gptoss::GptOssConfig::kPageTokens;
    size_t max_kv_pages = 0;
    size_t decode_steps = 0;
    BudgetSnapshot budget{};
    bool has_cold_start = false;
    ColdStartProfile cold_start{};
    std::vector<ColdEntry> cold_prefill;
    std::vector<GptOssDecodeEntry> decode_sweep;
    std::vector<std::string> skipped_prefill_cases;
    std::vector<LabeledStageProfile> stage_profiles;
    bool passed = true;
};

std::vector<ColdCase> resolve_gptoss_cold_cases(const BenchOptions& opts) {
    if (!opts.cold_lens.empty()) {
        std::vector<ColdCase> out;
        out.reserve(opts.cold_lens.size());
        for (size_t len : opts.cold_lens) {
            out.push_back(ColdCase{format_token_len(len), len});
        }
        return out;
    }
    return {
        ColdCase{"1K", 1024},
        ColdCase{"4K", 4096},
        ColdCase{"16K", 16384},
    };
}

double run_gptoss_barrier_wave(IEngineBackend& backend,
                               const std::vector<std::vector<int32_t>>& prompts,
                               size_t max_tokens,
                               bool greedy,
                               double temperature,
                               double top_p,
                               int64_t top_k,
                               std::vector<GenerationSummary>* out_summaries) {
    const size_t n = prompts.size();
    if (out_summaries != nullptr) {
        out_summaries->assign(n, GenerationSummary{});
    }
    auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };
    return cli_common::run_barrier_wave(n, [&](size_t lane) {
        GenerationRequest req{};
        req.prompt_ids = prompts[lane];
        req.max_tokens = max_tokens;
        req.greedy = greedy;
        req.temperature = greedy ? 0.0 : temperature;
        req.top_p = greedy ? 1.0 : top_p;
        req.top_k = greedy ? -1 : top_k;
        req.mtp_depth = 0;
        req.commit_to_cache = false;
        req.is_cancelled = is_cancelled;
        GenerationSummary sum = backend.generate(req);
        if (out_summaries != nullptr) {
            (*out_summaries)[lane] = std::move(sum);
        }
    });
}

bool run_gptoss_bench(const BenchOptions& opts, GptOssBenchReport& rep, std::string& err) {
    rep = GptOssBenchReport{};
    rep.dry_run = opts.dry_run;
    rep.profile_stages = opts.profile_stages;
    rep.model_dir = opts.model_dir;
    if (rep.model_dir.empty()) {
        if (const char* env_gptoss = std::getenv("Q4_GPTOSS_MODEL_DIR");
            env_gptoss != nullptr && env_gptoss[0] != '\0') {
            rep.model_dir = env_gptoss;
        } else if (const char* env_model = std::getenv("Q4_MODEL_DIR");
                   env_model != nullptr && env_model[0] != '\0') {
            rep.model_dir = env_model;
        }
    }
    if (!opts.dry_run && rep.model_dir.empty()) {
        err = "missing model directory: pass --model <dir> or set Q4_GPTOSS_MODEL_DIR / Q4_MODEL_DIR";
        return false;
    }

    if (opts.kv_cache_dtype_explicit && opts.kv_cache_dtype != "bf16") {
        err = "--kv-cache-dtype for gpt-oss must be bf16 (got " + opts.kv_cache_dtype + ")";
        return false;
    }
    rep.kv_cache_dtype = "bf16";
    rep.decode_steps = std::max<size_t>(1, opts.decode_steps);
    rep.max_kv_pages = opts.max_kv_pages;
    rep.passed = true;

    const std::vector<size_t> batches =
        opts.batches_explicit ? opts.batches : std::vector<size_t>{1, 2, 4, 8, 16, 32, 64};
    size_t max_batch = 1;
    for (size_t b : batches) {
        max_batch = std::max(max_batch, b);
    }

    const size_t min_resident_states =
        max_batch <= std::numeric_limits<size_t>::max() - 2
            ? max_batch + 2
            : std::numeric_limits<size_t>::max();

    BackendConfig bcfg{};
    apply_common_backend_config(bcfg, opts);
    bcfg.model_dir = rep.model_dir;
    bcfg.architecture =
        opts.architecture.empty() ? std::string("gpt_oss") : opts.architecture;
    bcfg.kv_cache_dtype = "bf16";
    bcfg.dry_run = opts.dry_run;
    bcfg.mtp_depth = 0;
    bcfg.dflash_model_dir.clear();
    bcfg.max_kv_pages = opts.max_kv_pages;
    bcfg.max_kv_pages_explicit = opts.max_kv_pages_explicit;
    bcfg.max_batch_size = std::max<size_t>(8u, max_batch);
    bcfg.max_resident_states = std::max(opts.max_resident_states, min_resident_states);
    bcfg.scratch_arena_bytes = opts.scratch_bytes;
    bcfg.enable_cuda_graphs = true;

    try {
        StartupTimer init_timer;
        std::unique_ptr<IEngineBackend> backend;
        if (opts.dry_run) {
            backend = std::make_unique<DryRunBackend>(bcfg);
        } else {
            backend = create_engine_backend(bcfg, &err);
            if (!backend) {
                return false;
            }
        }
        const double init_wall_ms = init_timer.elapsed_ms();
        rep.budget = backend->budget();
        rep.max_kv_pages = rep.budget.max_kv_pages;

        const size_t page_tokens =
            backend->model_spec().session_geometry.page_tokens > 0
                ? backend->model_spec().session_geometry.page_tokens
                : gptoss::GptOssConfig::kPageTokens;
        rep.page_tokens = page_tokens;

        rep.has_cold_start = true;
        if (auto cs = cli_common::query_cold_start_profile(*backend)) {
            rep.cold_start = *cs;
        } else {
            rep.cold_start.weights_h2d_ms = init_wall_ms;
            rep.cold_start.total_ms = init_wall_ms;
            rep.cold_start.loaded_weight_bytes = rep.budget.weights.total_vram_bytes();
        }

        const size_t usable_pages = rep.max_kv_pages > 2 ? (rep.max_kv_pages - 2) : 0;
        auto fits_kv_pages = [&](size_t tokens) -> bool {
            if (usable_pages == 0) return false;
            const size_t needed = (tokens + page_tokens - 1u) / page_tokens;
            return needed <= usable_pages;
        };

        auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

        if (opts.warmup_steps > 0 && !is_cancelled()) {
            GenerationRequest warm{};
            warm.prompt_ids = make_synthetic_prompt(32, 37);
            warm.max_tokens = opts.warmup_steps;
            warm.greedy = true;
            warm.commit_to_cache = false;
            warm.is_cancelled = is_cancelled;
            (void)backend->generate(warm);
        }

        // 1) Cold prefill sweep (default: 1K, 4K, 16K; honors --cold-lens).
        const std::vector<ColdCase> cold_cases = resolve_gptoss_cold_cases(opts);
        for (size_t i = 0; i < cold_cases.size(); ++i) {
            if (is_cancelled()) break;
            if (!fits_kv_pages(cold_cases[i].prompt_tokens)) {
                rep.skipped_prefill_cases.push_back(cold_cases[i].name);
                continue;
            }
            backend->reset_session_cache();
            GenerationRequest req{};
            req.prompt_ids = make_synthetic_prompt(
                cold_cases[i].prompt_tokens, static_cast<int32_t>(1200 + i * 29));
            req.max_tokens = 1;
            req.greedy = true;
            req.commit_to_cache = false;
            req.is_cancelled = is_cancelled;

            GptOssStageProfileGuard prof_guard(*backend, !opts.dry_run && opts.profile_stages);
            const auto t0 = std::chrono::steady_clock::now();
            const auto sum = backend->generate(req);
            const auto t1 = std::chrono::steady_clock::now();
            if (auto labeled =
                    prof_guard.finish_labeled("gptoss_cold_" + cold_cases[i].name)) {
                rep.stage_profiles.push_back(std::move(*labeled));
            }
            const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            ColdEntry ce{};
            ce.name = cold_cases[i].name;
            ce.prompt_tokens = sum.prompt_tokens;
            ce.recompute_tokens = sum.prefill_recompute_tokens;
            ce.ttft_ms = sum.simulated_ttft_ms > 0.0 ? sum.simulated_ttft_ms : wall_ms;
            ce.tpot_ms = sum.simulated_tpot_ms;
            ce.tokens_per_sec =
                ce.ttft_ms > 0.0
                    ? (static_cast<double>(ce.recompute_tokens) / (ce.ttft_ms / 1000.0))
                    : 0.0;
            ce.cuda_graph_bucket = sum.last_cuda_graph_bucket;
            ce.simulated = opts.dry_run;
            rep.cold_prefill.push_back(std::move(ce));
        }

        // 2) Decode concurrency sweep (default: B=1,2,4,8,16,32,64; honors --batches).
        const bool greedy = opts.temperature <= 0.0;
        for (size_t b_idx = 0; b_idx < batches.size(); ++b_idx) {
            if (is_cancelled()) break;
            const size_t b = batches[b_idx];
            backend->reset_session_cache();

            std::vector<std::vector<int32_t>> prompts(b);
            for (size_t lane = 0; lane < b; ++lane) {
                prompts[lane] = make_synthetic_prompt(
                    opts.prompt_len, static_cast<int32_t>(800 + b_idx * 59 + lane));
            }

            size_t match_idx = kDefaultCudaGraphBuckets.size();
            const size_t match_bucket =
                match_cuda_graph_bucket(b, bcfg.max_batch_size, match_idx);
            const BackendMetrics metrics_before = backend->metrics();
            const uint64_t extra_before =
                (match_bucket > 32)
                    ? cli_common::query_extra_graph_bucket_hits(*backend, match_bucket)
                    : 0u;

            std::vector<GenerationSummary> sums;
            GptOssStageProfileGuard prof_guard(*backend, !opts.dry_run && opts.profile_stages);
            const double wall_ms = run_gptoss_barrier_wave(
                *backend, prompts, rep.decode_steps, greedy,
                opts.temperature, opts.top_p, opts.top_k, &sums);
            if (auto labeled =
                    prof_guard.finish_labeled("gptoss_decode_B" + std::to_string(b))) {
                rep.stage_profiles.push_back(std::move(*labeled));
            }

            const BackendMetrics metrics_after = backend->metrics();
            const uint64_t extra_after =
                (match_bucket > 32)
                    ? cli_common::query_extra_graph_bucket_hits(*backend, match_bucket)
                    : 0u;

            size_t total_tokens = 0;
            size_t sum_decode_only_tokens = 0;
            double sum_ttft = 0.0;
            double sum_tpot = 0.0;
            size_t tpot_cnt = 0;
            for (const auto& s : sums) {
                total_tokens += s.output_ids.size();
                if (s.output_ids.size() > 1) {
                    sum_decode_only_tokens += (s.output_ids.size() - 1);
                }
                sum_ttft += s.simulated_ttft_ms;
                if (s.output_ids.size() > 1 && s.simulated_tpot_ms > 0.0) {
                    sum_tpot += s.simulated_tpot_ms;
                    ++tpot_cnt;
                }
            }

            uint64_t bucket_hit_delta = 0;
            for (size_t i = 0; i < kDefaultCudaGraphBuckets.size(); ++i) {
                const uint64_t d = metrics_after.cuda_graph_bucket_hits[i] >=
                                           metrics_before.cuda_graph_bucket_hits[i]
                                       ? (metrics_after.cuda_graph_bucket_hits[i] -
                                          metrics_before.cuda_graph_bucket_hits[i])
                                       : 0;
                if (i == match_idx || kDefaultCudaGraphBuckets[i] == b) {
                    bucket_hit_delta += d;
                }
            }
            if (match_bucket > 32 && extra_after >= extra_before) {
                bucket_hit_delta += (extra_after - extra_before);
            }

            GptOssDecodeEntry e{};
            e.output_hashes.reserve(sums.size());
            for (const auto& s : sums) {
                e.output_hashes.push_back(output_ids_fnv1a64(s.output_ids));
            }
            e.batch_size = b;
            e.decode_steps = rep.decode_steps;
            e.total_decode_tokens = total_tokens;
            e.wall_ms = wall_ms;
            e.tokens_per_sec =
                wall_ms > 0.0 ? (static_cast<double>(total_tokens) / (wall_ms / 1000.0)) : 0.0;
            e.per_req_tok_s = b > 0 ? (e.tokens_per_sec / static_cast<double>(b)) : 0.0;
            e.ttft_ms = b > 0 ? (sum_ttft / static_cast<double>(b)) : 0.0;
            e.tpot_ms = tpot_cnt > 0 ? (sum_tpot / static_cast<double>(tpot_cnt)) : 0.0;
            const double decode_window_ms = wall_ms - e.ttft_ms;
            e.decode_tok_s =
                (sum_decode_only_tokens > 0 && decode_window_ms > 0.0)
                    ? (static_cast<double>(sum_decode_only_tokens) / (decode_window_ms / 1000.0))
                    : 0.0;
            e.cuda_graph_bucket = match_bucket;
            e.cuda_graph_bucket_hits = bucket_hit_delta;
            e.simulated = opts.dry_run;
            if (total_tokens == 0) {
                rep.passed = false;
            }
            rep.decode_sweep.push_back(std::move(e));
        }
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }

    return true;
}

std::string format_gptoss_report_text(const GptOssBenchReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "Q4Engine gpt-oss Benchmark Report\n"
       << "  mode=gptoss, dry_run=" << (r.dry_run ? "true" : "false")
       << ", kv_cache_dtype=" << r.kv_cache_dtype
       << ", page_tokens=" << r.page_tokens
       << ", max_kv_pages=" << r.max_kv_pages
       << ", decode_steps=" << r.decode_steps << "\n"
       << "  model_dir=" << r.model_dir << "\n";
    if (r.has_cold_start) {
        os << "  cold_start: " << r.cold_start.format_text() << "\n";
    }
    if (!r.cold_prefill.empty()) {
        os << "Cold Prefill:\n";
        for (const auto& c : r.cold_prefill) {
            os << "  " << c.name
               << " prompt=" << c.prompt_tokens
               << " recompute=" << c.recompute_tokens
               << " ttft_ms=" << c.ttft_ms
               << " tok/s=" << c.tokens_per_sec << "\n";
        }
    }
    if (!r.skipped_prefill_cases.empty()) {
        os << "Skipped prefill cases (exceed KV pages):";
        for (const auto& s : r.skipped_prefill_cases) {
            os << " " << s;
        }
        os << "\n";
    }
    os << "Decode Sweep:\n";
    for (const auto& e : r.decode_sweep) {
        os << "  B=" << e.batch_size
           << " bucket=" << e.cuda_graph_bucket
           << " hits=" << e.cuda_graph_bucket_hits
           << " tokens=" << e.total_decode_tokens
           << " wall_ms=" << e.wall_ms
           << " tok/s=" << e.tokens_per_sec
           << " decode_tok/s=" << e.decode_tok_s
           << " per_req_tok/s=" << e.per_req_tok_s
           << " ttft_ms=" << e.ttft_ms
           << " tpot_ms=" << e.tpot_ms << "\n";
    }
    os << "Status: " << (r.passed ? "PASS" : "FAIL") << "\n";
    append_stage_profiles_text(os, r.profile_stages, r.dry_run, r.stage_profiles);
    return os.str();
}

std::string format_gptoss_report_json(const GptOssBenchReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{"
       << "\"mode\":\"gptoss\""
       << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"model_dir\":\"" << json_escape(r.model_dir) << "\""
       << ",\"kv_cache_dtype\":\"" << json_escape(r.kv_cache_dtype) << "\""
       << ",\"page_tokens\":" << r.page_tokens
       << ",\"max_kv_pages\":" << r.max_kv_pages
       << ",\"decode_steps\":" << r.decode_steps
       << ",\"passed\":" << (r.passed ? "true" : "false")
       << ",\"budget\":" << format_budget_json(r.budget);
    if (r.has_cold_start) {
        os << ",\"cold_start\":" << r.cold_start.format_json();
    }
    os << ",\"cold_prefill\":[";
    for (size_t i = 0; i < r.cold_prefill.size(); ++i) {
        const auto& c = r.cold_prefill[i];
        if (i > 0) os << ",";
        os << "{"
           << "\"name\":\"" << json_escape(c.name) << "\""
           << ",\"prompt_tokens\":" << c.prompt_tokens
           << ",\"recompute_tokens\":" << c.recompute_tokens
           << ",\"ttft_ms\":" << c.ttft_ms
           << ",\"tokens_per_sec\":" << c.tokens_per_sec
           << ",\"cuda_graph_bucket\":" << c.cuda_graph_bucket
           << ",\"simulated\":" << (c.simulated ? "true" : "false")
           << "}";
    }
    os << "],\"decode_sweep\":[";
    for (size_t i = 0; i < r.decode_sweep.size(); ++i) {
        const auto& e = r.decode_sweep[i];
        if (i > 0) os << ",";
        os << "{"
           << "\"batch_size\":" << e.batch_size
           << ",\"decode_steps\":" << e.decode_steps
           << ",\"total_decode_tokens\":" << e.total_decode_tokens
           << ",\"wall_ms\":" << e.wall_ms
           << ",\"tokens_per_sec\":" << e.tokens_per_sec
           << ",\"decode_tok_s\":" << e.decode_tok_s
           << ",\"per_req_tok_s\":" << e.per_req_tok_s
           << ",\"ttft_ms\":" << e.ttft_ms
           << ",\"tpot_ms\":" << e.tpot_ms
           << ",\"cuda_graph_bucket\":" << e.cuda_graph_bucket
           << ",\"cuda_graph_bucket_hits\":" << e.cuda_graph_bucket_hits
           << ",\"simulated\":" << (e.simulated ? "true" : "false");
        append_id_hashes_json(os, e.output_hashes);
        os << "}";
    }
    os << "],\"skipped_prefill_cases\":[";
    for (size_t i = 0; i < r.skipped_prefill_cases.size(); ++i) {
        if (i > 0) os << ",";
        os << "\"" << json_escape(r.skipped_prefill_cases[i]) << "\"";
    }
    os << "]";
    append_stage_profiles_json(os, r.profile_stages, r.stage_profiles);
    os << "}\n";
    return os.str();
}

} // namespace

bool run_gptoss_mode(const BenchOptions& opts,
                     std::string& out_report,
                     bool& out_passed,
                     std::string& err) {
    GptOssBenchReport rep{};
    if (!run_gptoss_bench(opts, rep, err)) {
        out_passed = false;
        return false;
    }
    out_passed = rep.passed;
    out_report = opts.json ? format_gptoss_report_json(rep) : format_gptoss_report_text(rep);
    return true;
}

} // namespace q4::engine::bench
