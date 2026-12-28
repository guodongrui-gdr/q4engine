#include "engine/apps/bench_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace q4::engine::bench {

namespace {

// -----------------------------------------------------------------------------
// --mode muse: Dedicated Muse Glimmer 1.5 30B NVFP4 + DFlash2-16 benchmark suite
//   1. ColdStartProfile breakdown (ms + weight load GB/s)
//   2. AR Decode sweep B = 1, 2, 4, 8, 16, 32, 64 (configurable via --batches)
//   3. Optional DFlash2-16 sweep B = 1, 2, 4, 8 (greedy exact parity vs AR +
//      optional stochastic --temperature run)
//   4. Prefill sweep 4K, 32K, 128K + incremental prefix cache 32K+512, 128K+512
//      (skipping cases exceeding configured KV pages cleanly)
// -----------------------------------------------------------------------------
struct MuseArDecodeEntry {
    std::vector<uint64_t> prompt_hashes;
    std::vector<uint64_t> output_hashes;
    size_t batch_size = 0;
    size_t decode_steps = 0;
    size_t total_decode_tokens = 0;
    double wall_ms = 0.0;
    double tokens_per_sec = 0.0;
    double per_req_tok_s = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    size_t cuda_graph_bucket = 0;
    uint64_t cuda_graph_bucket_hits = 0;
    bool simulated = false;
};

struct MuseDFlashEntry {
    std::vector<uint64_t> output_hashes;
    size_t batch_size = 0;
    std::string sampling; // "greedy" or "stoch"
    size_t decode_steps = 0;
    size_t ar_tokens = 0;
    size_t dflash_tokens = 0;
    double ar_wall_ms = 0.0;
    double dflash_wall_ms = 0.0;
    double ar_tok_s = 0.0;
    double dflash_tok_s = 0.0;
    double speedup = 0.0;
    size_t drafted = 0;
    size_t accepted = 0;
    size_t verify_steps = 0;
    double accept_rate = 0.0;
    double mean_tokens_per_step = 0.0;
    size_t exact_match_seqs = 0;
    size_t total_seqs = 0;
    int first_mismatch_seq = -1;
    int first_mismatch_pos = -1;
    int32_t first_mismatch_ar = -1;
    int32_t first_mismatch_df = -1;
    bool passed = true;
    bool simulated = false;
};

struct MuseBenchReport {
    bool dry_run = false;
    bool profile_stages = false;
    std::string model_dir;
    std::string dflash_model;
    size_t dflash_block_size = 16;
    std::string kv_cache_dtype = "bf16";
    size_t page_tokens = 256;
    size_t max_kv_pages = 0;
    size_t decode_steps = 0;
    double temperature = 0.0;
    double top_p = 1.0;
    int64_t top_k = -1;
    BudgetSnapshot budget{};
    bool has_cold_start = false;
    ColdStartProfile cold_start{};
    std::vector<MuseArDecodeEntry> ar_decode_sweep;
    std::vector<MuseDFlashEntry> dflash_sweep;
    std::vector<ColdEntry> cold_prefill;
    std::vector<IncrementalEntry> incremental_prefill;
    std::vector<std::string> skipped_prefill_cases;
    std::vector<LabeledStageProfile> stage_profiles;
    bool all_greedy_exact = true;
    bool passed = true;
};

double run_muse_barrier_wave(IEngineBackend& backend,
                             const std::vector<std::vector<int32_t>>& prompts,
                             size_t max_tokens,
                             bool greedy,
                             double temperature,
                             double top_p,
                             int64_t top_k,
                             int64_t seed_base,
                             std::vector<GenerationSummary>* out_summaries,
                             bool reset_prof_after_first_tok = false) {
    const size_t n = prompts.size();
    if (out_summaries != nullptr) {
        out_summaries->assign(n, GenerationSummary{});
    }
    std::atomic<size_t> first_toks_seen{0};
    auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

    return cli_common::run_barrier_wave(n, [&](size_t t) {
        GenerationRequest req{};
        req.prompt_ids = prompts[t];
        req.max_tokens = max_tokens;
        req.greedy = greedy;
        req.temperature = greedy ? 0.0 : temperature;
        req.top_p = greedy ? 1.0 : top_p;
        req.top_k = greedy ? -1 : top_k;
        if (!greedy) {
            req.seed = seed_base + static_cast<int64_t>(t);
        }
        req.mtp_depth = 0;
        req.commit_to_cache = false;
        req.is_cancelled = is_cancelled;

        GenerationSummary sum{};
        if (reset_prof_after_first_tok) {
            bool saw_first = false;
            sum = backend.generate(req, [&](const GenerationToken&) {
                if (!saw_first) {
                    saw_first = true;
                    if (first_toks_seen.fetch_add(1, std::memory_order_acq_rel) + 1u == n) {
                        backend.reset_stage_profile();
                    }
                }
                return cli_common::received_signal() == 0;
            });
        } else {
            sum = backend.generate(req);
        }
        if (out_summaries != nullptr) {
            (*out_summaries)[t] = std::move(sum);
        }
    });
}

std::string resolve_muse_kv_dtype_label(const BenchOptions& opts) {
    if (opts.kv_cache_dtype_explicit) {
        return opts.kv_cache_dtype;
    }
    if (!opts.dry_run) {
        if (const char* env_dt = std::getenv("Q4_MUSE_KV_DTYPE");
            env_dt != nullptr && env_dt[0] != '\0') {
            bool is_nvfp4 = false;
            std::string ignored;
            if (cli_common::parse_kv_cache_dtype(env_dt, is_nvfp4, ignored)) {
                return is_nvfp4 ? "nvfp4" : "bf16";
            }
        }
    }
    return opts.kv_cache_dtype;
}

bool run_muse_bench(const BenchOptions& opts, MuseBenchReport& rep, std::string& err) {
    rep = MuseBenchReport{};
    rep.dry_run = opts.dry_run;
    rep.profile_stages = opts.profile_stages;
    rep.model_dir = opts.model_dir;
    if (rep.model_dir.empty()) {
        if (const char* env_muse = std::getenv("Q4_MUSE_MODEL_DIR");
            env_muse != nullptr && env_muse[0] != '\0') {
            rep.model_dir = env_muse;
        } else if (const char* env_model = std::getenv("Q4_MODEL_DIR");
                   env_model != nullptr && env_model[0] != '\0') {
            rep.model_dir = env_model;
        }
    }
    if (!opts.dry_run && rep.model_dir.empty()) {
        err = "missing model directory: pass --model <dir> or set Q4_MUSE_MODEL_DIR / Q4_MODEL_DIR";
        return false;
    }
    rep.dflash_model = opts.dflash_model_dir;
    if (rep.dflash_model.empty()) {
        if (const char* env_df = std::getenv("Q4_MUSE_DFLASH2_MODEL_DIR");
            env_df != nullptr && env_df[0] != '\0') {
            rep.dflash_model = env_df;
        } else if (const char* env_df2 = std::getenv("Q4_DFLASH_MODEL_DIR");
                   env_df2 != nullptr && env_df2[0] != '\0') {
            rep.dflash_model = env_df2;
        }
    }
    rep.dflash_block_size = opts.dflash_block_size;
    rep.kv_cache_dtype = resolve_muse_kv_dtype_label(opts);
    rep.decode_steps = std::max<size_t>(1, opts.decode_steps);
    rep.temperature = opts.temperature;
    rep.top_p = opts.top_p;
    rep.top_k = opts.top_k;
    rep.max_kv_pages = opts.max_kv_pages;
    rep.all_greedy_exact = true;
    rep.passed = true;

    const std::vector<size_t> ar_batches =
        opts.batches_explicit ? opts.batches : std::vector<size_t>{1, 2, 4, 8, 16, 32, 64};
    std::vector<size_t> df_batches;
    if (!rep.dflash_model.empty()) {
        if (opts.batches_explicit) {
            for (size_t b : opts.batches) {
                if (b <= 8) df_batches.push_back(b);
            }
        } else {
            df_batches = {1, 2, 4, 8};
        }
    }

    size_t max_ar_batch = 1;
    for (size_t b : ar_batches) max_ar_batch = std::max(max_ar_batch, b);
    size_t max_df_batch = 1;
    for (size_t b : df_batches) max_df_batch = std::max(max_df_batch, b);

    auto make_cfg = [&](bool enable_dflash) -> BackendConfig {
        const size_t mb = enable_dflash ? std::max<size_t>(32, max_df_batch)
                                        : std::max<size_t>(32, max_ar_batch);
        const size_t min_resident_states =
            mb <= std::numeric_limits<size_t>::max() - 2
                ? mb + 2
                : std::numeric_limits<size_t>::max();
        BackendConfig bcfg{};
        apply_common_backend_config(bcfg, opts);
        bcfg.model_dir = rep.model_dir;
        bcfg.architecture =
            opts.architecture.empty() ? std::string("muse_glimmer") : opts.architecture;
        bcfg.dry_run = opts.dry_run;
        bcfg.mtp_depth = 0;
        bcfg.dflash_model_dir = enable_dflash ? rep.dflash_model : std::string{};
        bcfg.dflash_block_size = opts.dflash_block_size;
        bcfg.max_kv_pages = opts.max_kv_pages;
        bcfg.max_resident_states = std::max(opts.max_resident_states, min_resident_states);
        bcfg.scratch_arena_bytes = opts.scratch_bytes;
        bcfg.max_batch_size = mb;
        bcfg.enable_cuda_graphs = true;
        return bcfg;
    };

    struct SavedArBaseline {
        size_t batch_size = 0;
        std::vector<std::vector<int32_t>> prompts;
        std::vector<std::vector<int32_t>> outputs;
        size_t total_tokens = 0;
        double wall_ms = 0.0;
        double tok_s = 0.0;
    };
    std::vector<SavedArBaseline> ar_baselines;

    try {
        // -----------------------------------------------------------------
        // Step 1: standard token-by-token generation backend (ColdStartProfile + decode + prefill)
        // -----------------------------------------------------------------
        const BackendConfig ar_cfg = make_cfg(/*enable_dflash=*/false);
        StartupTimer init_timer;
        std::unique_ptr<IEngineBackend> ar_backend;
        if (opts.dry_run) {
            ar_backend = std::make_unique<DryRunBackend>(ar_cfg);
        } else {
            ar_backend = create_engine_backend(ar_cfg, &err);
            if (!ar_backend) return false;
        }
        const double init_wall_ms = init_timer.elapsed_ms();
        rep.budget = ar_backend->budget();

        const size_t page_tokens =
            ar_backend->model_spec().session_geometry.page_tokens > 0
                ? ar_backend->model_spec().session_geometry.page_tokens
                : 256u;
        rep.page_tokens = page_tokens;

        rep.has_cold_start = true;
        if (auto cs = cli_common::query_cold_start_profile(*ar_backend)) {
            rep.cold_start = *cs;
        } else {
            rep.cold_start.weights_h2d_ms = init_wall_ms;
            rep.cold_start.total_ms = init_wall_ms;
            rep.cold_start.loaded_weight_bytes = rep.budget.weights.total_vram_bytes();
        }

        const size_t usable_pages = ar_cfg.max_kv_pages > 2 ? (ar_cfg.max_kv_pages - 2) : 0;
        auto fits_kv_pages = [&](size_t tokens) -> bool {
            if (usable_pages == 0) return false;
            const size_t needed = (tokens + page_tokens - 1u) / page_tokens;
            return needed <= usable_pages;
        };

        auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

        if (opts.warmup_steps > 0 && !is_cancelled()) {
            GenerationRequest warm{};
            warm.prompt_ids = make_synthetic_prompt(32, 13);
            warm.max_tokens = opts.warmup_steps;
            warm.greedy = true;
            warm.commit_to_cache = false;
            warm.is_cancelled = is_cancelled;
            (void)ar_backend->generate(warm);
        }

        // Optional real Muse prompts when --prompt-preset real is selected.
        // Live mode loads the model's BPE tokenizer strictly (reporting errors cleanly instead
        // of silently falling back to magic token IDs); dry-run stays pure CPU without disk I/O.
        std::vector<std::vector<int32_t>> real_prompts;
        if (opts.prompt_preset == "real") {
            static const std::array<const char*, 8> kRealTexts = {{
                "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number iteratively.\"\"\"\n",
                "def binary_search(arr: list[int], target: int) -> int:\n    \"\"\"Return index of target in sorted arr or -1.\"\"\"\n",
                "def quicksort(arr: list[int]) -> list[int]:\n    \"\"\"Sort a list of integers using quicksort.\"\"\"\n",
                "def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:\n    \"\"\"Multiply two dense matrices.\"\"\"\n",
                "def sieve_primes(limit: int) -> list[int]:\n    \"\"\"Return all prime numbers up to limit using Sieve of Eratosthenes.\"\"\"\n",
                "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    \"\"\"Merge two sorted lists in O(n+m) time.\"\"\"\n",
                "class LRUCache:\n    \"\"\"O(1) get/put Least Recently Used cache.\"\"\"\n    def __init__(self, capacity: int):\n",
                "def dijkstra(graph: dict[int, list[tuple[int, int]]], start: int) -> dict[int, int]:\n    \"\"\"Compute shortest path distances from start.\"\"\"\n",
            }};

            if (opts.dry_run) {
                for (const char* text : kRealTexts) {
                    real_prompts.push_back(encode_text_prefix_preserving(text));
                }
            } else {
                const std::filesystem::path tok_path = resolve_tokenizer_json_path(rep.model_dir);
                if (!std::filesystem::exists(tok_path)) {
                    err = "failed to load tokenizer for --mode muse --prompt-preset real: "
                          "tokenizer file not found: " + tok_path.string();
                    return false;
                }
                BpeTokenizer tok;
                try {
                    tok = BpeTokenizer::from_file(tok_path.string());
                } catch (const std::exception& ex) {
                    err = "failed to load tokenizer for --mode muse --prompt-preset real from " +
                          tok_path.string() + ": " + ex.what();
                    return false;
                }
                if (!tok.is_loaded()) {
                    err = "tokenizer loaded empty for --mode muse --prompt-preset real: " +
                          tok_path.string();
                    return false;
                }
                const size_t vocab_limit =
                    ar_backend->vocab_size() > 0 ? ar_backend->vocab_size() : tok.vocab_size();
                const int32_t bos_id = ar_backend->model_spec().bos_token_id;
                for (size_t i = 0; i < kRealTexts.size(); ++i) {
                    std::vector<int32_t> ids;
                    if (bos_id >= 0 && static_cast<uint64_t>(bos_id) < vocab_limit) {
                        ids.push_back(bos_id);
                    }
                    const auto enc = tok.encode(kRealTexts[i], /*parse_special=*/false);
                    if (enc.empty()) {
                        err = "tokenizer produced empty token sequence for --mode muse real prompt #" +
                              std::to_string(i);
                        return false;
                    }
                    ids.reserve(ids.size() + enc.size());
                    for (int64_t id : enc) {
                        if (id < 0 || static_cast<uint64_t>(id) >= vocab_limit) {
                            err = "tokenized id out of vocab range in --mode muse real prompt #" +
                                  std::to_string(i) + ": " + std::to_string(id);
                            return false;
                        }
                        ids.push_back(static_cast<int32_t>(id));
                    }
                    real_prompts.push_back(std::move(ids));
                }
            }
        }
        auto make_decode_prompt = [&](size_t lane, size_t b_idx) -> std::vector<int32_t> {
            if (!real_prompts.empty()) {
                return real_prompts[(b_idx * 3u + lane) % real_prompts.size()];
            }
            return make_synthetic_prompt(
                opts.prompt_len, static_cast<int32_t>(1000 + ((b_idx * 97 + lane) % 900)));
        };

        // 1A) AR Decode sweep.
        for (size_t b_idx = 0; b_idx < ar_batches.size(); ++b_idx) {
            if (is_cancelled()) break;
            const size_t b = ar_batches[b_idx];
            ar_backend->reset_session_cache();

            std::vector<std::vector<int32_t>> prewarm_prompts(b);
            std::vector<std::vector<int32_t>> prompts(b);
            for (size_t t = 0; t < b; ++t) {
                prewarm_prompts[t] = make_synthetic_prompt(
                    16, static_cast<int32_t>(3000 + ((b_idx * 97 + t) % 900)));
                prompts[t] = make_decode_prompt(t, b_idx);
            }
            (void)run_muse_barrier_wave(*ar_backend, prewarm_prompts, 2,
                                        /*greedy=*/true, 0.0, 1.0, -1, 0, nullptr);
            if (is_cancelled()) break;

            size_t match_idx = kDefaultCudaGraphBuckets.size();
            const size_t match_bucket =
                match_cuda_graph_bucket(b, ar_cfg.max_batch_size, match_idx);
            const BackendMetrics metrics_before = ar_backend->metrics();
            const uint64_t extra_before =
                (match_bucket > 32)
                    ? cli_common::query_extra_graph_bucket_hits(*ar_backend, match_bucket)
                    : 0u;
            std::vector<GenerationSummary> sums;
            const double wall_ms = run_muse_barrier_wave(
                *ar_backend, prompts, rep.decode_steps,
                /*greedy=*/true, 0.0, 1.0, -1, 0, &sums);
            const BackendMetrics metrics_after = ar_backend->metrics();
            const uint64_t extra_after =
                (match_bucket > 32)
                    ? cli_common::query_extra_graph_bucket_hits(*ar_backend, match_bucket)
                    : 0u;

            if (!opts.dry_run && opts.profile_stages && !is_cancelled()) {
                const size_t prof_steps =
                    std::max<size_t>(2u, std::min<size_t>(rep.decode_steps, 5u));
                StageProfileScope prof_scope(*ar_backend, true);
                (void)run_muse_barrier_wave(*ar_backend, prompts, prof_steps,
                                            /*greedy=*/true, 0.0, 1.0, -1, 0, nullptr,
                                            /*reset_prof_after_first_tok=*/true);
                if (auto labeled =
                        prof_scope.finish_labeled("muse_ar_decode_B" + std::to_string(b))) {
                    rep.stage_profiles.push_back(std::move(*labeled));
                }
            }

            size_t total_tokens = 0;
            double sum_ttft = 0.0;
            double sum_tpot = 0.0;
            size_t tpot_cnt = 0;
            for (const auto& s : sums) {
                total_tokens += s.output_ids.size();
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

            MuseArDecodeEntry e{};
            e.prompt_hashes.reserve(prompts.size());
            for (const auto& prompt : prompts) e.prompt_hashes.push_back(output_ids_fnv1a64(prompt));
            e.output_hashes.reserve(sums.size());
            for (const auto& s : sums) e.output_hashes.push_back(output_ids_fnv1a64(s.output_ids));
            e.batch_size = b;
            e.decode_steps = rep.decode_steps;
            e.total_decode_tokens = total_tokens;
            e.wall_ms = wall_ms;
            e.tokens_per_sec =
                wall_ms > 0.0 ? (static_cast<double>(total_tokens) / (wall_ms / 1000.0)) : 0.0;
            e.per_req_tok_s = b > 0 ? (e.tokens_per_sec / static_cast<double>(b)) : 0.0;
            e.ttft_ms = b > 0 ? (sum_ttft / static_cast<double>(b)) : 0.0;
            e.tpot_ms = tpot_cnt > 0 ? (sum_tpot / static_cast<double>(tpot_cnt)) : 0.0;
            e.cuda_graph_bucket = match_bucket;
            e.cuda_graph_bucket_hits = bucket_hit_delta;
            e.simulated = opts.dry_run;

            if (std::find(df_batches.begin(), df_batches.end(), b) != df_batches.end()) {
                SavedArBaseline base{};
                base.batch_size = b;
                base.prompts = std::move(prompts);
                base.outputs.reserve(sums.size());
                for (auto& s : sums) base.outputs.push_back(std::move(s.output_ids));
                base.total_tokens = total_tokens;
                base.wall_ms = wall_ms;
                base.tok_s = e.tokens_per_sec;
                ar_baselines.push_back(std::move(base));
            }
            rep.ar_decode_sweep.push_back(std::move(e));
        }

        // Capture any missing AR baselines if --batches was customized or df_batches had extras.
        for (size_t b : df_batches) {
            if (is_cancelled()) break;
            bool found = false;
            for (const auto& ab : ar_baselines) {
                if (ab.batch_size == b) {
                    found = true;
                    break;
                }
            }
            if (found) continue;
            ar_backend->reset_session_cache();
            std::vector<std::vector<int32_t>> prompts(b);
            for (size_t t = 0; t < b; ++t) {
                prompts[t] = make_synthetic_prompt(
                    opts.prompt_len, static_cast<int32_t>(2000 + b * 31 + t));
            }
            (void)run_muse_barrier_wave(*ar_backend, prompts, 2, true, 0.0, 1.0, -1, 0, nullptr);
            std::vector<GenerationSummary> sums;
            const double wall_ms = run_muse_barrier_wave(
                *ar_backend, prompts, rep.decode_steps, true, 0.0, 1.0, -1, 0, &sums);
            SavedArBaseline base{};
            base.batch_size = b;
            base.prompts = std::move(prompts);
            for (auto& s : sums) {
                base.total_tokens += s.output_ids.size();
                base.outputs.push_back(std::move(s.output_ids));
            }
            base.wall_ms = wall_ms;
            base.tok_s =
                wall_ms > 0.0 ? (static_cast<double>(base.total_tokens) / (wall_ms / 1000.0)) : 0.0;
            ar_baselines.push_back(std::move(base));
        }

        // 1B) Cold Prefill sweep: 4K, 32K, 128K.
        if (opts.warmup_steps > 0 && fits_kv_pages(1024) && !is_cancelled()) {
            ar_backend->reset_session_cache();
            GenerationRequest pwarm{};
            pwarm.prompt_ids = make_synthetic_prompt(1024, 77);
            pwarm.max_tokens = 1;
            pwarm.greedy = true;
            pwarm.commit_to_cache = false;
            pwarm.is_cancelled = is_cancelled;
            (void)ar_backend->generate(pwarm);
        }
        constexpr std::array<std::pair<const char*, size_t>, 3> kMuseColdCases = {{
            {"4K", 4096},
            {"32K", 32768},
            {"128K", 131072},
        }};
        for (size_t i = 0; i < kMuseColdCases.size(); ++i) {
            if (is_cancelled()) break;
            if (!fits_kv_pages(kMuseColdCases[i].second)) {
                rep.skipped_prefill_cases.emplace_back(kMuseColdCases[i].first);
                continue;
            }
            ar_backend->reset_session_cache();
            GenerationRequest req{};
            req.prompt_ids =
                make_synthetic_prompt(kMuseColdCases[i].second, static_cast<int32_t>(100 + i));
            req.max_tokens = 1;
            req.greedy = true;
            req.commit_to_cache = false;
            req.is_cancelled = is_cancelled;
            StageProfileScope prof_scope(*ar_backend, !opts.dry_run && opts.profile_stages);
            const auto sum = ar_backend->generate(req);
            if (auto labeled =
                    prof_scope.finish_labeled(std::string("muse_cold_") + kMuseColdCases[i].first)) {
                rep.stage_profiles.push_back(std::move(*labeled));
            }
            ColdEntry e{};
            e.name = kMuseColdCases[i].first;
            e.prompt_tokens = sum.prompt_tokens;
            e.recompute_tokens = sum.prefill_recompute_tokens;
            e.ttft_ms = sum.simulated_ttft_ms;
            e.tpot_ms = sum.simulated_tpot_ms;
            e.tokens_per_sec =
                e.ttft_ms > 0.0 ? (static_cast<double>(e.recompute_tokens) / (e.ttft_ms / 1000.0))
                                : 0.0;
            e.cuda_graph_bucket = sum.last_cuda_graph_bucket;
            e.simulated = opts.dry_run;
            rep.cold_prefill.push_back(std::move(e));
        }

        // 1C) Incremental prefix cache sweep: 32K+512, 128K+512.
        constexpr std::array<std::pair<const char*, size_t>, 2> kMuseIncCases = {{
            {"32K+512", 32768},
            {"128K+512", 131072},
        }};
        constexpr size_t kAppendTokens = 512;
        for (size_t i = 0; i < kMuseIncCases.size(); ++i) {
            if (is_cancelled()) break;
            const size_t total_tokens = kMuseIncCases[i].second + kAppendTokens;
            if (!fits_kv_pages(total_tokens)) {
                rep.skipped_prefill_cases.emplace_back(kMuseIncCases[i].first);
                continue;
            }
            ar_backend->reset_session_cache();
            auto full_prompt =
                make_synthetic_prompt(total_tokens, static_cast<int32_t>(500 + i * 17));

            GenerationRequest warm{};
            warm.prompt_ids.assign(
                full_prompt.begin(),
                full_prompt.begin() + static_cast<ptrdiff_t>(kMuseIncCases[i].second));
            warm.max_tokens = 0;
            warm.greedy = true;
            warm.commit_to_cache = true;
            warm.is_cancelled = is_cancelled;
            const auto warm_sum = ar_backend->generate(warm);
            if (is_cancelled()) break;

            GenerationRequest inc{};
            inc.session_id = warm_sum.session_id;
            inc.prompt_ids = std::move(full_prompt);
            inc.max_tokens = 1;
            inc.greedy = true;
            inc.commit_to_cache = true;
            inc.is_cancelled = is_cancelled;
            const auto inc_sum = ar_backend->generate(inc);

            IncrementalEntry e{};
            e.name = kMuseIncCases[i].first;
            e.base_tokens = kMuseIncCases[i].second;
            e.append_tokens = kAppendTokens;
            e.matched_tokens = inc_sum.prefix_matched_tokens;
            e.recompute_tokens = inc_sum.prefill_recompute_tokens;
            e.aligned_vllm_recompute_tokens = inc_sum.aligned_vllm_recompute_tokens;
            e.resident_tail_saved_tokens = inc_sum.resident_tail_saved_tokens;
            e.prefix_match_kind = std::string(prefix_match_kind_name(inc_sum.prefix_match_kind));
            e.ttft_ms = inc_sum.simulated_ttft_ms;
            e.tpot_ms = inc_sum.simulated_tpot_ms;
            e.tokens_per_sec =
                e.ttft_ms > 0.0 ? (static_cast<double>(e.recompute_tokens) / (e.ttft_ms / 1000.0))
                                : 0.0;
            e.simulated = opts.dry_run;
            rep.incremental_prefill.push_back(std::move(e));
        }

        // Release standard backend VRAM before Step 2 (DFlash2-16).
        ar_backend.reset();

        // -----------------------------------------------------------------
        // Step 2: Optional DFlash2-16 Sweep (B = 1, 2, 4, 8)
        // -----------------------------------------------------------------
        if (!rep.dflash_model.empty() && !df_batches.empty() && !is_cancelled()) {
            const BackendConfig df_cfg = make_cfg(/*enable_dflash=*/true);
            std::unique_ptr<IEngineBackend> df_backend;
            if (opts.dry_run) {
                df_backend = std::make_unique<DryRunBackend>(df_cfg);
            } else {
                df_backend = create_engine_backend(df_cfg, &err);
                if (!df_backend) return false;
            }

            if (opts.warmup_steps > 0 && !is_cancelled()) {
                GenerationRequest warm{};
                warm.prompt_ids = make_synthetic_prompt(32, 19);
                warm.max_tokens = opts.warmup_steps;
                warm.greedy = true;
                warm.commit_to_cache = false;
                warm.is_cancelled = is_cancelled;
                (void)df_backend->generate(warm);
            }

            for (size_t b : df_batches) {
                if (is_cancelled()) break;
                const SavedArBaseline* base = nullptr;
                for (const auto& ab : ar_baselines) {
                    if (ab.batch_size == b) {
                        base = &ab;
                        break;
                    }
                }
                if (base == nullptr) continue;

                const size_t df_prewarm_tokens =
                    std::max<size_t>(opts.dflash_block_size * 4u, 48u);
                auto prewarm_df_mode = [&](bool greedy, int64_t seed_base) {
                    if (b == 4u && base->prompts.size() >= 3u) {
                        std::vector<std::vector<int32_t>> sub3(
                            base->prompts.begin(), base->prompts.begin() + 3);
                        df_backend->reset_session_cache();
                        (void)run_muse_barrier_wave(*df_backend, sub3, df_prewarm_tokens,
                                                    greedy, opts.temperature, opts.top_p,
                                                    opts.top_k, seed_base + 30, nullptr);
                    } else if (b == 8u && base->prompts.size() >= 6u) {
                        std::vector<std::vector<int32_t>> sub6(
                            base->prompts.begin(), base->prompts.begin() + 6);
                        df_backend->reset_session_cache();
                        (void)run_muse_barrier_wave(*df_backend, sub6, df_prewarm_tokens,
                                                    greedy, opts.temperature, opts.top_p,
                                                    opts.top_k, seed_base + 60, nullptr);
                    }
                    df_backend->reset_session_cache();
                    (void)run_muse_barrier_wave(*df_backend, base->prompts, df_prewarm_tokens,
                                                greedy, opts.temperature, opts.top_p,
                                                opts.top_k, seed_base, nullptr);
                    df_backend->reset_session_cache();
                };
                prewarm_df_mode(/*greedy=*/true, 0);

                // Greedy parity pass vs AR baseline.
                {
                    std::vector<GenerationSummary> df_sums;
                    const double df_wall_ms = run_muse_barrier_wave(
                        *df_backend, base->prompts, rep.decode_steps,
                        /*greedy=*/true, 0.0, 1.0, -1, 0, &df_sums);
                    if (!opts.dry_run && opts.profile_stages && !is_cancelled()) {
                        const size_t prof_steps =
                            std::max<size_t>(2u, std::min<size_t>(rep.decode_steps, 32u));
                        df_backend->reset_session_cache();
                        StageProfileScope prof_scope(*df_backend, true);
                        (void)run_muse_barrier_wave(*df_backend, base->prompts, prof_steps,
                                                    /*greedy=*/true, 0.0, 1.0, -1, 0, nullptr,
                                                    /*reset_prof_after_first_tok=*/true);
                        if (auto labeled = prof_scope.finish_labeled(
                                "muse_dflash_greedy_B" + std::to_string(b))) {
                            rep.stage_profiles.push_back(std::move(*labeled));
                        }
                    }
                    MuseDFlashEntry e{};
                    e.batch_size = b;
                    e.sampling = "greedy";
                    e.decode_steps = rep.decode_steps;
                    e.ar_tokens = base->total_tokens;
                    e.ar_wall_ms = base->wall_ms;
                    e.ar_tok_s = base->tok_s;
                    e.dflash_wall_ms = df_wall_ms;
                    e.total_seqs = b;
                    e.simulated = opts.dry_run;
                    for (size_t t = 0; t < b; ++t) {
                        e.dflash_tokens += df_sums[t].output_ids.size();
                        e.output_hashes.push_back(output_ids_fnv1a64(df_sums[t].output_ids));
                        e.drafted += df_sums[t].dflash_drafted_tokens;
                        e.accepted += df_sums[t].dflash_accepted_tokens;
                        e.verify_steps += df_sums[t].dflash_verify_steps;
                        const auto& a = base->outputs[t];
                        const auto& d = df_sums[t].output_ids;
                        if (a == d) {
                            ++e.exact_match_seqs;
                        } else if (e.first_mismatch_seq < 0) {
                            e.first_mismatch_seq = static_cast<int>(t);
                            const size_t min_len = std::min(a.size(), d.size());
                            size_t p = 0;
                            for (; p < min_len; ++p) {
                                if (a[p] != d[p]) break;
                            }
                            e.first_mismatch_pos = static_cast<int>(p);
                            e.first_mismatch_ar = p < a.size() ? a[p] : -1;
                            e.first_mismatch_df = p < d.size() ? d[p] : -1;
                        }
                    }
                    e.dflash_tok_s =
                        df_wall_ms > 0.0
                            ? (static_cast<double>(e.dflash_tokens) / (df_wall_ms / 1000.0))
                            : 0.0;
                    e.speedup = e.ar_tok_s > 0.0 ? (e.dflash_tok_s / e.ar_tok_s) : 0.0;
                    e.accept_rate = e.drafted > 0
                                        ? (static_cast<double>(e.accepted) /
                                           static_cast<double>(e.drafted))
                                        : 0.0;
                    e.mean_tokens_per_step =
                        e.verify_steps > 0
                            ? (static_cast<double>(e.accepted + e.verify_steps) /
                               static_cast<double>(e.verify_steps))
                            : 0.0;
                    e.passed = (e.exact_match_seqs == e.total_seqs);
                    if (!e.passed) {
                        rep.all_greedy_exact = false;
                        rep.passed = false;
                    }
                    rep.dflash_sweep.push_back(std::move(e));
                }

                // Optional stochastic pass when --temperature > 0.
                if (opts.temperature > 0.0 && !is_cancelled()) {
                    prewarm_df_mode(/*greedy=*/false, static_cast<int64_t>(8000 + b * 100));

                    std::vector<GenerationSummary> st_sums;
                    const double st_wall_ms = run_muse_barrier_wave(
                        *df_backend, base->prompts, rep.decode_steps,
                        /*greedy=*/false, opts.temperature, opts.top_p, opts.top_k,
                        static_cast<int64_t>(9000 + b * 100), &st_sums);
                    MuseDFlashEntry e{};
                    e.batch_size = b;
                    e.sampling = "stoch";
                    e.decode_steps = rep.decode_steps;
                    e.ar_tokens = base->total_tokens;
                    e.ar_wall_ms = base->wall_ms;
                    e.ar_tok_s = base->tok_s;
                    e.dflash_wall_ms = st_wall_ms;
                    e.total_seqs = b;
                    e.simulated = opts.dry_run;
                    for (size_t t = 0; t < b; ++t) {
                        e.dflash_tokens += st_sums[t].output_ids.size();
                        e.output_hashes.push_back(output_ids_fnv1a64(st_sums[t].output_ids));
                        e.drafted += st_sums[t].dflash_drafted_tokens;
                        e.accepted += st_sums[t].dflash_accepted_tokens;
                        e.verify_steps += st_sums[t].dflash_verify_steps;
                    }
                    e.dflash_tok_s =
                        st_wall_ms > 0.0
                            ? (static_cast<double>(e.dflash_tokens) / (st_wall_ms / 1000.0))
                            : 0.0;
                    e.speedup = e.ar_tok_s > 0.0 ? (e.dflash_tok_s / e.ar_tok_s) : 0.0;
                    e.accept_rate = e.drafted > 0
                                        ? (static_cast<double>(e.accepted) /
                                           static_cast<double>(e.drafted))
                                        : 0.0;
                    e.mean_tokens_per_step =
                        e.verify_steps > 0
                            ? (static_cast<double>(e.accepted + e.verify_steps) /
                               static_cast<double>(e.verify_steps))
                            : 0.0;
                    e.passed = (e.dflash_tokens > 0);
                    if (!e.passed) rep.passed = false;
                    rep.dflash_sweep.push_back(std::move(e));
                }
            }
        }
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }

    return true;
}

std::string format_muse_report_text(const MuseBenchReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "q4_bench report (mode=muse, dry_run=" << (r.dry_run ? "true" : "false")
       << ", kv_cache_dtype=" << r.kv_cache_dtype
       << ", page_tokens=" << r.page_tokens
       << ", max_kv_pages=" << r.max_kv_pages
       << ", decode_steps=" << r.decode_steps;
    if (!r.dflash_model.empty()) {
        os << ", dflash_model=" << r.dflash_model
           << ", dflash_block_size=" << r.dflash_block_size;
    }
    os << ")\n";
    if (r.has_cold_start) {
        os << "Cold Start: total_ms=" << r.cold_start.total_ms
           << " weights_h2d_ms=" << r.cold_start.weights_h2d_ms
           << " pool_alloc_ms=" << r.cold_start.pool_alloc_ms
           << " warmup_ms=" << r.cold_start.warmup_ms
           << " weight_gb_s=" << r.cold_start.effective_gb_per_sec() << "\n";
    }
    if (!r.ar_decode_sweep.empty()) {
        os << "Muse AR Decode Sweep (" << (r.dry_run ? "simulated" : "live") << "):\n";
        for (const auto& e : r.ar_decode_sweep) {
            os << "  B=" << std::setw(2) << e.batch_size
               << " bucket=" << std::setw(2) << e.cuda_graph_bucket
               << " hits=" << e.cuda_graph_bucket_hits
               << " ttft_ms=" << e.ttft_ms
               << " tpot_ms=" << e.tpot_ms
               << " per_req=" << e.per_req_tok_s
               << " tok/s=" << e.tokens_per_sec
               << " wall_ms=" << e.wall_ms << "\n";
        }
    }
    if (!r.dflash_sweep.empty()) {
        os << "Muse DFlash2-" << r.dflash_block_size << " Sweep ("
           << (r.dry_run ? "simulated" : "live") << "):\n";
        for (const auto& e : r.dflash_sweep) {
            os << "  B=" << std::setw(2) << e.batch_size
               << " " << std::setw(6) << e.sampling;
            if (e.sampling == "greedy") {
                os << " exact=" << e.exact_match_seqs << "/" << e.total_seqs
                   << (e.passed ? " [PASS]" : " [MISMATCH]");
            } else {
                os << (e.passed ? " [STOCH]" : " [STOCH-FAIL]");
            }
            os << " ar_tok/s=" << e.ar_tok_s
               << " df_tok/s=" << e.dflash_tok_s
               << " speedup=" << e.speedup << "x"
               << " accept=" << e.accepted << "/" << e.drafted
               << " (" << (e.accept_rate * 100.0) << "%)"
               << " tok/step=" << e.mean_tokens_per_step;
            if (e.sampling == "greedy" && !e.passed) {
                os << " first_diff(seq=" << e.first_mismatch_seq
                   << ",pos=" << e.first_mismatch_pos
                   << ",ar=" << e.first_mismatch_ar
                   << ",df=" << e.first_mismatch_df << ")";
            }
            os << "\n";
        }
    }
    if (!r.cold_prefill.empty()) {
        os << "Muse Cold Prefill (" << (r.dry_run ? "simulated" : "live") << "):\n";
        for (const auto& e : r.cold_prefill) {
            os << "  " << std::setw(6) << e.name
               << " tokens=" << e.prompt_tokens
               << " recompute=" << e.recompute_tokens
               << " ttft_ms=" << e.ttft_ms
               << " tok/s=" << e.tokens_per_sec << "\n";
        }
    }
    if (!r.incremental_prefill.empty()) {
        os << "Muse Incremental Prefix Cache (" << (r.dry_run ? "simulated" : "live") << "):\n";
        for (const auto& e : r.incremental_prefill) {
            os << "  " << std::setw(10) << e.name
               << " matched=" << e.matched_tokens
               << " recompute=" << e.recompute_tokens
               << " saved=" << e.resident_tail_saved_tokens
               << " kind=" << e.prefix_match_kind
               << " ttft_ms=" << e.ttft_ms
               << " tok/s=" << e.tokens_per_sec << "\n";
        }
    }
    if (!r.skipped_prefill_cases.empty()) {
        os << "Skipped prefill cases (exceed KV pages):";
        for (const auto& s : r.skipped_prefill_cases) os << " " << s;
        os << "\n";
    }
    os << "Summary: all_greedy_exact=" << (r.all_greedy_exact ? "true" : "false")
       << " passed=" << (r.passed ? "true" : "false") << "\n";
    append_stage_profiles_text(os, r.profile_stages, r.dry_run, r.stage_profiles);
    return os.str();
}

std::string format_muse_report_json(const MuseBenchReport& r, const BenchOptions& opts) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"mode\":\"muse\""
       << ",\"prompt_preset\":\"" << json_escape(opts.prompt_preset) << "\"";
    if (opts.prompt_preset == "synthetic") os << ",\"prompt_len\":" << opts.prompt_len;
    append_run_config_json(os, opts.warmup_steps);
    os << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"model\":\"" << json_escape(r.model_dir) << "\""
       << ",\"dflash_model\":\"" << json_escape(r.dflash_model) << "\""
       << ",\"dflash_block_size\":" << r.dflash_block_size
       << ",\"kv_cache_dtype\":\"" << json_escape(r.kv_cache_dtype) << "\""
       << ",\"page_tokens\":" << r.page_tokens
       << ",\"max_kv_pages\":" << r.max_kv_pages
       << ",\"decode_steps\":" << r.decode_steps
       << ",\"temperature\":" << sampling_parameter_json(r.temperature)
       << ",\"top_p\":" << sampling_parameter_json(r.top_p)
       << ",\"top_k\":" << r.top_k
       << ",\"all_greedy_exact\":" << (r.all_greedy_exact ? "true" : "false")
       << ",\"passed\":" << (r.passed ? "true" : "false")
       << ",\"vram_budget\":" << format_budget_json(r.budget);
    if (r.has_cold_start) {
        os << ",\"cold_start\":" << r.cold_start.format_json();
    }
    os << ",\"ar_decode_sweep\":[";
    for (size_t i = 0; i < r.ar_decode_sweep.size(); ++i) {
        const auto& e = r.ar_decode_sweep[i];
        if (i > 0) os << ",";
        os << "{\"batch_size\":" << e.batch_size
           << ",\"decode_steps\":" << e.decode_steps
           << ",\"total_decode_tokens\":" << e.total_decode_tokens
           << ",\"wall_ms\":" << e.wall_ms
           << ",\"tokens_per_sec\":" << e.tokens_per_sec
           << ",\"per_req_tok_s\":" << e.per_req_tok_s
           << ",\"ttft_ms\":" << e.ttft_ms
           << ",\"tpot_ms\":" << e.tpot_ms
           << ",\"cuda_graph_bucket\":" << e.cuda_graph_bucket
           << ",\"cuda_graph_bucket_hits\":" << e.cuda_graph_bucket_hits
           << ",\"simulated\":" << (e.simulated ? "true" : "false");
        append_id_hashes_json(os, e.prompt_hashes, "prompt_ids_fnv1a64");
        append_id_hashes_json(os, e.output_hashes);
        os << "}";
    }
    os << "],\"dflash_sweep\":[";
    for (size_t i = 0; i < r.dflash_sweep.size(); ++i) {
        const auto& e = r.dflash_sweep[i];
        if (i > 0) os << ",";
        os << "{\"batch_size\":" << e.batch_size
           << ",\"sampling\":\"" << json_escape(e.sampling) << "\""
           << ",\"decode_steps\":" << e.decode_steps
           << ",\"ar_tokens\":" << e.ar_tokens
           << ",\"dflash_tokens\":" << e.dflash_tokens
           << ",\"ar_wall_ms\":" << e.ar_wall_ms
           << ",\"dflash_wall_ms\":" << e.dflash_wall_ms
           << ",\"ar_tok_s\":" << e.ar_tok_s
           << ",\"dflash_tok_s\":" << e.dflash_tok_s
           << ",\"speedup\":" << e.speedup
           << ",\"drafted\":" << e.drafted
           << ",\"accepted\":" << e.accepted
           << ",\"verify_steps\":" << e.verify_steps
           << ",\"accept_rate\":" << e.accept_rate
           << ",\"mean_tokens_per_step\":" << e.mean_tokens_per_step
           << ",\"exact_match_seqs\":" << e.exact_match_seqs
           << ",\"total_seqs\":" << e.total_seqs
           << ",\"first_mismatch_seq\":" << e.first_mismatch_seq
           << ",\"first_mismatch_pos\":" << e.first_mismatch_pos
           << ",\"first_mismatch_ar\":" << e.first_mismatch_ar
           << ",\"first_mismatch_df\":" << e.first_mismatch_df
           << ",\"passed\":" << (e.passed ? "true" : "false")
           << ",\"simulated\":" << (e.simulated ? "true" : "false");
        append_id_hashes_json(os, e.output_hashes);
        os << "}";
    }
    os << "],\"cold_prefill\":[";
    for (size_t i = 0; i < r.cold_prefill.size(); ++i) {
        const auto& e = r.cold_prefill[i];
        if (i > 0) os << ",";
        os << "{\"name\":\"" << json_escape(e.name) << "\""
           << ",\"prompt_tokens\":" << e.prompt_tokens
           << ",\"recompute_tokens\":" << e.recompute_tokens
           << ",\"tokens_per_sec\":" << e.tokens_per_sec
           << ",\"ttft_ms\":" << e.ttft_ms
           << ",\"tpot_ms\":" << e.tpot_ms
           << ",\"cuda_graph_bucket\":" << e.cuda_graph_bucket
           << ",\"simulated\":" << (e.simulated ? "true" : "false") << "}";
    }
    os << "],\"incremental_prefill\":[";
    for (size_t i = 0; i < r.incremental_prefill.size(); ++i) {
        const auto& e = r.incremental_prefill[i];
        if (i > 0) os << ",";
        os << "{\"name\":\"" << json_escape(e.name) << "\""
           << ",\"base_tokens\":" << e.base_tokens
           << ",\"append_tokens\":" << e.append_tokens
           << ",\"matched_tokens\":" << e.matched_tokens
           << ",\"recompute_tokens\":" << e.recompute_tokens
           << ",\"aligned_vllm_recompute_tokens\":" << e.aligned_vllm_recompute_tokens
           << ",\"resident_tail_saved_tokens\":" << e.resident_tail_saved_tokens
           << ",\"prefix_match_kind\":\"" << json_escape(e.prefix_match_kind) << "\""
           << ",\"tokens_per_sec\":" << e.tokens_per_sec
           << ",\"ttft_ms\":" << e.ttft_ms
           << ",\"tpot_ms\":" << e.tpot_ms
           << ",\"simulated\":" << (e.simulated ? "true" : "false") << "}";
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

bool run_muse_mode(const BenchOptions& opts,
                   std::string& out_report,
                   bool& out_passed,
                   std::string& err) {
    MuseBenchReport rep;
    if (!run_muse_bench(opts, rep, err)) {
        return false;
    }
    out_passed = rep.passed;
    out_report = opts.json ? format_muse_report_json(rep, opts) : format_muse_report_text(rep);
    return true;
}

} // namespace q4::engine::bench
