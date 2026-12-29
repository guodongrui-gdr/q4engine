#include "engine/apps/bench_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4::engine::bench {

namespace {

size_t required_kv_pages(size_t tokens, size_t page_tokens) noexcept {
    if (tokens == 0 || page_tokens == 0) return 0;
    return 1u + (tokens - 1u) / page_tokens;
}

} // namespace

BenchReport run_dry_run_bench(const BenchOptions& opts) {
    size_t max_batch = 1;
    for (size_t b : opts.batches) {
        if (b > max_batch) max_batch = b;
    }
    const size_t min_resident_states =
        max_batch <= std::numeric_limits<size_t>::max() - 2
            ? max_batch + 2
            : std::numeric_limits<size_t>::max();

    BackendConfig bcfg{};
    apply_common_backend_config(bcfg, opts);
    bcfg.dry_run = true;
    bcfg.mtp_depth = opts.mtp_depth;
    bcfg.dflash_model_dir = opts.dflash_model_dir;
    bcfg.dflash_block_size = opts.dflash_block_size;
    // Default 512 KV pages handles full 1M+ easily; explicit --max-kv-pages is respected as-is.
    bcfg.max_kv_pages =
        opts.max_kv_pages_explicit ? opts.max_kv_pages : std::max<size_t>(opts.max_kv_pages, 256);
    bcfg.max_kv_pages_explicit = opts.max_kv_pages_explicit;
    bcfg.max_resident_states =
        std::max(opts.max_resident_states, std::max<size_t>(16, min_resident_states));
    bcfg.max_batch_size = std::max<size_t>(32, max_batch);
    bcfg.scratch_arena_bytes = opts.scratch_bytes;

    DryRunBackend backend(bcfg);

    const size_t effective_kv_pages =
        backend.budget().max_kv_pages > 0 ? backend.budget().max_kv_pages : bcfg.max_kv_pages;
    const size_t usable_pages = effective_kv_pages > 2 ? (effective_kv_pages - 2) : 0;
    const size_t page_tokens =
        backend.model_spec().session_geometry.page_tokens > 0
            ? backend.model_spec().session_geometry.page_tokens
            : SessionGeometry::kPageTokens;
    const size_t max_seq_len =
        backend.model_spec().session_geometry.max_context_tokens > 0
            ? std::min(bcfg.max_seq_len, backend.model_spec().session_geometry.max_context_tokens)
            : bcfg.max_seq_len;
    auto fits_kv_pages = [&](size_t tokens) -> bool {
        if (usable_pages == 0) return false;
        return required_kv_pages(tokens, page_tokens) <= usable_pages;
    };

    BenchReport rep{};
    rep.mode = std::string(mode_name(opts.mode));
    rep.model_label = std::string(cli_common::format_model_budget_label(backend.model_spec()));
    rep.dry_run = true;
    rep.profile_stages = opts.profile_stages;
    if (opts.mode == BenchMode::Incremental && opts.repeat.has_value()) {
        rep.repeat = opts.repeat;
    }
    rep.mtp_depth = opts.mtp_depth;
    rep.dflash_model = opts.dflash_model_dir;
    rep.dflash_block_size = opts.dflash_block_size;
    rep.kv_cache_dtype = bcfg.kv_cache_dtype.empty() ? opts.kv_cache_dtype : bcfg.kv_cache_dtype;
    rep.max_kv_pages = effective_kv_pages;
    rep.usable_kv_pages = usable_pages;
    rep.page_tokens = page_tokens;
    rep.scratch_bytes = bcfg.scratch_arena_bytes;
    rep.budget = backend.budget();

    const bool do_cold = opts.mode == BenchMode::All || opts.mode == BenchMode::Cold;
    const bool do_inc = opts.mode == BenchMode::All || opts.mode == BenchMode::Incremental;
    const bool do_dec = opts.mode == BenchMode::All || opts.mode == BenchMode::Decode;
    auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

    if (do_cold) {
        const auto cold_cases = resolve_cold_cases(opts);
        for (size_t i = 0; i < cold_cases.size(); ++i) {
            if (is_cancelled()) break;
            if (cold_cases[i].prompt_tokens > max_seq_len ||
                !fits_kv_pages(cold_cases[i].prompt_tokens)) {
                continue;
            }
            backend.reset_session_cache();
            GenerationRequest req{};
            req.prompt_ids =
                make_synthetic_prompt(cold_cases[i].prompt_tokens, static_cast<int32_t>(100 + i));
            req.max_tokens = 1;
            req.greedy = (opts.temperature <= 0.0);
            req.temperature = opts.temperature;
            req.top_p = opts.top_p;
            req.top_k = opts.top_k;
            req.mtp_depth = opts.mtp_depth;
            req.commit_to_cache = false;
            req.is_cancelled = is_cancelled;
            const auto sum = backend.generate(req);

            ColdEntry e{};
            e.name = cold_cases[i].name;
            e.prompt_tokens = sum.prompt_tokens;
            e.recompute_tokens = sum.prefill_recompute_tokens;
            e.ttft_ms = sum.simulated_ttft_ms;
            e.tpot_ms = sum.simulated_tpot_ms;
            e.tokens_per_sec =
                e.ttft_ms > 0.0 ? (static_cast<double>(e.recompute_tokens) / (e.ttft_ms / 1000.0))
                                : 0.0;
            e.cuda_graph_bucket = sum.last_cuda_graph_bucket;
            e.simulated = true;
            rep.total_recompute_tokens += e.recompute_tokens;
            rep.cold_prefill.push_back(std::move(e));
        }
    }

    if (do_inc && !is_cancelled()) {
        const auto inc_cases = resolve_incremental_cases(opts);
        rep.inc_cases_configured = inc_cases.size();
        const size_t inc_repeats = rep.repeat.value_or(1u);
        for (size_t i = 0; i < inc_cases.size(); ++i) {
            if (is_cancelled()) break;
            const auto& c = inc_cases[i];
            const size_t total_tokens = c.base_tokens + c.append_tokens;
            const size_t req_pages = required_kv_pages(total_tokens, page_tokens);
            if (total_tokens > max_seq_len || !fits_kv_pages(total_tokens)) {
                SkippedIncrementalEntry sk{};
                sk.name = c.name;
                sk.base_tokens = c.base_tokens;
                sk.append_tokens = c.append_tokens;
                sk.required_pages = req_pages;
                sk.usable_pages = usable_pages;
                sk.reason = total_tokens > max_seq_len ? "exceeds_max_seq_len"
                                                       : "insufficient_kv_pages";
                rep.skipped_incremental_prefill.push_back(std::move(sk));
                continue;
            }
            for (size_t rep_idx = 0; rep_idx < inc_repeats; ++rep_idx) {
                if (is_cancelled()) break;
                backend.reset_session_cache();
                const int32_t seed = static_cast<int32_t>(500 + i * 17);
                auto full_prompt = make_synthetic_prompt(total_tokens, seed);

                GenerationRequest warm{};
                warm.prompt_ids.assign(
                    full_prompt.begin(),
                    full_prompt.begin() + static_cast<ptrdiff_t>(c.base_tokens));
                warm.max_tokens = 0;
                warm.greedy = true;
                warm.mtp_depth = 0;
                warm.commit_to_cache = true;
                warm.is_cancelled = is_cancelled;
                const auto warm_sum = backend.generate(warm);
                if (is_cancelled()) break;

                GenerationRequest inc{};
                inc.session_id = warm_sum.session_id;
                inc.prompt_ids = std::move(full_prompt);
                inc.max_tokens = 1;
                inc.greedy = true;
                inc.temperature = 0.0;
                inc.top_p = 1.0;
                inc.top_k = -1;
                inc.mtp_depth = opts.mtp_depth;
                inc.commit_to_cache = true;
                inc.is_cancelled = is_cancelled;
                const auto inc_sum = backend.generate(inc);

                IncrementalEntry e{};
                e.name = c.name;
                e.base_tokens = c.base_tokens;
                e.append_tokens = c.append_tokens;
                e.matched_tokens = inc_sum.prefix_matched_tokens;
                e.recompute_tokens = inc_sum.prefill_recompute_tokens;
                e.aligned_vllm_recompute_tokens = inc_sum.aligned_vllm_recompute_tokens;
                e.resident_tail_saved_tokens = inc_sum.resident_tail_saved_tokens;
                e.prefix_match_kind = std::string(prefix_match_kind_name(inc_sum.prefix_match_kind));
                e.ttft_ms = inc_sum.simulated_ttft_ms;
                e.tpot_ms = inc_sum.simulated_tpot_ms;
                e.warm_ms = warm_sum.simulated_ttft_ms;
                e.output_tokens = inc_sum.output_ids.size();
                e.output_hash = output_ids_fnv1a64(inc_sum.output_ids);
                e.finish_reason = inc_sum.finish_reason;
                e.indexpool_score_rounds = inc_sum.indexpool_score_rounds;
                e.scratch_peak_bytes = inc_sum.scratch_peak_bytes;
                e.repeat_index = rep_idx;
                e.tokens_per_sec =
                    e.ttft_ms > 0.0 ? (static_cast<double>(e.recompute_tokens) / (e.ttft_ms / 1000.0))
                                    : 0.0;
                e.simulated = true;
                rep.total_resident_tail_saved_tokens += e.resident_tail_saved_tokens;
                rep.total_aligned_vllm_recompute_tokens += e.aligned_vllm_recompute_tokens;
                rep.total_recompute_tokens += e.recompute_tokens;
                rep.incremental_prefill.push_back(std::move(e));
            }
        }
    }

    if (do_dec && !is_cancelled()) {
        backend.reset_session_cache();
        std::vector<double> all_ttft_samples;
        std::vector<double> all_tpot_samples;
        for (size_t b : opts.batches) {
            if (is_cancelled()) break;
            const auto sw = backend.simulate_decode_batch(b, opts.decode_steps, opts.prompt_len);
            DecodeEntry e{};
            e.batch_size = sw.batch_size;
            e.decode_steps = sw.decode_steps;
            e.total_decode_tokens = sw.total_decode_tokens;
            e.tokens_per_sec = sw.tokens_per_sec;
            e.per_req_tok_s = b > 0 ? (sw.tokens_per_sec / static_cast<double>(b)) : 0.0;
            e.decode_tok_s = sw.tokens_per_sec;
            e.ttft_ms = sw.simulated_ttft_ms;
            e.ttft_p50_ms = sw.simulated_ttft_ms;
            e.ttft_p95_ms = sw.simulated_ttft_ms;
            e.ttft_p99_ms = sw.simulated_ttft_ms;
            e.tpot_ms = sw.simulated_tpot_ms;
            e.tpot_p50_ms = sw.simulated_tpot_ms;
            e.tpot_p95_ms = sw.simulated_tpot_ms;
            e.tpot_p99_ms = sw.simulated_tpot_ms;
            e.wall_ms = sw.simulated_tpot_ms * static_cast<double>(sw.decode_steps);
            e.cuda_graph_bucket = sw.cuda_graph_bucket;
            e.cuda_graph_bucket_hits = sw.bucket_hits;
            e.simulated = true;
            for (size_t i = 0; i < b; ++i) {
                all_ttft_samples.push_back(e.ttft_ms);
                all_tpot_samples.push_back(e.tpot_ms);
            }
            rep.decode_sweep.push_back(e);
        }
        rep.decode_ttft_percentiles = compute_latency_percentiles(std::move(all_ttft_samples));
        rep.decode_tpot_percentiles = compute_latency_percentiles(std::move(all_tpot_samples));
        const auto m = backend.metrics();
        rep.cuda_graph_bucket_hits = m.cuda_graph_bucket_hits;
        rep.eager_fallback_hits = m.eager_fallback_hits;
    }

    rep.total_simulated_requests =
        rep.cold_prefill.size() + rep.incremental_prefill.size() + rep.decode_sweep.size();
    return rep;
}

BenchReport run_live_bench(IEngineBackend& backend,
                           const BackendConfig& bcfg,
                           const BenchOptions& opts) {
    BenchReport rep{};
    rep.mode = std::string(mode_name(opts.mode));
    rep.model_label = std::string(cli_common::format_model_budget_label(backend.model_spec()));
    rep.dry_run = false;
    rep.profile_stages = opts.profile_stages;
    if (opts.mode == BenchMode::Incremental && opts.repeat.has_value()) {
        rep.repeat = opts.repeat;
    }
    rep.mtp_depth = opts.mtp_depth;
    rep.dflash_model = opts.dflash_model_dir;
    rep.dflash_block_size = opts.dflash_block_size;
    rep.kv_cache_dtype = bcfg.kv_cache_dtype.empty() ? opts.kv_cache_dtype : bcfg.kv_cache_dtype;
    rep.budget = backend.budget();

    const size_t effective_kv_pages =
        rep.budget.max_kv_pages > 0 ? rep.budget.max_kv_pages : bcfg.max_kv_pages;
    const size_t usable_pages = effective_kv_pages > 2 ? (effective_kv_pages - 2) : 0;
    const size_t page_tokens =
        backend.model_spec().session_geometry.page_tokens > 0
            ? backend.model_spec().session_geometry.page_tokens
            : SessionGeometry::kPageTokens;
    const size_t max_seq_len =
        backend.model_spec().session_geometry.max_context_tokens > 0
            ? std::min(bcfg.max_seq_len, backend.model_spec().session_geometry.max_context_tokens)
            : bcfg.max_seq_len;
    rep.max_kv_pages = effective_kv_pages;
    rep.usable_kv_pages = usable_pages;
    rep.page_tokens = page_tokens;
    rep.scratch_bytes = bcfg.scratch_arena_bytes;

    auto fits_kv_pages = [&](size_t tokens) -> bool {
        if (usable_pages == 0) return false;
        return required_kv_pages(tokens, page_tokens) <= usable_pages;
    };
    auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

    if (opts.warmup_steps > 0 && !is_cancelled()) {
        GenerationRequest warm{};
        warm.prompt_ids = make_synthetic_prompt(32, 7);
        warm.max_tokens = opts.warmup_steps;
        warm.greedy = (opts.temperature <= 0.0);
        warm.temperature = opts.temperature;
        warm.top_p = opts.top_p;
        warm.top_k = opts.top_k;
        warm.mtp_depth = opts.mtp_depth;
        warm.commit_to_cache = false;
        warm.is_cancelled = is_cancelled;
        (void)backend.generate(warm);
    }

    const bool do_cold = opts.mode == BenchMode::All || opts.mode == BenchMode::Cold;
    const bool do_inc = opts.mode == BenchMode::All || opts.mode == BenchMode::Incremental;
    const bool do_dec = opts.mode == BenchMode::All || opts.mode == BenchMode::Decode;

    if (do_cold) {
        const auto cold_cases = resolve_cold_cases(opts);
        for (size_t i = 0; i < cold_cases.size(); ++i) {
            if (is_cancelled()) break;
            if (cold_cases[i].prompt_tokens > max_seq_len ||
                !fits_kv_pages(cold_cases[i].prompt_tokens)) {
                continue;
            }
            backend.reset_session_cache();
            GenerationRequest req{};
            req.prompt_ids =
                make_synthetic_prompt(cold_cases[i].prompt_tokens, static_cast<int32_t>(100 + i));
            req.max_tokens = 1;
            req.greedy = (opts.temperature <= 0.0);
            req.temperature = opts.temperature;
            req.top_p = opts.top_p;
            req.top_k = opts.top_k;
            req.mtp_depth = opts.mtp_depth;
            req.commit_to_cache = false;
            req.is_cancelled = is_cancelled;

            StageProfileScope prof_scope(backend, opts.profile_stages);
            const auto sum = backend.generate(req);
            if (auto labeled = prof_scope.finish_labeled("cold_" + cold_cases[i].name)) {
                rep.stage_profiles.push_back(std::move(*labeled));
            }

            ColdEntry e{};
            e.name = cold_cases[i].name;
            e.prompt_tokens = sum.prompt_tokens;
            e.recompute_tokens = sum.prefill_recompute_tokens;
            e.ttft_ms = sum.simulated_ttft_ms;
            e.tpot_ms = sum.simulated_tpot_ms;
            e.tokens_per_sec =
                e.ttft_ms > 0.0 ? (static_cast<double>(e.recompute_tokens) / (e.ttft_ms / 1000.0))
                                : 0.0;
            e.cuda_graph_bucket = sum.last_cuda_graph_bucket;
            e.simulated = false;
            rep.total_recompute_tokens += e.recompute_tokens;
            rep.cold_prefill.push_back(std::move(e));
        }
    }

    if (do_inc && !is_cancelled()) {
        const auto inc_cases = resolve_incremental_cases(opts);
        rep.inc_cases_configured = inc_cases.size();
        const size_t inc_repeats = rep.repeat.value_or(1u);
        for (size_t i = 0; i < inc_cases.size(); ++i) {
            if (is_cancelled()) break;
            const auto& c = inc_cases[i];
            const size_t total_tokens = c.base_tokens + c.append_tokens;
            const size_t req_pages = required_kv_pages(total_tokens, page_tokens);
            if (total_tokens > max_seq_len || !fits_kv_pages(total_tokens)) {
                SkippedIncrementalEntry sk{};
                sk.name = c.name;
                sk.base_tokens = c.base_tokens;
                sk.append_tokens = c.append_tokens;
                sk.required_pages = req_pages;
                sk.usable_pages = usable_pages;
                sk.reason = total_tokens > max_seq_len ? "exceeds_max_seq_len"
                                                       : "insufficient_kv_pages";
                rep.skipped_incremental_prefill.push_back(std::move(sk));
                continue;
            }
            for (size_t rep_idx = 0; rep_idx < inc_repeats; ++rep_idx) {
                if (is_cancelled()) break;
                backend.reset_session_cache();
                const int32_t seed = static_cast<int32_t>(500 + i * 17);
                auto full_prompt = make_synthetic_prompt(total_tokens, seed);

                GenerationRequest warm{};
                warm.prompt_ids.assign(
                    full_prompt.begin(),
                    full_prompt.begin() + static_cast<ptrdiff_t>(c.base_tokens));
                warm.max_tokens = 0;
                warm.greedy = true;
                warm.mtp_depth = 0;
                warm.commit_to_cache = true;
                warm.is_cancelled = is_cancelled;
                const auto warm_t0 = std::chrono::steady_clock::now();
                const auto warm_sum = backend.generate(warm);
                const double warm_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - warm_t0)
                                           .count();
                if (is_cancelled()) break;

                GenerationRequest inc{};
                inc.session_id = warm_sum.session_id;
                inc.prompt_ids = std::move(full_prompt);
                inc.max_tokens = 1;
                inc.greedy = true;
                inc.temperature = 0.0;
                inc.top_p = 1.0;
                inc.top_k = -1;
                inc.mtp_depth = opts.mtp_depth;
                inc.commit_to_cache = true;
                inc.is_cancelled = is_cancelled;

                StageProfileScope prof_scope(backend, opts.profile_stages);
                const auto inc_sum = backend.generate(inc);
                std::string prof_label = "inc_" + c.name;
                if (inc_repeats > 1u) {
                    prof_label += "_r" + std::to_string(rep_idx);
                }
                if (auto labeled = prof_scope.finish_labeled(std::move(prof_label))) {
                    rep.stage_profiles.push_back(std::move(*labeled));
                }

                IncrementalEntry e{};
                e.name = c.name;
                e.base_tokens = c.base_tokens;
                e.append_tokens = c.append_tokens;
                e.matched_tokens = inc_sum.prefix_matched_tokens;
                e.recompute_tokens = inc_sum.prefill_recompute_tokens;
                e.aligned_vllm_recompute_tokens = inc_sum.aligned_vllm_recompute_tokens;
                e.resident_tail_saved_tokens = inc_sum.resident_tail_saved_tokens;
                e.prefix_match_kind = std::string(prefix_match_kind_name(inc_sum.prefix_match_kind));
                e.ttft_ms = inc_sum.simulated_ttft_ms;
                e.tpot_ms = inc_sum.simulated_tpot_ms;
                e.warm_ms = warm_ms;
                e.output_tokens = inc_sum.output_ids.size();
                e.output_hash = output_ids_fnv1a64(inc_sum.output_ids);
                e.finish_reason = inc_sum.finish_reason;
                e.indexpool_score_rounds = inc_sum.indexpool_score_rounds;
                e.scratch_peak_bytes = inc_sum.scratch_peak_bytes;
                e.repeat_index = rep_idx;
                e.tokens_per_sec =
                    e.ttft_ms > 0.0 ? (static_cast<double>(e.recompute_tokens) / (e.ttft_ms / 1000.0))
                                    : 0.0;
                e.simulated = false;
                rep.total_resident_tail_saved_tokens += e.resident_tail_saved_tokens;
                rep.total_aligned_vllm_recompute_tokens += e.aligned_vllm_recompute_tokens;
                rep.total_recompute_tokens += e.recompute_tokens;
                rep.incremental_prefill.push_back(std::move(e));
            }
        }
    }

    if (do_dec && !is_cancelled()) {
        std::vector<double> all_ttft_samples;
        std::vector<double> all_tpot_samples;
        for (size_t b_idx = 0; b_idx < opts.batches.size(); ++b_idx) {
            if (is_cancelled()) break;
            const size_t b = opts.batches[b_idx];
            backend.reset_session_cache();

            auto run_decode_wave = [&](const std::vector<std::vector<int32_t>>& wave_prompts,
                                       size_t max_tokens,
                                       std::vector<GenerationSummary>* out_summaries,
                                       double* out_wall_ms,
                                       bool reset_prof_after_first_tok = false) {
                const size_t n = wave_prompts.size();
                if (out_summaries != nullptr) {
                    out_summaries->assign(n, GenerationSummary{});
                }
                std::atomic<size_t> first_toks_seen{0};
                const double wall_ms = cli_common::run_barrier_wave(n, [&](size_t t) {
                    GenerationRequest req{};
                    req.prompt_ids = wave_prompts[t];
                    req.max_tokens = max_tokens;
                    req.greedy = (opts.temperature <= 0.0);
                    req.temperature = opts.temperature;
                    req.top_p = opts.top_p;
                    req.top_k = opts.top_k;
                    req.mtp_depth = opts.mtp_depth;
                    req.commit_to_cache = false;
                    req.is_cancelled = is_cancelled;

                    GenerationSummary sum{};
                    if (reset_prof_after_first_tok) {
                        bool saw_first = false;
                        sum = backend.generate(req, [&](const GenerationToken&) {
                            if (!saw_first) {
                                saw_first = true;
                                if (first_toks_seen.fetch_add(1, std::memory_order_acq_rel) + 1u ==
                                    n) {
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
                if (out_wall_ms != nullptr) {
                    *out_wall_ms = wall_ms;
                }
            };

            // Untimed pre-warm wave to capture CUDA Graph bucket B_pad before t_start.
            // Do NOT call reset_session_cache() between pre-warm and timed run.
            std::vector<std::vector<int32_t>> prewarm_prompts(b);
            for (size_t t = 0; t < b; ++t) {
                const int32_t seed =
                    static_cast<int32_t>(3000 + ((b_idx * 97 + t) % 900));
                prewarm_prompts[t] = make_synthetic_prompt(16, seed);
            }
            run_decode_wave(prewarm_prompts, 2, nullptr, nullptr);
            if (is_cancelled()) break;

            const BackendMetrics metrics_before = backend.metrics();
            const uint64_t bucket_64_before = cli_common::query_extra_graph_bucket_hits(backend, 64);
            const auto compact_before = cli_common::CompactGraphHits::read(backend);

            std::vector<std::vector<int32_t>> prompts(b);
            for (size_t t = 0; t < b; ++t) {
                const int32_t seed =
                    static_cast<int32_t>(1000 + ((b_idx * 97 + t) % 900));
                prompts[t] = make_synthetic_prompt(opts.prompt_len, seed);
            }

            std::vector<GenerationSummary> summaries(b);
            double wall_ms = 0.0;
            run_decode_wave(prompts, opts.decode_steps, &summaries, &wall_ms);

            const BackendMetrics metrics_after = backend.metrics();
            const uint64_t bucket_64_after = cli_common::query_extra_graph_bucket_hits(backend, 64);
            const uint64_t bucket_64_delta =
                bucket_64_after >= bucket_64_before ? (bucket_64_after - bucket_64_before) : 0;
            rep.cuda_graph_bucket_64_hits += bucket_64_delta;
            const auto compact_delta = rep.compact_hits.accumulate(
                compact_before, cli_common::CompactGraphHits::read(backend), b);

            if (opts.profile_stages && !is_cancelled()) {
                // Request 5 tokens and reset stage profiler once all B sequences finish prefill
                // (first token emitted) so decode_B* captures 4 pure decode steps (zero prefill mix!).
                const size_t prof_steps =
                    std::max<size_t>(2u, std::min<size_t>(opts.decode_steps, 5u));
                StageProfileScope prof_scope(backend, true);
                run_decode_wave(prompts, prof_steps, nullptr, nullptr,
                                /*reset_prof_after_first_tok=*/true);
                if (auto labeled = prof_scope.finish_labeled("decode_B" + std::to_string(b))) {
                    rep.stage_profiles.push_back(std::move(*labeled));
                }
            }

            size_t total_decode_tokens = 0;
            size_t sum_decode_only_tokens = 0;
            double sum_ttft_ms = 0.0;
            double sum_tpot_ms = 0.0;
            size_t tpot_count = 0;
            size_t sum_mtp_drafted = 0;
            size_t sum_mtp_accepted = 0;
            std::vector<double> batch_ttft_samples;
            std::vector<double> batch_tpot_samples;
            batch_ttft_samples.reserve(summaries.size());
            batch_tpot_samples.reserve(summaries.size());

            for (const auto& s : summaries) {
                const size_t comp = s.output_ids.size();
                total_decode_tokens += comp;
                if (comp > 1) {
                    sum_decode_only_tokens += (comp - 1);
                }
                sum_ttft_ms += s.simulated_ttft_ms;
                batch_ttft_samples.push_back(s.simulated_ttft_ms);
                all_ttft_samples.push_back(s.simulated_ttft_ms);
                if (comp > 1 && s.simulated_tpot_ms > 0.0) {
                    sum_tpot_ms += s.simulated_tpot_ms;
                    ++tpot_count;
                    batch_tpot_samples.push_back(s.simulated_tpot_ms);
                    all_tpot_samples.push_back(s.simulated_tpot_ms);
                }
                if (bcfg.dflash_enabled()) {
                    sum_mtp_drafted += (s.dflash_drafted_tokens > 0 ? s.dflash_drafted_tokens
                                                                    : s.mtp_drafted_tokens);
                    sum_mtp_accepted += (s.dflash_drafted_tokens > 0 ? s.dflash_accepted_tokens
                                                                     : s.mtp_accepted_tokens);
                } else {
                    sum_mtp_drafted += s.mtp_drafted_tokens;
                    sum_mtp_accepted += s.mtp_accepted_tokens;
                }
            }

            const LatencyPercentiles batch_ttft_pct =
                compute_latency_percentiles(std::move(batch_ttft_samples));
            const LatencyPercentiles batch_tpot_pct =
                compute_latency_percentiles(std::move(batch_tpot_samples));

            const double mean_ttft_ms =
                b > 0 ? (sum_ttft_ms / static_cast<double>(b)) : 0.0;
            const double mean_tpot_ms =
                tpot_count > 0 ? (sum_tpot_ms / static_cast<double>(tpot_count)) : 0.0;
            const double tokens_per_sec =
                wall_ms > 0.0 ? (static_cast<double>(total_decode_tokens) / (wall_ms / 1000.0))
                              : 0.0;
            const double per_req_tok_s =
                b > 0 ? (tokens_per_sec / static_cast<double>(b)) : 0.0;
            const double decode_window_ms = wall_ms - mean_ttft_ms;
            const double decode_tok_s =
                (sum_decode_only_tokens > 0 && decode_window_ms > 0.0)
                    ? (static_cast<double>(sum_decode_only_tokens) / (decode_window_ms / 1000.0))
                    : 0.0;

            const uint64_t m_drafted =
                bcfg.dflash_enabled()
                    ? (metrics_after.dflash_drafted_tokens_total >=
                               metrics_before.dflash_drafted_tokens_total
                           ? (metrics_after.dflash_drafted_tokens_total -
                              metrics_before.dflash_drafted_tokens_total)
                           : 0)
                    : (metrics_after.mtp_drafted_tokens_total >=
                               metrics_before.mtp_drafted_tokens_total
                           ? (metrics_after.mtp_drafted_tokens_total -
                              metrics_before.mtp_drafted_tokens_total)
                           : 0);
            const uint64_t m_accepted =
                bcfg.dflash_enabled()
                    ? (metrics_after.dflash_accepted_tokens_total >=
                               metrics_before.dflash_accepted_tokens_total
                           ? (metrics_after.dflash_accepted_tokens_total -
                              metrics_before.dflash_accepted_tokens_total)
                           : 0)
                    : (metrics_after.mtp_accepted_tokens_total >=
                               metrics_before.mtp_accepted_tokens_total
                           ? (metrics_after.mtp_accepted_tokens_total -
                              metrics_before.mtp_accepted_tokens_total)
                           : 0);
            const size_t mtp_drafted =
                sum_mtp_drafted > 0 ? sum_mtp_drafted : static_cast<size_t>(m_drafted);
            const size_t mtp_accepted =
                sum_mtp_accepted > 0 ? sum_mtp_accepted : static_cast<size_t>(m_accepted);

            size_t match_idx = kDefaultCudaGraphBuckets.size();
            const size_t match_bucket = match_cuda_graph_bucket(b, bcfg.max_batch_size, match_idx);
            uint64_t bucket_hit_delta = 0;
            for (size_t i = 0; i < kDefaultCudaGraphBuckets.size(); ++i) {
                const uint64_t d = metrics_after.cuda_graph_bucket_hits[i] >=
                                           metrics_before.cuda_graph_bucket_hits[i]
                                       ? (metrics_after.cuda_graph_bucket_hits[i] -
                                          metrics_before.cuda_graph_bucket_hits[i])
                                       : 0;
                rep.cuda_graph_bucket_hits[i] += d;
                if (i == match_idx || kDefaultCudaGraphBuckets[i] == b) {
                    bucket_hit_delta += d;
                }
            }
            if (match_bucket == 64) {
                bucket_hit_delta += bucket_64_delta;
            }
            const uint64_t eager_d =
                metrics_after.eager_fallback_hits >= metrics_before.eager_fallback_hits
                    ? (metrics_after.eager_fallback_hits - metrics_before.eager_fallback_hits)
                    : 0;
            rep.eager_fallback_hits += eager_d;

            DecodeEntry e{};
            e.batch_size = b;
            e.decode_steps = opts.decode_steps;
            e.total_decode_tokens = total_decode_tokens;
            e.tokens_per_sec = tokens_per_sec;
            e.per_req_tok_s = per_req_tok_s;
            e.decode_tok_s = decode_tok_s;
            e.ttft_ms = mean_ttft_ms;
            e.ttft_p50_ms = batch_ttft_pct.p50;
            e.ttft_p95_ms = batch_ttft_pct.p95;
            e.ttft_p99_ms = batch_ttft_pct.p99;
            e.tpot_ms = mean_tpot_ms;
            e.tpot_p50_ms = batch_tpot_pct.p50;
            e.tpot_p95_ms = batch_tpot_pct.p95;
            e.tpot_p99_ms = batch_tpot_pct.p99;
            e.wall_ms = wall_ms;
            e.cuda_graph_bucket = compact_delta ? b : match_bucket;
            e.cuda_graph_bucket_hits = compact_delta ? compact_delta : bucket_hit_delta;
            e.mtp_drafted = mtp_drafted;
            e.mtp_accepted = mtp_accepted;
            e.mtp_accept_rate = mtp_drafted > 0
                                    ? (static_cast<double>(mtp_accepted) /
                                       static_cast<double>(mtp_drafted))
                                    : 0.0;
            e.simulated = false;
            if (opts.json) {
                for (const auto& summary : summaries) {
                    e.output_hashes.push_back(output_ids_fnv1a64(summary.output_ids));
                }
            }
            rep.decode_sweep.push_back(std::move(e));
        }
        rep.decode_ttft_percentiles = compute_latency_percentiles(std::move(all_ttft_samples));
        rep.decode_tpot_percentiles = compute_latency_percentiles(std::move(all_tpot_samples));
    }

    rep.total_simulated_requests = 0;
    return rep;
}

std::string format_report_json(const BenchReport& r, const BenchOptions& opts) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"mode\":\"" << json_escape(r.mode) << "\""
       << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"model\":\"" << json_escape(opts.model_dir) << "\""
       << ",\"temperature\":" << sampling_parameter_json(opts.temperature)
       << ",\"top_p\":" << sampling_parameter_json(opts.top_p)
       << ",\"top_k\":" << opts.top_k
       << ",\"mtp_depth\":" << r.mtp_depth;
    append_run_config_json(os, r.dry_run ? 0 : opts.warmup_steps);
    os << ",\"kv_cache_dtype\":\"" << json_escape(r.kv_cache_dtype) << "\""
       << ",\"max_kv_pages\":" << r.max_kv_pages
       << ",\"usable_kv_pages\":" << r.usable_kv_pages
       << ",\"page_tokens\":" << r.page_tokens
       << ",\"scratch_bytes\":" << r.scratch_bytes;
    if (r.repeat.has_value()) {
        os << ",\"repeat\":" << *r.repeat;
    }
    if (r.inc_cases_configured > 0) {
        os << ",\"inc_cases_configured\":" << r.inc_cases_configured;
    }
    if (!r.decode_sweep.empty()) {
        os << ",\"prompt_len\":" << opts.prompt_len
           << ",\"decode_steps\":" << opts.decode_steps;
    }
    if (!r.dflash_model.empty()) {
        os << ",\"dflash_model\":\"" << json_escape(r.dflash_model) << "\""
           << ",\"dflash_block_size\":" << r.dflash_block_size;
    }
    os << ",\"vram_budget\":" << format_budget_json(r.budget)
       << ",\"cold_prefill\":[";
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
           << ",\"warm_ms\":" << e.warm_ms
           << ",\"output_tokens\":" << e.output_tokens
           << ",\"output_ids_fnv1a64\":\"" << std::hex << std::setw(16) << std::setfill('0')
           << e.output_hash << std::dec << std::setfill(' ') << "\""
           << ",\"finish_reason\":\"" << json_escape(e.finish_reason) << "\""
           << ",\"indexpool_score_rounds\":" << e.indexpool_score_rounds
           << ",\"scratch_peak_bytes\":" << e.scratch_peak_bytes;
        if (r.repeat.has_value()) {
            os << ",\"repeat_index\":" << e.repeat_index;
        }
        os << ",\"simulated\":" << (e.simulated ? "true" : "false") << "}";
    }
    os << "]";
    if (!r.skipped_incremental_prefill.empty()) {
        os << ",\"skipped_incremental_prefill\":[";
        for (size_t i = 0; i < r.skipped_incremental_prefill.size(); ++i) {
            const auto& sk = r.skipped_incremental_prefill[i];
            if (i > 0) os << ",";
            os << "{\"name\":\"" << json_escape(sk.name) << "\""
               << ",\"base_tokens\":" << sk.base_tokens
               << ",\"append_tokens\":" << sk.append_tokens
               << ",\"required_pages\":" << sk.required_pages
               << ",\"usable_pages\":" << sk.usable_pages
               << ",\"reason\":\"" << json_escape(sk.reason) << "\"}";
        }
        os << "]";
    }
    os << ",\"decode_sweep\":[";
    for (size_t i = 0; i < r.decode_sweep.size(); ++i) {
        const auto& e = r.decode_sweep[i];
        if (i > 0) os << ",";
        os << "{\"batch_size\":" << e.batch_size
           << ",\"decode_steps\":" << e.decode_steps
           << ",\"total_decode_tokens\":" << e.total_decode_tokens
           << ",\"tokens_per_sec\":" << e.tokens_per_sec
           << ",\"per_req_tok_s\":" << e.per_req_tok_s
           << ",\"decode_tok_s\":" << e.decode_tok_s
           << ",\"ttft_ms\":" << e.ttft_ms
           << ",\"ttft_p50_ms\":" << e.ttft_p50_ms
           << ",\"ttft_p95_ms\":" << e.ttft_p95_ms
           << ",\"ttft_p99_ms\":" << e.ttft_p99_ms
           << ",\"tpot_ms\":" << e.tpot_ms
           << ",\"tpot_p50_ms\":" << e.tpot_p50_ms
           << ",\"tpot_p95_ms\":" << e.tpot_p95_ms
           << ",\"tpot_p99_ms\":" << e.tpot_p99_ms
           << ",\"wall_ms\":" << e.wall_ms
           << ",\"cuda_graph_bucket\":" << e.cuda_graph_bucket
           << ",\"cuda_graph_bucket_hits\":" << e.cuda_graph_bucket_hits
           << ",\"mtp_drafted\":" << e.mtp_drafted
           << ",\"mtp_accepted\":" << e.mtp_accepted
           << ",\"mtp_accept_rate\":" << e.mtp_accept_rate
           << ",\"simulated\":" << (e.simulated ? "true" : "false");
        // The synthetic dry-run sweep only models latency and produces no IDs.
        if (!e.simulated) append_id_hashes_json(os, e.output_hashes);
        os << "}";
    }
    os << "],\"cuda_graph_bucket_hits\":{";
    for (size_t i = 0; i < kDefaultCudaGraphBuckets.size(); ++i) {
        if (i > 0) os << ",";
        os << "\"" << kDefaultCudaGraphBuckets[i] << "\":" << r.cuda_graph_bucket_hits[i];
    }
    if (r.compact_hits.b5) os << ",\"5\":" << r.compact_hits.b5;
    if (r.compact_hits.b7) os << ",\"7\":" << r.compact_hits.b7;
    if (r.cuda_graph_bucket_64_hits > 0) {
        os << ",\"64\":" << r.cuda_graph_bucket_64_hits;
    }
    os << ",\"eager\":" << r.eager_fallback_hits << "}"
       << ",\"summary\":{"
       << "\"total_resident_tail_saved_tokens\":" << r.total_resident_tail_saved_tokens
       << ",\"total_aligned_vllm_recompute_tokens\":" << r.total_aligned_vllm_recompute_tokens
       << ",\"total_recompute_tokens\":" << r.total_recompute_tokens
       << ",\"total_simulated_requests\":" << r.total_simulated_requests
       << ",\"decode_ttft_p50_ms\":" << r.decode_ttft_percentiles.p50
       << ",\"decode_ttft_p95_ms\":" << r.decode_ttft_percentiles.p95
       << ",\"decode_ttft_p99_ms\":" << r.decode_ttft_percentiles.p99
       << ",\"decode_tpot_p50_ms\":" << r.decode_tpot_percentiles.p50
       << ",\"decode_tpot_p95_ms\":" << r.decode_tpot_percentiles.p95
       << ",\"decode_tpot_p99_ms\":" << r.decode_tpot_percentiles.p99
       << "}";
    append_stage_profiles_json(os, r.profile_stages, r.stage_profiles);
    os << "}\n";
    return os.str();
}

std::string format_report_text(const BenchReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "q4_bench report (mode=" << r.mode
       << ", dry_run=" << (r.dry_run ? "true" : "false")
       << ", mtp_depth=" << r.mtp_depth;
    if (!r.dflash_model.empty()) {
        os << ", dflash_model=" << r.dflash_model
           << ", dflash_block_size=" << r.dflash_block_size;
    }
    os << ")\n"
       << format_budget_text(r.budget, r.model_label);
    if (!r.cold_prefill.empty()) {
        os << "Cold Prefill (" << (r.dry_run ? "simulated" : "live") << "):\n";
        for (const auto& e : r.cold_prefill) {
            os << "  " << std::setw(6) << e.name
               << " tokens=" << e.prompt_tokens
               << " recompute=" << e.recompute_tokens
               << " ttft_ms=" << e.ttft_ms
               << " tok/s=" << e.tokens_per_sec << "\n";
        }
    }
    if (!r.incremental_prefill.empty()) {
        os << "Incremental Prefill (resident tail vs 2176-aligned):\n";
        for (const auto& e : r.incremental_prefill) {
            os << "  " << std::setw(10) << e.name
               << " matched=" << e.matched_tokens
               << " recompute=" << e.recompute_tokens
               << " aligned_vllm_extra=" << e.aligned_vllm_recompute_tokens
               << " saved=" << e.resident_tail_saved_tokens
               << " kind=" << e.prefix_match_kind
               << " warm_ms=" << e.warm_ms
               << " ttft_ms=" << e.ttft_ms;
            if (r.repeat.has_value()) {
                os << " repeat_index=" << e.repeat_index;
            }
            os << "\n";
        }
    }
    if (!r.skipped_incremental_prefill.empty()) {
        os << "Skipped Incremental Prefill:\n";
        for (const auto& sk : r.skipped_incremental_prefill) {
            os << "  " << std::setw(10) << sk.name
               << " required_pages=" << sk.required_pages
               << " usable_pages=" << sk.usable_pages
               << " reason=" << sk.reason << "\n";
        }
    }
    if (!r.decode_sweep.empty()) {
        os << "Decode Concurrency Sweep (" << (r.dry_run ? "simulated" : "live") << "):\n";
        for (const auto& e : r.decode_sweep) {
            os << "  B=" << std::setw(2) << e.batch_size
               << " bucket=" << std::setw(2) << e.cuda_graph_bucket
               << " hits=" << e.cuda_graph_bucket_hits
               << " ttft_ms=" << e.ttft_ms
               << " (p50=" << e.ttft_p50_ms << "/p95=" << e.ttft_p95_ms << "/p99=" << e.ttft_p99_ms << ")"
               << " tpot_ms=" << e.tpot_ms
               << " (p50=" << e.tpot_p50_ms << "/p95=" << e.tpot_p95_ms << "/p99=" << e.tpot_p99_ms << ")"
               << " wall_ms=" << e.wall_ms
               << " tok/s=" << e.tokens_per_sec
               << " per_req=" << e.per_req_tok_s
               << " dec_tok/s=" << e.decode_tok_s;
            if (e.mtp_drafted > 0) {
                os << " mtp_accept=" << e.mtp_accepted << "/" << e.mtp_drafted
                   << " (" << (e.mtp_accept_rate * 100.0) << "%)";
            }
            os << "\n";
        }
    }
    os << "Total resident tail tokens saved: " << r.total_resident_tail_saved_tokens << "\n";
    append_stage_profiles_text(os, r.profile_stages, r.dry_run, r.stage_profiles);
    return os.str();
}

namespace {

// -----------------------------------------------------------------------------
// --mode multi-concurrency-soak: 支持纯 CPU 模拟与 GPU 实跑的长短请求混合并发压测
// （128 词元短请求 + 4K-32K 长请求），统计首字延迟与单字生成耗时的 P50/P95/P99，
// aggregate/per-request throughput, and exact resource leak-clean verification.
// -----------------------------------------------------------------------------
struct SoakWaveEntry {
    size_t concurrency = 0;
    size_t round = 0;
    size_t short_requests = 0;
    size_t long_requests = 0;
    size_t failed_requests = 0;
    size_t short_prompt_tokens = 128;
    size_t min_long_prompt_tokens = 0;
    size_t max_long_prompt_tokens = 0;
    size_t decode_steps = 0;
    size_t total_prompt_tokens = 0;
    size_t total_completion_tokens = 0;
    double wall_ms = 0.0;
    double aggregate_tok_s = 0.0;
    double per_req_tok_s = 0.0;
    LatencyPercentiles ttft_ms{};
    LatencyPercentiles tpot_ms{};
    LatencyPercentiles short_ttft_ms{};
    LatencyPercentiles long_ttft_ms{};
    size_t mtp_drafted = 0;
    size_t mtp_accepted = 0;
    double mtp_accept_rate = 0.0;
    size_t leaked_pages = 0;
    size_t leaked_state_slots = 0;
    size_t leaked_sessions = 0;
    bool leak_clean = true;
    bool simulated = false;
};

struct SoakLeakSummary {
    size_t baseline_used_pages = 0;
    size_t final_used_pages = 0;
    size_t leaked_pages = 0;
    size_t baseline_used_state_slots = 0;
    size_t final_used_state_slots = 0;
    size_t leaked_state_slots = 0;
    size_t baseline_sessions = 0;
    size_t final_sessions = 0;
    size_t leaked_sessions = 0;
    uint64_t final_requests_active = 0;
    size_t final_scheduler_active = 0;
    size_t final_scheduler_waiting = 0;
    bool leak_clean = true;
};

struct MultiConcurrencySoakReport {
    bool dry_run = false;
    size_t mtp_depth = 0;
    size_t decode_steps = 0;
    double temperature = 0.0;
    double top_p = 1.0;
    int64_t top_k = -1;
    BudgetSnapshot budget{};
    size_t total_requests = 0;
    size_t short_requests = 0;
    size_t long_requests = 0;
    size_t failed_requests = 0;
    size_t total_prompt_tokens = 0;
    size_t total_completion_tokens = 0;
    double total_wall_ms = 0.0;
    double aggregate_tok_s = 0.0;
    LatencyPercentiles ttft_ms{};
    LatencyPercentiles tpot_ms{};
    LatencyPercentiles short_ttft_ms{};
    LatencyPercentiles long_ttft_ms{};
    LatencyPercentiles short_tpot_ms{};
    LatencyPercentiles long_tpot_ms{};
    size_t total_mtp_drafted = 0;
    size_t total_mtp_accepted = 0;
    double overall_mtp_accept_rate = 0.0;
    SoakLeakSummary leak{};
    bool passed = true;
    std::string first_error;
    std::vector<SoakWaveEntry> waves;
};

size_t soak_pages_for_request(size_t prompt_len, size_t decode_steps) noexcept {
    const size_t max_sz = std::numeric_limits<size_t>::max();
    const size_t total = (prompt_len <= max_sz - decode_steps) ? (prompt_len + decode_steps) : max_sz;
    return (total / SessionGeometry::kPageTokens) +
           ((total % SessionGeometry::kPageTokens) != 0 ? 1u : 0u);
}

bool run_multi_concurrency_soak_bench(const BenchOptions& opts,
                                      MultiConcurrencySoakReport& rep,
                                      std::string& err) {
    const std::vector<size_t> batches =
        opts.batches_explicit ? opts.batches : std::vector<size_t>{4, 8, 16};
    size_t max_batch = 1;
    for (size_t b : batches) {
        if (b > max_batch) max_batch = b;
    }
    const size_t min_resident_states =
        max_batch <= std::numeric_limits<size_t>::max() - 4
            ? max_batch + 4
            : std::numeric_limits<size_t>::max();

    BackendConfig bcfg{};
    apply_common_backend_config(bcfg, opts);
    bcfg.dry_run = opts.dry_run;
    bcfg.mtp_depth = opts.mtp_depth;
    bcfg.dflash_model_dir = opts.dflash_model_dir;
    bcfg.dflash_block_size = opts.dflash_block_size;
    bcfg.max_kv_pages = opts.dry_run ? std::max<size_t>(opts.max_kv_pages, 256) : opts.max_kv_pages;
    bcfg.max_resident_states = std::max(opts.max_resident_states, min_resident_states);
    bcfg.scratch_arena_bytes = opts.scratch_bytes;
    bcfg.max_batch_size = std::max<size_t>(32, max_batch);

    std::unique_ptr<IEngineBackend> backend;
    try {
        if (opts.dry_run) {
            backend = std::make_unique<DryRunBackend>(bcfg);
        } else {
            backend = create_engine_backend(bcfg, &err);
            if (!backend) return false;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

    if (opts.warmup_steps > 0 && !is_cancelled()) {
        try {
            GenerationRequest warm{};
            warm.prompt_ids = make_synthetic_prompt(64, 17);
            warm.max_tokens = opts.warmup_steps;
            warm.greedy = (opts.temperature <= 0.0);
            warm.temperature = opts.temperature;
            warm.top_p = opts.top_p;
            warm.top_k = opts.top_k;
            warm.mtp_depth = opts.mtp_depth;
            warm.commit_to_cache = false;
            warm.is_cancelled = is_cancelled;
            (void)backend->generate(warm);
        } catch (const std::exception& e) {
            err = std::string("multi-concurrency-soak warmup failed: ") + e.what();
            return false;
        }
    }

    backend->reset_session_cache();
    const BackendMetrics baseline = backend->metrics();
    const size_t baseline_used_pages = baseline.session_stats.used_pages;
    const size_t baseline_used_states = baseline.session_stats.used_state_slots;
    const size_t baseline_sessions =
        baseline.session_stats.active_sessions + baseline.session_stats.idle_sessions;
    const size_t usable_pages =
        bcfg.max_kv_pages > baseline_used_pages + 2
            ? (bcfg.max_kv_pages - baseline_used_pages - 2)
            : 0;

    rep = MultiConcurrencySoakReport{};
    rep.dry_run = opts.dry_run;
    rep.mtp_depth = opts.mtp_depth;
    rep.decode_steps = opts.decode_steps;
    rep.temperature = opts.temperature;
    rep.top_p = opts.top_p;
    rep.top_k = opts.top_k;
    rep.budget = backend->budget();
    rep.leak.baseline_used_pages = baseline_used_pages;
    rep.leak.baseline_used_state_slots = baseline_used_states;
    rep.leak.baseline_sessions = baseline_sessions;

    constexpr size_t kShortPromptLen = 128;
    constexpr std::array<size_t, 4> kLongTiers = {4096, 8192, 16384, 32768};
    constexpr size_t kRoundsPerBatch = 2;

    std::vector<double> all_ttft, all_tpot;
    std::vector<double> all_short_ttft, all_long_ttft;
    std::vector<double> all_short_tpot, all_long_tpot;
    bool all_waves_leak_clean = true;

    for (size_t b_idx = 0; b_idx < batches.size(); ++b_idx) {
        if (is_cancelled()) break;
        const size_t b = batches[b_idx];
        for (size_t round = 0; round < kRoundsPerBatch; ++round) {
            if (is_cancelled()) break;
            std::vector<size_t> prompt_lens(b, kShortPromptLen);
            std::vector<bool> is_long(b, false);
            if (b == 1) {
                if (round % 2 == 1) {
                    prompt_lens[0] = kLongTiers[0];
                    is_long[0] = true;
                }
            } else {
                size_t long_slot = 0;
                for (size_t t = 0; t < b; ++t) {
                    if ((t % 2) == 1) {
                        const size_t tier_idx = (long_slot + round * 2) % kLongTiers.size();
                        prompt_lens[t] = kLongTiers[tier_idx];
                        is_long[t] = true;
                        ++long_slot;
                    }
                }
            }

            // Cap long prompt tiers cleanly if user configured a small --max-kv-pages.
            auto total_wave_pages = [&]() -> size_t {
                size_t sum = 0;
                for (size_t len : prompt_lens) {
                    sum += soak_pages_for_request(len, opts.decode_steps);
                }
                return sum;
            };
            while (total_wave_pages() > usable_pages) {
                size_t max_idx = b;
                size_t max_len = kShortPromptLen;
                for (size_t t = 0; t < b; ++t) {
                    if (prompt_lens[t] > max_len) {
                        max_len = prompt_lens[t];
                        max_idx = t;
                    }
                }
                if (max_idx == b) {
                    err = "multi-concurrency-soak: --max-kv-pages (" +
                          std::to_string(bcfg.max_kv_pages) + ") too small for concurrency B=" +
                          std::to_string(b);
                    return false;
                }
                if (prompt_lens[max_idx] > 16384) prompt_lens[max_idx] = 16384;
                else if (prompt_lens[max_idx] > 8192) prompt_lens[max_idx] = 8192;
                else if (prompt_lens[max_idx] > 4096) prompt_lens[max_idx] = 4096;
                else {
                    prompt_lens[max_idx] = kShortPromptLen;
                    is_long[max_idx] = false;
                }
            }

            std::vector<std::vector<int32_t>> wave_prompts(b);
            for (size_t t = 0; t < b; ++t) {
                const int32_t seed =
                    static_cast<int32_t>(4000 + ((b_idx * 131 + round * 53 + t * 17) % 3000));
                wave_prompts[t] = make_synthetic_prompt(prompt_lens[t], seed);
            }

            std::vector<GenerationSummary> summaries(b);
            std::vector<double> req_walls_ms(b, 0.0);
            std::vector<std::string> lane_errors(b);

            const double wave_wall_ms = cli_common::run_barrier_wave(b, [&](size_t t) {
                GenerationRequest req{};
                req.prompt_ids = wave_prompts[t];
                req.max_tokens = opts.decode_steps;
                req.greedy = (opts.temperature <= 0.0);
                req.temperature = opts.temperature;
                req.top_p = opts.top_p;
                req.top_k = opts.top_k;
                if (!req.greedy) {
                    req.seed = static_cast<int64_t>(7000 + b_idx * 1000 + round * 100 + t);
                }
                req.mtp_depth = opts.mtp_depth;
                req.commit_to_cache = false;
                req.is_cancelled = is_cancelled;
                const auto r0 = std::chrono::steady_clock::now();
                try {
                    summaries[t] = backend->generate(req);
                } catch (const std::exception& ex) {
                    lane_errors[t] = ex.what();
                } catch (...) {
                    lane_errors[t] = "unknown exception during soak generate()";
                }
                const auto r1 = std::chrono::steady_clock::now();
                req_walls_ms[t] =
                    std::chrono::duration<double, std::milli>(r1 - r0).count();
            });

            const BackendMetrics after_wave = backend->metrics();
            const size_t after_sessions =
                after_wave.session_stats.active_sessions + after_wave.session_stats.idle_sessions;

            SoakWaveEntry w{};
            w.concurrency = b;
            w.round = round;
            w.short_prompt_tokens = kShortPromptLen;
            w.decode_steps = opts.decode_steps;
            w.wall_ms = wave_wall_ms;
            w.simulated = opts.dry_run;

            std::vector<double> w_ttft, w_tpot, w_short_ttft, w_long_ttft;
            w_ttft.reserve(b);
            w_tpot.reserve(b);

            for (size_t t = 0; t < b; ++t) {
                if (is_long[t]) {
                    ++w.long_requests;
                    if (w.min_long_prompt_tokens == 0 || prompt_lens[t] < w.min_long_prompt_tokens) {
                        w.min_long_prompt_tokens = prompt_lens[t];
                    }
                    if (prompt_lens[t] > w.max_long_prompt_tokens) {
                        w.max_long_prompt_tokens = prompt_lens[t];
                    }
                } else {
                    ++w.short_requests;
                }

                if (!lane_errors[t].empty() || summaries[t].output_ids.empty()) {
                    ++w.failed_requests;
                    if (rep.first_error.empty()) {
                        rep.first_error = !lane_errors[t].empty()
                                              ? lane_errors[t]
                                              : "soak request produced empty output_ids";
                    }
                    continue;
                }

                const auto& s = summaries[t];
                w.total_prompt_tokens += s.prompt_tokens;
                w.total_completion_tokens += s.output_ids.size();
                if (bcfg.dflash_enabled()) {
                    w.mtp_drafted += (s.dflash_drafted_tokens > 0 ? s.dflash_drafted_tokens
                                                                  : s.mtp_drafted_tokens);
                    w.mtp_accepted += (s.dflash_drafted_tokens > 0 ? s.dflash_accepted_tokens
                                                                   : s.mtp_accepted_tokens);
                } else {
                    w.mtp_drafted += s.mtp_drafted_tokens;
                    w.mtp_accepted += s.mtp_accepted_tokens;
                }

                const double ttft = s.simulated_ttft_ms;
                w_ttft.push_back(ttft);
                all_ttft.push_back(ttft);
                if (is_long[t]) {
                    w_long_ttft.push_back(ttft);
                    all_long_ttft.push_back(ttft);
                } else {
                    w_short_ttft.push_back(ttft);
                    all_short_ttft.push_back(ttft);
                }

                double tpot = s.simulated_tpot_ms;
                if (tpot <= 0.0 && s.output_ids.size() > 1) {
                    tpot = req_walls_ms[t] / static_cast<double>(s.output_ids.size());
                }
                if (tpot > 0.0) {
                    w_tpot.push_back(tpot);
                    all_tpot.push_back(tpot);
                    if (is_long[t]) all_long_tpot.push_back(tpot);
                    else all_short_tpot.push_back(tpot);
                }
            }

            w.aggregate_tok_s =
                w.wall_ms > 0.0
                    ? (static_cast<double>(w.total_completion_tokens) / (w.wall_ms / 1000.0))
                    : 0.0;
            w.per_req_tok_s = b > 0 ? (w.aggregate_tok_s / static_cast<double>(b)) : 0.0;
            w.ttft_ms = compute_latency_percentiles(std::move(w_ttft));
            w.tpot_ms = compute_latency_percentiles(std::move(w_tpot));
            w.short_ttft_ms = compute_latency_percentiles(std::move(w_short_ttft));
            w.long_ttft_ms = compute_latency_percentiles(std::move(w_long_ttft));
            w.mtp_accept_rate =
                w.mtp_drafted > 0
                    ? (static_cast<double>(w.mtp_accepted) / static_cast<double>(w.mtp_drafted))
                    : 0.0;
            w.leaked_pages = after_wave.session_stats.used_pages > baseline_used_pages
                                 ? (after_wave.session_stats.used_pages - baseline_used_pages)
                                 : 0;
            w.leaked_state_slots =
                after_wave.session_stats.used_state_slots > baseline_used_states
                    ? (after_wave.session_stats.used_state_slots - baseline_used_states)
                    : 0;
            w.leaked_sessions = after_sessions > baseline_sessions
                                    ? (after_sessions - baseline_sessions)
                                    : 0;
            w.leak_clean = (w.leaked_pages == 0 && w.leaked_state_slots == 0 &&
                            w.leaked_sessions == 0 && after_wave.requests_active == 0 &&
                            after_wave.scheduler_stats.active_requests == 0 &&
                            after_wave.scheduler_stats.waiting_requests == 0 &&
                            w.failed_requests == 0);
            if (!w.leak_clean) {
                all_waves_leak_clean = false;
            }

            rep.total_requests += b;
            rep.short_requests += w.short_requests;
            rep.long_requests += w.long_requests;
            rep.failed_requests += w.failed_requests;
            rep.total_prompt_tokens += w.total_prompt_tokens;
            rep.total_completion_tokens += w.total_completion_tokens;
            rep.total_wall_ms += w.wall_ms;
            rep.total_mtp_drafted += w.mtp_drafted;
            rep.total_mtp_accepted += w.mtp_accepted;
            rep.waves.push_back(std::move(w));
        }
    }

    const BackendMetrics final_metrics = backend->metrics();
    const size_t final_sessions =
        final_metrics.session_stats.active_sessions + final_metrics.session_stats.idle_sessions;
    rep.leak.final_used_pages = final_metrics.session_stats.used_pages;
    rep.leak.leaked_pages =
        rep.leak.final_used_pages > baseline_used_pages
            ? (rep.leak.final_used_pages - baseline_used_pages)
            : 0;
    rep.leak.final_used_state_slots = final_metrics.session_stats.used_state_slots;
    rep.leak.leaked_state_slots =
        rep.leak.final_used_state_slots > baseline_used_states
            ? (rep.leak.final_used_state_slots - baseline_used_states)
            : 0;
    rep.leak.final_sessions = final_sessions;
    rep.leak.leaked_sessions =
        final_sessions > baseline_sessions ? (final_sessions - baseline_sessions) : 0;
    rep.leak.final_requests_active = final_metrics.requests_active;
    rep.leak.final_scheduler_active = final_metrics.scheduler_stats.active_requests;
    rep.leak.final_scheduler_waiting = final_metrics.scheduler_stats.waiting_requests;
    rep.leak.leak_clean =
        all_waves_leak_clean && rep.leak.leaked_pages == 0 && rep.leak.leaked_state_slots == 0 &&
        rep.leak.leaked_sessions == 0 && rep.leak.final_requests_active == 0 &&
        rep.leak.final_scheduler_active == 0 && rep.leak.final_scheduler_waiting == 0 &&
        rep.failed_requests == 0;

    rep.aggregate_tok_s =
        rep.total_wall_ms > 0.0
            ? (static_cast<double>(rep.total_completion_tokens) / (rep.total_wall_ms / 1000.0))
            : 0.0;
    rep.ttft_ms = compute_latency_percentiles(std::move(all_ttft));
    rep.tpot_ms = compute_latency_percentiles(std::move(all_tpot));
    rep.short_ttft_ms = compute_latency_percentiles(std::move(all_short_ttft));
    rep.long_ttft_ms = compute_latency_percentiles(std::move(all_long_ttft));
    rep.short_tpot_ms = compute_latency_percentiles(std::move(all_short_tpot));
    rep.long_tpot_ms = compute_latency_percentiles(std::move(all_long_tpot));
    rep.overall_mtp_accept_rate =
        rep.total_mtp_drafted > 0
            ? (static_cast<double>(rep.total_mtp_accepted) /
               static_cast<double>(rep.total_mtp_drafted))
            : 0.0;
    rep.passed = (rep.leak.leak_clean && rep.failed_requests == 0 && rep.total_requests > 0);
    return true;
}

std::string format_multi_concurrency_soak_text(const MultiConcurrencySoakReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "q4_bench report (mode=multi-concurrency-soak, dry_run="
       << (r.dry_run ? "true" : "false")
       << ", mtp_depth=" << r.mtp_depth
       << ", decode_steps=" << r.decode_steps
       << ", temperature=" << r.temperature
       << ", top_p=" << r.top_p
       << ", top_k=" << r.top_k << ")\n"
       << "Mixed Short (128-tok) + Long (4K-32K) Concurrent Soak ("
       << (r.dry_run ? "simulated" : "live") << "):\n";
    for (const auto& w : r.waves) {
        os << "  B=" << std::setw(2) << w.concurrency
           << " r=" << w.round
           << " mix=" << w.short_requests << "x128+" << w.long_requests << "x("
           << w.min_long_prompt_tokens << "-" << w.max_long_prompt_tokens << ")"
           << " fail=" << w.failed_requests
           << " wall_ms=" << w.wall_ms
           << " agg_tok/s=" << w.aggregate_tok_s
           << " per_req=" << w.per_req_tok_s
           << " ttft_p50/p95/p99=" << w.ttft_ms.p50 << "/" << w.ttft_ms.p95 << "/" << w.ttft_ms.p99
           << " tpot_p50/p95/p99=" << w.tpot_ms.p50 << "/" << w.tpot_ms.p95 << "/" << w.tpot_ms.p99;
        if (w.mtp_drafted > 0) {
            os << " mtp_accept=" << w.mtp_accepted << "/" << w.mtp_drafted
               << " (" << (w.mtp_accept_rate * 100.0) << "%)";
        }
        os << (w.leak_clean ? " [LEAK_CLEAN]" : " [LEAK_DETECTED]") << "\n";
    }
    os << "Summary: requests=" << r.total_requests
       << " (short=" << r.short_requests << ", long=" << r.long_requests
       << ", failed=" << r.failed_requests << ")"
       << " prompt_toks=" << r.total_prompt_tokens
       << " comp_toks=" << r.total_completion_tokens
       << " agg_tok/s=" << r.aggregate_tok_s
       << " ttft_p50/p95/p99=" << r.ttft_ms.p50 << "/" << r.ttft_ms.p95 << "/" << r.ttft_ms.p99
       << " tpot_p50/p95/p99=" << r.tpot_ms.p50 << "/" << r.tpot_ms.p95 << "/" << r.tpot_ms.p99
       << " leak_clean=" << (r.leak.leak_clean ? "true" : "false")
       << " (pages=" << r.leak.baseline_used_pages << "->" << r.leak.final_used_pages
       << ", states=" << r.leak.baseline_used_state_slots << "->" << r.leak.final_used_state_slots
       << ", sessions=" << r.leak.baseline_sessions << "->" << r.leak.final_sessions << ")"
       << " passed=" << (r.passed ? "true" : "false") << "\n";
    return os.str();
}

std::string format_multi_concurrency_soak_json(const MultiConcurrencySoakReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"mode\":\"multi-concurrency-soak\""
       << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"mtp_depth\":" << r.mtp_depth
       << ",\"decode_steps\":" << r.decode_steps
       << ",\"temperature\":" << sampling_parameter_json(r.temperature)
       << ",\"top_p\":" << sampling_parameter_json(r.top_p)
       << ",\"top_k\":" << r.top_k
       << ",\"passed\":" << (r.passed ? "true" : "false")
       << ",\"vram_budget\":" << format_budget_json(r.budget)
       << ",\"summary\":{"
       << "\"total_requests\":" << r.total_requests
       << ",\"short_requests\":" << r.short_requests
       << ",\"long_requests\":" << r.long_requests
       << ",\"failed_requests\":" << r.failed_requests
       << ",\"total_prompt_tokens\":" << r.total_prompt_tokens
       << ",\"total_completion_tokens\":" << r.total_completion_tokens
       << ",\"total_wall_ms\":" << r.total_wall_ms
       << ",\"aggregate_tok_s\":" << r.aggregate_tok_s
       << ",\"ttft_ms\":" << format_percentiles_json(r.ttft_ms)
       << ",\"tpot_ms\":" << format_percentiles_json(r.tpot_ms)
       << ",\"short_ttft_ms\":" << format_percentiles_json(r.short_ttft_ms)
       << ",\"long_ttft_ms\":" << format_percentiles_json(r.long_ttft_ms)
       << ",\"short_tpot_ms\":" << format_percentiles_json(r.short_tpot_ms)
       << ",\"long_tpot_ms\":" << format_percentiles_json(r.long_tpot_ms)
       << ",\"mtp_drafted\":" << r.total_mtp_drafted
       << ",\"mtp_accepted\":" << r.total_mtp_accepted
       << ",\"mtp_accept_rate\":" << r.overall_mtp_accept_rate
       << ",\"first_error\":\"" << json_escape(r.first_error) << "\""
       << "}"
       << ",\"leak_summary\":{"
       << "\"baseline_used_pages\":" << r.leak.baseline_used_pages
       << ",\"final_used_pages\":" << r.leak.final_used_pages
       << ",\"leaked_pages\":" << r.leak.leaked_pages
       << ",\"baseline_used_state_slots\":" << r.leak.baseline_used_state_slots
       << ",\"final_used_state_slots\":" << r.leak.final_used_state_slots
       << ",\"leaked_state_slots\":" << r.leak.leaked_state_slots
       << ",\"baseline_sessions\":" << r.leak.baseline_sessions
       << ",\"final_sessions\":" << r.leak.final_sessions
       << ",\"leaked_sessions\":" << r.leak.leaked_sessions
       << ",\"final_requests_active\":" << r.leak.final_requests_active
       << ",\"final_scheduler_active\":" << r.leak.final_scheduler_active
       << ",\"final_scheduler_waiting\":" << r.leak.final_scheduler_waiting
       << ",\"leak_clean\":" << (r.leak.leak_clean ? "true" : "false")
       << "}"
       << ",\"waves\":[";
    for (size_t i = 0; i < r.waves.size(); ++i) {
        const auto& w = r.waves[i];
        if (i > 0) os << ",";
        os << "{\"concurrency\":" << w.concurrency
           << ",\"round\":" << w.round
           << ",\"short_requests\":" << w.short_requests
           << ",\"long_requests\":" << w.long_requests
           << ",\"failed_requests\":" << w.failed_requests
           << ",\"short_prompt_tokens\":" << w.short_prompt_tokens
           << ",\"min_long_prompt_tokens\":" << w.min_long_prompt_tokens
           << ",\"max_long_prompt_tokens\":" << w.max_long_prompt_tokens
           << ",\"decode_steps\":" << w.decode_steps
           << ",\"total_prompt_tokens\":" << w.total_prompt_tokens
           << ",\"total_completion_tokens\":" << w.total_completion_tokens
           << ",\"wall_ms\":" << w.wall_ms
           << ",\"aggregate_tok_s\":" << w.aggregate_tok_s
           << ",\"per_req_tok_s\":" << w.per_req_tok_s
           << ",\"ttft_ms\":" << format_percentiles_json(w.ttft_ms)
           << ",\"tpot_ms\":" << format_percentiles_json(w.tpot_ms)
           << ",\"short_ttft_ms\":" << format_percentiles_json(w.short_ttft_ms)
           << ",\"long_ttft_ms\":" << format_percentiles_json(w.long_ttft_ms)
           << ",\"mtp_drafted\":" << w.mtp_drafted
           << ",\"mtp_accepted\":" << w.mtp_accepted
           << ",\"mtp_accept_rate\":" << w.mtp_accept_rate
           << ",\"leaked_pages\":" << w.leaked_pages
           << ",\"leaked_state_slots\":" << w.leaked_state_slots
           << ",\"leaked_sessions\":" << w.leaked_sessions
           << ",\"leak_clean\":" << (w.leak_clean ? "true" : "false")
           << ",\"simulated\":" << (w.simulated ? "true" : "false") << "}";
    }
    os << "]}\n";
    return os.str();
}

struct MixedTempEntry {
    size_t batch_size = 0;
    size_t greedy_lanes = 0;
    size_t stoch_lanes = 0;
    size_t decode_steps = 0;
    size_t total_tokens = 0;
    double wall_ms = 0.0;
    double total_tok_s = 0.0;
    size_t greedy_exact_lanes = 0;
    bool stoch_valid = true;
    bool passed = true;
};

struct MixedTempReport {
    bool dry_run = false;
    bool unify_enabled = true;
    size_t decode_steps = 0;
    std::vector<MixedTempEntry> entries;
    bool passed = true;
};

bool run_mixed_temp_bench(const BenchOptions& opts,
                          MixedTempReport& rep,
                          std::string& err) {
    rep = MixedTempReport{};
    rep.dry_run = opts.dry_run;
    rep.decode_steps = std::max<size_t>(1, opts.decode_steps);
    {
        const char* v = std::getenv("Q4_UNIFY_MIXED_TEMP_BATCH");
        rep.unify_enabled = !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }

    const std::vector<size_t> batches =
        opts.batches_explicit ? opts.batches : std::vector<size_t>{4, 8};

    size_t max_b = 1;
    for (size_t b : batches) max_b = std::max(max_b, b);

    BackendConfig bcfg{};
    apply_common_backend_config(bcfg, opts);
    bcfg.dry_run = opts.dry_run;
    bcfg.max_batch_size = std::max<size_t>(max_b, 8);
    bcfg.max_resident_states = std::max<size_t>(bcfg.max_batch_size * 2, 16);
    bcfg.max_kv_pages = opts.max_kv_pages;
    bcfg.scratch_arena_bytes = opts.scratch_bytes;
    bcfg.enable_cuda_graphs = true;

    std::unique_ptr<IEngineBackend> backend =
        opts.dry_run ? std::unique_ptr<IEngineBackend>(std::make_unique<DryRunBackend>(bcfg))
                     : create_engine_backend(bcfg, &err);
    if (!backend) {
        if (err.empty()) err = "failed to create backend for --mode mixed-temp";
        return false;
    }

    auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };
    const std::vector<int32_t> base_prompt = make_synthetic_prompt(opts.prompt_len, 42);

    try {
        // Build deterministic greedy reference once (T=0.0).
        GenerationRequest ref_req{};
        ref_req.prompt_ids = base_prompt;
        ref_req.max_tokens = rep.decode_steps;
        ref_req.greedy = true;
        ref_req.temperature = 0.0;
        ref_req.commit_to_cache = false;
        ref_req.is_cancelled = is_cancelled;
        const GenerationSummary ref_sum = backend->generate(ref_req);

        // Warmup mixed wave via barrier wave (exception-safe ThreadJoinGuard).
        if (opts.warmup_steps > 0 && !is_cancelled()) {
            (void)cli_common::run_barrier_wave(2, [&](size_t i) {
                GenerationRequest wr{};
                wr.prompt_ids = base_prompt;
                wr.max_tokens = std::min<size_t>(opts.warmup_steps, 4);
                wr.greedy = (i == 0);
                wr.temperature = (i == 0) ? 0.0 : 1.0;
                wr.top_p = (i == 0) ? 1.0 : 0.95;
                wr.top_k = (i == 0) ? -1 : 20;
                wr.seed = static_cast<int64_t>(100 + i);
                wr.commit_to_cache = false;
                wr.is_cancelled = is_cancelled;
                (void)backend->generate(wr);
            });
        }

        for (size_t B : batches) {
            if (is_cancelled()) break;
            MixedTempEntry e{};
            e.batch_size = B;
            e.decode_steps = rep.decode_steps;
            e.greedy_lanes = (B + 1u) / 2u;
            e.stoch_lanes = B - e.greedy_lanes;

            std::vector<GenerationSummary> sums(B);
            e.wall_ms = cli_common::run_barrier_wave(B, [&](size_t lane) {
                const bool is_greedy = (lane % 2u == 0u);
                GenerationRequest rq{};
                rq.prompt_ids = base_prompt;
                rq.max_tokens = rep.decode_steps;
                rq.greedy = is_greedy;
                rq.temperature = is_greedy ? 0.0 : 1.0;
                rq.top_p = is_greedy ? 1.0 : 0.95;
                rq.top_k = is_greedy ? -1 : 20;
                if (!is_greedy) rq.seed = static_cast<int64_t>(1000 + B * 32 + lane);
                rq.commit_to_cache = false;
                rq.is_cancelled = is_cancelled;
                sums[lane] = backend->generate(rq);
            });

            for (size_t lane = 0; lane < B; ++lane) {
                e.total_tokens += sums[lane].output_ids.size();
                if (lane % 2u == 0u) {
                    if (sums[lane].output_ids == ref_sum.output_ids) {
                        ++e.greedy_exact_lanes;
                    }
                } else {
                    if (sums[lane].output_ids.size() != rep.decode_steps) {
                        e.stoch_valid = false;
                    }
                    for (int32_t tok : sums[lane].output_ids) {
                        if (tok < 0) e.stoch_valid = false;
                    }
                }
            }
            e.total_tok_s = e.wall_ms > 0.0
                                ? (static_cast<double>(e.total_tokens) / (e.wall_ms / 1000.0))
                                : 0.0;
            e.passed = (e.greedy_exact_lanes == e.greedy_lanes) && e.stoch_valid;
            if (!e.passed) rep.passed = false;
            rep.entries.push_back(e);
        }
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
    return true;
}

std::string format_mixed_temp_text(const MixedTempReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "q4_bench report (mode=mixed-temp, dry_run=" << (r.dry_run ? "true" : "false")
       << ", Q4_UNIFY_MIXED_TEMP_BATCH=" << (r.unify_enabled ? "1" : "0")
       << ", decode_steps=" << r.decode_steps << ")\n";
    for (const auto& e : r.entries) {
        os << "  B=" << e.batch_size
           << " (greedy=" << e.greedy_lanes << ", stoch=" << e.stoch_lanes << ")"
           << " tokens=" << e.total_tokens
           << " wall_ms=" << e.wall_ms
           << " total_tok/s=" << e.total_tok_s
           << " greedy_exact=" << e.greedy_exact_lanes << "/" << e.greedy_lanes
           << " stoch_valid=" << (e.stoch_valid ? "true" : "false")
           << " passed=" << (e.passed ? "true" : "false") << "\n";
    }
    os << "Summary: passed=" << (r.passed ? "true" : "false") << "\n";
    return os.str();
}

std::string format_mixed_temp_json(const MixedTempReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"mode\":\"mixed-temp\""
       << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"unify_mixed_temp_batch\":" << (r.unify_enabled ? "true" : "false")
       << ",\"decode_steps\":" << r.decode_steps
       << ",\"passed\":" << (r.passed ? "true" : "false")
       << ",\"entries\":[";
    for (size_t i = 0; i < r.entries.size(); ++i) {
        const auto& e = r.entries[i];
        if (i > 0) os << ",";
        os << "{\"batch_size\":" << e.batch_size
           << ",\"greedy_lanes\":" << e.greedy_lanes
           << ",\"stoch_lanes\":" << e.stoch_lanes
           << ",\"decode_steps\":" << e.decode_steps
           << ",\"total_tokens\":" << e.total_tokens
           << ",\"wall_ms\":" << e.wall_ms
           << ",\"total_tok_s\":" << e.total_tok_s
           << ",\"greedy_exact_lanes\":" << e.greedy_exact_lanes
           << ",\"stoch_valid\":" << (e.stoch_valid ? "true" : "false")
           << ",\"passed\":" << (e.passed ? "true" : "false") << "}";
    }
    os << "]}\n";
    return os.str();
}

} // namespace

bool run_multi_concurrency_soak_mode(const BenchOptions& opts,
                                     std::string& out_report,
                                     bool& out_passed,
                                     std::string& err) {
    MultiConcurrencySoakReport rep;
    if (!run_multi_concurrency_soak_bench(opts, rep, err)) {
        return false;
    }
    out_passed = rep.passed;
    out_report = opts.json ? format_multi_concurrency_soak_json(rep)
                           : format_multi_concurrency_soak_text(rep);
    return true;
}

bool run_mixed_temp_mode(const BenchOptions& opts,
                         std::string& out_report,
                         bool& out_passed,
                         std::string& err) {
    MixedTempReport rep;
    if (!run_mixed_temp_bench(opts, rep, err)) {
        return false;
    }
    out_passed = rep.passed;
    out_report = opts.json ? format_mixed_temp_json(rep) : format_mixed_temp_text(rep);
    return true;
}

} // namespace q4::engine::bench
