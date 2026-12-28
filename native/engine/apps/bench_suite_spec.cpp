#include "engine/apps/bench_common.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace q4::engine::bench {

namespace {

// -----------------------------------------------------------------------------
// Optional --mode mtp-real / dflash-real: isolated real-prompt AR vs spec parity & tok/s
// -----------------------------------------------------------------------------
struct RealPromptSpec {
    std::string name;
    std::string text;
    std::vector<int32_t> token_ids;
    bool is_strict = true;
};

struct MtpRealTiming {
    std::vector<uint64_t> output_hashes;
    size_t prefill_recompute_tokens = 0;
    size_t decode_output_tokens = 0;
    double mean_ttft_ms = 0.0;
    double mean_decode_ms = 0.0;
    double prefill_tok_s_per_request = 0.0;
    double decode_tok_s_per_request = 0.0;
};

struct MtpRealEntry {
    size_t repeat_index = 0;
    MtpRealTiming ar;
    MtpRealTiming spec;
    double decode_speedup = 0.0;
    size_t batch_size = 0;
    std::string label;
    size_t decode_steps = 0;
    size_t total_tokens_mtp0 = 0;
    size_t total_tokens_mtp3 = 0;
    double wall_ms_mtp0 = 0.0;
    double wall_ms_mtp3 = 0.0;
    double tok_s_mtp0 = 0.0;
    double tok_s_mtp3 = 0.0;
    double speedup = 0.0;
    size_t mtp_drafted = 0;
    size_t mtp_accepted = 0;
    double mtp_accept_rate = 0.0;
    size_t dflash_drafted = 0;
    size_t dflash_accepted = 0;
    size_t dflash_verify_steps = 0;
    size_t dflash_bypass_steps = 0;
    double draft_ms_total = 0.0;
    double effective_ms_per_verify_step = 0.0;
    double avg_accepted_per_step = 0.0;
    double avg_committed_per_step = 0.0;
    size_t greedy_exact_match_seqs = 0;
    size_t greedy_total_seqs = 0;
    size_t exact_match_seqs = 0;
    size_t total_seqs = 0;
    size_t strict_mismatch_seqs = 0;
    size_t prose_tie_mismatch_seqs = 0;
    bool passed = true;
    int first_mismatch_seq = -1;
    int first_mismatch_pos = -1;
    int32_t first_mismatch_mtp0 = -1;
    int32_t first_mismatch_mtp3 = -1;
    size_t double_comma_mtp0 = 0;
    size_t double_comma_mtp3 = 0;
    bool simulated = false;
};

struct MtpRealReport {
    bool requested_dflash = false;
    std::optional<int64_t> seed;
    std::optional<size_t> repeat;
    std::optional<size_t> warmup;
    bool dry_run = false;
    bool profile_stages = false;
    bool allow_tie_mismatch = false;
    size_t mtp_depth = 3;
    std::string dflash_model;
    size_t dflash_block_size = 8;
    size_t decode_steps = 0;
    bool mixed_temperature = false;
    double temperature = 0.0;
    double top_p = 1.0;
    int64_t top_k = -1;
    std::vector<RealPromptSpec> prompts;
    std::vector<MtpRealEntry> entries;
    std::vector<LabeledStageProfile> stage_profiles;
    bool all_exact_match = true;
    bool strict_all_exact = true;
    bool passed = true;
    size_t total_strict_mismatches = 0;
    size_t total_prose_tie_mismatches = 0;
    size_t total_double_comma_mtp0 = 0;
    size_t total_double_comma_mtp3 = 0;
    size_t total_dflash_drafted = 0;
    size_t total_dflash_accepted = 0;
    size_t total_dflash_verify_steps = 0;
    size_t total_dflash_bypass_steps = 0;
    double total_draft_ms = 0.0;
    double avg_accepted_per_step = 0.0;
    double avg_committed_per_step = 0.0;
};

double extract_draft_ms_from_profile(const GenericStageProfileReport& report) noexcept {
    double draft_us = 0.0;
    for (const auto& st : report.stages) {
        if (st.name == nullptr) continue;
        const std::string_view name(st.name);
        if (name == "dflash_draft" || name == "dflash_commit" || name == "DFlashDraft") {
            draft_us += st.total_us;
        }
    }
    return draft_us / 1000.0;
}

std::vector<RealPromptSpec> load_real_prompts(const std::string& model_dir,
                                              bool dry_run,
                                              BpeTokenizer& tok,
                                              std::string& err) {
    bool tokenizer_loaded = false;
    try {
        tok = BpeTokenizer::from_file(model_dir);
        tokenizer_loaded = tok.is_loaded();
    } catch (const std::exception& e) {
        if (!dry_run) {
            err = std::string("failed to load tokenizer from ") + model_dir + ": " + e.what();
            return {};
        }
    }

    const size_t vocab_limit =
        (tokenizer_loaded && tok.vocab_size() > 0) ? tok.vocab_size() : kVocab;

    std::vector<RealPromptSpec> specs = {
        {"count_1_100",
         "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, ",
         {},
         true},
        {"python_code",
         "def merge_sort(arr: list[int]) -> list[int]:\n"
         "    \"\"\"Sort a list of integers in ascending order.\"\"\"\n",
         {},
         true},
        {"en_prose",
         "Modern GPU inference engines achieve high throughput by batching requests, "
         "reusing KV caches across shared prefixes, and using speculative decoding to ",
         {},
         false},
        {"zh_prose",
         "现代大模型推理引擎通过连续批处理、前缀缓存复用以及多令牌预测（MTP）技术来降低延迟并提高吞吐量。在实际部署中，",
         {},
         false},
    };

    for (auto& s : specs) {
        if (tokenizer_loaded) {
            const auto ids64 = tok.encode(s.text, /*parse_special=*/false);
            if (ids64.empty()) {
                err = "tokenizer produced empty token sequence for prompt: " + s.name;
                return {};
            }
            s.token_ids.reserve(ids64.size());
            for (int64_t id : ids64) {
                if (id < 0 || static_cast<uint64_t>(id) >= vocab_limit) {
                    err = "tokenized id out of vocab range for prompt: " + s.name;
                    return {};
                }
                s.token_ids.push_back(static_cast<int32_t>(id));
            }
        } else {
            s.token_ids = encode_text_prefix_preserving(s.text);
        }
    }
    return specs;
}

struct MtpRealWaveResult {
    MtpRealTiming timing;
    std::vector<std::vector<int32_t>> outputs;
    std::vector<size_t> double_commas;
    size_t total_tokens = 0;
    double wall_ms = 0.0;
    size_t mtp_drafted = 0;
    size_t mtp_accepted = 0;
    size_t dflash_drafted = 0;
    size_t dflash_accepted = 0;
    size_t dflash_verify_steps = 0;
};

MtpRealWaveResult run_mtp_real_wave(IEngineBackend& backend,
                                    const BpeTokenizer& tok,
                                    const std::vector<std::vector<int32_t>>& prompts,
                                    size_t max_tokens,
                                    size_t mtp_depth,
                                    const BenchOptions& opts) {
    const size_t n = prompts.size();
    std::vector<GenerationSummary> summaries(n);
    auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

    // Keep prompt copies outside the timed wave for both AR and DFlash2.
    std::vector<GenerationRequest> requests(n);
    for (size_t t = 0; t < n; ++t) {
        auto& req = requests[t];
        req.prompt_ids = prompts[t];
        req.max_tokens = max_tokens;
        req.temperature = opts.mixed_greedy_lane(t) ? 0.0 : opts.temperature;
        req.greedy = (req.temperature <= 0.0);
        req.top_p = opts.top_p;
        req.top_k = opts.top_k;
        if (opts.seed) req.seed = *opts.seed + static_cast<int64_t>(t);
        req.mtp_depth = mtp_depth;
        req.commit_to_cache = false;
        req.is_cancelled = is_cancelled;
    }

    const BackendMetrics metrics_before = backend.metrics();
    const double wall_ms = cli_common::run_barrier_wave(n, [&](size_t t) {
        summaries[t] = backend.generate(requests[t]);
    });
    const BackendMetrics metrics_after = backend.metrics();

    const bool use_dflash = backend.config().dflash_enabled();
    MtpRealWaveResult res{};
    res.wall_ms = wall_ms;
    res.outputs.resize(n);
    res.double_commas.resize(n, 0);
    size_t timed_requests = 0;
    double ttft_ms = 0.0;
    double decode_ms = 0.0;
    auto& timing = res.timing;
    for (size_t t = 0; t < n; ++t) {
        const auto& sum = summaries[t];
        if (sum.output_ids.empty()) {
            throw std::runtime_error("real benchmark returned no output for lane " +
                                     std::to_string(t));
        }
        ++timed_requests;
        timing.prefill_recompute_tokens += sum.prefill_recompute_tokens;
        ttft_ms += sum.simulated_ttft_ms;
        // Count only emitted tokens after truncation, including bypass and correction.
        const size_t decode_tokens = sum.output_ids.size() - 1;
        timing.decode_output_tokens += decode_tokens;
        decode_ms += sum.simulated_tpot_ms * static_cast<double>(decode_tokens);
        res.total_tokens += sum.output_ids.size();
        res.dflash_drafted += summaries[t].dflash_drafted_tokens;
        res.dflash_accepted += summaries[t].dflash_accepted_tokens;
        res.dflash_verify_steps += summaries[t].dflash_verify_steps;
        if (use_dflash) {
            res.mtp_drafted += (summaries[t].dflash_drafted_tokens > 0
                                    ? summaries[t].dflash_drafted_tokens
                                    : summaries[t].mtp_drafted_tokens);
            res.mtp_accepted += (summaries[t].dflash_drafted_tokens > 0
                                     ? summaries[t].dflash_accepted_tokens
                                     : summaries[t].mtp_accepted_tokens);
        } else {
            res.mtp_drafted += summaries[t].mtp_drafted_tokens;
            res.mtp_accepted += summaries[t].mtp_accepted_tokens;
        }
        res.double_commas[t] = count_double_comma(decode_i32_tokens(tok, summaries[t].output_ids));
        res.outputs[t] = std::move(summaries[t].output_ids);
    }
    if (use_dflash) {
        if (res.dflash_drafted == 0 &&
            metrics_after.dflash_drafted_tokens_total > metrics_before.dflash_drafted_tokens_total) {
            res.dflash_drafted = static_cast<size_t>(
                metrics_after.dflash_drafted_tokens_total - metrics_before.dflash_drafted_tokens_total);
            if (res.mtp_drafted == 0) res.mtp_drafted = res.dflash_drafted;
        }
        if (res.dflash_accepted == 0 &&
            metrics_after.dflash_accepted_tokens_total > metrics_before.dflash_accepted_tokens_total) {
            res.dflash_accepted = static_cast<size_t>(
                metrics_after.dflash_accepted_tokens_total - metrics_before.dflash_accepted_tokens_total);
            if (res.mtp_accepted == 0) res.mtp_accepted = res.dflash_accepted;
        }
        if (res.dflash_verify_steps == 0 &&
            metrics_after.dflash_verify_steps_total > metrics_before.dflash_verify_steps_total) {
            res.dflash_verify_steps = static_cast<size_t>(
                metrics_after.dflash_verify_steps_total - metrics_before.dflash_verify_steps_total);
        }
    }
    if (ttft_ms > 0.0) {
        timing.prefill_tok_s_per_request =
            1000.0 * static_cast<double>(timing.prefill_recompute_tokens) / ttft_ms;
    }
    if (decode_ms > 0.0) {
        timing.decode_tok_s_per_request =
            1000.0 * static_cast<double>(timing.decode_output_tokens) / decode_ms;
    }
    if (timed_requests > 0) {
        timing.mean_ttft_ms = ttft_ms / static_cast<double>(timed_requests);
        timing.mean_decode_ms = decode_ms / static_cast<double>(timed_requests);
    }
    return res;
}

struct MtpRealPhasePlan {
    size_t batch_size = 0;
    std::string label;
    std::vector<std::vector<int32_t>> prompts;
    std::vector<bool> prompt_strict;
};

std::vector<MtpRealPhasePlan> build_mtp_real_plans(
    const std::vector<RealPromptSpec>& prompts,
    const std::vector<size_t>& batches) {
    std::vector<MtpRealPhasePlan> plans;
    for (size_t b : batches) {
        if (b == 1) {
            for (const auto& p : prompts) {
                plans.push_back({1, p.name, {p.token_ids}, {p.is_strict}});
            }
        } else {
            MtpRealPhasePlan pl{};
            pl.batch_size = b;
            pl.label = "mixed_B" + std::to_string(b);
            pl.prompts.reserve(b);
            pl.prompt_strict.reserve(b);
            for (size_t t = 0; t < b; ++t) {
                const auto& p = prompts[t % prompts.size()];
                pl.prompts.push_back(p.token_ids);
                pl.prompt_strict.push_back(p.is_strict);
            }
            plans.push_back(std::move(pl));
        }
    }
    return plans;
}

bool run_mtp_real_bench(const BenchOptions& opts, MtpRealReport& rep, std::string& err) {
    BpeTokenizer tok;
    const auto prompts = load_real_prompts(opts.model_dir, opts.dry_run, tok, err);
    if (prompts.empty()) return false;

    const bool dflash_mode = !opts.dflash_model_dir.empty();
    const auto& batches = opts.batches;
    const size_t repeats = opts.repeat.value_or(1);
    const size_t target_mtp_depth = dflash_mode ? 0 : (opts.mtp_depth > 0 ? opts.mtp_depth : 3);

    size_t max_batch = 1;
    for (size_t b : batches) {
        if (b > max_batch) max_batch = b;
    }
    const auto plans = build_mtp_real_plans(prompts, batches);
    const size_t min_resident_states =
        max_batch <= std::numeric_limits<size_t>::max() - 2
            ? max_batch + 2
            : std::numeric_limits<size_t>::max();

    auto make_cfg = [&](bool enable_spec) -> BackendConfig {
        BackendConfig bcfg{};
        apply_common_backend_config(bcfg, opts);
        bcfg.dry_run = opts.dry_run;
        if (!enable_spec) {
            bcfg.mtp_depth = 0;
            bcfg.dflash_model_dir.clear();
            bcfg.dflash_block_size = opts.dflash_block_size;
        } else if (dflash_mode) {
            bcfg.mtp_depth = 0;
            bcfg.dflash_model_dir = opts.dflash_model_dir;
            bcfg.dflash_block_size = opts.dflash_block_size;
        } else {
            bcfg.mtp_depth = target_mtp_depth;
            bcfg.dflash_model_dir.clear();
            bcfg.dflash_block_size = opts.dflash_block_size;
        }
        bcfg.max_kv_pages = opts.max_kv_pages;
        bcfg.max_resident_states = std::max(opts.max_resident_states, min_resident_states);
        bcfg.scratch_arena_bytes = opts.scratch_bytes;
        bcfg.max_batch_size = std::max<size_t>(32, max_batch);
        return bcfg;
    };

    auto run_phase = [&](bool enable_spec,
                         std::vector<MtpRealWaveResult>& out_waves,
                         std::vector<LabeledStageProfile>& out_profiles) -> bool {
        const BackendConfig bcfg = make_cfg(enable_spec);
        const size_t depth = bcfg.mtp_depth;
        std::unique_ptr<IEngineBackend> backend;
        if (opts.dry_run) {
            backend = std::make_unique<DryRunBackend>(bcfg);
        } else {
            backend = create_engine_backend(bcfg, &err);
            if (!backend) return false;
        }
        if (opts.warmup_steps > 0) {
            GenerationRequest warm{};
            warm.prompt_ids = prompts[0].token_ids;
            warm.max_tokens = opts.warmup_steps;
            warm.greedy = (opts.temperature <= 0.0);
            warm.temperature = opts.temperature;
            warm.top_p = opts.top_p;
            warm.top_k = opts.top_k;
            warm.mtp_depth = depth;
            warm.seed = opts.seed;
            warm.commit_to_cache = false;
            warm.is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };
            (void)backend->generate(warm);
        }
        out_waves.clear();
        out_waves.reserve(plans.size() * repeats);
        out_profiles.clear();
        for (const auto& pl : plans) {
            if (cli_common::received_signal() != 0) return false;
            // Use a short warmup unless full-length waves are requested.
            // Each timed wave snapshots backend counters after all warmups finish.
            for (size_t wave = 0; wave < opts.warmup.value_or(1); ++wave) {
                (void)run_mtp_real_wave(*backend, tok, pl.prompts,
                                        opts.warmup ? opts.decode_steps : 2, depth, opts);
            }
            for (size_t wave = 0; wave < repeats; ++wave) {
                out_waves.push_back(run_mtp_real_wave(*backend, tok, pl.prompts, opts.decode_steps,
                                                      depth, opts));
            }
            if (!opts.dry_run && opts.profile_stages) {
                const size_t prof_steps = std::min<size_t>(opts.decode_steps, 8u);
                const std::string prefix =
                    !enable_spec
                        ? "baseline"
                        : (dflash_mode ? "dflash"
                                       : ("mtp" + std::to_string(target_mtp_depth)));
                const std::string prof_label =
                    pl.batch_size == 1
                        ? (prefix + "_B1_" + pl.label)
                        : (prefix + "_B" + std::to_string(pl.batch_size));
                StageProfileScope prof_scope(*backend, true);
                (void)run_mtp_real_wave(*backend, tok, pl.prompts, prof_steps, depth, opts);
                if (auto labeled = prof_scope.finish_labeled(prof_label)) {
                    out_profiles.push_back(std::move(*labeled));
                }
            }
        }
        return true;
    };

    std::vector<MtpRealWaveResult> waves0;
    std::vector<MtpRealWaveResult> waves3;
    std::vector<LabeledStageProfile> profiles0;
    std::vector<LabeledStageProfile> profiles3;
    try {
        // Step 1: baseline (MTP=0, dflash_model_dir="") — release VRAM before Step 2.
        if (!run_phase(false, waves0, profiles0)) return false;
        // Step 2: speculative backend (DFlash2 when --dflash-model is set, else MTP=target_mtp_depth).
        if (!run_phase(true, waves3, profiles3)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    rep.requested_dflash = opts.mode_requires_dflash;
    rep.seed = opts.seed;
    rep.repeat = opts.repeat;
    rep.warmup = opts.warmup;
    rep.dry_run = opts.dry_run;
    rep.profile_stages = opts.profile_stages;
    rep.stage_profiles.clear();
    rep.stage_profiles.reserve(profiles0.size() + profiles3.size());
    for (auto& p : profiles0) rep.stage_profiles.push_back(std::move(p));
    rep.allow_tie_mismatch = opts.allow_tie_mismatch;
    rep.mtp_depth = target_mtp_depth;
    rep.dflash_model = opts.dflash_model_dir;
    rep.dflash_block_size = opts.dflash_block_size;
    rep.decode_steps = opts.decode_steps;
    rep.mixed_temperature = opts.mixed_temperature;
    rep.temperature = opts.temperature;
    rep.top_p = opts.top_p;
    rep.top_k = opts.top_k;
    rep.prompts = prompts;
    rep.all_exact_match = true;
    rep.strict_all_exact = true;
    rep.passed = true;
    rep.total_strict_mismatches = 0;
    rep.total_prose_tie_mismatches = 0;
    rep.total_double_comma_mtp0 = 0;
    rep.total_double_comma_mtp3 = 0;
    rep.total_dflash_drafted = 0;
    rep.total_dflash_accepted = 0;
    rep.total_dflash_verify_steps = 0;
    rep.total_dflash_bypass_steps = 0;
    rep.total_draft_ms = 0.0;
    rep.avg_accepted_per_step = 0.0;
    rep.avg_committed_per_step = 0.0;
    rep.entries.reserve(plans.size() * repeats);

    for (size_t i = 0; i < waves0.size(); ++i) {
        const size_t plan_index = i / repeats;
        const auto& pl = plans[plan_index];
        const auto& w0 = waves0[i];
        const auto& w3 = waves3[i];

        MtpRealEntry e{};
        e.repeat_index = i % repeats;
        e.batch_size = pl.batch_size;
        e.label = pl.label;
        e.decode_steps = opts.decode_steps;
        e.ar = w0.timing;
        e.spec = w3.timing;
        if (e.ar.decode_tok_s_per_request > 0.0) {
            e.decode_speedup = e.spec.decode_tok_s_per_request / e.ar.decode_tok_s_per_request;
        }
        e.total_tokens_mtp0 = w0.total_tokens;
        e.total_tokens_mtp3 = w3.total_tokens;
        e.wall_ms_mtp0 = w0.wall_ms;
        e.wall_ms_mtp3 = w3.wall_ms;
        e.tok_s_mtp0 = w0.wall_ms > 0.0
                           ? (static_cast<double>(w0.total_tokens) / (w0.wall_ms / 1000.0))
                           : 0.0;
        e.tok_s_mtp3 = w3.wall_ms > 0.0
                           ? (static_cast<double>(w3.total_tokens) / (w3.wall_ms / 1000.0))
                           : 0.0;
        e.speedup = e.tok_s_mtp0 > 0.0 ? (e.tok_s_mtp3 / e.tok_s_mtp0) : 0.0;
        e.mtp_drafted = w3.mtp_drafted;
        e.mtp_accepted = w3.mtp_accepted;
        e.mtp_accept_rate = w3.mtp_drafted > 0
                                ? (static_cast<double>(w3.mtp_accepted) /
                                   static_cast<double>(w3.mtp_drafted))
                                : 0.0;
        e.dflash_drafted = w3.dflash_drafted;
        e.dflash_accepted = w3.dflash_accepted;
        e.dflash_verify_steps = w3.dflash_verify_steps;
        {
            const size_t n_seqs_e = pl.prompts.size();
            const size_t accounted = n_seqs_e + e.dflash_accepted + e.dflash_verify_steps;
            e.dflash_bypass_steps =
                (e.total_tokens_mtp3 > accounted) ? (e.total_tokens_mtp3 - accounted) : 0u;
        }
        // One separate profile per shape, shared by all its timed waves.
        if (plan_index < profiles3.size()) {
            e.draft_ms_total = extract_draft_ms_from_profile(profiles3[plan_index].report);
        }
        if (e.dflash_verify_steps > 0) {
            e.avg_accepted_per_step = static_cast<double>(e.dflash_accepted) /
                                      static_cast<double>(e.dflash_verify_steps);
            e.avg_committed_per_step =
                static_cast<double>(e.dflash_accepted + e.dflash_verify_steps) /
                static_cast<double>(e.dflash_verify_steps);
            const double ar_ms_per_tok =
                (e.total_tokens_mtp0 > 0)
                    ? (e.wall_ms_mtp0 / static_cast<double>(e.total_tokens_mtp0))
                    : 0.0;
            const double est_bypass_ms = static_cast<double>(e.dflash_bypass_steps) * ar_ms_per_tok;
            const double verify_ms =
                (e.wall_ms_mtp3 > est_bypass_ms) ? (e.wall_ms_mtp3 - est_bypass_ms) : 0.0;
            e.effective_ms_per_verify_step =
                verify_ms / static_cast<double>(e.dflash_verify_steps);
        }
        rep.total_dflash_drafted += e.dflash_drafted;
        rep.total_dflash_accepted += e.dflash_accepted;
        rep.total_dflash_verify_steps += e.dflash_verify_steps;
        rep.total_dflash_bypass_steps += e.dflash_bypass_steps;
        if (e.repeat_index == 0) rep.total_draft_ms += e.draft_ms_total;
        e.total_seqs = pl.prompts.size();
        e.simulated = opts.dry_run;

        for (size_t s = 0; s < pl.prompts.size(); ++s) {
            e.double_comma_mtp0 += w0.double_commas[s];
            e.double_comma_mtp3 += w3.double_commas[s];
            const auto& a = w0.outputs[s];
            const auto& b = w3.outputs[s];
            if (opts.json) {
                e.ar.output_hashes.push_back(output_ids_fnv1a64(a));
                e.spec.output_hashes.push_back(output_ids_fnv1a64(b));
            }
            const bool is_strict_seq = (s < pl.prompt_strict.size()) ? pl.prompt_strict[s] : true;
            const bool greedy_lane = opts.mixed_greedy_lane(s);
            if (greedy_lane) ++e.greedy_total_seqs;
            if (a == b) {
                if (greedy_lane) ++e.greedy_exact_match_seqs;
                ++e.exact_match_seqs;
            } else {
                if (is_strict_seq) {
                    ++e.strict_mismatch_seqs;
                } else {
                    ++e.prose_tie_mismatch_seqs;
                }
                if (e.first_mismatch_seq < 0) {
                    e.first_mismatch_seq = static_cast<int>(s);
                    const size_t min_len = std::min(a.size(), b.size());
                    size_t p = 0;
                    for (; p < min_len; ++p) {
                        if (a[p] != b[p]) break;
                    }
                    e.first_mismatch_pos = static_cast<int>(p);
                    e.first_mismatch_mtp0 = p < a.size() ? a[p] : -1;
                    e.first_mismatch_mtp3 = p < b.size() ? b[p] : -1;
                }
            }
        }
        if (e.exact_match_seqs != e.total_seqs) rep.all_exact_match = false;
        if (e.strict_mismatch_seqs > 0) rep.strict_all_exact = false;
        if (opts.temperature > 0.0) {
            e.passed = e.greedy_exact_match_seqs == e.greedy_total_seqs &&
                       (!opts.allow_tie_mismatch || e.double_comma_mtp3 == 0);
        } else if (opts.allow_tie_mismatch) {
            e.passed = (e.strict_mismatch_seqs == 0 && e.double_comma_mtp3 == 0);
        } else {
            e.passed = (e.exact_match_seqs == e.total_seqs);
        }
        rep.total_strict_mismatches += e.strict_mismatch_seqs;
        rep.total_prose_tie_mismatches += e.prose_tie_mismatch_seqs;
        rep.total_double_comma_mtp0 += e.double_comma_mtp0;
        rep.total_double_comma_mtp3 += e.double_comma_mtp3;
        rep.entries.push_back(std::move(e));
    }
    if (rep.total_dflash_verify_steps > 0) {
        rep.avg_accepted_per_step = static_cast<double>(rep.total_dflash_accepted) /
                                    static_cast<double>(rep.total_dflash_verify_steps);
        rep.avg_committed_per_step =
            static_cast<double>(rep.total_dflash_accepted + rep.total_dflash_verify_steps) /
            static_cast<double>(rep.total_dflash_verify_steps);
    }
    rep.passed = std::all_of(rep.entries.begin(), rep.entries.end(),
                             [](const auto& e) { return e.passed; });
    for (auto& p : profiles3) rep.stage_profiles.push_back(std::move(p));
    return true;
}

std::string format_mtp_real_text(const MtpRealReport& r) {
    const bool is_dflash = !r.dflash_model.empty();
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "q4_bench report (mode=mtp-real, dry_run=" << (r.dry_run ? "true" : "false")
       << ", mtp_depth=" << r.mtp_depth;
    if (is_dflash) {
        os << ", dflash_model=" << r.dflash_model
           << ", dflash_block_size=" << r.dflash_block_size;
    }
    if (r.seed) os << ", seed=" << *r.seed;
    if (r.repeat) os << ", repeat=" << *r.repeat;
    if (r.warmup) {
        os << ", warmup_waves_per_plan_per_phase=" << *r.warmup
           << ", timed_waves_per_plan_per_phase=" << r.repeat.value_or(1);
    }
    os << ", decode_steps=" << r.decode_steps
       << ", temperature=" << r.temperature
       << ", top_p=" << r.top_p
       << ", top_k=" << r.top_k
       << ", allow_tie_mismatch=" << (r.allow_tie_mismatch ? "true" : "false") << ")\n"
       << "Real Tokenized Prompts:\n";
    for (const auto& p : r.prompts) {
        os << "  " << std::setw(12) << p.name
           << " prompt_tokens=" << p.token_ids.size()
           << " policy=" << (p.is_strict ? "strict" : "prose") << "\n";
    }
    if (is_dflash) {
        os << "MTP=0 vs DFlash2 (block=" << r.dflash_block_size << ") Parity & Throughput ("
           << (r.dry_run ? "simulated" : "live") << "):\n";
    } else {
        os << "MTP=0 vs MTP=" << r.mtp_depth << " Parity & Throughput ("
           << (r.dry_run ? "simulated" : "live") << "):\n";
    }
    os << "  AR/spec request means (TTFT includes scheduling), rates per request. "
          "Acceptance and avg_commit/step are raw before truncation. "
          "Decode output excludes first tokens and includes bypass.\n";
    for (const auto& e : r.entries) {
        const bool exact = (e.exact_match_seqs == e.total_seqs);
        const char* status_tag = nullptr;
        if (e.greedy_total_seqs) {
            status_tag = e.passed ? " [MIXED-PASS]" : " [MIXED-FAIL]";
        } else if (r.temperature > 0.0) {
            status_tag = (r.allow_tie_mismatch && e.double_comma_mtp3 > 0) ? " [STOCH-FAIL]"
                                                                           : " [STOCH]";
        } else if (exact && (!r.allow_tie_mismatch || e.double_comma_mtp3 == 0)) {
            status_tag = " [PASS]";
        } else if (r.allow_tie_mismatch && e.strict_mismatch_seqs == 0 &&
                   e.double_comma_mtp3 == 0) {
            status_tag = " [TIE-OK]";
        } else {
            status_tag = " [MISMATCH]";
        }
        os << "  B=" << std::setw(2) << e.batch_size
           << " " << std::setw(12) << e.label;
        if (r.repeat) os << " repeat_index=" << e.repeat_index;
        if (e.greedy_total_seqs) {
            os << " greedy_exact=" << e.greedy_exact_match_seqs << "/" << e.greedy_total_seqs;
        }
        os << " exact=" << e.exact_match_seqs << "/" << e.total_seqs
           << status_tag
           << " ,,=" << e.double_comma_mtp0 << "/" << e.double_comma_mtp3
           << " mtp0_tok/s=" << e.tok_s_mtp0;
        if (is_dflash) {
            os << " dflash_tok/s=" << e.tok_s_mtp3;
        } else {
            os << " mtp" << r.mtp_depth << "_tok/s=" << e.tok_s_mtp3;
        }
        os << " speedup=" << e.speedup << "x"
           << " accept=" << e.mtp_accepted << "/" << e.mtp_drafted
           << " (" << (e.mtp_accept_rate * 100.0) << "%)"
           << " ttft_ms=" << e.ar.mean_ttft_ms << "/" << e.spec.mean_ttft_ms
           << " prefill_tok/s=" << e.ar.prefill_tok_s_per_request << "/" << e.spec.prefill_tok_s_per_request
           << " decode_output=" << e.ar.decode_output_tokens << "/" << e.spec.decode_output_tokens
           << " decode_ms=" << e.ar.mean_decode_ms << "/" << e.spec.mean_decode_ms
           << " decode_tok/s=" << e.ar.decode_tok_s_per_request << "/" << e.spec.decode_tok_s_per_request
           << " decode_speedup=" << e.decode_speedup << "x";
        if (is_dflash) {
            os << " verify_steps=" << e.dflash_verify_steps
               << " bypass_steps=" << e.dflash_bypass_steps
               << " draft_ms=" << e.draft_ms_total
               << " eff_ms/vstep=" << e.effective_ms_per_verify_step
               << " avg_acc/step=" << e.avg_accepted_per_step
               << " avg_commit/step=" << e.avg_committed_per_step;
        }
        if (!exact) {
            os << " first_diff(seq=" << e.first_mismatch_seq
               << ",pos=" << e.first_mismatch_pos
               << ",mtp0=" << e.first_mismatch_mtp0
               << "," << (is_dflash ? "dflash" : ("mtp" + std::to_string(r.mtp_depth)))
               << "=" << e.first_mismatch_mtp3 << ")";
        }
        os << "\n";
    }
    os << "Summary: all_exact_match=" << (r.all_exact_match ? "true" : "false")
       << " strict_all_exact=" << (r.strict_all_exact ? "true" : "false")
       << " strict_mismatches=" << r.total_strict_mismatches
       << " prose_tie_mismatches=" << r.total_prose_tie_mismatches
       << " total_double_comma_mtp0=" << r.total_double_comma_mtp0;
    if (is_dflash) {
        os << " total_double_comma_dflash=" << r.total_double_comma_mtp3
           << " verify_steps=" << r.total_dflash_verify_steps
           << " bypass_steps=" << r.total_dflash_bypass_steps
           << " draft_ms_total=" << r.total_draft_ms
           << " avg_acc/step=" << r.avg_accepted_per_step
           << " avg_commit/step=" << r.avg_committed_per_step;
    } else {
        os << " total_double_comma_mtp" << r.mtp_depth << "=" << r.total_double_comma_mtp3;
    }
    os << " passed=" << (r.passed ? "true" : "false") << "\n";
    append_stage_profiles_text(os, r.profile_stages, r.dry_run, r.stage_profiles);
    return os.str();
}

void append_mtp_real_timing_json(std::ostream& os, const MtpRealTiming& t) {
    os << "{\"prefill_recompute_tokens\":" << t.prefill_recompute_tokens
       << ",\"mean_ttft_ms\":" << t.mean_ttft_ms
       << ",\"prefill_tok_s_per_request\":" << t.prefill_tok_s_per_request
       << ",\"decode_output_tokens\":" << t.decode_output_tokens
       << ",\"mean_decode_ms\":" << t.mean_decode_ms
       << ",\"decode_tok_s_per_request\":" << t.decode_tok_s_per_request;
    append_id_hashes_json(os, t.output_hashes);
    os << "}";
}

std::string format_mtp_real_json(const MtpRealReport& r, const BenchOptions& opts) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"mode\":\"mtp-real\""
       << ",\"model\":\"" << json_escape(opts.model_dir) << "\""
       << ",\"requested_mode\":\"" << (r.requested_dflash ? "dflash-real" : "mtp-real") << "\"";
    append_run_config_json(os, opts.warmup_steps);
    if (r.profile_stages && !r.dry_run) {
        os << ",\"draft_profile_max_steps\":" << std::min<size_t>(r.decode_steps, 8u)
           << ",\"draft_profile_shared_across_repeats\":true";
    }
    if (r.seed) os << ",\"seed\":" << *r.seed;
    if (r.mixed_temperature) os << ",\"mixed_temperature\":true";
    if (r.repeat) os << ",\"repeat\":" << *r.repeat;
    if (r.warmup) {
        os << ",\"warmup_waves_per_plan_per_phase\":" << *r.warmup
           << ",\"timed_waves_per_plan_per_phase\":" << r.repeat.value_or(1);
    }
    os << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"allow_tie_mismatch\":" << (r.allow_tie_mismatch ? "true" : "false")
       << ",\"mtp_depth\":" << r.mtp_depth
       << ",\"dflash_model\":\"" << json_escape(r.dflash_model) << "\""
       << ",\"dflash_block_size\":" << r.dflash_block_size
       << ",\"dflash_accepted_raw\":" << r.total_dflash_accepted
       << ",\"dflash_verify_steps\":" << r.total_dflash_verify_steps
       << ",\"dflash_bypass_steps\":" << r.total_dflash_bypass_steps
       << ",\"draft_ms_total\":" << r.total_draft_ms
       << ",\"avg_accepted_per_step\":" << r.avg_accepted_per_step
       << ",\"avg_committed_per_step\":" << r.avg_committed_per_step
       << ",\"decode_steps\":" << r.decode_steps
       << ",\"temperature\":" << sampling_parameter_json(r.temperature)
       << ",\"top_p\":" << sampling_parameter_json(r.top_p)
       << ",\"top_k\":" << r.top_k
       << ",\"all_exact_match\":" << (r.all_exact_match ? "true" : "false")
       << ",\"strict_all_exact\":" << (r.strict_all_exact ? "true" : "false")
       << ",\"total_strict_mismatches\":" << r.total_strict_mismatches
       << ",\"total_prose_tie_mismatches\":" << r.total_prose_tie_mismatches
       << ",\"passed\":" << (r.passed ? "true" : "false")
       << ",\"total_double_comma_mtp0\":" << r.total_double_comma_mtp0
       << ",\"total_double_comma_mtp3\":" << r.total_double_comma_mtp3
       << ",\"prompts\":[";
    for (size_t i = 0; i < r.prompts.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"name\":\"" << json_escape(r.prompts[i].name) << "\""
           << ",\"prompt_tokens\":" << r.prompts[i].token_ids.size()
           << ",\"strict\":" << (r.prompts[i].is_strict ? "true" : "false") << "}";
    }
    os << "],\"entries\":[";
    for (size_t i = 0; i < r.entries.size(); ++i) {
        const auto& e = r.entries[i];
        if (i > 0) os << ",";
        os << "{\"batch_size\":" << e.batch_size
           << ",\"label\":\"" << json_escape(e.label) << "\""
           << ",\"decode_steps\":" << e.decode_steps;
        if (r.repeat) os << ",\"repeat_index\":" << e.repeat_index;
        if (e.greedy_total_seqs) {
            os << ",\"greedy_exact_match_seqs\":" << e.greedy_exact_match_seqs
               << ",\"greedy_total_seqs\":" << e.greedy_total_seqs;
        }
        os << ",\"ar\":";
        append_mtp_real_timing_json(os, e.ar);
        os << ",\"spec\":";
        append_mtp_real_timing_json(os, e.spec);
        os << ",\"decode_speedup\":" << e.decode_speedup
           << ",\"total_tokens_mtp0\":" << e.total_tokens_mtp0
           << ",\"total_tokens_mtp3\":" << e.total_tokens_mtp3
           << ",\"wall_ms_mtp0\":" << e.wall_ms_mtp0
           << ",\"wall_ms_mtp3\":" << e.wall_ms_mtp3
           << ",\"tok_s_mtp0\":" << e.tok_s_mtp0
           << ",\"tok_s_mtp3\":" << e.tok_s_mtp3
           << ",\"speedup\":" << e.speedup
           << ",\"mtp_drafted\":" << e.mtp_drafted
           << ",\"mtp_accepted\":" << e.mtp_accepted
           << ",\"mtp_accept_rate\":" << e.mtp_accept_rate
           << ",\"dflash_drafted\":" << e.dflash_drafted
           << ",\"dflash_accepted\":" << e.dflash_accepted
           << ",\"dflash_verify_steps\":" << e.dflash_verify_steps
           << ",\"bypass_steps\":" << e.dflash_bypass_steps
           << ",\"draft_ms_total\":" << e.draft_ms_total
           << ",\"effective_ms_per_verify_step\":" << e.effective_ms_per_verify_step
           << ",\"avg_accepted_per_step\":" << e.avg_accepted_per_step
           << ",\"avg_committed_per_step\":" << e.avg_committed_per_step
           << ",\"exact_match_seqs\":" << e.exact_match_seqs
           << ",\"total_seqs\":" << e.total_seqs
           << ",\"exact_match\":" << (e.exact_match_seqs == e.total_seqs ? "true" : "false")
           << ",\"strict_mismatch_seqs\":" << e.strict_mismatch_seqs
           << ",\"prose_tie_mismatch_seqs\":" << e.prose_tie_mismatch_seqs
           << ",\"passed\":" << (e.passed ? "true" : "false")
           << ",\"first_mismatch_seq\":" << e.first_mismatch_seq
           << ",\"first_mismatch_pos\":" << e.first_mismatch_pos
           << ",\"first_mismatch_mtp0\":" << e.first_mismatch_mtp0
           << ",\"first_mismatch_mtp3\":" << e.first_mismatch_mtp3
           << ",\"double_comma_mtp0\":" << e.double_comma_mtp0
           << ",\"double_comma_mtp3\":" << e.double_comma_mtp3
           << ",\"simulated\":" << (e.simulated ? "true" : "false") << "}";
    }
    os << "]";
    append_stage_profiles_json(os, r.profile_stages, r.stage_profiles);
    os << "}\n";
    return os.str();
}

// -----------------------------------------------------------------------------
// --mode hybrid-spec: realistic code-editing refactor + JSON tool-call
// repetition + multi-turn prefix reuse (greedy exact parity + stochastic),
// with P50/P95/P99 latency and MTP acceptance reporting.
// -----------------------------------------------------------------------------
struct HybridSpecScenario {
    std::string name;
    bool sequential_multiturn = false;
    std::vector<std::string> sample_names;
    std::vector<std::vector<int32_t>> prompts;
    std::vector<std::vector<int32_t>> turn_user_deltas;
};

struct HybridSpecPhaseRun {
    std::vector<std::vector<int32_t>> outputs;
    std::vector<size_t> double_commas;
    std::vector<double> ttft_samples;
    std::vector<double> tpot_samples;
    std::vector<double> wall_samples;
    size_t total_tokens = 0;
    double total_wall_ms = 0.0;
    size_t mtp_drafted = 0;
    size_t mtp_accepted = 0;
    size_t mtp_rejected = 0;
    size_t prefix_matched_tokens = 0;
    size_t prefill_recompute_tokens = 0;
    size_t resident_tail_saved_tokens = 0;
    size_t prefix_hit_turns = 0;
};

struct HybridSpecEntry {
    std::string scenario;
    std::string sampling; // "greedy" or "stoch"
    size_t samples = 0;
    size_t decode_steps = 0;
    size_t total_tokens_mtp0 = 0;
    size_t total_tokens_spec = 0;
    double wall_ms_mtp0 = 0.0;
    double wall_ms_spec = 0.0;
    double tok_s_mtp0 = 0.0;
    double tok_s_spec = 0.0;
    double speedup = 0.0;
    LatencyPercentiles ttft_ms{};
    LatencyPercentiles tpot_ms{};
    LatencyPercentiles wall_ms{};
    size_t mtp_drafted = 0;
    size_t mtp_accepted = 0;
    size_t mtp_rejected = 0;
    double mtp_accept_rate = 0.0;
    size_t exact_match_seqs = 0;
    size_t total_seqs = 0;
    size_t tie_mismatch_seqs = 0;
    bool exact = false;
    bool passed = true;
    int first_mismatch_seq = -1;
    int first_mismatch_pos = -1;
    int32_t first_mismatch_mtp0 = -1;
    int32_t first_mismatch_spec = -1;
    size_t double_comma_mtp0 = 0;
    size_t double_comma_spec = 0;
    size_t prefix_matched_tokens = 0;
    size_t prefill_recompute_tokens = 0;
    size_t resident_tail_saved_tokens = 0;
    size_t prefix_hit_turns = 0;
    bool simulated = false;
};

struct HybridSpecReport {
    bool dry_run = false;
    bool allow_tie_mismatch = false;
    bool tokenizer_loaded = false;
    size_t mtp_depth = 3;
    size_t decode_steps = 0;
    double stoch_temperature = 0.7;
    double stoch_top_p = 0.95;
    int64_t stoch_top_k = 20;
    bool greedy_all_exact = true;
    size_t total_tie_mismatches = 0;
    bool passed = true;
    size_t total_double_comma_mtp0 = 0;
    size_t total_double_comma_spec = 0;
    size_t total_mtp_drafted = 0;
    size_t total_mtp_accepted = 0;
    size_t total_mtp_rejected = 0;
    double overall_mtp_accept_rate = 0.0;
    size_t total_prefix_matched_tokens = 0;
    size_t total_prefill_recompute_tokens = 0;
    size_t total_resident_tail_saved_tokens = 0;
    LatencyPercentiles overall_ttft_ms{};
    LatencyPercentiles overall_tpot_ms{};
    LatencyPercentiles overall_wall_ms{};
    LatencyPercentiles greedy_ttft_ms{};
    LatencyPercentiles greedy_tpot_ms{};
    LatencyPercentiles stoch_ttft_ms{};
    LatencyPercentiles stoch_tpot_ms{};
    std::vector<HybridSpecEntry> entries;
};

std::vector<int32_t> encode_hybrid_text(const BpeTokenizer* tok,
                                        std::string_view text,
                                        std::string& err) {
    if (tok != nullptr && tok->is_loaded()) {
        const auto ids64 = tok->encode(text, /*parse_special=*/false);
        if (ids64.empty()) {
            err = "tokenizer produced empty token sequence for hybrid-spec prompt";
            return {};
        }
        const size_t vocab_limit = tok->vocab_size() > 0 ? tok->vocab_size() : kVocab;
        std::vector<int32_t> ids;
        ids.reserve(ids64.size());
        for (int64_t id : ids64) {
            if (id < 0 || static_cast<uint64_t>(id) >= vocab_limit) {
                err = "tokenized id out of vocab range in hybrid-spec prompt";
                return {};
            }
            ids.push_back(static_cast<int32_t>(id));
        }
        return ids;
    }
    return encode_text_prefix_preserving(text);
}

bool build_hybrid_spec_scenarios(const BenchOptions& opts,
                                 BpeTokenizer& tok,
                                 bool& tokenizer_loaded,
                                 std::vector<HybridSpecScenario>& out,
                                 std::string& err) {
    tokenizer_loaded = false;
    try {
        tok = BpeTokenizer::from_file(opts.model_dir);
        tokenizer_loaded = tok.is_loaded();
    } catch (const std::exception& e) {
        if (!opts.dry_run) {
            err = std::string("failed to load tokenizer from ") + opts.model_dir + ": " + e.what();
            return false;
        }
    }
    const BpeTokenizer* tok_ptr = tokenizer_loaded ? &tok : nullptr;
    auto enc = [&](std::string_view text, std::vector<int32_t>& dst) -> bool {
        dst = encode_hybrid_text(tok_ptr, text, err);
        return !dst.empty();
    };

    out.clear();
    out.reserve(3);

    // 1) Realistic code-editing refactor (repeated symbols, signatures, diff edits).
    {
        HybridSpecScenario sc{};
        sc.name = "code_refactor";
        sc.sequential_multiturn = false;
        const std::array<std::pair<const char*, const char*>, 3> kCodePrompts = {{
            {"cpp_cache_refactor",
             "Refactor the following C++20 KV page manager to return std::expected-style status "
             "and use std::span for page tables while preserving all field names:\n"
             "```cpp\n"
             "struct KvPageSlot { uint32_t page_id; uint32_t ref_count; uint64_t prefix_hash; bool pinned; };\n"
             "class KvPageManager {\n"
             "public:\n"
             "    uint32_t allocate_page(uint64_t prefix_hash, bool pinned);\n"
             "    void retain_page(uint32_t page_id);\n"
             "    void release_page(uint32_t page_id);\n"
             "    bool evict_unpinned_page(uint32_t* evicted_page_id);\n"
             "private:\n"
             "    std::vector<KvPageSlot> slots_;\n"
             "    std::vector<uint32_t> free_list_;\n"
             "};\n"
             "```\n"
             "Refactored C++20 implementation:\n"
             "```cpp\n"
             "struct KvPageSlot { uint32_t page_id; uint32_t ref_count; uint64_t prefix_hash; bool pinned; };\n"},
            {"py_service_refactor",
             "Refactor this Python metrics collector to replace manual dicts with frozen dataclasses "
             "and keep every method signature and field name identical:\n"
             "```python\n"
             "class RequestMetricsCollector:\n"
             "    def record_ttft(self, request_id: str, ttft_ms: float) -> None:\n"
             "        self.ttft_samples.append((request_id, ttft_ms))\n"
             "    def record_tpot(self, request_id: str, tpot_ms: float) -> None:\n"
             "        self.tpot_samples.append((request_id, tpot_ms))\n"
             "    def record_mtp(self, request_id: str, drafted: int, accepted: int) -> None:\n"
             "        self.mtp_samples.append((request_id, drafted, accepted))\n"
             "```\n"
             "Refactored module:\n"
             "```python\n"
             "from dataclasses import dataclass\n"},
            {"unified_diff_refactor",
             "Complete the unified diff that moves the remaining default values in the image cache "
             "configuration to named constants:\n"
             "```diff\n"
             "--- a/src/cache/config.hpp\n"
             "+++ b/src/cache/config.hpp\n"
             "@@ -12,5 +12,5 @@ struct CacheConfig {\n"
             "-    size_t max_tiles = 512;\n"
             "-    size_t max_clients = 64;\n"
             "-    size_t max_bytes = 268435456;\n"
             "+    size_t max_tiles = kDefaultMaxTiles;\n"
             "+    size_t max_clients = kDefaultMaxClients;\n"
             "+    size_t max_bytes = "},
        }};
        for (const auto& [sname, text] : kCodePrompts) {
            std::vector<int32_t> ids;
            if (!enc(text, ids)) return false;
            sc.sample_names.emplace_back(sname);
            sc.prompts.push_back(std::move(ids));
        }
        out.push_back(std::move(sc));
    }

    // 2) Realistic JSON tool-call repetition (structured keys & repeated schemas).
    {
        HybridSpecScenario sc{};
        sc.name = "json_tool_call";
        sc.sequential_multiturn = false;
        const std::array<std::pair<const char*, const char*>, 3> kToolPrompts = {{
            {"tool_batch_read",
             "Complete the inventory queries for warehouses WH-01 through WH-06 using the same JSON schema:\n"
             "{\"tool_calls\":[\n"
             "  {\"id\":\"call_001\",\"type\":\"function\",\"function\":{\"name\":\"get_stock\",\"arguments\":{\"warehouse\":\"WH-01\",\"sku\":\"A-101\",\"include_reserved\":true}}},\n"
             "  {\"id\":\"call_002\",\"type\":\"function\",\"function\":{\"name\":\"get_stock\",\"arguments\":{\"warehouse\":\"WH-02\",\"sku\":\"A-101\",\"include_reserved\":true}}},\n"
             "  {\"id\":\"call_003\",\"type\":\"function\",\"function\":{\"name\":\"get_stock\",\"arguments\":{\"warehouse\":\"WH-03\",\"sku\":\"A-101\",\"include_reserved\":true}}},\n"
             "  {\"id\":\"call_004\",\"type\":\"function\",\"function\":{\"name\":\"get_stock\",\"arguments\":{\"warehouse\":\"WH-"},
            {"tool_telemetry_array",
             "Continue the JSON array of shard health entries using identical keys:\n"
             "[\n"
             "  {\"shard_id\":0,\"status\":\"ready\",\"ttft_p50_ms\":12.4,\"ttft_p95_ms\":18.9,\"ttft_p99_ms\":24.1,\"mtp_accept_rate\":0.78},\n"
             "  {\"shard_id\":1,\"status\":\"ready\",\"ttft_p50_ms\":12.6,\"ttft_p95_ms\":19.1,\"ttft_p99_ms\":24.5,\"mtp_accept_rate\":0.77},\n"
             "  {\"shard_id\":2,\"status\":\"ready\",\"ttft_p50_ms\":12.5,\"ttft_p95_ms\":18.7,\"ttft_p99_ms\":23.9,\"mtp_accept_rate\":0.79},\n"
             "  {\"shard_id\":3,\"status\":\"ready\",\"ttft_p50_ms\":"},
            {"tool_edit_sequence",
             "Complete the sequence of stock updates for warehouses WH-01 through WH-04:\n"
             "<tool_call>\n"
             "{\"name\":\"update_stock\",\"arguments\":{\"warehouse\":\"WH-01\",\"sku\":\"A-101\",\"reorder_point\":20}}\n"
             "</tool_call>\n"
             "<tool_call>\n"
             "{\"name\":\"update_stock\",\"arguments\":{\"warehouse\":\"WH-02\",\"sku\":\"A-101\",\"reorder_point\":20}}\n"
             "</tool_call>\n"
             "<tool_call>\n"
             "{\"name\":\"update_stock\",\"arguments\":{\"warehouse\":\"WH-"},
        }};
        for (const auto& [sname, text] : kToolPrompts) {
            std::vector<int32_t> ids;
            if (!enc(text, ids)) return false;
            sc.sample_names.emplace_back(sname);
            sc.prompts.push_back(std::move(ids));
        }
        out.push_back(std::move(sc));
    }

    // 3) Realistic multi-turn prefix reuse.
    {
        HybridSpecScenario sc{};
        sc.name = "multiturn_prefix_reuse";
        sc.sequential_multiturn = true;

        const std::string_view kTurn1 =
            "An image service stores rendered map tiles in a shared cache. Each request looks up "
            "a tile by its coordinates and zoom level. A cache hit returns the image immediately. "
            "On a miss the service renders the image and stores it in the cache. If the cache is "
            "full, the service evicts the least recently used tile. Counters reset every minute.\n"
            "struct CacheStats { size_t hits; size_t misses; size_t evictions; size_t capacity; "
            "size_t occupied; };\n"
            "struct RequestLatency { double lookup_p50_ms; double lookup_p95_ms; double lookup_p99_ms; "
            "double render_p50_ms; double render_p95_ms; double render_p99_ms; };\n"
            "Question 1: How should a dashboard calculate the cache hit rate, including minutes "
            "with zero requests?\n"
            "Answer 1: ";

        const std::string_view kTurn2UserDelta =
            "\nQuestion 2: Which fields in CacheStats distinguish a full cache from one that "
            "is actively evicting tiles? Show an example in JSON.\n"
            "Answer 2: ";

        const std::string_view kTurn3UserDelta =
            "\nQuestion 3: List the P50, P95, and P99 latency fields for lookup and rendering. "
            "When should a dashboard omit the rendering percentiles?\n"
            "Answer 3: ";

        std::vector<int32_t> t1, d2, d3;
        if (!enc(kTurn1, t1) || !enc(kTurn2UserDelta, d2) || !enc(kTurn3UserDelta, d3)) {
            return false;
        }
        std::vector<int32_t> t2_base = t1;
        t2_base.insert(t2_base.end(), d2.begin(), d2.end());
        std::vector<int32_t> t3_base = t2_base;
        t3_base.insert(t3_base.end(), d3.begin(), d3.end());

        sc.sample_names = {"turn_1_cold", "turn_2_reuse", "turn_3_reuse"};
        sc.prompts = {std::move(t1), std::move(t2_base), std::move(t3_base)};
        sc.turn_user_deltas = {{}, std::move(d2), std::move(d3)};
        out.push_back(std::move(sc));
    }

    return true;
}

HybridSpecPhaseRun run_hybrid_spec_scenario(IEngineBackend& backend,
                                            const BpeTokenizer* tok,
                                            const HybridSpecScenario& sc,
                                            size_t decode_steps,
                                            size_t mtp_depth,
                                            bool greedy,
                                            double temperature,
                                            double top_p,
                                            int64_t top_k,
                                            int64_t seed_base) {
    HybridSpecPhaseRun run{};
    const size_t n = sc.prompts.size();
    run.outputs.resize(n);
    run.double_commas.resize(n, 0);
    run.ttft_samples.reserve(n);
    run.tpot_samples.reserve(n);
    run.wall_samples.reserve(n);

    backend.reset_session_cache();
    SessionId active_session = kInvalidSession;
    constexpr uint64_t kScenarioConfigHash = 0;
    std::vector<int32_t> running_history;

    const auto t_scenario_start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n; ++i) {
        if (cli_common::received_signal() != 0) break;
        GenerationRequest req{};
        if (sc.sequential_multiturn) {
            if (i == 0) {
                running_history = sc.prompts[0];
            } else if (i < sc.turn_user_deltas.size() && !sc.turn_user_deltas[i].empty()) {
                running_history.insert(running_history.end(),
                                       sc.turn_user_deltas[i].begin(),
                                       sc.turn_user_deltas[i].end());
            } else {
                running_history = sc.prompts[i];
            }
            req.prompt_ids = running_history;
        } else {
            req.prompt_ids = sc.prompts[i];
        }
        req.max_tokens = decode_steps;
        req.greedy = greedy;
        req.temperature = greedy ? 0.0 : temperature;
        req.top_p = greedy ? 1.0 : top_p;
        req.top_k = greedy ? -1 : top_k;
        req.repetition_penalty = 1.0;
        req.frequency_penalty = 0.0;
        req.presence_penalty = 0.0;
        req.config_hash = kScenarioConfigHash;
        if (!greedy) {
            req.seed = seed_base + static_cast<int64_t>(i);
        }
        req.mtp_depth = mtp_depth;
        req.commit_to_cache = sc.sequential_multiturn;
        if (sc.sequential_multiturn && active_session != kInvalidSession) {
            req.session_id = active_session;
        }
        req.is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

        const auto t0 = std::chrono::steady_clock::now();
        GenerationSummary sum = backend.generate(req);
        const auto t1 = std::chrono::steady_clock::now();
        const double req_wall_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (sc.sequential_multiturn) {
            if (sum.session_id != kInvalidSession) {
                active_session = sum.session_id;
            }
            running_history.insert(running_history.end(),
                                   sum.output_ids.begin(),
                                   sum.output_ids.end());
        }

        run.total_tokens += sum.output_ids.size();
        if (backend.config().dflash_enabled()) {
            const size_t d_draft = sum.dflash_drafted_tokens > 0 ? sum.dflash_drafted_tokens
                                                                 : sum.mtp_drafted_tokens;
            const size_t d_acc = sum.dflash_drafted_tokens > 0 ? sum.dflash_accepted_tokens
                                                               : sum.mtp_accepted_tokens;
            run.mtp_drafted += d_draft;
            run.mtp_accepted += d_acc;
            run.mtp_rejected += (d_draft >= d_acc ? (d_draft - d_acc) : sum.mtp_rejected_tokens);
        } else {
            run.mtp_drafted += sum.mtp_drafted_tokens;
            run.mtp_accepted += sum.mtp_accepted_tokens;
            run.mtp_rejected += sum.mtp_rejected_tokens;
        }
        run.prefix_matched_tokens += sum.prefix_matched_tokens;
        run.prefill_recompute_tokens += sum.prefill_recompute_tokens;
        run.resident_tail_saved_tokens += sum.resident_tail_saved_tokens;
        if (sum.prefix_matched_tokens > 0) {
            ++run.prefix_hit_turns;
        }

        run.ttft_samples.push_back(sum.simulated_ttft_ms);
        if (sum.simulated_tpot_ms > 0.0) {
            run.tpot_samples.push_back(sum.simulated_tpot_ms);
        } else if (sum.output_ids.size() > 1) {
            run.tpot_samples.push_back(
                req_wall_ms / static_cast<double>(sum.output_ids.size()));
        }
        run.wall_samples.push_back(req_wall_ms);

        if (tok != nullptr && tok->is_loaded()) {
            run.double_commas[i] = count_double_comma(decode_i32_tokens(*tok, sum.output_ids));
        }
        run.outputs[i] = std::move(sum.output_ids);
    }
    const auto t_scenario_end = std::chrono::steady_clock::now();
    run.total_wall_ms =
        std::chrono::duration<double, std::milli>(t_scenario_end - t_scenario_start).count();
    return run;
}

bool run_hybrid_spec_bench(const BenchOptions& opts,
                           HybridSpecReport& rep,
                           std::string& err) {
    BpeTokenizer tok;
    bool tokenizer_loaded = false;
    std::vector<HybridSpecScenario> scenarios;
    if (!build_hybrid_spec_scenarios(opts, tok, tokenizer_loaded, scenarios, err)) {
        return false;
    }
    const BpeTokenizer* tok_ptr = tokenizer_loaded ? &tok : nullptr;

    const bool dflash_mode = !opts.dflash_model_dir.empty();
    const size_t target_mtp_depth = dflash_mode ? 0 : (opts.mtp_depth > 0 ? opts.mtp_depth : 3);
    const double stoch_temp = opts.temperature > 0.0 ? opts.temperature : 0.7;
    const double stoch_top_p =
        (opts.temperature > 0.0) ? opts.top_p : (opts.top_p < 1.0 ? opts.top_p : 0.95);
    const int64_t stoch_top_k = (opts.top_k >= 0) ? opts.top_k : 20;

    size_t max_batch = 1;
    for (size_t b : opts.batches) {
        if (b > max_batch) max_batch = b;
    }
    const size_t min_resident_states =
        max_batch <= std::numeric_limits<size_t>::max() - 2
            ? max_batch + 2
            : std::numeric_limits<size_t>::max();

    auto make_cfg = [&](bool enable_spec) -> BackendConfig {
        BackendConfig bcfg{};
        apply_common_backend_config(bcfg, opts);
        bcfg.dry_run = opts.dry_run;
        if (!enable_spec) {
            bcfg.mtp_depth = 0;
            bcfg.dflash_model_dir.clear();
            bcfg.dflash_block_size = opts.dflash_block_size;
        } else if (dflash_mode) {
            bcfg.mtp_depth = 0;
            bcfg.dflash_model_dir = opts.dflash_model_dir;
            bcfg.dflash_block_size = opts.dflash_block_size;
        } else {
            bcfg.mtp_depth = target_mtp_depth;
            bcfg.dflash_model_dir.clear();
            bcfg.dflash_block_size = opts.dflash_block_size;
        }
        bcfg.max_kv_pages = std::max<size_t>(opts.max_kv_pages, 64);
        bcfg.max_resident_states =
            std::max(opts.max_resident_states, std::max<size_t>(16, min_resident_states));
        bcfg.scratch_arena_bytes = opts.scratch_bytes;
        bcfg.max_batch_size = std::max<size_t>(32, max_batch);
        return bcfg;
    };

    struct PhaseBundle {
        std::vector<HybridSpecPhaseRun> greedy_runs;
        std::vector<HybridSpecPhaseRun> stoch_runs;
    };

    auto run_phase = [&](bool enable_spec, PhaseBundle& out_bundle) -> bool {
        const BackendConfig bcfg = make_cfg(enable_spec);
        const size_t depth = bcfg.mtp_depth;
        std::unique_ptr<IEngineBackend> backend;
        if (opts.dry_run) {
            backend = std::make_unique<DryRunBackend>(bcfg);
        } else {
            backend = create_engine_backend(bcfg, &err);
            if (!backend) return false;
        }
        if (opts.warmup_steps > 0) {
            GenerationRequest warm{};
            warm.prompt_ids = scenarios[0].prompts[0];
            warm.max_tokens = opts.warmup_steps;
            warm.greedy = true;
            warm.mtp_depth = depth;
            warm.commit_to_cache = false;
            warm.is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };
            (void)backend->generate(warm);
        }

        out_bundle.greedy_runs.clear();
        out_bundle.stoch_runs.clear();
        out_bundle.greedy_runs.reserve(scenarios.size());
        out_bundle.stoch_runs.reserve(scenarios.size());

        for (size_t s = 0; s < scenarios.size(); ++s) {
            if (cli_common::received_signal() != 0) return false;
            out_bundle.greedy_runs.push_back(run_hybrid_spec_scenario(
                *backend, tok_ptr, scenarios[s], opts.decode_steps, depth,
                /*greedy=*/true, 0.0, 1.0, -1, 1000 + static_cast<int64_t>(s * 100)));
        }
        for (size_t s = 0; s < scenarios.size(); ++s) {
            if (cli_common::received_signal() != 0) return false;
            out_bundle.stoch_runs.push_back(run_hybrid_spec_scenario(
                *backend, tok_ptr, scenarios[s], opts.decode_steps, depth,
                /*greedy=*/false, stoch_temp, stoch_top_p, stoch_top_k,
                2000 + static_cast<int64_t>(s * 100)));
        }
        return true;
    };

    PhaseBundle phase_ar;
    PhaseBundle phase_spec;
    try {
        if (!run_phase(false, phase_ar)) return false;
        if (!run_phase(true, phase_spec)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    rep = HybridSpecReport{};
    rep.dry_run = opts.dry_run;
    rep.allow_tie_mismatch = opts.allow_tie_mismatch;
    rep.tokenizer_loaded = tokenizer_loaded;
    rep.mtp_depth = target_mtp_depth;
    rep.decode_steps = opts.decode_steps;
    rep.stoch_temperature = stoch_temp;
    rep.stoch_top_p = stoch_top_p;
    rep.stoch_top_k = stoch_top_k;
    rep.greedy_all_exact = true;
    rep.total_tie_mismatches = 0;
    rep.passed = true;

    std::vector<double> all_ttft, all_tpot, all_wall;
    std::vector<double> greedy_ttft, greedy_tpot;
    std::vector<double> stoch_ttft, stoch_tpot;

    auto append_entry = [&](const HybridSpecScenario& sc,
                            const char* sampling_name,
                            bool is_greedy,
                            const HybridSpecPhaseRun& r0,
                            const HybridSpecPhaseRun& rs) {
        HybridSpecEntry e{};
        e.scenario = sc.name;
        e.sampling = sampling_name;
        e.samples = sc.prompts.size();
        e.decode_steps = opts.decode_steps;
        e.total_tokens_mtp0 = r0.total_tokens;
        e.total_tokens_spec = rs.total_tokens;
        e.wall_ms_mtp0 = r0.total_wall_ms;
        e.wall_ms_spec = rs.total_wall_ms;
        e.tok_s_mtp0 = r0.total_wall_ms > 0.0
                           ? (static_cast<double>(r0.total_tokens) / (r0.total_wall_ms / 1000.0))
                           : 0.0;
        e.tok_s_spec = rs.total_wall_ms > 0.0
                           ? (static_cast<double>(rs.total_tokens) / (rs.total_wall_ms / 1000.0))
                           : 0.0;
        e.speedup = e.tok_s_mtp0 > 0.0 ? (e.tok_s_spec / e.tok_s_mtp0) : 0.0;
        e.ttft_ms = compute_latency_percentiles(rs.ttft_samples);
        e.tpot_ms = compute_latency_percentiles(rs.tpot_samples);
        e.wall_ms = compute_latency_percentiles(rs.wall_samples);
        e.mtp_drafted = rs.mtp_drafted;
        e.mtp_accepted = rs.mtp_accepted;
        e.mtp_rejected = rs.mtp_rejected;
        e.mtp_accept_rate = rs.mtp_drafted > 0
                                ? (static_cast<double>(rs.mtp_accepted) /
                                   static_cast<double>(rs.mtp_drafted))
                                : 0.0;
        e.total_seqs = sc.prompts.size();
        e.prefix_matched_tokens = rs.prefix_matched_tokens;
        e.prefill_recompute_tokens = rs.prefill_recompute_tokens;
        e.resident_tail_saved_tokens = rs.resident_tail_saved_tokens;
        e.prefix_hit_turns = rs.prefix_hit_turns;
        e.simulated = opts.dry_run;

        for (size_t i = 0; i < sc.prompts.size(); ++i) {
            e.double_comma_mtp0 += r0.double_commas[i];
            e.double_comma_spec += rs.double_commas[i];
            const auto& a = r0.outputs[i];
            const auto& b = rs.outputs[i];
            if (a == b) {
                ++e.exact_match_seqs;
            } else {
                if (is_greedy) {
                    ++e.tie_mismatch_seqs;
                }
                if (e.first_mismatch_seq < 0) {
                    e.first_mismatch_seq = static_cast<int>(i);
                    const size_t min_len = std::min(a.size(), b.size());
                    size_t p = 0;
                    for (; p < min_len; ++p) {
                        if (a[p] != b[p]) break;
                    }
                    e.first_mismatch_pos = static_cast<int>(p);
                    e.first_mismatch_mtp0 = p < a.size() ? a[p] : -1;
                    e.first_mismatch_spec = p < b.size() ? b[p] : -1;
                }
            }
        }
        e.exact = (e.exact_match_seqs == e.total_seqs);
        if (is_greedy && !e.exact) {
            rep.greedy_all_exact = false;
        }
        if (is_greedy) {
            if (opts.allow_tie_mismatch) {
                e.passed = (e.double_comma_spec == 0 && e.total_tokens_spec > 0);
            } else {
                e.passed = (e.exact && e.double_comma_spec == 0 && e.total_tokens_spec > 0);
            }
        } else {
            e.passed = (e.double_comma_spec == 0 && e.total_tokens_spec > 0);
        }
        if (!e.passed) {
            rep.passed = false;
        }
        rep.total_tie_mismatches += e.tie_mismatch_seqs;

        rep.total_double_comma_mtp0 += e.double_comma_mtp0;
        rep.total_double_comma_spec += e.double_comma_spec;
        rep.total_mtp_drafted += e.mtp_drafted;
        rep.total_mtp_accepted += e.mtp_accepted;
        rep.total_mtp_rejected += e.mtp_rejected;
        rep.total_prefix_matched_tokens += e.prefix_matched_tokens;
        rep.total_prefill_recompute_tokens += e.prefill_recompute_tokens;
        rep.total_resident_tail_saved_tokens += e.resident_tail_saved_tokens;

        all_ttft.insert(all_ttft.end(), rs.ttft_samples.begin(), rs.ttft_samples.end());
        all_tpot.insert(all_tpot.end(), rs.tpot_samples.begin(), rs.tpot_samples.end());
        all_wall.insert(all_wall.end(), rs.wall_samples.begin(), rs.wall_samples.end());
        if (is_greedy) {
            greedy_ttft.insert(greedy_ttft.end(), rs.ttft_samples.begin(), rs.ttft_samples.end());
            greedy_tpot.insert(greedy_tpot.end(), rs.tpot_samples.begin(), rs.tpot_samples.end());
        } else {
            stoch_ttft.insert(stoch_ttft.end(), rs.ttft_samples.begin(), rs.ttft_samples.end());
            stoch_tpot.insert(stoch_tpot.end(), rs.tpot_samples.begin(), rs.tpot_samples.end());
        }

        rep.entries.push_back(std::move(e));
    };

    for (size_t s = 0; s < scenarios.size(); ++s) {
        append_entry(scenarios[s], "greedy", true, phase_ar.greedy_runs[s], phase_spec.greedy_runs[s]);
        append_entry(scenarios[s], "stoch", false, phase_ar.stoch_runs[s], phase_spec.stoch_runs[s]);
    }

    if (rep.total_double_comma_spec != 0) {
        rep.passed = false;
    }
    if (!opts.allow_tie_mismatch && !rep.greedy_all_exact) {
        rep.passed = false;
    }
    rep.overall_mtp_accept_rate = rep.total_mtp_drafted > 0
                                      ? (static_cast<double>(rep.total_mtp_accepted) /
                                         static_cast<double>(rep.total_mtp_drafted))
                                      : 0.0;
    rep.overall_ttft_ms = compute_latency_percentiles(std::move(all_ttft));
    rep.overall_tpot_ms = compute_latency_percentiles(std::move(all_tpot));
    rep.overall_wall_ms = compute_latency_percentiles(std::move(all_wall));
    rep.greedy_ttft_ms = compute_latency_percentiles(std::move(greedy_ttft));
    rep.greedy_tpot_ms = compute_latency_percentiles(std::move(greedy_tpot));
    rep.stoch_ttft_ms = compute_latency_percentiles(std::move(stoch_ttft));
    rep.stoch_tpot_ms = compute_latency_percentiles(std::move(stoch_tpot));
    return true;
}

std::string format_hybrid_spec_text(const HybridSpecReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "q4_bench report (mode=hybrid-spec, dry_run=" << (r.dry_run ? "true" : "false")
       << ", tokenizer=" << (r.tokenizer_loaded ? "bpe" : "byte-fallback")
       << ", mtp_depth=" << r.mtp_depth
       << ", decode_steps=" << r.decode_steps
       << ", allow_tie_mismatch=" << (r.allow_tie_mismatch ? "true" : "false")
       << ", stoch_temp=" << r.stoch_temperature
       << ", stoch_top_p=" << r.stoch_top_p
       << ", stoch_top_k=" << r.stoch_top_k << ")\n"
       << "Hybrid Speculative Workloads (" << (r.dry_run ? "simulated" : "live") << "):\n";
    for (const auto& e : r.entries) {
        const char* tag = nullptr;
        if (e.sampling == "stoch") {
            tag = e.passed ? " [STOCH]" : " [STOCH-FAIL]";
        } else if (e.exact && e.double_comma_spec == 0) {
            tag = " [PASS]";
        } else if (r.allow_tie_mismatch && e.passed) {
            tag = " [TIE-OK]";
        } else {
            tag = " [MISMATCH]";
        }
        os << "  " << std::setw(22) << e.scenario
           << " " << std::setw(6) << e.sampling
           << " exact=" << e.exact_match_seqs << "/" << e.total_seqs
           << tag
           << " ,,=" << e.double_comma_mtp0 << "/" << e.double_comma_spec
           << " mtp0_tok/s=" << e.tok_s_mtp0
           << " spec_tok/s=" << e.tok_s_spec
           << " speedup=" << e.speedup << "x"
           << " accept=" << e.mtp_accepted << "/" << e.mtp_drafted
           << " (" << (e.mtp_accept_rate * 100.0) << "%)"
           << " ttft_p50/p95/p99=" << e.ttft_ms.p50 << "/" << e.ttft_ms.p95 << "/" << e.ttft_ms.p99
           << " tpot_p50/p95/p99=" << e.tpot_ms.p50 << "/" << e.tpot_ms.p95 << "/" << e.tpot_ms.p99;
        if (e.prefix_matched_tokens > 0 || e.resident_tail_saved_tokens > 0) {
            os << " prefix_matched=" << e.prefix_matched_tokens
               << " tail_saved=" << e.resident_tail_saved_tokens
               << " hit_turns=" << e.prefix_hit_turns;
        }
        if (e.sampling == "greedy" && !e.exact) {
            os << " first_diff(seq=" << e.first_mismatch_seq
               << ",pos=" << e.first_mismatch_pos
               << ",mtp0=" << e.first_mismatch_mtp0
               << ",spec=" << e.first_mismatch_spec << ")";
        }
        os << "\n";
    }
    os << "Summary: greedy_all_exact=" << (r.greedy_all_exact ? "true" : "false")
       << " tie_mismatches=" << r.total_tie_mismatches
       << " mtp_accept=" << r.total_mtp_accepted << "/" << r.total_mtp_drafted
       << " (" << (r.overall_mtp_accept_rate * 100.0) << "%)"
       << " prefix_matched=" << r.total_prefix_matched_tokens
       << " resident_tail_saved=" << r.total_resident_tail_saved_tokens
       << " ttft_p50/p95/p99=" << r.overall_ttft_ms.p50 << "/" << r.overall_ttft_ms.p95
       << "/" << r.overall_ttft_ms.p99
       << " tpot_p50/p95/p99=" << r.overall_tpot_ms.p50 << "/" << r.overall_tpot_ms.p95
       << "/" << r.overall_tpot_ms.p99
       << " ,,=" << r.total_double_comma_mtp0 << "/" << r.total_double_comma_spec
       << " passed=" << (r.passed ? "true" : "false") << "\n";
    return os.str();
}

std::string format_hybrid_spec_json(const HybridSpecReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "{"
       << "\"mode\":\"hybrid-spec\""
       << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"allow_tie_mismatch\":" << (r.allow_tie_mismatch ? "true" : "false")
       << ",\"tokenizer_loaded\":" << (r.tokenizer_loaded ? "true" : "false")
       << ",\"mtp_depth\":" << r.mtp_depth
       << ",\"decode_steps\":" << r.decode_steps
       << ",\"exact\":" << (r.greedy_all_exact ? "true" : "false")
       << ",\"greedy_all_exact\":" << (r.greedy_all_exact ? "true" : "false")
       << ",\"total_tie_mismatches\":" << r.total_tie_mismatches
       << ",\"passed\":" << (r.passed ? "true" : "false")
       << ",\"total_double_comma_mtp0\":" << r.total_double_comma_mtp0
       << ",\"total_double_comma_spec\":" << r.total_double_comma_spec
       << ",\"stoch_sampling\":{"
       << "\"temperature\":" << sampling_parameter_json(r.stoch_temperature)
       << ",\"top_p\":" << sampling_parameter_json(r.stoch_top_p)
       << ",\"top_k\":" << r.stoch_top_k << "}"
       << ",\"latency_summary\":{"
       << "\"ttft_ms\":" << format_percentiles_json(r.overall_ttft_ms)
       << ",\"tpot_ms\":" << format_percentiles_json(r.overall_tpot_ms)
       << ",\"wall_ms\":" << format_percentiles_json(r.overall_wall_ms)
       << ",\"greedy_ttft_ms\":" << format_percentiles_json(r.greedy_ttft_ms)
       << ",\"greedy_tpot_ms\":" << format_percentiles_json(r.greedy_tpot_ms)
       << ",\"stoch_ttft_ms\":" << format_percentiles_json(r.stoch_ttft_ms)
       << ",\"stoch_tpot_ms\":" << format_percentiles_json(r.stoch_tpot_ms) << "}"
       << ",\"mtp_summary\":{"
       << "\"drafted\":" << r.total_mtp_drafted
       << ",\"accepted\":" << r.total_mtp_accepted
       << ",\"rejected\":" << r.total_mtp_rejected
       << ",\"accept_rate\":" << r.overall_mtp_accept_rate << "}"
       << ",\"prefix_reuse_summary\":{"
       << "\"matched_tokens\":" << r.total_prefix_matched_tokens
       << ",\"recompute_tokens\":" << r.total_prefill_recompute_tokens
       << ",\"resident_tail_saved_tokens\":" << r.total_resident_tail_saved_tokens << "}"
       << ",\"entries\":[";
    for (size_t i = 0; i < r.entries.size(); ++i) {
        const auto& e = r.entries[i];
        if (i > 0) os << ",";
        os << "{\"scenario\":\"" << json_escape(e.scenario) << "\""
           << ",\"sampling\":\"" << json_escape(e.sampling) << "\""
           << ",\"samples\":" << e.samples
           << ",\"decode_steps\":" << e.decode_steps
           << ",\"total_tokens_mtp0\":" << e.total_tokens_mtp0
           << ",\"total_tokens_spec\":" << e.total_tokens_spec
           << ",\"wall_ms_mtp0\":" << e.wall_ms_mtp0
           << ",\"wall_ms_spec\":" << e.wall_ms_spec
           << ",\"tok_s_mtp0\":" << e.tok_s_mtp0
           << ",\"tok_s_spec\":" << e.tok_s_spec
           << ",\"speedup\":" << e.speedup
           << ",\"ttft_ms\":" << format_percentiles_json(e.ttft_ms)
           << ",\"tpot_ms\":" << format_percentiles_json(e.tpot_ms)
           << ",\"wall_ms\":" << format_percentiles_json(e.wall_ms)
           << ",\"mtp_drafted\":" << e.mtp_drafted
           << ",\"mtp_accepted\":" << e.mtp_accepted
           << ",\"mtp_rejected\":" << e.mtp_rejected
           << ",\"mtp_accept_rate\":" << e.mtp_accept_rate
           << ",\"exact\":" << (e.exact ? "true" : "false")
           << ",\"exact_match_seqs\":" << e.exact_match_seqs
           << ",\"total_seqs\":" << e.total_seqs
           << ",\"tie_mismatch_seqs\":" << e.tie_mismatch_seqs
           << ",\"passed\":" << (e.passed ? "true" : "false")
           << ",\"first_mismatch_seq\":" << e.first_mismatch_seq
           << ",\"first_mismatch_pos\":" << e.first_mismatch_pos
           << ",\"first_mismatch_mtp0\":" << e.first_mismatch_mtp0
           << ",\"first_mismatch_spec\":" << e.first_mismatch_spec
           << ",\"double_comma_mtp0\":" << e.double_comma_mtp0
           << ",\"double_comma_spec\":" << e.double_comma_spec
           << ",\"prefix_matched_tokens\":" << e.prefix_matched_tokens
           << ",\"prefill_recompute_tokens\":" << e.prefill_recompute_tokens
           << ",\"resident_tail_saved_tokens\":" << e.resident_tail_saved_tokens
           << ",\"prefix_hit_turns\":" << e.prefix_hit_turns
           << ",\"simulated\":" << (e.simulated ? "true" : "false") << "}";
    }
    os << "]}\n";
    return os.str();
}

} // namespace

bool run_mtp_real_mode(const BenchOptions& opts,
                       std::string& out_report,
                       bool& out_passed,
                       std::string& err) {
    MtpRealReport rep;
    if (!run_mtp_real_bench(opts, rep, err)) {
        return false;
    }
    out_passed = rep.passed;
    out_report = opts.json ? format_mtp_real_json(rep, opts) : format_mtp_real_text(rep);
    return true;
}

bool run_hybrid_spec_mode(const BenchOptions& opts,
                          std::string& out_report,
                          bool& out_passed,
                          std::string& err) {
    HybridSpecReport rep;
    if (!run_hybrid_spec_bench(opts, rep, err)) {
        return false;
    }
    out_passed = rep.passed;
    out_report = opts.json ? format_hybrid_spec_json(rep) : format_hybrid_spec_text(rep);
    return true;
}

} // namespace q4::engine::bench
