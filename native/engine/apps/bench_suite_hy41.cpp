#include "engine/apps/bench_common.hpp"
#include "engine/core/image_decode.hpp"
#include "engine/models/hy41/config.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace q4::engine::bench {

namespace {

// Hy4.1-flash-INT4 基准测试条目（文本解码与图文多模态基准）。
struct Hy41DecodeEntry {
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
    bool simulated = false;
};

struct Hy41MultimodalEntry {
    std::string name;
    uint32_t image_width = 0;
    uint32_t image_height = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    size_t num_image_tokens = 0;
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    double wall_ms = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    double decode_tok_s = 0.0;
    uint64_t output_hash = 0;
    bool simulated = false;
};

struct Hy41BenchReport {
    bool dry_run = false;
    std::string model_dir;
    std::string kv_cache_dtype = "bf16";
    size_t max_kv_pages = 0;
    size_t decode_steps = 0;
    BudgetSnapshot budget{};
    bool has_cold_start = false;
    ColdStartProfile cold_start{};
    std::vector<Hy41DecodeEntry> text_decode_sweep;
    std::vector<ColdEntry> cold_prefill;
    std::vector<Hy41MultimodalEntry> multimodal_cases;
    bool passed = true;
};

RgbImage make_synthetic_rgb_image(uint32_t width, uint32_t height, uint32_t seed) {
    RgbImage img{};
    img.width = width;
    img.height = height;
    img.rgb.resize(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * width + x) * 3u;
            img.rgb[idx + 0] = static_cast<uint8_t>((x * 7u + y * 3u + seed) & 0xFFu);
            img.rgb[idx + 1] = static_cast<uint8_t>((x * 5u + y * 11u + seed * 3u) & 0xFFu);
            img.rgb[idx + 2] = static_cast<uint8_t>((x * 13u + y * 2u + seed * 7u) & 0xFFu);
        }
    }
    return img;
}

MultimodalImageInput to_multimodal_input(const Hy41PreprocessedImage& prep) {
    MultimodalImageInput mm{};
    mm.width = prep.resized_width;
    mm.height = prep.resized_height;
    mm.grid_h = prep.grid_h;
    mm.grid_w = prep.grid_w;
    mm.merged_h = prep.merged_h;
    mm.merged_w = prep.merged_w;
    mm.num_image_tokens = prep.num_image_tokens;
    mm.patch_pixels = prep.patch_pixels;
    return mm;
}

double run_hy41_barrier_wave(IEngineBackend& backend,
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

bool run_hy41_bench(const BenchOptions& opts, Hy41BenchReport& rep, std::string& err) {
    rep = Hy41BenchReport{};
    rep.dry_run = opts.dry_run;
    rep.model_dir = opts.model_dir;
    if (rep.model_dir.empty()) {
        if (const char* env_hy41 = std::getenv("Q4_HY41_MODEL_DIR");
            env_hy41 != nullptr && env_hy41[0] != '\0') {
            rep.model_dir = env_hy41;
        } else if (const char* env_model = std::getenv("Q4_MODEL_DIR");
                   env_model != nullptr && env_model[0] != '\0') {
            rep.model_dir = env_model;
        }
    }
    if (!opts.dry_run && rep.model_dir.empty()) {
        err = "missing model directory: pass --model <dir> or set Q4_HY41_MODEL_DIR / Q4_MODEL_DIR";
        return false;
    }
    rep.kv_cache_dtype = opts.kv_cache_dtype_explicit ? opts.kv_cache_dtype : std::string("bf16");
    rep.decode_steps = std::max<size_t>(1, opts.decode_steps);
    rep.max_kv_pages = opts.max_kv_pages;
    rep.passed = true;

    const std::vector<size_t> batches =
        opts.batches_explicit ? opts.batches : std::vector<size_t>{1, 2, 4};
    size_t max_batch = 1;
    for (size_t b : batches) max_batch = std::max(max_batch, b);

    BackendConfig bcfg{};
    apply_common_backend_config(bcfg, opts);
    bcfg.model_dir = rep.model_dir;
    bcfg.architecture =
        opts.architecture.empty() ? std::string("hy_v4_flash") : opts.architecture;
    bcfg.dry_run = opts.dry_run;
    bcfg.mtp_depth = 0;
    bcfg.max_kv_pages = opts.max_kv_pages;
    bcfg.max_batch_size = std::max<size_t>(8u, max_batch);
    bcfg.max_resident_states = std::max(opts.max_resident_states, bcfg.max_batch_size + 2u);
    bcfg.scratch_arena_bytes = opts.scratch_bytes;
    bcfg.enable_cuda_graphs = true;

    try {
        StartupTimer init_timer;
        std::unique_ptr<IEngineBackend> backend;
        if (opts.dry_run) {
            backend = std::make_unique<DryRunBackend>(bcfg);
        } else {
            backend = create_engine_backend(bcfg, &err);
            if (!backend) return false;
        }
        const double init_wall_ms = init_timer.elapsed_ms();
        rep.budget = backend->budget();
        rep.max_kv_pages = rep.budget.max_kv_pages;
        if (!opts.kv_cache_dtype_explicit) {
            constexpr size_t kHy41Fp8KvPageBytes =
                hy41::Hy41Config::kNumSparseLayers * 256u *
                    (hy41::Hy41Config::kKvLoraRank * sizeof(uint8_t) +
                     4u * sizeof(float) +
                     hy41::Hy41Config::kQkRopeHeadDim * 2u) +
                hy41::Hy41Config::kNumSparseLayers *
                    (256u / hy41::Hy41Config::kIndexerCompressRatio) *
                    hy41::Hy41Config::kIndexerHeadDim * 2u;
            if (!opts.dry_run &&
                backend->model_spec().session_geometry.kv_page_bytes == kHy41Fp8KvPageBytes) {
                rep.kv_cache_dtype = "fp8";
            } else if (const char* env_fp8 = std::getenv("Q4_HY41_KV_FP8");
                       env_fp8 != nullptr && env_fp8[0] == '1' && env_fp8[1] == '\0') {
                rep.kv_cache_dtype = "fp8";
            }
        }

        rep.has_cold_start = true;
        if (auto cs = cli_common::query_cold_start_profile(*backend)) {
            rep.cold_start = *cs;
        } else {
            rep.cold_start.weights_h2d_ms = init_wall_ms;
            rep.cold_start.total_ms = init_wall_ms;
            rep.cold_start.loaded_weight_bytes = rep.budget.weights.total_vram_bytes();
        }

        auto is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

        if (opts.warmup_steps > 0 && !is_cancelled()) {
            GenerationRequest warm{};
            warm.prompt_ids = make_synthetic_prompt(32, 29);
            warm.max_tokens = opts.warmup_steps;
            warm.greedy = true;
            warm.commit_to_cache = false;
            warm.is_cancelled = is_cancelled;
            (void)backend->generate(warm);
        }

        // 1) 纯文本解码并发扫描。
        for (size_t b_idx = 0; b_idx < batches.size(); ++b_idx) {
            if (is_cancelled()) break;
            const size_t b = batches[b_idx];
            backend->reset_session_cache();

            std::vector<std::vector<int32_t>> prompts(b);
            for (size_t lane = 0; lane < b; ++lane) {
                prompts[lane] = make_synthetic_prompt(
                    opts.prompt_len, static_cast<int32_t>(700 + b_idx * 53 + lane));
            }
            std::vector<GenerationSummary> sums;
            const double wall_ms = run_hy41_barrier_wave(
                *backend, prompts, rep.decode_steps,
                /*greedy=*/opts.temperature <= 0.0,
                opts.temperature, opts.top_p, opts.top_k, &sums);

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

            Hy41DecodeEntry e{};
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
            e.simulated = opts.dry_run;
            if (total_tokens == 0) {
                rep.passed = false;
            }
            rep.text_decode_sweep.push_back(std::move(e));
        }

        // 2) 纯文本预填充基准（1K, 4K）。
        constexpr std::array<std::pair<const char*, size_t>, 2> kColdCases = {{
            {"1K", 1024},
            {"4K", 4096},
        }};
        const size_t page_tokens =
            backend->model_spec().session_geometry.page_tokens > 0
                ? backend->model_spec().session_geometry.page_tokens
                : 256u;
        const size_t usable_pages = bcfg.max_kv_pages > 2 ? (bcfg.max_kv_pages - 2) : 0;
        for (size_t i = 0; i < kColdCases.size(); ++i) {
            if (is_cancelled()) break;
            const size_t need_pages = (kColdCases[i].second + page_tokens - 1u) / page_tokens;
            if (need_pages > usable_pages) continue;

            backend->reset_session_cache();
            GenerationRequest req{};
            req.prompt_ids =
                make_synthetic_prompt(kColdCases[i].second, static_cast<int32_t>(1100 + i * 19));
            req.max_tokens = 1;
            req.greedy = true;
            req.commit_to_cache = false;
            req.is_cancelled = is_cancelled;
            const auto sum = backend->generate(req);

            ColdEntry ce{};
            ce.name = kColdCases[i].first;
            ce.prompt_tokens = sum.prompt_tokens;
            ce.recompute_tokens = sum.prefill_recompute_tokens;
            ce.ttft_ms = sum.simulated_ttft_ms;
            ce.tpot_ms = sum.simulated_tpot_ms;
            ce.tokens_per_sec =
                ce.ttft_ms > 0.0 ? (static_cast<double>(ce.recompute_tokens) / (ce.ttft_ms / 1000.0))
                                 : 0.0;
            ce.simulated = opts.dry_run;
            rep.cold_prefill.push_back(std::move(ce));
        }

        // 3) 图文多模态基准（合成 RGB 图像 -> hy41_preprocess_image -> image_pad 槽）。
        constexpr std::array<std::pair<const char*, std::pair<uint32_t, uint32_t>>, 2> kImageCases = {{
            {"img_256x256", {256u, 256u}},
            {"img_512x512", {512u, 512u}},
        }};
        for (size_t i = 0; i < kImageCases.size(); ++i) {
            if (is_cancelled()) break;
            const uint32_t w = kImageCases[i].second.first;
            const uint32_t h = kImageCases[i].second.second;
            const RgbImage rgb = make_synthetic_rgb_image(w, h, static_cast<uint32_t>(41 + i * 17));
            Hy41PreprocessedImage prep{};
            std::string prep_err;
            if (!hy41_preprocess_image(rgb, prep, Hy41ImagePreprocessConfig{}, &prep_err)) {
                err = "hy41_preprocess_image failed: " + prep_err;
                return false;
            }

            std::vector<int32_t> prompt;
            prompt.reserve(prep.num_image_tokens + 24u);
            prompt.push_back(hy41::Hy41Config::kBosTokenId);
            prompt.push_back(hy41::Hy41Config::kImageStartTokenId);
            prompt.insert(prompt.end(), prep.num_image_tokens, hy41::Hy41Config::kImagePadTokenId);
            prompt.push_back(hy41::Hy41Config::kImageEndTokenId);
            for (int k = 0; k < 12; ++k) {
                prompt.push_back(100 + k);
            }

            const size_t need_pages = (prompt.size() + rep.decode_steps + page_tokens - 1u) / page_tokens;
            if (need_pages > usable_pages) continue;

            backend->reset_session_cache();
            GenerationRequest req{};
            req.prompt_ids = std::move(prompt);
            req.images.push_back(to_multimodal_input(prep));
            req.max_tokens = rep.decode_steps;
            req.greedy = true;
            req.commit_to_cache = false;
            req.is_cancelled = is_cancelled;

            const auto t0 = std::chrono::steady_clock::now();
            const auto sum = backend->generate(req);
            const auto t1 = std::chrono::steady_clock::now();
            const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            Hy41MultimodalEntry me{};
            me.name = kImageCases[i].first;
            me.image_width = prep.resized_width;
            me.image_height = prep.resized_height;
            me.grid_h = prep.grid_h;
            me.grid_w = prep.grid_w;
            me.num_image_tokens = prep.num_image_tokens;
            me.prompt_tokens = sum.prompt_tokens;
            me.completion_tokens = sum.output_ids.size();
            me.wall_ms = wall_ms;
            me.ttft_ms = sum.simulated_ttft_ms;
            me.tpot_ms = sum.simulated_tpot_ms;
            me.decode_tok_s =
                wall_ms > 0.0 ? (static_cast<double>(me.completion_tokens) / (wall_ms / 1000.0)) : 0.0;
            me.output_hash = output_ids_fnv1a64(sum.output_ids);
            me.simulated = opts.dry_run;
            if (me.completion_tokens == 0) {
                rep.passed = false;
            }
            rep.multimodal_cases.push_back(std::move(me));
        }
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
    return true;
}

std::string format_hy41_report_text(const Hy41BenchReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "Q4Engine Hy4.1-flash-INT4 Benchmark Report\n"
       << "  mode=hy41, dry_run=" << (r.dry_run ? "true" : "false")
       << ", kv_cache_dtype=" << r.kv_cache_dtype
       << ", max_kv_pages=" << r.max_kv_pages
       << ", decode_steps=" << r.decode_steps << "\n"
       << "  model=" << r.model_dir << "\n";
    if (r.has_cold_start) {
        os << "  cold_start: " << r.cold_start.format_text() << "\n";
    }
    os << "Text Decode Sweep:\n";
    for (const auto& e : r.text_decode_sweep) {
        os << "  B=" << e.batch_size
           << " tokens=" << e.total_decode_tokens
           << " wall_ms=" << e.wall_ms
           << " tok/s=" << e.tokens_per_sec
           << " decode_tok/s=" << e.decode_tok_s
           << " per_req_tok/s=" << e.per_req_tok_s
           << " ttft_ms=" << e.ttft_ms
           << " tpot_ms=" << e.tpot_ms << "\n";
    }
    if (!r.cold_prefill.empty()) {
        os << "Cold Prefill:\n";
        for (const auto& c : r.cold_prefill) {
            os << "  " << c.name
               << " prompt=" << c.prompt_tokens
               << " ttft_ms=" << c.ttft_ms
               << " tok/s=" << c.tokens_per_sec << "\n";
        }
    }
    if (!r.multimodal_cases.empty()) {
        os << "Multimodal (Image + Text):\n";
        for (const auto& m : r.multimodal_cases) {
            os << "  " << m.name
               << " size=" << m.image_width << "x" << m.image_height
               << " grid=" << m.grid_h << "x" << m.grid_w
               << " img_tokens=" << m.num_image_tokens
               << " prompt=" << m.prompt_tokens
               << " comp=" << m.completion_tokens
               << " wall_ms=" << m.wall_ms
               << " ttft_ms=" << m.ttft_ms
               << " tok/s=" << m.decode_tok_s << "\n";
        }
    }
    os << "Status: " << (r.passed ? "PASS" : "FAIL") << "\n";
    return os.str();
}

std::string format_hy41_report_json(const Hy41BenchReport& r) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{"
       << "\"mode\":\"hy41\""
       << ",\"dry_run\":" << (r.dry_run ? "true" : "false")
       << ",\"model\":\"" << json_escape(r.model_dir) << "\""
       << ",\"kv_cache_dtype\":\"" << json_escape(r.kv_cache_dtype) << "\""
       << ",\"max_kv_pages\":" << r.max_kv_pages
       << ",\"decode_steps\":" << r.decode_steps
       << ",\"passed\":" << (r.passed ? "true" : "false")
       << ",\"budget\":" << format_budget_json(r.budget);
    if (r.has_cold_start) {
        os << ",\"cold_start\":" << r.cold_start.format_json();
    }
    os << ",\"text_decode_sweep\":[";
    for (size_t i = 0; i < r.text_decode_sweep.size(); ++i) {
        const auto& e = r.text_decode_sweep[i];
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
           << ",\"simulated\":" << (e.simulated ? "true" : "false");
        append_id_hashes_json(os, e.output_hashes);
        os << "}";
    }
    os << "],\"cold_prefill\":[";
    for (size_t i = 0; i < r.cold_prefill.size(); ++i) {
        const auto& c = r.cold_prefill[i];
        if (i > 0) os << ",";
        os << "{"
           << "\"name\":\"" << json_escape(c.name) << "\""
           << ",\"prompt_tokens\":" << c.prompt_tokens
           << ",\"recompute_tokens\":" << c.recompute_tokens
           << ",\"ttft_ms\":" << c.ttft_ms
           << ",\"tokens_per_sec\":" << c.tokens_per_sec
           << ",\"simulated\":" << (c.simulated ? "true" : "false")
           << "}";
    }
    os << "],\"multimodal_cases\":[";
    for (size_t i = 0; i < r.multimodal_cases.size(); ++i) {
        const auto& m = r.multimodal_cases[i];
        if (i > 0) os << ",";
        os << "{"
           << "\"name\":\"" << json_escape(m.name) << "\""
           << ",\"image_width\":" << m.image_width
           << ",\"image_height\":" << m.image_height
           << ",\"grid_h\":" << m.grid_h
           << ",\"grid_w\":" << m.grid_w
           << ",\"num_image_tokens\":" << m.num_image_tokens
           << ",\"prompt_tokens\":" << m.prompt_tokens
           << ",\"completion_tokens\":" << m.completion_tokens
           << ",\"wall_ms\":" << m.wall_ms
           << ",\"ttft_ms\":" << m.ttft_ms
           << ",\"tpot_ms\":" << m.tpot_ms
           << ",\"decode_tok_s\":" << m.decode_tok_s
           << ",\"output_hash\":\"" << std::hex << std::setw(16) << std::setfill('0')
           << m.output_hash << std::dec << std::setfill(' ') << "\""
           << ",\"simulated\":" << (m.simulated ? "true" : "false")
           << "}";
    }
    os << "]}\n";
    return os.str();
}

} // namespace

bool run_hy41_mode(const BenchOptions& opts,
                   std::string& out_report,
                   bool& out_passed,
                   std::string& err) {
    Hy41BenchReport rep{};
    if (!run_hy41_bench(opts, rep, err)) {
        out_passed = false;
        return false;
    }
    out_passed = rep.passed;
    out_report = opts.json ? format_hy41_report_json(rep) : format_hy41_report_text(rep);
    return true;
}

} // namespace q4::engine::bench
