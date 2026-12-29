#include "engine/apps/common_cli.hpp"
#include "engine/core/app_backend.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/image_decode.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/tokenizer/chat_adapter.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace q4::engine::cli {

inline constexpr std::string_view kCliVersion = Q4_PROJECT_VERSION;

struct CliOptions {
    std::string model_dir;
    bool model_dir_explicit = false;
    std::string index_path;
    bool index_path_explicit = false;
    std::string architecture;
    std::string ids_csv;
    bool has_ids = false;
    std::vector<int32_t> ids;
    std::string prompt;
    bool has_prompt = false;
    std::string system_prompt;
    bool has_system = false;
    std::vector<std::string> image_paths;
    size_t max_tokens = 16;
    bool greedy = true;
    bool explicit_greedy = false;
    double temperature = 0.0;
    int64_t top_k = -1;
    double top_p = 1.0;
    size_t mtp_depth = 0;
    std::string dflash_model_dir;
    bool dflash_model_dir_explicit = false;
    size_t dflash_block_size = 8;
    std::string kv_cache_dtype = "bf16";
    bool kv_cache_dtype_explicit = false;
    size_t max_kv_pages = kDefaultMaxKvPages;
    size_t max_resident_states = kDefaultMaxResidentStates;
    size_t scratch_bytes = kDefaultScratchArenaBytes;
    cli_common::KvTierCliOptions kv_tier;
    bool dry_run = false;
    bool print_budget = false;
    bool json = false;
    bool version = false;
    bool help = false;
};

static bool parse_cli_args(int argc, char** argv, CliOptions& opts, std::string& err) {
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
        } else if (arg == "--ids") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "token id list must not be empty";
                return false;
            }
            opts.ids_csv = v;
            opts.has_ids = true;
        } else if (arg == "--prompt") {
            const char* v = need_val();
            if (!v) return false;
            opts.prompt = v;
            opts.has_prompt = true;
        } else if (arg == "--system") {
            const char* v = need_val();
            if (!v) return false;
            opts.system_prompt = v;
            opts.has_system = true;
        } else if (arg == "--image") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--image path must not be empty";
                return false;
            }
            opts.image_paths.emplace_back(v);
        } else if (arg == "--max-tokens") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_tokens, err, "--max-tokens")) return false;
        } else if (arg == "--greedy") {
            if (!reject_inline_value(split, err)) return false;
            opts.greedy = true;
            opts.explicit_greedy = true;
        } else if (arg == "--temperature") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_double_arg(v, opts.temperature, err, "--temperature")) return false;
            if (opts.temperature < 0.0) {
                err = std::string("--temperature must be >= 0 (got ") + v + ")";
                return false;
            }
        } else if (arg == "--top-k") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_i64_arg(v, opts.top_k, err, "--top-k")) return false;
            if (opts.top_k < -1) {
                err = std::string("--top-k must be >= -1 (got ") + v + ")";
                return false;
            }
        } else if (arg == "--top-p") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_double_arg(v, opts.top_p, err, "--top-p")) return false;
            if (opts.top_p <= 0.0 || opts.top_p > 1.0) {
                err = std::string("--top-p must be in (0, 1] (got ") + v + ")";
                return false;
            }
        } else if (arg == "--mtp-depth") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.mtp_depth, err, "--mtp-depth")) return false;
            if (opts.mtp_depth > kMaxMtpDepth) {
                err = "--mtp-depth must be in [0, " + std::to_string(kMaxMtpDepth) +
                      "] (got " + v + ")";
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
                err = std::string("--dflash-block-size must be in [2, 16] (got ") + v + ")";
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
        } else if (arg == "--max-kv-pages") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_kv_pages, err, "--max-kv-pages")) return false;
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
        } else if (arg == "--dry-run") {
            if (!reject_inline_value(split, err)) return false;
            opts.dry_run = true;
        } else if (arg == "--print-budget") {
            if (!reject_inline_value(split, err)) return false;
            opts.print_budget = true;
        } else if (arg == "--json") {
            if (!reject_inline_value(split, err)) return false;
            opts.json = true;
        } else {
            const auto kv_res =
                cli_common::apply_kv_tier_cli_flag(split, i, argc, argv, opts.kv_tier, err);
            if (kv_res == cli_common::KvTierFlagResult::Consumed) {
                continue;
            }
            if (kv_res == cli_common::KvTierFlagResult::Error) {
                return false;
            }
            err = "unknown argument: '" + std::string(argv[i]) + "' (run with --help for usage)";
            return false;
        }
    }
    if (opts.version) {
        return true;
    }
    if (!opts.dflash_model_dir.empty() && opts.mtp_depth > 0) {
        err = "--dflash-model and --mtp-depth > 0 are mutually exclusive";
        return false;
    }
    if (opts.has_prompt && opts.has_ids) {
        err = "--prompt and --ids are mutually exclusive";
        return false;
    }
    if (opts.has_system && !opts.has_prompt) {
        err = "--system requires --prompt and cannot be used without a text prompt";
        return false;
    }
    if (!opts.image_paths.empty() && !opts.has_prompt) {
        err = "--image requires --prompt and cannot be used without a text prompt";
        return false;
    }
    if (opts.temperature > 0.0 && !opts.explicit_greedy) {
        opts.greedy = false;
    }
    return true;
}

static void print_usage(std::ostream& os) {
    const CliOptions def{};
    os << "Usage: q4_cli [options]\n"
       << "Options:\n"
       << "  --model <path>                Model directory (required unless --dry-run / --print-budget; or Q4_MODEL_DIR env var)\n"
       << "  --index <path>                Optional weights index TSV or Q4_WEIGHTS_INDEX. Defaults to safetensors discovery.\n"
       << "  --arch <name>                 Model architecture override (default: auto-detect from config.json)\n"
       << "  --ids <csv>                   Comma-separated input token IDs\n"
       << "  --prompt <text>               Text prompt tokenized via model tokenizer.json\n"
       << "  --system <text>               System instruction prepended via model chat template (requires --prompt)\n"
       << "  --image <path>                Input image path (repeatable, requires --prompt, for multimodal models)\n"
       << "  --max-tokens <N>              Maximum tokens to generate (default: " << def.max_tokens << ")\n"
       << "  --greedy                      Force greedy decoding\n"
       << "  --temperature <float>         Sampling temperature >= 0 (default: 0.0)\n"
       << "  --top-k <int>                 Top-k filter, -1 disables (default: " << def.top_k << ")\n"
       << "  --top-p <float>               Top-p nucleus in (0, 1] (default: 1.0)\n"
       << "  --mtp-depth <0.." << kMaxMtpDepth << ">            MTP speculative draft depth (default: " << def.mtp_depth << ")\n"
       << "  --dflash-model <path>         DFlash2 speculative drafter directory (or Q4_DFLASH_MODEL_DIR; mutually exclusive with --mtp-depth > 0)\n"
       << "  --dflash-block-size <2..16>   DFlash2 speculative block size (default: " << def.dflash_block_size << ")\n"
       << "  --kv-cache-dtype <bf16|nvfp4|fp8> Global KV cache dtype (nvfp4 for Muse, fp8 for Hy4.1; default: " << def.kv_cache_dtype << ")\n"
       << "  --max-kv-pages <N>            Planned KV cache pages (default: " << kDefaultMaxKvPages << ")\n"
       << "  --max-resident-states <N>     Planned resident GDN/Conv/PLE slots (default: " << kDefaultMaxResidentStates << ")\n"
       << "  --scratch-bytes <N>           Scratch arena bytes (default: " << kDefaultScratchArenaBytes << ")\n"
       << "  --l2-kv-cache-gb <float>      L2 Host RAM KV/State cache GiB in [0.0, 1024.0] (default: 0.0, disabled)\n"
       << "  --l2-staging-mb <N>           L2 staging buffer MiB in [16, 4096] (default: " << def.kv_tier.l2_staging_mb << ")\n"
       << "  --l2-write-through            Enable async L2 write-through (default: on)\n"
       << "  --no-l2-write-through         Disable async L2 write-through\n"
       << "  --l4-kv-endpoint <host:port>  Optional L4 remote LAN SSD node endpoint (default: disabled)\n"
       << "  --l4-bandwidth-mbps <float>   L4 LAN bandwidth MB/s in (0.0, 100000.0] (default: 100.0)\n"
       << "  --dry-run                     Run CPU-only simulation (no GPU access)\n"
       << "  --print-budget                Print exact VRAM and host-RAM budget breakdown\n"
       << "  --json                        Emit JSON report (and JSON error envelopes on failure)\n"
       << "  -V, --version                 Show version information and exit\n"
       << "  -h, --help                    Show this help message and exit\n"
       << "\nExamples:\n"
       << "  q4_cli --dry-run --print-budget\n"
       << "  q4_cli --dry-run --ids 1,2,3,4 --max-tokens 8 --json\n"
       << "  q4_cli --prompt \"Hello world\" --max-tokens 32\n";
}

static void emit_error(bool json_mode,
                       std::string_view code,
                       std::string_view message,
                       int exit_code,
                       bool show_usage = false) {
    if (json_mode) {
        std::cerr << format_error_envelope_json("q4_cli_error", code, message, exit_code)
                  << "\n"
                  << std::flush;
    } else {
        std::cerr << "q4_cli error: [" << code << "] " << message << "\n";
        if (show_usage) {
            print_usage(std::cerr);
        }
        std::cerr.flush();
    }
}

static std::string ids_to_json(const std::vector<int32_t>& ids) {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) os << ",";
        os << ids[i];
    }
    os << "]";
    return os.str();
}

} // namespace q4::engine::cli

int main(int argc, char** argv) {
    using namespace q4::engine;
    cli_common::install_signal_handlers();
    cli_common::register_builtin_backends();

    const bool pre_json = cli_common::argv_requests_json(argc, argv);
    cli::CliOptions opts;
    std::string err;
    if (!cli::parse_cli_args(argc, argv, opts, err)) {
        cli::emit_error(pre_json || opts.json, "invalid_argument", err, 2, /*show_usage=*/true);
        return 2;
    }
    if (opts.help) {
        cli::print_usage(std::cout);
        return 0;
    }
    if (opts.version) {
        if (opts.json) {
            std::cout << "{\"tool\":\"q4_cli\",\"version\":\"" << cli::kCliVersion
                      << "\",\"cuda_linked\":"
#ifdef Q4_ENGINE_LINK_CUDA
                      << "true"
#else
                      << "false"
#endif
                      << ",\"max_mtp_depth\":" << kMaxMtpDepth << "}\n"
                      << std::flush;
        } else {
            std::cout << "q4_cli " << cli::kCliVersion << " (cuda_linked="
#ifdef Q4_ENGINE_LINK_CUDA
                      << "yes"
#else
                      << "no"
#endif
                      << ", max_mtp_depth=" << kMaxMtpDepth << ")\n"
                      << std::flush;
        }
        return 0;
    }

    if (!opts.model_dir_explicit) {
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
    if (!opts.dflash_model_dir_explicit && opts.mtp_depth == 0) {
        if (const char* env_dflash = std::getenv("Q4_DFLASH_MODEL_DIR");
            env_dflash != nullptr && env_dflash[0] != '\0') {
            opts.dflash_model_dir = env_dflash;
            opts.dflash_model_dir_explicit = true;
            dflash_model_from_env = true;
        }
    }

    StartupTimer startup_timer;
    ColdStartProfile cold_start{};

    BackendConfig bcfg{};
    bcfg.model_dir = opts.model_dir;
    bcfg.index_path = opts.index_path;
    bcfg.architecture = opts.architecture;
    if (opts.kv_cache_dtype_explicit) {
        bcfg.kv_cache_dtype = opts.kv_cache_dtype;
    }
    bcfg.dry_run = opts.dry_run;
    bcfg.mtp_depth = opts.mtp_depth;
    bcfg.dflash_model_dir = opts.dflash_model_dir;
    bcfg.dflash_block_size = opts.dflash_block_size;
    bcfg.max_kv_pages = opts.max_kv_pages;
    bcfg.max_resident_states = opts.max_resident_states;
    bcfg.scratch_arena_bytes = opts.scratch_bytes;
    cli_common::copy_kv_tier_cli_options(bcfg.kv_tier, opts.kv_tier);
    apply_kv_model_revision_from_env(bcfg.kv_tier);

    const ModelSpec spec = resolve_model_spec(bcfg.model_dir, bcfg.architecture);
    cold_start.config_ms = startup_timer.lap_ms();
    if (dflash_model_from_env &&
        (spec.arch == ModelArchitecture::Hy41Flash ||
         spec.arch == ModelArchitecture::MuseGlimmer)) {
        // Do not inherit Q4_DFLASH_MODEL_DIR into Hy4.1 or Muse unless explicitly passed.
        opts.dflash_model_dir.clear();
        opts.dflash_model_dir_explicit = false;
        bcfg.dflash_model_dir.clear();
    }
    if (opts.kv_cache_dtype_explicit && opts.kv_cache_dtype == "fp8" &&
        spec.arch != ModelArchitecture::Hy41Flash) {
        cli::emit_error(opts.json,
                        "invalid_argument",
                        "--kv-cache-dtype must be bf16 or nvfp4 (got fp8)",
                        2,
                        /*show_usage=*/true);
        return 2;
    }
    const size_t vocab_limit = spec.vocab_size > 0 ? spec.vocab_size : kVocab;

    if (opts.has_ids) {
        if (!parse_csv_token_ids(opts.ids_csv, opts.ids, err, vocab_limit)) {
            cli::emit_error(opts.json, "invalid_argument", err, 2, /*show_usage=*/true);
            return 2;
        }
    } else if (!opts.has_prompt && opts.dry_run) {
        opts.ids = {1, 2, 3, 4};
    }

    const auto safe_diagnostic = [&](std::string_view message) {
        return cli_common::redact_paths(
            message, {opts.model_dir, opts.index_path, opts.dflash_model_dir});
    };
    BudgetSnapshot budget{};
    try {
        budget = compute_budget_snapshot(bcfg, spec);
    } catch (const std::exception& ex) {
        cli::emit_error(opts.json, "budget_error", safe_diagnostic(ex.what()), 1);
        return 1;
    }
    const std::string_view budget_label = cli_common::format_model_budget_label(spec);
    const char* index_source = opts.index_path.empty() ? "auto" : "explicit";

    if (!opts.has_prompt && opts.ids.empty()) {
        if (opts.print_budget) {
            if (opts.json) {
                std::cout << "{\"mode\":\"" << (opts.dry_run ? "dry-run" : "budget-only")
                          << "\",\"model\":\"" << json_escape(budget_label)
                          << "\",\"architecture\":\"" << json_escape(model_architecture_name(spec.arch))
                          << "\",\"index\":\"" << index_source
                          << "\",\"budget\":" << format_budget_json(budget) << "}\n"
                          << std::flush;
            } else {
                std::cout << format_budget_text(budget, budget_label) << std::flush;
            }
            return 0;
        }
        cli::emit_error(
            opts.json,
            "invalid_argument",
            "--ids or --prompt is required (or pass --dry-run / --print-budget)",
            2,
            /*show_usage=*/true);
        return 2;
    }

    if (!opts.dry_run && opts.model_dir.empty()) {
        cli::emit_error(opts.json,
                        "invalid_argument",
                        "missing model directory: pass --model <dir> or set Q4_MODEL_DIR",
                        2,
                        /*show_usage=*/true);
        return 2;
    }

    if (const int sig = cli_common::received_signal(); sig != 0) {
        cli::emit_error(opts.json,
                        "cancelled",
                        "interrupted by signal " + std::to_string(sig) + " before generation",
                        128 + sig);
        return 128 + sig;
    }

    std::unique_ptr<IChatTokenizerAdapter> tokenizer;
    std::string tok_err;
    double tok_load_ms = 0.0;
    std::thread tok_thread;

    if (opts.has_prompt) {
        if (opts.model_dir.empty()) {
            cli::emit_error(opts.json,
                            "tokenizer_not_found",
                            "missing model directory: pass --model <dir> or set Q4_MODEL_DIR (required to load tokenizer)",
                            2);
            return 2;
        }
        const std::filesystem::path tok_path = resolve_tokenizer_json_path(opts.model_dir);
        if (!std::filesystem::exists(tok_path)) {
            cli::emit_error(opts.json,
                            "tokenizer_not_found",
                            "tokenizer file not found in the model directory",
                            1);
            return 1;
        }
        cold_start.parallel_tokenizer = true;
        tok_thread = std::thread([&spec, &opts, &tokenizer, &tok_err, &tok_load_ms]() {
            StartupTimer t;
            try {
                tokenizer = create_chat_adapter(spec, opts.model_dir, &tok_err);
                if (!tokenizer && tok_err.empty()) {
                    tok_err = "failed to load tokenizer";
                }
            } catch (const std::exception& ex) {
                tok_err = std::string("failed to load tokenizer: ") + ex.what();
                tokenizer.reset();
            } catch (...) {
                tok_err = "unknown error while loading tokenizer";
                tokenizer.reset();
            }
            tok_load_ms = t.elapsed_ms();
        });
    }

    std::unique_ptr<IEngineBackend> backend;
    std::string backend_err;
    {
        cli_common::ThreadJoinGuard tok_guard{tok_thread};
        StartupTimer backend_timer;
        try {
            backend = create_engine_backend(bcfg, &backend_err);
        } catch (const std::exception& ex) {
            backend_err = ex.what();
            backend.reset();
        }
        cold_start.weights_h2d_ms = backend_timer.elapsed_ms();
    }
    cold_start.tokenizer_ms = tok_load_ms;
    cold_start.total_ms = startup_timer.elapsed_ms();

    if (opts.has_prompt && (!tokenizer || !tokenizer->is_loaded())) {
        if (tok_err.empty()) {
            tok_err = "failed to load tokenizer";
        }
        cli::emit_error(opts.json, "tokenizer_load_error", safe_diagnostic(tok_err), 1);
        return 1;
    }
    if (!backend) {
        cli::emit_error(opts.json, "backend_init_error", safe_diagnostic(backend_err), 1);
        return 1;
    }

    std::vector<MultimodalImageInput> mm_images;
    std::vector<size_t> image_token_counts;
    if (!opts.image_paths.empty()) {
        mm_images.reserve(opts.image_paths.size());
        image_token_counts.reserve(opts.image_paths.size());
        for (const std::string& img_path : opts.image_paths) {
            RgbImage rgb{};
            std::string img_err;
            if (!decode_image_file(img_path, rgb, &img_err)) {
                cli::emit_error(opts.json,
                                "image_decode_error",
                                "failed to decode --image: " + cli_common::redact_paths(img_err, {img_path}),
                                1);
                return 1;
            }
            Hy41PreprocessedImage prep{};
            if (!hy41_preprocess_image(rgb, prep, Hy41ImagePreprocessConfig{}, &img_err)) {
                cli::emit_error(opts.json,
                                "image_preprocess_error",
                                "failed to preprocess --image: " + cli_common::redact_paths(img_err, {img_path}),
                                1);
                return 1;
            }
            MultimodalImageInput mm{};
            mm.width = prep.resized_width;
            mm.height = prep.resized_height;
            mm.grid_h = prep.grid_h;
            mm.grid_w = prep.grid_w;
            mm.merged_h = prep.merged_h;
            mm.merged_w = prep.merged_w;
            mm.num_image_tokens = prep.num_image_tokens;
            mm.patch_pixels = std::move(prep.patch_pixels);
            image_token_counts.push_back(mm.num_image_tokens);
            mm_images.push_back(std::move(mm));
        }
    }

    if (opts.has_prompt) {
        std::vector<int64_t> encoded;
        try {
            if (!image_token_counts.empty()) {
                tokenizer->encode_cli_prompt(
                    opts.system_prompt, opts.has_system, opts.prompt, image_token_counts, encoded);
            } else {
                tokenizer->encode_cli_prompt(
                    opts.system_prompt, opts.has_system, opts.prompt, encoded);
            }
        } catch (const std::exception& ex) {
            cli::emit_error(opts.json,
                            "tokenization_error",
                            "failed to tokenize --prompt: " + safe_diagnostic(ex.what()),
                            1);
            return 1;
        }
        if (encoded.empty()) {
            cli::emit_error(opts.json,
                            "tokenization_error",
                            "--prompt produced zero tokens",
                            1);
            return 1;
        }
        opts.ids.reserve(encoded.size());
        for (int64_t id : encoded) {
            if (id < 0 || static_cast<uint64_t>(id) >= vocab_limit) {
                cli::emit_error(opts.json,
                                "tokenization_error",
                                "tokenized id out of vocab range: " + std::to_string(id),
                                1);
                return 1;
            }
            opts.ids.push_back(static_cast<int32_t>(id));
        }
    }

    if (const int sig = cli_common::received_signal(); sig != 0) {
        cli::emit_error(opts.json,
                        "cancelled",
                        "interrupted by signal " + std::to_string(sig) + " before generation",
                        128 + sig);
        return 128 + sig;
    }

    GenerationRequest req{};
    req.prompt_ids = opts.ids;
    req.images = std::move(mm_images);
    if (tokenizer && tokenizer->is_loaded()) {
        req.stop_token_ids = tokenizer->stop_token_ids();
    }
    req.max_tokens = opts.max_tokens;
    req.greedy = opts.greedy;
    req.temperature = opts.temperature;
    req.top_k = opts.top_k;
    req.top_p = opts.top_p;
    req.mtp_depth = opts.mtp_depth;
    req.is_cancelled = []() noexcept { return cli_common::received_signal() != 0; };

    std::string decoded_text;
    std::string stream_chunk;
    stream_chunk.reserve(64);
    bool stdout_write_failed = false;
    bool streaming_text_header_printed = false;
    std::unique_ptr<IDecodeStream> decode_stream;
    IEngineBackend::TokenCallback token_cb;

    if (opts.has_prompt && tokenizer && tokenizer->is_loaded()) {
        decode_stream = tokenizer->make_decode_stream(/*skip_special=*/true);
    }
    if (decode_stream) {
        if (!opts.json) {
            if (opts.print_budget) {
                std::cout << format_budget_text(budget, budget_label);
            }
            std::cout << "output_text=" << std::flush;
            streaming_text_header_printed = true;
            token_cb = [&](const GenerationToken& tok) -> bool {
                if (cli_common::received_signal() != 0) {
                    return false;
                }
                stream_chunk.clear();
                decode_stream->step_into(tok.token_id, stream_chunk);
                if (!stream_chunk.empty()) {
                    std::cout.write(stream_chunk.data(),
                                    static_cast<std::streamsize>(stream_chunk.size()));
                    std::cout.flush();
                    if (!std::cout.good()) {
                        stdout_write_failed = true;
                        return false;
                    }
                }
                return cli_common::received_signal() == 0;
            };
        } else {
            token_cb = [&](const GenerationToken& tok) -> bool {
                if (cli_common::received_signal() != 0) {
                    return false;
                }
                decode_stream->step_into(tok.token_id, decoded_text);
                return cli_common::received_signal() == 0;
            };
        }
    } else {
        token_cb = [&](const GenerationToken&) -> bool {
            return cli_common::received_signal() == 0;
        };
    }

    GenerationSummary sum;
    try {
        sum = backend->generate(req, token_cb);
    } catch (const std::exception& ex) {
        if (streaming_text_header_printed) {
            std::cout << "\n" << std::flush;
        }
        cli::emit_error(opts.json, "generation_error", safe_diagnostic(ex.what()), 1);
        return 1;
    }

    if (decode_stream) {
        if (!opts.json) {
            stream_chunk.clear();
            decode_stream->flush_into(stream_chunk);
            if (!stream_chunk.empty() && std::cout.good()) {
                std::cout.write(stream_chunk.data(),
                                static_cast<std::streamsize>(stream_chunk.size()));
            }
            if (std::cout.good()) {
                std::cout << "\n" << std::flush;
            }
        } else {
            decode_stream->flush_into(decoded_text);
        }
    }

    const int sig = cli_common::received_signal();
    const bool cancelled = (sig != 0) || (sum.finish_reason == "cancelled");
    if (sig != 0) {
        sum.finish_reason = "cancelled";
    }

    if (opts.json) {
        std::cout << "{"
                  << "\"mode\":\"" << (backend->is_dry_run() ? "dry-run" : "cuda") << "\""
                  << ",\"model\":\"" << json_escape(budget_label) << "\""
                  << ",\"architecture\":\"" << json_escape(model_architecture_name(spec.arch)) << "\""
                  << ",\"index\":\"" << index_source << "\""
                  << ",\"greedy\":" << (opts.greedy ? "true" : "false")
                  << ",\"temperature\":" << opts.temperature
                  << ",\"top_k\":" << opts.top_k
                  << ",\"top_p\":" << opts.top_p
                  << ",\"mtp_depth\":" << opts.mtp_depth;
        if (opts.has_system) {
            std::cout << ",\"system\":\"" << json_escape(opts.system_prompt) << "\"";
        }
        if (!opts.image_paths.empty()) {
            std::cout << ",\"num_images\":" << opts.image_paths.size();
        }
        std::cout << ",\"finish_reason\":\"" << json_escape(sum.finish_reason) << "\""
                  << ",\"cancelled\":" << (cancelled ? "true" : "false");
        if (sig != 0) {
            std::cout << ",\"signal\":" << sig;
        }
        std::cout << ",\"prompt_ids\":" << cli::ids_to_json(opts.ids)
                  << ",\"output_ids\":" << cli::ids_to_json(sum.output_ids);
        if (opts.has_prompt) {
            std::cout << ",\"output_text\":\"" << json_escape(decoded_text) << "\"";
        }
        std::cout << ",\"completion_tokens\":" << sum.completion_tokens
                  << ",\"prefix_match_kind\":\"" << prefix_match_kind_name(sum.prefix_match_kind) << "\""
                  << ",\"prefix_matched_tokens\":" << sum.prefix_matched_tokens
                  << ",\"prefill_recompute_tokens\":" << sum.prefill_recompute_tokens
                  << ",\"aligned_vllm_recompute_tokens\":" << sum.aligned_vllm_recompute_tokens
                  << ",\"resident_tail_saved_tokens\":" << sum.resident_tail_saved_tokens
                  << ",\"mtp_drafted_tokens\":" << sum.mtp_drafted_tokens
                  << ",\"mtp_accepted_tokens\":" << sum.mtp_accepted_tokens
                  << ",\"mtp_rejected_tokens\":" << sum.mtp_rejected_tokens;
        if (!opts.dflash_model_dir.empty()) {
            std::cout << ",\"dflash_model\":\"DFlash2\""
                      << ",\"dflash_block_size\":" << opts.dflash_block_size
                      << ",\"dflash_drafted\":" << sum.dflash_drafted_tokens
                      << ",\"dflash_accepted\":" << sum.dflash_accepted_tokens
                      << ",\"dflash_verify_steps\":" << sum.dflash_verify_steps;
        }
        if (opts.kv_cache_dtype_explicit) {
            std::cout << ",\"kv_cache_dtype\":\"" << json_escape(opts.kv_cache_dtype) << "\"";
        }
        std::cout << ",\"scheduler_steps\":" << sum.scheduler_steps
                  << ",\"last_cuda_graph_bucket\":" << sum.last_cuda_graph_bucket
                  << ",\"simulated_ttft_ms\":" << sum.simulated_ttft_ms
                  << ",\"simulated_tpot_ms\":" << sum.simulated_tpot_ms
                  << ",\"wall_ms\":" << sum.wall_ms
                  << ",\"cold_start\":" << cold_start.format_json();
        if (opts.print_budget) {
            std::cout << ",\"budget\":" << format_budget_json(budget);
        }
        std::cout << "}\n" << std::flush;
    } else if (!stdout_write_failed) {
        if (opts.print_budget && !streaming_text_header_printed) {
            std::cout << format_budget_text(budget, budget_label);
        }
        std::cout << "mode=" << (backend->is_dry_run() ? "dry-run" : "cuda")
                  << " prompt_tokens=" << sum.prompt_tokens
                  << " completion_tokens=" << sum.completion_tokens
                  << " finish_reason=" << sum.finish_reason
                  << " mtp_depth=" << opts.mtp_depth
                  << " prefix_match=" << prefix_match_kind_name(sum.prefix_match_kind)
                  << " resident_tail_saved=" << sum.resident_tail_saved_tokens
                  << " graph_bucket=" << sum.last_cuda_graph_bucket;
        if (!opts.dflash_model_dir.empty()) {
            std::cout << " dflash_model=DFlash2"
                      << " dflash_block_size=" << opts.dflash_block_size
                      << " dflash_drafted=" << sum.dflash_drafted_tokens
                      << " dflash_accepted=" << sum.dflash_accepted_tokens
                      << " dflash_verify_steps=" << sum.dflash_verify_steps;
        }
        std::cout << "\n"
                  << "output_ids=";
        for (size_t i = 0; i < sum.output_ids.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << sum.output_ids[i];
        }
        std::cout << "\n" << std::flush;
    }

    if (sig != 0) {
        return 128 + sig;
    }
    if (stdout_write_failed || !std::cout.good()) {
        cli::emit_error(opts.json, "io_error", "failed writing output to stdout", 1);
        return 1;
    }
    return 0;
}
