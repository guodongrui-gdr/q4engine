#include "engine/apps/common_cli.hpp"
#include "engine/apps/runtime_config.hpp"
#include "engine/core/app_backend.hpp"
#include "engine/core/fast_loader.hpp"
#include "engine/core/image_decode.hpp"
#include "engine/core/model_spec.hpp"
#include "engine/tokenizer/chat_adapter.hpp"
#include "engine/tokenizer/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace q4::engine::serve {

#ifndef Q4_SERVE_NO_MAIN
// The local process manager passes a fresh file descriptor at launch. Never
// accept a destination path over HTTP or wait on a pipe during shutdown.
static int request_trace_fd(const BackendConfig& backend, bool admin_enabled) {
    const auto value = runtime_env("Q4_REQUEST_TRACE_FD");
    if (value.empty()) return -1;
    int fd = -1;
    const auto last = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), last, fd);
    struct stat info {};
    const int flags = fd >= 3 ? ::fcntl(fd, F_GETFL) : -1;
    if (!admin_enabled || ec != std::errc{} || ptr != last || fd < 3 ||
        ::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size || info.st_nlink > 1 ||
        flags < 0 || (flags & O_ACCMODE) == O_RDONLY ||
        ::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        throw std::invalid_argument(
            "Q4_REQUEST_TRACE_FD requires Q4_ADMIN_KEY and an empty writable regular file");
    }
    namespace fs = std::filesystem;
    const auto target = fs::read_symlink("/proc/self/fd/" + value);
    require_outside_models(fs::weakly_canonical(fs::absolute(target)), backend);
    return fd;
}

static bool save_request_trace(int fd, const HttpServer& server) {
    const auto snapshot = server.shutdown_request_snapshot();
    size_t pos = 0;
    while (pos < snapshot.size()) {
        const auto n = ::pwrite(fd, snapshot.data() + pos, snapshot.size() - pos, pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        pos += static_cast<size_t>(n);
    }
    return ::fsync(fd) == 0;
}

struct ServeOptions {
    std::string host = "127.0.0.1";
    bool host_from_cli = false;
    uint16_t port = kDefaultServePort;
    bool port_from_cli = false;
    bool dry_run = false;
    size_t mtp_depth = 0;
    std::string dflash_model_dir;
    bool dflash_model_dir_explicit = false;
    size_t dflash_block_size = 8;
    std::string kv_cache_dtype = "bf16";
    bool kv_cache_dtype_explicit = false;
    size_t max_batch_size = 32;
    size_t max_kv_pages = kDefaultMaxKvPages;
    bool max_kv_pages_explicit = false;
    double gpu_memory_utilization = 0.0;
    bool gpu_mem_util_from_cli = false;
    bool enable_mixed_batch = true;
    bool enable_tree_mtp = true;
    bool enable_mixed_mtp = true;
    bool enable_tool_spec = true;
    size_t max_prefill_chunk = 4096;
    size_t decode_recent_grace_steps = 2;
    bool prewarm_small_graphs = true;
    size_t max_prefill_chunk_with_decode = 1024;
    bool max_prefill_chunk_with_decode_explicit = false;
    size_t decode_steps_per_prefill = 2;
    bool decode_steps_per_prefill_explicit = false;
    size_t short_prefill_fast_tokens = 512;
    bool short_prefill_first = true;
    bool force_ple_on_cpu = false;
    bool enable_lpm_admission = true;
    size_t prefix_coalesce_min_tokens = 4096;
    double kv_admission_watermark = 0.90;
    bool watermark_explicit = false;
    size_t max_resident_states = kDefaultMaxResidentStates;
    bool max_resident_states_explicit = false;
    size_t scratch_bytes = kDefaultScratchArenaBytes;
    cli_common::KvTierCliOptions kv_tier;
    std::string model_dir;
    bool model_dir_explicit = false;
    std::string index_path;
    bool index_path_explicit = false;
    std::string model_id;
    std::string architecture;
    std::optional<double> default_temperature;
    size_t max_connections = 128;
    size_t max_body_bytes = 16ULL * 1024ULL * 1024ULL;
    uint32_t read_timeout_ms = 30000;
    uint32_t write_timeout_ms = 30000;
    uint32_t shutdown_timeout_ms = 5000;
    std::string api_key;
    bool api_key_from_cli = false;
    std::string cors_origin = "*";
    bool cors_origin_from_cli = false;
    LogFormat log_format = LogFormat::Text;
    bool log_format_from_cli = false;
    bool help = false;
};

static bool parse_serve_args(int argc, char** argv, ServeOptions& opts, std::string& err) {
    using cli_common::consume_flag_value;
    using cli_common::parse_size_arg;
    using cli_common::reject_inline_value;
    using cli_common::split_cli_arg;
    auto parse_nonneg_double = [](const char* raw, double& out, std::string& e, const char* flag) {
        return cli_common::parse_double_arg(raw, out, e, flag, /*allow_negative=*/false);
    };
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
        } else if (arg == "--host") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--host must not be empty";
                return false;
            }
            opts.host = v;
            opts.host_from_cli = true;
        } else if (arg == "--port") {
            const char* v = need_val();
            if (!v) return false;
            size_t p = 0;
            if (!parse_size_arg(v, p, err, "--port")) return false;
            if (p > 65535) {
                err = "--port must be in [0, 65535]";
                return false;
            }
            opts.port = static_cast<uint16_t>(p);
            opts.port_from_cli = true;
        } else if (arg == "--dry-run") {
            if (!reject_inline_value(split, err)) return false;
            opts.dry_run = true;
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
            if (!parse_size_arg(v, opts.dflash_block_size, err, "--dflash-block-size")) {
                return false;
            }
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
        } else if (arg == "--max-batch-size") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_batch_size, err, "--max-batch-size")) return false;
            if (opts.max_batch_size == 0) {
                err = "--max-batch-size must be >= 1";
                return false;
            }
        } else if (arg == "--max-kv-pages") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_kv_pages, err, "--max-kv-pages")) return false;
            opts.max_kv_pages_explicit = true;
        } else if (arg == "--gpu-memory-utilization") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_nonneg_double(v, opts.gpu_memory_utilization, err,
                                     "--gpu-memory-utilization")) {
                return false;
            }
            if (opts.gpu_memory_utilization < 0.10 || opts.gpu_memory_utilization > 0.98) {
                err = "--gpu-memory-utilization must be in [0.10, 0.98]";
                return false;
            }
            opts.gpu_mem_util_from_cli = true;
        } else if (arg == "--enable-mixed-batch") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_mixed_batch = true;
        } else if (arg == "--disable-mixed-batch") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_mixed_batch = false;
        } else if (arg == "--enable-tree-mtp") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_tree_mtp = true;
        } else if (arg == "--disable-tree-mtp") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_tree_mtp = false;
        } else if (arg == "--enable-mixed-mtp") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_mixed_mtp = true;
        } else if (arg == "--disable-mixed-mtp") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_mixed_mtp = false;
        } else if (arg == "--enable-tool-spec") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_tool_spec = true;
        } else if (arg == "--disable-tool-spec") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_tool_spec = false;
        } else if (arg == "--max-prefill-chunk") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_prefill_chunk, err, "--max-prefill-chunk")) {
                return false;
            }
            if (opts.max_prefill_chunk == 0) {
                err = "--max-prefill-chunk must be >= 1";
                return false;
            }
        } else if (arg == "--decode-grace-steps") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.decode_recent_grace_steps, err,
                                "--decode-grace-steps")) {
                return false;
            }
        } else if (arg == "--prewarm-graphs") {
            if (!reject_inline_value(split, err)) return false;
            opts.prewarm_small_graphs = true;
        } else if (arg == "--no-prewarm-graphs") {
            if (!reject_inline_value(split, err)) return false;
            opts.prewarm_small_graphs = false;
        } else if (arg == "--max-prefill-chunk-with-decode") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_prefill_chunk_with_decode, err,
                                "--max-prefill-chunk-with-decode")) {
                return false;
            }
            opts.max_prefill_chunk_with_decode_explicit = true;
        } else if (arg == "--decode-steps-per-prefill") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.decode_steps_per_prefill, err,
                                "--decode-steps-per-prefill")) {
                return false;
            }
            opts.decode_steps_per_prefill_explicit = true;
        } else if (arg == "--short-prefill-fast-tokens") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.short_prefill_fast_tokens, err,
                                "--short-prefill-fast-tokens")) {
                return false;
            }
        } else if (arg == "--no-short-prefill-first") {
            if (!reject_inline_value(split, err)) return false;
            opts.short_prefill_first = false;
        } else if (arg == "--ple-on-cpu") {
            if (!reject_inline_value(split, err)) return false;
            opts.force_ple_on_cpu = true;
        } else if (arg == "--no-lpm-admission") {
            if (!reject_inline_value(split, err)) return false;
            opts.enable_lpm_admission = false;
        } else if (arg == "--prefix-coalesce-min-tokens") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.prefix_coalesce_min_tokens, err,
                                "--prefix-coalesce-min-tokens")) {
                return false;
            }
        } else if (arg == "--kv-admission-watermark") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_nonneg_double(v, opts.kv_admission_watermark, err,
                                     "--kv-admission-watermark")) {
                return false;
            }
            opts.watermark_explicit = true;
            if (opts.kv_admission_watermark > 1.0) {
                err = "--kv-admission-watermark must be in [0.0, 1.0]";
                return false;
            }
        } else if (arg == "--max-resident-states") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_resident_states, err, "--max-resident-states")) {
                return false;
            }
            opts.max_resident_states_explicit = true;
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
        } else if (arg == "--model-id") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--model-id must not be empty";
                return false;
            }
            opts.model_id = v;
        } else if (arg == "--arch") {
            const char* v = need_val();
            if (!v) return false;
            if (v[0] == '\0') {
                err = "--arch must not be empty";
                return false;
            }
            opts.architecture = v;
        } else if (arg == "--default-temperature") {
            const char* v = need_val();
            if (!v) return false;
            double temp = 0.0;
            if (!parse_nonneg_double(v, temp, err, "--default-temperature")) return false;
            opts.default_temperature = temp;
        } else if (arg == "--max-connections") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_connections, err, "--max-connections")) return false;
            if (opts.max_connections == 0) {
                err = "--max-connections must be >= 1";
                return false;
            }
        } else if (arg == "--max-body-bytes") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_size_arg(v, opts.max_body_bytes, err, "--max-body-bytes")) return false;
            if (opts.max_body_bytes == 0) {
                err = "--max-body-bytes must be >= 1";
                return false;
            }
        } else if (arg == "--read-timeout-ms") {
            const char* v = need_val();
            if (!v) return false;
            size_t ms = 0;
            if (!parse_size_arg(v, ms, err, "--read-timeout-ms")) return false;
            opts.read_timeout_ms = static_cast<uint32_t>(std::min<size_t>(ms, 3600000));
        } else if (arg == "--write-timeout-ms") {
            const char* v = need_val();
            if (!v) return false;
            size_t ms = 0;
            if (!parse_size_arg(v, ms, err, "--write-timeout-ms")) return false;
            opts.write_timeout_ms = static_cast<uint32_t>(std::min<size_t>(ms, 3600000));
        } else if (arg == "--shutdown-timeout-ms") {
            const char* v = need_val();
            if (!v) return false;
            size_t ms = 0;
            if (!parse_size_arg(v, ms, err, "--shutdown-timeout-ms")) return false;
            opts.shutdown_timeout_ms = static_cast<uint32_t>(std::min<size_t>(ms, 600000));
        } else if (arg == "--api-key") {
            const char* v = need_val();
            if (!v) return false;
            opts.api_key = v;
            opts.api_key_from_cli = true;
        } else if (arg == "--cors-origin") {
            const char* v = need_val();
            if (!v) return false;
            const std::string_view sv(v);
            if (sv.find('\r') != std::string_view::npos ||
                sv.find('\n') != std::string_view::npos) {
                err = "--cors-origin must not contain CR or LF characters";
                return false;
            }
            opts.cors_origin = v;
            opts.cors_origin_from_cli = true;
        } else if (arg == "--log-format") {
            const char* v = need_val();
            if (!v) return false;
            if (!parse_log_format(v, opts.log_format)) {
                err = std::string("invalid --log-format: ") + v + " (expected 'text' or 'json')";
                return false;
            }
            opts.log_format_from_cli = true;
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
    if (!opts.dflash_model_dir.empty() && opts.mtp_depth > 0) {
        err = "--dflash-model and --mtp-depth > 0 are mutually exclusive";
        return false;
    }
    return true;
}

static void print_usage(std::ostream& os) {
    const ServeOptions def{};
    os << "Usage: q4_serve [options]\n"
       << "  --host <addr>                 Bind address (default: " << def.host
       << "; or Q4_HOST env var)\n"
       << "  --port <N>                    Bind port in [0, 65535] (default: " << kDefaultServePort
       << "; or Q4_PORT env var)\n"
       << "  --dry-run                     Run CPU-only simulation backend (no GPU)\n"
       << "  --mtp-depth <0.." << kMaxMtpDepth << ">            MTP speculative draft depth (default: " << def.mtp_depth << ")\n"
       << "  --dflash-model <path>         DFlash2 speculative drafter directory (or Q4_DFLASH_MODEL_DIR; mutually exclusive with --mtp-depth > 0)\n"
       << "  --dflash-block-size <2..16>   DFlash2 speculative block size (default: " << def.dflash_block_size << "; 16 for Muse)\n"
       << "  --kv-cache-dtype <bf16|nvfp4|fp8> Global KV cache dtype (nvfp4 for Muse, fp8 for Hy4.1; default: " << def.kv_cache_dtype << ")\n"
       << "  --max-batch-size <N>          Max concurrent decode batch size (default: " << def.max_batch_size << ")\n"
       << "  --max-kv-pages <N>            Max KV cache pages (default: " << kDefaultMaxKvPages << ")\n"
       << "  --gpu-memory-utilization <f>  Auto-size KV cache pages to fraction in [0.10, 0.98] (or Q4_GPU_MEMORY_UTILIZATION)\n"
       << "  --enable-mixed-batch          Enable unified mixed prefill+decode batching (default: on)\n"
       << "  --disable-mixed-batch         Disable unified mixed prefill+decode batching\n"
       << "  --enable-tree-mtp             Enable 2-branch tree MTP speculative verification (default: on)\n"
       << "  --disable-tree-mtp            Disable 2-branch tree MTP speculative verification\n"
       << "  --enable-mixed-mtp            Enable mixed-batch + MTP speculative verification (default: on)\n"
       << "  --disable-mixed-mtp           Disable mixed-batch + MTP speculative verification\n"
       << "  --enable-tool-spec            Enable tool-template speculative drafting (default: on)\n"
       << "  --disable-tool-spec           Disable tool-template speculative drafting\n"
       << "  --max-prefill-chunk <N>       Max prefill chunk size in tokens (default: " << def.max_prefill_chunk << "; >= 1)\n"
       << "  --decode-grace-steps <N>      Grace steps after decode empties before full prefill chunk (default: " << def.decode_recent_grace_steps << "; 0 disables)\n"
       << "  --prewarm-graphs              Prewarm small CUDA Graph buckets at startup (default: on)\n"
       << "  --no-prewarm-graphs           Disable small CUDA Graph bucket prewarming at startup\n"
       << "  --max-prefill-chunk-with-decode <N>\n"
       << "                                Cap co-scheduled prefill chunk while decode is active (default: " << def.max_prefill_chunk_with_decode << ", Hy4.1: 512; 0 disables)\n"
       << "  --decode-steps-per-prefill <N> Run N decode-only steps between long prefill chunks (default: " << def.decode_steps_per_prefill << ", Hy4.1: 3; 0 disables)\n"
       << "  --short-prefill-fast-tokens <N> Short prefill fast-lane threshold in tokens (default: " << def.short_prefill_fast_tokens << ")\n"
       << "  --no-short-prefill-first      Disable SRPT ordering among equal-priority prefills\n"
       << "  --ple-on-cpu                  Keep 19 GiB PLE table in Host RAM to maximize GPU KV cache\n"
       << "  --no-lpm-admission            Disable longest-prefix-match admission order\n"
       << "  --prefix-coalesce-min-tokens <N>\n"
       << "                                Defer duplicate large cold prefills >= N tokens to coalesce KV (default: " << def.prefix_coalesce_min_tokens << "; 0 disables)\n"
       << "  --kv-admission-watermark <f>  Defer large cold prefills above KV fraction in [0.0, 1.0] (default: 0.90, Muse: 0, 0 disables)\n"
       << "  --max-resident-states <N>     Max resident GDN/Conv/PLE slots (default: " << kDefaultMaxResidentStates << ")\n"
       << "  --scratch-bytes <N>           Scratch arena bytes (default: " << kDefaultScratchArenaBytes << ")\n"
       << "  --l2-kv-cache-gb <float>      L2 Host RAM KV/State cache GiB in [0.0, 1024.0] (default: 0.0; or Q4_L2_KV_CACHE_GB)\n"
       << "  --l2-staging-mb <N>           L2 staging buffer MiB in [16, 4096] (default: " << def.kv_tier.l2_staging_mb << ")\n"
       << "  --l2-write-through            Enable async L2 write-through (default: on)\n"
       << "  --no-l2-write-through         Disable async L2 write-through\n"
       << "  --l4-kv-endpoint <host:port>  Optional L4 remote LAN SSD node endpoint (default: disabled)\n"
       << "  --l4-bandwidth-mbps <float>   L4 LAN bandwidth MB/s in (0.0, 100000.0] (default: 100.0)\n"
       << "  --model <path>                Model directory (required unless --dry-run; or Q4_MODEL_DIR env var)\n"
       << "  --index <path>                Optional weights index TSV or Q4_WEIGHTS_INDEX. Defaults to safetensors discovery.\n"
       << "  --model-id <id>               Public model ID (defaults to the model architecture label)\n"
       << "  --arch <name>                 Model architecture override (default: auto-detect from config.json)\n"
       << "  --default-temperature <float> Override default sampling temperature from generation_config.json\n"
       << "  --max-connections <N>         Max concurrent HTTP connections (default: " << def.max_connections << ")\n"
       << "  --max-body-bytes <N>          Max HTTP request body bytes (default: " << def.max_body_bytes << ")\n"
       << "  --read-timeout-ms <N>         Socket read timeout in ms (default: " << def.read_timeout_ms << ")\n"
       << "  --write-timeout-ms <N>        Socket write timeout in ms (default: " << def.write_timeout_ms << ")\n"
       << "  --shutdown-timeout-ms <N>     Graceful shutdown drain timeout in ms (default: " << def.shutdown_timeout_ms << ")\n"
       << "  --api-key <key>               Require Bearer API key (or set Q4_API_KEY env var)\n"
       << "  --cors-origin <origin>        CORS Access-Control-Allow-Origin (default: " << def.cors_origin
       << "; empty disables; or Q4_CORS_ORIGIN env var)\n"
       << "  --log-format <text|json>      Request/lifecycle log format (default: text; or Q4_LOG_FORMAT env var)\n"
       << "  -h, --help                    Show this help message\n"
       << "\nEnvironment variables:\n"
       << "  Q4_LOAD_THREADS / Q4_LOAD_STREAMS         Optional weight reader and copy stream counts\n"
       << "  Q4_LOAD_CHUNK_MIB / Q4_LOAD_READAHEAD_MIB Optional staging slot size and read-ahead distance\n"
       << "  Q4_LOAD_DIRECT=1                         Try Linux direct I/O for large Hy4.1 and Muse weights\n"
       << "  Q4_LOAD_PROFILE=1                        Log weight transfer timing\n"
       << "  Q4_KV_MODEL_REVISION          Optional cache-isolation revision id for weight updates\n"
       << "  Q4_ADMIN_KEY                  Separate bearer key for loopback /admin/ routes (off by default)\n"
       << "  Q4_REQUEST_TRACE_FD           Inherited file for final request metrics (requires Q4_ADMIN_KEY)\n"
       << "  Q4_RUNTIME_CONFIG             Optional JSON override file outside model directories\n";
}
#endif // Q4_SERVE_NO_MAIN

static constexpr int64_t kToolCallStartTokenId = 248058; // <tool_call>
static constexpr int64_t kToolCallEndTokenId = 248059;   // </tool_call>
static constexpr int64_t kThinkStartTokenId = 248068;    // <think>
static constexpr int64_t kThinkEndTokenId = 248069;      // </think>

struct LastTokenRing {
    static constexpr size_t kCap = 5;
    std::array<int32_t, kCap> ids{};
    size_t count = 0;
    size_t head = 0;

    void push(int32_t id) noexcept {
        ids[(head + count) % kCap] = id;
        if (count < kCap) {
            ++count;
        } else {
            head = (head + 1) % kCap;
        }
    }

    void append_to(std::string& dst) const {
        dst.push_back('[');
        for (size_t i = 0; i < count; ++i) {
            if (i > 0) dst.push_back(',');
            dst.append(std::to_string(ids[(head + i) % kCap]));
        }
        dst.push_back(']');
    }
};

static void log_request_summary(std::string_view id,
                                bool stream,
                                size_t tools,
                                std::string_view effort,
                                double temperature,
                                double top_p,
                                int64_t top_k,
                                size_t prompt_tokens,
                                size_t comp_tokens,
                                size_t max_tokens,
                                std::string_view finish_reason,
                                bool stop_filter_hit,
                                size_t tool_calls,
                                size_t tool_parse_fail,
                                bool unclosed_tool,
                                bool client_abort,
                                const LastTokenRing& last_ids,
                                size_t prefix_hit,
                                std::string_view prefix_kind,
                                size_t mtp_accepted,
                                size_t mtp_drafted,
                                double wall_ms,
                                double ttft_ms = 0.0,
                                double tpot_ms = 0.0,
                                std::string_view response_format_type = {},
                                std::optional<bool> response_format_valid = std::nullopt,
                                std::optional<size_t> prefill_recompute_tokens = std::nullopt,
                                std::optional<double> tokenize_ms = std::nullopt,
                                std::optional<double> first_step_ms = std::nullopt,
                                std::optional<double> first_token_callback_ms = std::nullopt) {
    char wall_buf[32];
    const int wall_n = std::snprintf(wall_buf, sizeof(wall_buf), "%.1f", wall_ms);
    char ttft_buf[32];
    const int ttft_n = std::snprintf(ttft_buf, sizeof(ttft_buf), "%.1f", ttft_ms);
    char tpot_buf[32];
    const int tpot_n = std::snprintf(tpot_buf, sizeof(tpot_buf), "%.2f", tpot_ms);
    char temp_buf[32];
    const int temp_n = std::snprintf(temp_buf, sizeof(temp_buf), "%.2f", temperature);
    char top_p_buf[32];
    const int top_p_n = std::snprintf(top_p_buf, sizeof(top_p_buf), "%.2f", top_p);
    std::string line;
    line.reserve(384);
    line.append("[req] id=").append(id);
    line.append(" stream=").append(stream ? "1" : "0");
    line.append(" tools=").append(std::to_string(tools));
    line.append(" effort=").append(effort);
    line.append(" temp=");
    if (temp_n > 0) {
        line.append(temp_buf, static_cast<size_t>(std::min<int>(temp_n, static_cast<int>(sizeof(temp_buf) - 1))));
    } else {
        line.append("0.00");
    }
    line.append(" top_p=");
    if (top_p_n > 0) {
        line.append(top_p_buf, static_cast<size_t>(std::min<int>(top_p_n, static_cast<int>(sizeof(top_p_buf) - 1))));
    } else {
        line.append("1.00");
    }
    line.append(" top_k=").append(std::to_string(top_k));
    line.append(" prompt=").append(std::to_string(prompt_tokens));
    line.append(" comp=").append(std::to_string(comp_tokens));
    line.append(" max_tok=").append(std::to_string(max_tokens));
    line.append(" finish=").append(finish_reason);
    line.append(" stop_filter=").append(stop_filter_hit ? "1" : "0");
    line.append(" tool_calls=").append(std::to_string(tool_calls));
    line.append(" tool_parse_fail=").append(std::to_string(tool_parse_fail));
    line.append(" unclosed_tool=").append(unclosed_tool ? "1" : "0");
    line.append(" client_abort=").append(client_abort ? "1" : "0");
    if (last_ids.count != 0) {
        line.append(" last_ids=");
        last_ids.append_to(line);
    }
    line.append(" prefix_hit=").append(std::to_string(prefix_hit));
    if (prefill_recompute_tokens.has_value()) {
        line.append(" recompute=").append(std::to_string(*prefill_recompute_tokens));
    }
    line.append(" kind=").append(prefix_kind);
    line.append(" mtp_acc=").append(std::to_string(mtp_accepted))
        .append("/").append(std::to_string(mtp_drafted));
    line.append(" wall_ms=");
    if (wall_n > 0) {
        line.append(wall_buf, static_cast<size_t>(std::min<int>(wall_n, static_cast<int>(sizeof(wall_buf) - 1))));
    } else {
        line.append("0.0");
    }
    line.append(" ttft_ms=");
    if (ttft_n > 0) {
        line.append(ttft_buf, static_cast<size_t>(std::min<int>(ttft_n, static_cast<int>(sizeof(ttft_buf) - 1))));
    } else {
        line.append("0.0");
    }
    line.append(" tpot_ms=");
    if (tpot_n > 0) {
        line.append(tpot_buf, static_cast<size_t>(std::min<int>(tpot_n, static_cast<int>(sizeof(tpot_buf) - 1))));
    } else {
        line.append("0.00");
    }
    auto append_opt_ms = [&](std::string_view key, const std::optional<double>& val, const char* fmt) {
        if (!val.has_value() || !std::isfinite(*val)) return;
        char buf[32];
        const int n = std::snprintf(buf, sizeof(buf), fmt, *val < 0.0 ? 0.0 : *val);
        line.append(" ").append(key).append("=");
        if (n > 0) {
            line.append(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1))));
        } else {
            line.append("0.0");
        }
    };
    append_opt_ms("tokenize_ms", tokenize_ms, "%.2f");
    append_opt_ms("first_step_ms", first_step_ms, "%.1f");
    append_opt_ms("first_token_callback_ms", first_token_callback_ms, "%.1f");
    if (!response_format_type.empty()) {
        line.append(" resp_fmt=").append(response_format_type);
        if (response_format_valid.has_value()) {
            line.append(" json_valid=").append(*response_format_valid ? "1" : "0");
        }
    }

    write_log_line(stderr, line);
}

static std::string_view trim_ascii_ws(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

static bool is_valid_reasoning_effort(std::string_view effort) {
    return effort == "xhigh" || effort == "high" || effort == "low" || effort == "off";
}

// Reorder each consecutive run of role == "tool" messages to match the preceding
// assistant message's tool_calls[].id order (encoding_qwen4.py::_reorder_tool_results).
// Unresolved runs (missing or unknown tool_call_id) are left untouched.
static std::vector<const ChatMessage*> reorder_tool_results(
    const std::vector<ChatMessage>& messages) {
    std::vector<const ChatMessage*> out;
    out.reserve(messages.size());
    std::unordered_map<std::string, size_t> id_index;

    size_t i = 0;
    const size_t n = messages.size();
    while (i < n) {
        const auto& m = messages[i];
        if (m.role == "assistant") {
            id_index.clear();
            for (size_t pos = 0; pos < m.tool_calls.size(); ++pos) {
                const auto& tc = m.tool_calls[pos];
                if (!tc.id.empty() && id_index.find(tc.id) == id_index.end()) {
                    id_index.emplace(tc.id, pos + 1);
                }
            }
            out.push_back(&m);
            ++i;
            continue;
        }
        if (m.role != "tool") {
            out.push_back(&m);
            ++i;
            continue;
        }
        struct ToolItem {
            size_t pos;
            size_t off;
            const ChatMessage* msg;
        };
        std::vector<ToolItem> run;
        bool unresolved = false;
        size_t off = 0;
        while (i < n && messages[i].role == "tool") {
            const auto& tm = messages[i];
            auto it = tm.tool_call_id.empty() ? id_index.end() : id_index.find(tm.tool_call_id);
            if (it == id_index.end()) {
                unresolved = true;
                run.push_back({0, off, &tm});
            } else {
                run.push_back({it->second, off, &tm});
            }
            ++off;
            ++i;
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const ToolItem& a, const ToolItem& b) {
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.off < b.off;
            });
        }
        for (const auto& item : run) {
            out.push_back(item.msg);
        }
    }
    return out;
}

// Streaming stop-string filter: buffers at most the longest suffix that is a strict
// prefix of any stop sequence, trims matched stop text, and returns false to halt generation.
class StopStringFilter {
public:
    explicit StopStringFilter(const std::vector<std::string>& stop_strings) {
        for (const auto& s : stop_strings) {
            if (!s.empty()) {
                stops_.push_back(s);
                max_len_ = std::max(max_len_, s.size());
            }
        }
    }

    template <typename EmitFn>
    bool push(std::string_view delta, EmitFn&& emit) {
        if (stopped_) return false;
        if (delta.empty()) return true;
        if (max_len_ == 0) {
            return emit(delta);
        }
        pending_.append(delta);
        size_t earliest_pos = std::string::npos;
        for (const auto& s : stops_) {
            const size_t pos = pending_.find(s);
            if (pos != std::string::npos && pos < earliest_pos) {
                earliest_pos = pos;
            }
        }
        if (earliest_pos != std::string::npos) {
            const std::string_view before(pending_.data(), earliest_pos);
            if (!before.empty()) {
                (void)emit(before);
            }
            pending_.clear();
            stopped_ = true;
            return false;
        }
        size_t hold = 0;
        for (const auto& s : stops_) {
            const size_t lim = std::min(pending_.size(), s.size() - 1);
            for (size_t k = lim; k > hold; --k) {
                if (pending_.compare(pending_.size() - k, k, s, 0, k) == 0) {
                    hold = k;
                    break;
                }
            }
        }
        const size_t safe = pending_.size() - hold;
        if (safe > 0) {
            const bool ok = emit(std::string_view(pending_.data(), safe));
            if (safe == pending_.size()) {
                pending_.clear();
            } else {
                pending_.erase(0, safe);
            }
            if (!ok) return false;
        }
        return true;
    }

    template <typename EmitFn>
    bool flush(EmitFn&& emit) {
        if (stopped_ || pending_.empty()) return true;
        size_t earliest_pos = std::string::npos;
        for (const auto& s : stops_) {
            const size_t pos = pending_.find(s);
            if (pos != std::string::npos && pos < earliest_pos) {
                earliest_pos = pos;
            }
        }
        if (earliest_pos != std::string::npos) {
            bool ok = true;
            if (earliest_pos > 0) {
                ok = emit(std::string_view(pending_.data(), earliest_pos));
            }
            pending_.clear();
            stopped_ = true;
            return ok;
        }
        const bool ok = emit(pending_);
        pending_.clear();
        return ok;
    }

    bool stopped() const noexcept { return stopped_; }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    std::string pending_;
    bool stopped_ = false;
};

// Shared helpers eliminating duplication between wire_tokenized_handlers and wire_adapter_handlers.
struct RequestTimings {
    double wall_ms = 0.0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
};

inline RequestTimings compute_request_timings(
    std::chrono::steady_clock::time_point req_t0,
    bool saw_first_tok,
    std::chrono::steady_clock::time_point first_tok_t,
    size_t completion_tokens) noexcept {
    const auto req_t1 = std::chrono::steady_clock::now();
    RequestTimings out{};
    out.wall_ms = std::chrono::duration<double, std::milli>(req_t1 - req_t0).count();
    out.ttft_ms =
        std::chrono::duration<double, std::milli>((saw_first_tok ? first_tok_t : req_t1) - req_t0)
            .count();
    out.tpot_ms =
        (completion_tokens > 1 && saw_first_tok)
            ? std::chrono::duration<double, std::milli>(req_t1 - first_tok_t).count() /
                  static_cast<double>(completion_tokens - 1)
            : (completion_tokens == 1 ? out.ttft_ms : 0.0);
    return out;
}

inline GenerationRequest build_generation_request(std::vector<int32_t> prompt_ids,
                                                  const std::vector<int32_t>& default_stop_ids,
                                                  size_t max_tokens,
                                                  const SamplingParams& sampling,
                                                  const IEngineBackend& backend,
                                                  const std::function<bool()>& is_cancelled) {
    GenerationRequest greq{};
    greq.prompt_ids = std::move(prompt_ids);
    greq.stop_token_ids = default_stop_ids;
    greq.max_tokens = max_tokens;
    greq.temperature = sampling.temperature;
    greq.greedy = sampling.temperature <= 0.0;
    greq.top_k = sampling.top_k;
    greq.top_p = sampling.top_p;
    greq.repetition_penalty = sampling.repetition_penalty;
    greq.frequency_penalty = sampling.frequency_penalty;
    greq.presence_penalty = sampling.presence_penalty;
    greq.seed = sampling.seed;
    greq.mtp_depth = backend.config().mtp_depth;
    greq.is_cancelled = is_cancelled;
    return greq;
}

inline const std::vector<ToolDefinition>& resolve_active_tools(
    const ChatCompletionRequest& req,
    std::vector<ToolDefinition>& filtered_storage) {
    if (req.tool_choice == "none") {
        filtered_storage.clear();
        return filtered_storage;
    }
    if (req.tool_choice == "function" && !req.tool_choice_function.empty()) {
        filtered_storage.clear();
        for (const auto& t : req.tools) {
            if (t.name == req.tool_choice_function) {
                filtered_storage.push_back(t);
                break;
            }
        }
        if (!filtered_storage.empty()) {
            return filtered_storage;
        }
    }
    return req.tools;
}

inline void record_backend_summary_metrics(HttpServer& server, const GenerationSummary& sum) {
    server.record_prefix_hits(
        static_cast<uint64_t>(sum.prefix_matched_tokens),
        sum.prefix_match_kind == PrefixMatchKind::ExactResidentTail ? 1ULL : 0ULL);
    server.record_mtp_stats(
        static_cast<uint64_t>(sum.mtp_accepted_tokens),
        static_cast<uint64_t>(sum.mtp_rejected_tokens));
    server.record_prefill_decode_tokens(
        static_cast<uint64_t>(sum.prompt_tokens),
        static_cast<uint64_t>(sum.completion_tokens));
}

template <typename EncodeFn, typename MakeStreamFn, typename IsStopFn>
inline GenerationResult run_completion_shared(HttpServer& server,
                                              IEngineBackend& backend,
                                              const std::vector<int32_t>& default_stop_ids,
                                              const EncodeFn& encode_prompt,
                                              const MakeStreamFn& make_decode_ops,
                                              const IsStopFn& is_stop_tok,
                                              const CompletionRequest& req,
                                              const HttpServer::StreamCallback& on_delta) {
    const auto req_t0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point first_tok_t{};
    bool saw_first_tok = false;
    const auto& sampling = req.sampling;
    const auto& is_cancelled = req.is_cancelled;
    const auto tok_t0 = std::chrono::steady_clock::now();
    auto prompt_ids = encode_prompt(req.prompt);
    const double tokenize_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tok_t0)
            .count();
    check_serve_prompt(backend, req, prompt_ids.size(), tokenize_ms);
    GenerationRequest greq = build_generation_request(
        std::move(prompt_ids), default_stop_ids, req.max_tokens, sampling, backend, is_cancelled);

    auto decode_ops = make_decode_ops();
    StopStringFilter stop_filter(sampling.stop);
    std::string decoded_text;
    decoded_text.reserve(std::min<size_t>(req.max_tokens * 4 + 32, 8192));
    std::string tok_chunk;
    tok_chunk.reserve(64);
    bool stream_flushed = false;
    bool client_abort = false;
    LastTokenRing last_ids;

    auto emit_content = [&](std::string_view chunk) -> bool {
        decoded_text.append(chunk);
        if (on_delta && !on_delta(chunk)) {
            client_abort = true;
            return false;
        }
        return true;
    };

    GenerationSummary sum{};
    if (is_cancelled && is_cancelled()) {
        client_abort = true;
        sum.prompt_tokens = greq.prompt_ids.size();
        sum.finish_reason = "cancelled";
    } else {
        sum = generate_for_server(
            backend, greq, req.progress,
            [&](const GenerationToken& tok) -> bool {
                if (!saw_first_tok) {
                    saw_first_tok = true;
                    first_tok_t = std::chrono::steady_clock::now();
                }
                if (is_cancelled && is_cancelled()) {
                    client_abort = true;
                    return false;
                }
                if (!req.progress) last_ids.push(tok.token_id);
                if (is_stop_tok(tok)) {
                    if (!stream_flushed) {
                        stream_flushed = true;
                        tok_chunk.clear();
                        decode_ops.flush_into(tok_chunk);
                        if (!tok_chunk.empty()) {
                            (void)stop_filter.push(tok_chunk, emit_content);
                        }
                    }
                    return true;
                }
                tok_chunk.clear();
                decode_ops.step_into(tok.token_id, tok_chunk);
                if (!tok_chunk.empty()) {
                    return stop_filter.push(tok_chunk, emit_content);
                }
                return true;
            });
    }
    if (sum.finish_reason == "cancelled" && !stop_filter.stopped()) client_abort = true;
    if (!client_abort && !stop_filter.stopped()) {
        if (!stream_flushed) {
            tok_chunk.clear();
            decode_ops.flush_into(tok_chunk);
            if (!tok_chunk.empty()) {
                (void)stop_filter.push(tok_chunk, emit_content);
            }
        }
        stop_filter.flush(emit_content);
    }

    record_backend_summary_metrics(server, sum);
    const RequestTimings timings =
        compute_request_timings(req_t0, saw_first_tok, first_tok_t, sum.completion_tokens);
    std::optional<double> first_token_callback_ms;
    if (saw_first_tok) {
        first_token_callback_ms =
            std::chrono::duration<double, std::milli>(first_tok_t - req_t0).count();
    } else if (sum.first_token_callback_ms.has_value()) {
        first_token_callback_ms = sum.first_token_callback_ms;
    }

    GenerationResult out{};
    out.id = "cmpl-" + std::to_string(sum.request_id);
    out.text = std::move(decoded_text);
    out.finish_reason =
        client_abort ? "cancelled"
                     : (stop_filter.stopped() ? "stop" : std::move(sum.finish_reason));
    out.prompt_tokens = sum.prompt_tokens;
    out.completion_tokens = sum.completion_tokens;
    out.prefix_matched_tokens = sum.prefix_matched_tokens;
    out.queue_wait_ms = sum.queue_wait_ms;
    out.prefill_recompute_tokens = sum.prefill_recompute_tokens;
    out.tokenize_ms = tokenize_ms;
    out.first_step_ms = sum.first_step_ms;
    out.first_token_callback_ms = first_token_callback_ms;
    out.ttft_ms = timings.ttft_ms;
    out.tpot_ms = timings.tpot_ms;

    if (server.log_format() != LogFormat::Json) {
        log_request_summary(
            out.id, req.stream, /*tools=*/0, /*effort=*/"none",
            sampling.temperature, sampling.top_p, sampling.top_k,
            sum.prompt_tokens, sum.completion_tokens, req.max_tokens, out.finish_reason,
            stop_filter.stopped(), /*tool_calls=*/0, /*tool_parse_fail=*/0,
            /*unclosed_tool=*/false, client_abort, last_ids,
            sum.prefix_matched_tokens, prefix_match_kind_name(sum.prefix_match_kind),
            sum.mtp_accepted_tokens, sum.mtp_drafted_tokens,
            timings.wall_ms, timings.ttft_ms, timings.tpot_ms,
            /*response_format_type=*/{}, /*response_format_valid=*/std::nullopt,
            out.prefill_recompute_tokens, out.tokenize_ms,
            out.first_step_ms, out.first_token_callback_ms);
    }
    return out;
}

inline GenerationResult finalize_chat_generation_result(
    HttpServer& server,
    const ChatCompletionRequest& req,
    size_t active_tools_count,
    std::string_view effective_effort,
    GenerationSummary& sum,
    std::string content_text,
    std::string reasoning_text,
    std::vector<ToolCall> tool_calls,
    bool stop_filter_stopped,
    size_t tool_parse_fail,
    bool unclosed_tool,
    bool client_abort,
    const LastTokenRing& last_ids,
    std::chrono::steady_clock::time_point req_t0,
    bool saw_first_tok,
    std::chrono::steady_clock::time_point first_tok_t,
    std::optional<double> tokenize_ms = std::nullopt) {
    record_backend_summary_metrics(server, sum);
    const RequestTimings timings =
        compute_request_timings(req_t0, saw_first_tok, first_tok_t, sum.completion_tokens);
    std::optional<double> first_token_callback_ms;
    if (saw_first_tok) {
        first_token_callback_ms =
            std::chrono::duration<double, std::milli>(first_tok_t - req_t0).count();
    } else if (sum.first_token_callback_ms.has_value()) {
        first_token_callback_ms = sum.first_token_callback_ms;
    }

    GenerationResult out{};
    out.id = "chatcmpl-" + std::to_string(sum.request_id);
    out.text = std::move(content_text);
    out.reasoning_text = std::move(reasoning_text);
    out.tool_calls = std::move(tool_calls);
    out.finish_reason =
        client_abort ? "cancelled"
                     : (stop_filter_stopped ? "stop" : std::move(sum.finish_reason));
    if (!out.tool_calls.empty() && out.finish_reason == "stop") {
        out.finish_reason = "tool_calls";
    }
    out.prompt_tokens = sum.prompt_tokens;
    out.completion_tokens = sum.completion_tokens;
    out.prefix_matched_tokens = sum.prefix_matched_tokens;
    out.queue_wait_ms = sum.queue_wait_ms;
    out.prefill_recompute_tokens = sum.prefill_recompute_tokens;
    out.tokenize_ms = tokenize_ms;
    out.first_step_ms = sum.first_step_ms;
    out.first_token_callback_ms = first_token_callback_ms;
    out.ttft_ms = timings.ttft_ms;
    out.tpot_ms = timings.tpot_ms;
    if (req.response_format.type == "json_object") {
        out.response_format_valid = is_valid_json_object(out.text);
    }

    if (server.log_format() != LogFormat::Json) {
        log_request_summary(
            out.id, req.stream, active_tools_count, effective_effort,
            req.sampling.temperature, req.sampling.top_p, req.sampling.top_k,
            sum.prompt_tokens, sum.completion_tokens, req.max_tokens, out.finish_reason,
            stop_filter_stopped, out.tool_calls.size(), tool_parse_fail,
            unclosed_tool, client_abort, last_ids,
            sum.prefix_matched_tokens, prefix_match_kind_name(sum.prefix_match_kind),
            sum.mtp_accepted_tokens, sum.mtp_drafted_tokens,
            timings.wall_ms, timings.ttft_ms, timings.tpot_ms,
            req.response_format.type, out.response_format_valid,
            out.prefill_recompute_tokens, out.tokenize_ms,
            out.first_step_ms, out.first_token_callback_ms);
    }
    return out;
}

template <typename RunCompletionFn, typename RunChatFn>
inline void register_chat_and_completion_routes(HttpServer& server,
                                                RunCompletionFn run_completion,
                                                RunChatFn run_chat) {
    server.set_completion_handler(std::move(run_completion));

    server.set_chat_full_stream_handler(run_chat);
    server.set_chat_reasoning_stream_handler(
        [run_chat](const ChatCompletionRequest& req,
                   const HttpServer::ReasoningStreamCallback& on_delta) -> GenerationResult {
            return run_chat(
                req,
                on_delta ? HttpServer::ChatFullStreamCallback(
                               [&on_delta](const ChatStreamEvent& ev) {
                                   if (ev.content_delta.empty() && ev.reasoning_delta.empty()) {
                                       return true;
                                   }
                                   return on_delta(ev.content_delta, ev.reasoning_delta);
                               })
                         : HttpServer::ChatFullStreamCallback{});
        });
    server.set_chat_completion_handler(
        [run_chat](const ChatCompletionRequest& req,
                   const HttpServer::StreamCallback& on_delta) -> GenerationResult {
            return run_chat(
                req,
                on_delta ? HttpServer::ChatFullStreamCallback(
                               [&on_delta](const ChatStreamEvent& ev) {
                                   return ev.content_delta.empty() ? true : on_delta(ev.content_delta);
                               })
                         : HttpServer::ChatFullStreamCallback{});
        });
}

inline std::string compact_graph_metrics(cli_common::CompactGraphHits hits) {
    std::string result;
    auto append = [&](size_t bucket, uint64_t count) {
        if (!count) return;
        result += "q4engine_cuda_graph_bucket_hits_total{bucket=\"" + std::to_string(bucket) +
                  "\"} " + std::to_string(count) + "\n";
    };
    append(5, hits.b5);
    append(7, hits.b7);
    return result;
}

inline void wire_production_observability(HttpServer& server, IEngineBackend& backend) {
    auto ready_fn = [&backend]() -> bool {
        return backend.is_ready();
    };
    server.set_health_provider(ready_fn);
    server.set_ready_provider(ready_fn);
    server.set_metrics_provider([&server, &backend]() -> std::string {
        std::optional<uint64_t> extra_bucket_64_hits;
        const uint64_t bucket_64_hits = cli_common::query_extra_graph_bucket_hits(backend, 64);
        if (backend.config().max_batch_size >= 64 || bucket_64_hits > 0) {
            extra_bucket_64_hits = bucket_64_hits;
        }
        return server.format_metrics_prometheus() +
               format_backend_metrics_prometheus(backend.metrics(), backend.is_dry_run(),
                                                 extra_bucket_64_hits) +
               compact_graph_metrics(cli_common::CompactGraphHits::read(backend)) +
               backend.extra_prometheus_metrics();
    });
}

// Append the tokenizer's native int32 IDs to the request buffer.
// A backend with a smaller vocabulary still filters each new segment.
inline void append_qwen4_ids(const Qwen4Tokenizer& tokenizer, std::string_view text,
                             bool parse_special, size_t vocab_size, std::vector<int32_t>& ids) {
    const size_t first = ids.size();
    tokenizer.encode_into(text, ids, parse_special);
    if (vocab_size < tokenizer.vocab_size()) {
        ids.erase(std::remove_if(ids.begin() + first, ids.end(), [vocab_size](int32_t id) {
            return id < 0 || static_cast<size_t>(id) >= vocab_size;
        }), ids.end());
    }
}

inline void wire_tokenized_handlers(HttpServer& server,
                                    IEngineBackend& backend,
                                    const Qwen4Tokenizer& tokenizer) {
    wire_production_observability(server, backend);
    const size_t vocab_size = backend.vocab_size() > 0 ? backend.vocab_size() : kVocab;
    const int32_t eos_id = static_cast<int32_t>(tokenizer.eos_token_id());
    const int32_t im_end_id = static_cast<int32_t>(tokenizer.im_end_id());
    std::vector<int32_t> default_stop_ids;
    if (eos_id >= 0) {
        default_stop_ids.push_back(eos_id);
    }
    if (im_end_id >= 0 && im_end_id != eos_id) {
        default_stop_ids.push_back(im_end_id);
    }
    for (int32_t sid : backend.default_stop_token_ids()) {
        if (sid >= 0 &&
            std::find(default_stop_ids.begin(), default_stop_ids.end(), sid) ==
                default_stop_ids.end()) {
            default_stop_ids.push_back(sid);
        }
    }
    auto is_stop_tok = [default_stop_ids](const GenerationToken& tok) noexcept -> bool {
        if (tok.is_eos) return true;
        return std::find(default_stop_ids.begin(), default_stop_ids.end(), tok.token_id) !=
               default_stop_ids.end();
    };

    auto encode_prompt = [&tokenizer, vocab_size](std::string_view text) -> std::vector<int32_t> {
        std::vector<int32_t> ids;
        append_qwen4_ids(tokenizer, text, /*parse_special=*/true, vocab_size, ids);
        if (ids.empty()) {
            ids.push_back(1);
        }
        return ids;
    };

    auto make_decode_ops = [&tokenizer]() {
        return tokenizer.make_decode_stream(/*skip_special_tokens=*/true);
    };

    auto run_completion = [&server, &backend, default_stop_ids, encode_prompt,
                           make_decode_ops, is_stop_tok](
                              const CompletionRequest& req,
                              const HttpServer::StreamCallback& on_delta) -> GenerationResult {
        return run_completion_shared(server, backend, default_stop_ids, encode_prompt,
                                     make_decode_ops, is_stop_tok, req, on_delta);
    };

    // Pre-tokenize static chat template scaffolding once per tokenizer instance
    // (immutable after construction, thread-safe across all concurrent HTTP workers).
    struct ChatTemplateTokenCache {
        std::vector<int32_t> im_start_system;
        std::vector<int32_t> im_start_user;
        std::vector<int32_t> im_start_assistant;
        std::vector<int32_t> im_start_tool;
        std::vector<int32_t> im_end_nl;
        std::vector<int32_t> nl_im_end_nl;
        std::vector<int32_t> think_open;
        std::vector<int32_t> think_close;
        std::vector<int32_t> tool_call_open;
        std::vector<int32_t> tool_call_close;
        std::vector<int32_t> nl;
        std::vector<int32_t> nl2;
        std::vector<int32_t> tools_header;
        std::vector<int32_t> tools_footer_before_call;
        std::vector<int32_t> tools_template_body;
        std::vector<int32_t> effort_off;
        std::vector<int32_t> effort_low;
        std::vector<int32_t> effort_medium;
        std::vector<int32_t> effort_high;
    };
    const auto encode_static_seg = [&tokenizer, vocab_size](std::string_view text,
                                                            bool parse_special) {
        std::vector<int32_t> out;
        append_qwen4_ids(tokenizer, text, parse_special, vocab_size, out);
        return out;
    };
    auto chat_tok_cache = std::make_shared<const ChatTemplateTokenCache>(ChatTemplateTokenCache{
        encode_static_seg("<|im_start|>system\n", true),
        encode_static_seg("<|im_start|>user\n", true),
        encode_static_seg("<|im_start|>assistant\n", true),
        encode_static_seg("<|im_start|>tool\n", true),
        encode_static_seg("<|im_end|>\n", true),
        encode_static_seg("\n<|im_end|>\n", true),
        encode_static_seg("<think>", true),
        encode_static_seg("</think>", true),
        encode_static_seg("<tool_call>\n", true),
        encode_static_seg("</tool_call>", true),
        encode_static_seg("\n", true),
        encode_static_seg("\n\n", true),
        encode_static_seg(
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",
            true),
        encode_static_seg(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            true),
        encode_static_seg(
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
            false),
        encode_static_seg("Reasoning effort is set to off.", false),
        encode_static_seg("Reasoning effort is set to low.", false),
        encode_static_seg("Reasoning effort is set to medium.", false),
        encode_static_seg("Reasoning effort is set to high.", false),
    });

    auto run_chat = [&server, &backend, &tokenizer, chat_tok_cache, default_stop_ids,
                     is_stop_tok, vocab_size](
                        const ChatCompletionRequest& req,
                        const HttpServer::ChatFullStreamCallback& on_event) -> GenerationResult {
        static std::atomic<uint64_t> s_call_group_seq{1};
        const auto req_t0 = std::chrono::steady_clock::now();

        // Resolve effective reasoning effort matching encoding_qwen4.py.
        std::string_view effective_effort = "high";
        if (!req.enable_thinking) {
            effective_effort = "off";
        } else if (is_valid_reasoning_effort(req.reasoning_effort)) {
            effective_effort = req.reasoning_effort;
        }

        std::vector<ToolDefinition> filtered_tools;
        const std::vector<ToolDefinition>& active_tools =
            resolve_active_tools(req, filtered_tools);

        // Segment-by-segment encoding matching encoding_qwen4.py:
        // scaffolding uses parse_special=true, data uses parse_special=false.
        // Static scaffolding segments are served straight from chat_tok_cache.
        const auto tok_t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> prompt_ids;
        prompt_ids.reserve(256 + req.messages.size() * 128);
        auto append_cached = [&](const std::vector<int32_t>& cached) {
            prompt_ids.insert(prompt_ids.end(), cached.begin(), cached.end());
        };
        auto append_seg = [&](std::string_view text, bool parse_special) {
            append_qwen4_ids(tokenizer, text, parse_special, vocab_size, prompt_ids);
        };

        // Always emit the leading system turn with reasoning effort (+ optional tools block).
        const ChatTemplateTokenCache& ctc = *chat_tok_cache;
        append_cached(ctc.im_start_system);
        if (effective_effort == "off") {
            append_cached(ctc.effort_off);
        } else if (effective_effort == "low") {
            append_cached(ctc.effort_low);
        } else if (effective_effort == "medium") {
            append_cached(ctc.effort_medium);
        } else if (effective_effort == "high") {
            append_cached(ctc.effort_high);
        } else {
            std::string effort_line;
            effort_line.reserve(40);
            effort_line.append("Reasoning effort is set to ");
            effort_line.append(effective_effort);
            effort_line.push_back('.');
            append_seg(effort_line, /*parse_special=*/false);
        }
        if (!active_tools.empty()) {
            append_cached(ctc.nl2);
            append_cached(ctc.tools_header);
            for (const auto& t : active_tools) {
                append_seg(t.raw_json, /*parse_special=*/false);
                append_cached(ctc.nl);
            }
            append_cached(ctc.tools_footer_before_call);
            append_cached(ctc.tool_call_open);
            append_cached(ctc.tools_template_body);
            append_cached(ctc.tool_call_close);
        }
        append_cached(ctc.im_end_nl);

        const std::vector<const ChatMessage*> ordered = reorder_tool_results(req.messages);
        for (const ChatMessage* mp : ordered) {
            const ChatMessage& m = *mp;
            const std::string_view role =
                (m.role == "developer") ? std::string_view("system") : std::string_view(m.role);
            if (role == "assistant") {
                append_cached(ctc.im_start_assistant);
                append_cached(ctc.think_open);
                append_seg(trim_ascii_ws(m.reasoning_content), /*parse_special=*/false);
                append_cached(ctc.think_close);
                append_seg(trim_ascii_ws(m.content), /*parse_special=*/false);
                for (const auto& tc : m.tool_calls) {
                    std::string tc_body;
                    tc_body.reserve(64 + tc.name.size() + tc.arguments.size());
                    tc_body.append("<function=");
                    tc_body.append(tc.name);
                    tc_body.append(">\n");
                    std::vector<std::pair<std::string, std::string>> pairs;
                    if (extract_json_object_param_pairs(tc.arguments, pairs)) {
                        for (const auto& [k, v] : pairs) {
                            tc_body.append("<parameter=");
                            tc_body.append(k);
                            tc_body.append(">\n");
                            tc_body.append(v);
                            tc_body.append("\n</parameter>\n");
                        }
                    } else if (!tc.arguments.empty()) {
                        tc_body.append("<parameter=>\n");
                        tc_body.append(tc.arguments);
                        tc_body.append("\n</parameter>\n");
                    }
                    tc_body.append("</function>\n");
                    append_cached(ctc.tool_call_open);
                    append_seg(tc_body, /*parse_special=*/false);
                    append_cached(ctc.tool_call_close);
                }
                append_cached(ctc.im_end_nl);
            } else if (role == "tool") {
                append_cached(ctc.im_start_tool);
                append_seg(m.content, /*parse_special=*/false);
                append_cached(ctc.nl_im_end_nl);
            } else if (role == "system") {
                append_cached(ctc.im_start_system);
                append_seg(m.content, /*parse_special=*/false);
                append_cached(ctc.im_end_nl);
            } else {
                append_cached(ctc.im_start_user);
                append_seg(m.content, /*parse_special=*/false);
                append_cached(ctc.im_end_nl);
            }
        }

        // Exact generation prompt from encoding_qwen4.py.
        append_cached(ctc.im_start_assistant);
        append_cached(ctc.think_open);
        if (effective_effort == "off") {
            append_cached(ctc.think_close);
        }
        if (prompt_ids.empty()) {
            prompt_ids.push_back(1);
        }
        const double tokenize_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tok_t0)
                .count();

        check_serve_prompt(backend, req, prompt_ids.size(), tokenize_ms);
        GenerationRequest greq = build_generation_request(
            std::move(prompt_ids), default_stop_ids, req.max_tokens, req.sampling, backend,
            req.is_cancelled);

        const bool tools_enabled = !active_tools.empty();
        const uint64_t call_group_id = s_call_group_seq.fetch_add(1, std::memory_order_relaxed);
        static constexpr std::string_view kToolOpen = "<tool_call>";
        static constexpr std::string_view kToolClose = "</tool_call>";

        auto decode_stream = tokenizer.make_decode_stream(/*skip_special_tokens=*/true);
        StopStringFilter content_filter(req.sampling.stop);
        bool in_thinking = (effective_effort != "off");
        bool in_tool_call = false;
        bool in_raw_tool_call = false;
        bool stream_flushed = false;
        bool client_abort = false;
        bool unclosed_tool = false;
        size_t tool_parse_fail = 0;
        LastTokenRing last_ids;
        std::string reasoning_text;
        std::string content_text;
        std::string tok_chunk;
        std::string tool_call_buf;
        std::string raw_text_buf;
        reasoning_text.reserve(std::min<size_t>(req.max_tokens * 2 + 32, 4096));
        content_text.reserve(std::min<size_t>(req.max_tokens * 4 + 32, 8192));
        tok_chunk.reserve(64);
        if (tools_enabled) {
            tool_call_buf.reserve(256);
            raw_text_buf.reserve(128);
        }
        std::vector<ToolCall> tool_calls;

        auto emit_reasoning = [&](std::string_view chunk) -> bool {
            reasoning_text.append(chunk);
            if (on_event && !on_event(ChatStreamEvent{.reasoning_delta = chunk})) {
                client_abort = true;
                return false;
            }
            return true;
        };
        auto emit_content = [&](std::string_view chunk) -> bool {
            content_text.append(chunk);
            if (on_event && !on_event(ChatStreamEvent{.content_delta = chunk})) {
                client_abort = true;
                return false;
            }
            return true;
        };
        auto finalize_tool_call = [&](bool has_close_tag) -> bool {
            ToolCall tc;
            bool ok = true;
            if (parse_qwen4_tool_call_body(tool_call_buf, active_tools, tc)) {
                if (!content_filter.flush(emit_content)) {
                    tool_call_buf.clear();
                    return false;
                }
                const size_t idx = tool_calls.size();
                tc.id = "call_" + std::to_string(call_group_id) + "_" + std::to_string(idx);
                tc.type = "function";
                tool_calls.push_back(std::move(tc));
                if (on_event) {
                    if (!on_event(ChatStreamEvent{.tool_call = &tool_calls.back(),
                                                  .tool_call_index = idx})) {
                        client_abort = true;
                        ok = false;
                    }
                }
            } else {
                ++tool_parse_fail;
                std::string raw;
                raw.reserve(kToolOpen.size() + tool_call_buf.size() +
                            (has_close_tag ? kToolClose.size() : 0));
                raw.append(kToolOpen);
                raw.append(tool_call_buf);
                if (has_close_tag) {
                    raw.append(kToolClose);
                }
                ok = content_filter.push(raw, emit_content);
                if (ok && !has_close_tag) {
                    ok = content_filter.flush(emit_content);
                }
            }
            tool_call_buf.clear();
            return ok;
        };

        // Raw-text fallback scanner for literal <tool_call>...</tool_call> when tools are enabled.
        auto feed_content_or_raw_tool = [&](std::string_view chunk, bool flush_all) -> bool {
            if (!tools_enabled) {
                return content_filter.push(chunk, emit_content);
            }
            // Both literal tool tags start with '<'. Without a buffered prefix
            // or a new '<', the entire chunk is safe to forward in one piece.
            if (raw_text_buf.empty() && chunk.find('<') == std::string_view::npos) {
                if (chunk.empty()) return true;
                if (!in_tool_call) return content_filter.push(chunk, emit_content);
                tool_call_buf.append(chunk);
                return true;
            }
            raw_text_buf.append(chunk);
            while (!raw_text_buf.empty()) {
                if (in_tool_call) {
                    const size_t close_pos = raw_text_buf.find(kToolClose);
                    if (close_pos != std::string::npos) {
                        tool_call_buf.append(raw_text_buf.data(), close_pos);
                        raw_text_buf.erase(0, close_pos + kToolClose.size());
                        in_tool_call = false;
                        in_raw_tool_call = false;
                        if (!finalize_tool_call(/*has_close_tag=*/true)) return false;
                        continue;
                    }
                    if (!flush_all) {
                        size_t hold = 0;
                        const size_t lim = std::min(raw_text_buf.size(), kToolClose.size() - 1);
                        for (size_t k = lim; k > 0; --k) {
                            if (raw_text_buf.compare(raw_text_buf.size() - k, k, kToolClose, 0, k) == 0) {
                                hold = k;
                                break;
                            }
                        }
                        const size_t safe = raw_text_buf.size() - hold;
                        if (safe > 0) {
                            tool_call_buf.append(raw_text_buf.data(), safe);
                            raw_text_buf.erase(0, safe);
                        }
                        break;
                    }
                    tool_call_buf.append(raw_text_buf);
                    raw_text_buf.clear();
                    break;
                }
                const size_t open_pos = raw_text_buf.find(kToolOpen);
                if (open_pos != std::string::npos) {
                    if (open_pos > 0) {
                        if (!content_filter.push(std::string_view(raw_text_buf.data(), open_pos),
                                                 emit_content)) {
                            raw_text_buf.clear();
                            return false;
                        }
                    }
                    raw_text_buf.erase(0, open_pos + kToolOpen.size());
                    in_tool_call = true;
                    in_raw_tool_call = true;
                    tool_call_buf.clear();
                    continue;
                }
                if (!flush_all) {
                    size_t hold = 0;
                    const size_t lim = std::min(raw_text_buf.size(), kToolOpen.size() - 1);
                    for (size_t k = lim; k > 0; --k) {
                        if (raw_text_buf.compare(raw_text_buf.size() - k, k, kToolOpen, 0, k) == 0) {
                            hold = k;
                            break;
                        }
                    }
                    const size_t safe = raw_text_buf.size() - hold;
                    if (safe > 0) {
                        const bool ok = content_filter.push(
                            std::string_view(raw_text_buf.data(), safe), emit_content);
                        raw_text_buf.erase(0, safe);
                        if (!ok) return false;
                    }
                    break;
                }
                const bool ok = content_filter.push(raw_text_buf, emit_content);
                raw_text_buf.clear();
                return ok;
            }
            return true;
        };

        auto flush_active_stream = [&]() {
            if (stream_flushed) return;
            stream_flushed = true;
            tok_chunk.clear();
            decode_stream.flush_into(tok_chunk);
            if (in_tool_call) {
                if (!raw_text_buf.empty()) {
                    tool_call_buf.append(raw_text_buf);
                    raw_text_buf.clear();
                }
                if (!tok_chunk.empty()) {
                    tool_call_buf.append(tok_chunk);
                }
                in_tool_call = false;
                in_raw_tool_call = false;
                unclosed_tool = true;
                (void)finalize_tool_call(/*has_close_tag=*/false);
                return;
            }
            if (!tok_chunk.empty()) {
                if (in_thinking) {
                    (void)emit_reasoning(tok_chunk);
                } else {
                    (void)feed_content_or_raw_tool(tok_chunk, /*flush_all=*/true);
                }
            } else if (!in_thinking && tools_enabled && !raw_text_buf.empty()) {
                (void)feed_content_or_raw_tool("", /*flush_all=*/true);
            }
            if (in_tool_call) {
                if (!raw_text_buf.empty()) {
                    tool_call_buf.append(raw_text_buf);
                    raw_text_buf.clear();
                }
                in_tool_call = false;
                in_raw_tool_call = false;
                unclosed_tool = true;
                (void)finalize_tool_call(/*has_close_tag=*/false);
            }
        };

        std::chrono::steady_clock::time_point first_tok_t{};
        bool saw_first_tok = false;
        GenerationSummary sum{};
        if (req.is_cancelled && req.is_cancelled()) {
            client_abort = true;
            sum.prompt_tokens = greq.prompt_ids.size();
            sum.finish_reason = "cancelled";
        } else {
            sum = generate_for_server(
                backend, greq, req.progress,
                [&](const GenerationToken& tok) -> bool {
                    if (!saw_first_tok) {
                        saw_first_tok = true;
                        first_tok_t = std::chrono::steady_clock::now();
                    }
                    if (req.is_cancelled && req.is_cancelled()) {
                        client_abort = true;
                        return false;
                    }
                    if (!req.progress) last_ids.push(tok.token_id);
                    if (is_stop_tok(tok)) {
                        flush_active_stream();
                        return true;
                    }
                    if (tok.token_id == kThinkStartTokenId) {
                        if (!in_tool_call && !in_thinking) {
                            tok_chunk.clear();
                            decode_stream.flush_into(tok_chunk);
                            decode_stream.reset();
                            if (!tok_chunk.empty()) {
                                if (!feed_content_or_raw_tool(tok_chunk, /*flush_all=*/true)) {
                                    return false;
                                }
                            } else if (tools_enabled && !raw_text_buf.empty()) {
                                if (!feed_content_or_raw_tool("", /*flush_all=*/true)) {
                                    return false;
                                }
                            }
                            if (!in_tool_call) {
                                in_thinking = true;
                            }
                        }
                        return true;
                    }
                    if (tok.token_id == kThinkEndTokenId) {
                        if (in_thinking) {
                            tok_chunk.clear();
                            decode_stream.flush_into(tok_chunk);
                            decode_stream.reset();
                            if (!tok_chunk.empty() && !emit_reasoning(tok_chunk)) {
                                return false;
                            }
                            in_thinking = false;
                        }
                        return true;
                    }
                    if (tools_enabled && tok.token_id == kToolCallStartTokenId) {
                        tok_chunk.clear();
                        decode_stream.flush_into(tok_chunk);
                        decode_stream.reset();
                        if (in_tool_call) {
                            if (!raw_text_buf.empty()) {
                                tool_call_buf.append(raw_text_buf);
                                raw_text_buf.clear();
                            }
                            if (!tok_chunk.empty()) {
                                tool_call_buf.append(tok_chunk);
                            }
                        } else if (!tok_chunk.empty()) {
                            if (in_thinking) {
                                if (!emit_reasoning(tok_chunk)) return false;
                            } else {
                                if (!feed_content_or_raw_tool(tok_chunk, /*flush_all=*/true)) return false;
                            }
                        } else if (!in_thinking && !raw_text_buf.empty()) {
                            if (!feed_content_or_raw_tool("", /*flush_all=*/true)) return false;
                        }
                        if (in_tool_call) {
                            if (!raw_text_buf.empty()) {
                                tool_call_buf.append(raw_text_buf);
                                raw_text_buf.clear();
                            }
                            unclosed_tool = true;
                            if (!finalize_tool_call(/*has_close_tag=*/false)) return false;
                        }
                        in_thinking = false;
                        in_tool_call = true;
                        in_raw_tool_call = false;
                        tool_call_buf.clear();
                        raw_text_buf.clear();
                        return true;
                    }
                    if (tools_enabled && tok.token_id == kToolCallEndTokenId) {
                        if (in_tool_call) {
                            tok_chunk.clear();
                            decode_stream.flush_into(tok_chunk);
                            decode_stream.reset();
                            if (!raw_text_buf.empty()) {
                                tool_call_buf.append(raw_text_buf);
                                raw_text_buf.clear();
                            }
                            if (!tok_chunk.empty()) {
                                tool_call_buf.append(tok_chunk);
                            }
                            in_tool_call = false;
                            in_raw_tool_call = false;
                            return finalize_tool_call(/*has_close_tag=*/true);
                        }
                        return true;
                    }
                    const auto piece = decode_stream.step_view(tok.token_id, tok_chunk);
                    if (!piece.empty()) {
                        if (in_tool_call && !in_raw_tool_call) {
                            tool_call_buf.append(piece);
                            return true;
                        }
                        if (in_thinking) {
                            return emit_reasoning(piece);
                        }
                        return feed_content_or_raw_tool(piece, /*flush_all=*/false);
                    }
                    return true;
                }, req.on_generated_token);
        }

        if (sum.finish_reason == "cancelled" && !content_filter.stopped()) client_abort = true;
        if (!client_abort && !content_filter.stopped()) {
            flush_active_stream();
            content_filter.flush(emit_content);
        }

        return finalize_chat_generation_result(
            server, req, active_tools.size(), effective_effort, sum,
            std::move(content_text), std::move(reasoning_text), std::move(tool_calls),
            content_filter.stopped(), tool_parse_fail, unclosed_tool, client_abort, last_ids,
            req_t0, saw_first_tok, first_tok_t, tokenize_ms);
    };

    register_chat_and_completion_routes(server, std::move(run_completion), std::move(run_chat));
}

// Generic adapter-based HTTP handlers for non-Qwen4 architectures (e.g. Muse Glimmer,
// GenericDense/GenericMoe). Qwen4 continues to use wire_tokenized_handlers unchanged.
inline void wire_adapter_handlers(HttpServer& server,
                                  IEngineBackend& backend,
                                  const IChatTokenizerAdapter& adapter) {
    wire_production_observability(server, backend);
    const size_t vocab_size =
        backend.vocab_size() > 0 ? backend.vocab_size() : adapter.vocab_size();
    std::vector<int32_t> default_stop_ids = adapter.stop_token_ids();
    for (int32_t sid : backend.default_stop_token_ids()) {
        if (sid >= 0 &&
            std::find(default_stop_ids.begin(), default_stop_ids.end(), sid) ==
                default_stop_ids.end()) {
            default_stop_ids.push_back(sid);
        }
    }
    auto is_stop_tok = [default_stop_ids, &adapter](const GenerationToken& tok) noexcept -> bool {
        if (tok.is_eos || adapter.is_eos_token(tok.token_id)) return true;
        return std::find(default_stop_ids.begin(), default_stop_ids.end(), tok.token_id) !=
               default_stop_ids.end();
    };

    auto encode_prompt = [&adapter, vocab_size](std::string_view text) -> std::vector<int32_t> {
        std::vector<int64_t> raw;
        adapter.encode_into(text, raw, /*parse_special=*/true);
        std::vector<int32_t> ids;
        ids.reserve(raw.empty() ? 1 : raw.size());
        for (int64_t id : raw) {
            if (id >= 0 && static_cast<uint64_t>(id) < vocab_size &&
                id <= std::numeric_limits<int32_t>::max()) {
                ids.push_back(static_cast<int32_t>(id));
            }
        }
        if (ids.empty()) {
            ids.push_back(1);
        }
        return ids;
    };

    struct AdapterDecodeOps {
        std::unique_ptr<IDecodeStream> stream;
        void step_into(int64_t token_id, std::string& out) { stream->step_into(token_id, out); }
        void flush_into(std::string& out) { stream->flush_into(out); }
    };
    auto make_decode_ops = [&adapter]() {
        return AdapterDecodeOps{adapter.make_decode_stream(/*skip_special=*/true)};
    };

    auto run_completion = [&server, &backend, default_stop_ids, encode_prompt,
                           make_decode_ops, is_stop_tok](
                              const CompletionRequest& req,
                              const HttpServer::StreamCallback& on_delta) -> GenerationResult {
        return run_completion_shared(server, backend, default_stop_ids, encode_prompt,
                                     make_decode_ops, is_stop_tok, req, on_delta);
    };

    auto run_chat = [&server, &backend, &adapter, default_stop_ids, is_stop_tok, vocab_size](
                        const ChatCompletionRequest& req,
                        const HttpServer::ChatFullStreamCallback& on_event) -> GenerationResult {
        static std::atomic<uint64_t> s_adapter_call_group_seq{1};
        const auto req_t0 = std::chrono::steady_clock::now();

        std::vector<ToolDefinition> filtered_tools;
        const std::vector<ToolDefinition>& active_tools =
            resolve_active_tools(req, filtered_tools);
        const std::string_view effective_effort = adapter.resolve_reasoning_effort(req);

        std::vector<MultimodalImageInput> mm_images;
        std::vector<size_t> image_token_counts;
        auto decode_one_chat_image = [&](const ChatImageInput& img) {
            RgbImage rgb{};
            std::string img_err;
            if (!img.raw_bytes.empty()) {
                if (!decode_image_bytes(img.raw_bytes, rgb, &img_err)) {
                    throw std::invalid_argument("failed to decode request image bytes: " + img_err);
                }
            } else if (!img.url.empty()) {
                if (img.url.rfind("data:", 0) == 0) {
                    std::string mime;
                    std::vector<uint8_t> raw;
                    if (!decode_base64_data_uri(img.url, mime, raw, &img_err)) {
                        throw std::invalid_argument("failed to decode image data URI: " + img_err);
                    }
                    if (!decode_image_bytes(raw, rgb, &img_err)) {
                        throw std::invalid_argument("failed to decode image bytes from data URI: " + img_err);
                    }
                } else {
                    if (!decode_image_file(img.url, rgb, &img_err)) {
                        throw std::invalid_argument("failed to decode image file '" + img.url + "': " + img_err);
                    }
                }
            } else {
                throw std::invalid_argument("chat image input is empty");
            }
            Hy41PreprocessedImage prep{};
            if (!hy41_preprocess_image(rgb, prep, Hy41ImagePreprocessConfig{}, &img_err)) {
                throw std::invalid_argument("failed to preprocess chat image: " + img_err);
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
        };

        for (const auto& msg : req.messages) {
            const bool is_sys = (msg.role == "system");
            if (!msg.parts.empty()) {
                for (const auto& part : msg.parts) {
                    if (part.kind == ChatContentPart::Kind::Image) {
                        if (is_sys) {
                            throw std::invalid_argument("System message cannot contain images.");
                        }
                        if (part.image_index >= msg.images.size()) {
                            throw std::invalid_argument("chat image part index out of range");
                        }
                        decode_one_chat_image(msg.images[part.image_index]);
                    }
                }
            } else if (!msg.images.empty()) {
                if (is_sys) {
                    throw std::invalid_argument("System message cannot contain images.");
                }
                for (const auto& img : msg.images) {
                    decode_one_chat_image(img);
                }
            }
        }

        const auto tok_t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> prompt_ids;
        if (!image_token_counts.empty()) {
            adapter.encode_chat_request(req, image_token_counts, prompt_ids, vocab_size);
        } else {
            adapter.encode_chat_request(req, prompt_ids, vocab_size);
        }
        const double tokenize_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tok_t0)
                .count();
        check_serve_prompt(backend, req, prompt_ids.size(), tokenize_ms);
        GenerationRequest greq = build_generation_request(
            std::move(prompt_ids), default_stop_ids, req.max_tokens, req.sampling, backend,
            req.is_cancelled);
        greq.images = std::move(mm_images);

        const uint64_t call_group_id =
            s_adapter_call_group_seq.fetch_add(1, std::memory_order_relaxed);
        auto parser =
            adapter.make_chat_stream_parser(active_tools, effective_effort, call_group_id);
        StopStringFilter content_filter(req.sampling.stop);
        std::string filtered_content;
        filtered_content.reserve(std::min<size_t>(req.max_tokens * 4 + 32, 8192));
        bool client_abort = false;
        bool parser_flushed = false;
        LastTokenRing last_ids;

        auto emit_content = [&](std::string_view chunk) -> bool {
            filtered_content.append(chunk);
            if (on_event && !on_event(ChatStreamEvent{.content_delta = chunk})) {
                client_abort = true;
                return false;
            }
            return true;
        };
        auto on_parser_event = [&](const ChatStreamEvent& ev) -> bool {
            if (ev.tool_call != nullptr) {
                if (!content_filter.flush(emit_content)) {
                    return false;
                }
                if (on_event && !on_event(ev)) {
                    client_abort = true;
                    return false;
                }
                return true;
            }
            if (!ev.reasoning_delta.empty()) {
                if (on_event && !on_event(ev)) {
                    client_abort = true;
                    return false;
                }
            }
            if (!ev.content_delta.empty()) {
                return content_filter.push(ev.content_delta, emit_content);
            }
            return true;
        };

        std::chrono::steady_clock::time_point first_tok_t{};
        bool saw_first_tok = false;
        GenerationSummary sum{};
        if (req.is_cancelled && req.is_cancelled()) {
            client_abort = true;
            sum.prompt_tokens = greq.prompt_ids.size();
            sum.finish_reason = "cancelled";
        } else {
            sum = generate_for_server(
                backend, greq, req.progress,
                [&](const GenerationToken& tok) -> bool {
                    if (!saw_first_tok) {
                        saw_first_tok = true;
                        first_tok_t = std::chrono::steady_clock::now();
                    }
                    if (req.is_cancelled && req.is_cancelled()) {
                        client_abort = true;
                        return false;
                    }
                    if (!req.progress) last_ids.push(tok.token_id);
                    if (is_stop_tok(tok)) {
                        if (!parser_flushed) {
                            parser_flushed = true;
                            parser->flush(on_parser_event);
                        }
                        return true;
                    }
                    return parser->push_token(tok.token_id, on_parser_event);
                }, req.on_generated_token);
        }
        if (sum.finish_reason == "cancelled" && !content_filter.stopped()) client_abort = true;
        if (!client_abort && !content_filter.stopped()) {
            if (!parser_flushed) {
                parser_flushed = true;
                parser->flush(on_parser_event);
            }
            content_filter.flush(emit_content);
        }

        return finalize_chat_generation_result(
            server, req, active_tools.size(), effective_effort, sum,
            std::move(filtered_content), parser->reasoning_text(), parser->tool_calls(),
            content_filter.stopped(), parser->tool_parse_failures(),
            parser->has_unclosed_tool_call(), client_abort, last_ids,
            req_t0, saw_first_tok, first_tok_t, tokenize_ms);
    };

    register_chat_and_completion_routes(server, std::move(run_completion), std::move(run_chat));
}

inline std::string format_server_listening_json(std::string_view host,
                                                uint16_t port,
                                                bool dry_run,
                                                bool tokenizer_loaded,
                                                size_t mtp_depth,
                                                size_t max_batch_size,
                                                size_t max_connections,
                                                bool auth_enabled,
                                                std::string_view cors_origin,
                                                std::string_view ts = {},
                                                bool enable_mixed_batch = true,
                                                size_t max_prefill_chunk = 4096,
                                                size_t decode_grace_steps = 2,
                                                bool prewarm_small_graphs = true,
                                                bool enable_tree_mtp = true,
                                                bool enable_mixed_mtp = true,
                                                bool enable_tool_spec = true,
                                                bool dflash_enabled = false,
                                                size_t dflash_block_size = 8,
                                                std::optional<double> startup_ms = std::nullopt,
                                                std::string_view architecture = {},
                                                std::string_view tokenizer_name = {}) {
    std::string owned_ts;
    if (ts.empty()) {
        owned_ts = format_log_timestamp_iso8601();
        ts = owned_ts;
    }
    std::string line;
    line.reserve(512);
    line.append("{\"ts\":\"");
    json_escape_log_into(line, ts);
    line.append("\",\"level\":\"info\",\"event\":\"server_listening\",\"host\":\"");
    json_escape_log_into(line, host);
    line.append("\",\"port\":");
    line.append(std::to_string(port));
    line.append(",\"mode\":\"");
    line.append(dry_run ? "dry-run" : "cuda");
    if (!architecture.empty()) {
        line.append("\",\"arch\":\"");
        json_escape_log_into(line, architecture);
    }
    line.append("\",\"tokenizer\":\"");
    json_escape_log_into(line, !tokenizer_name.empty()
                                   ? tokenizer_name
                                   : (tokenizer_loaded ? std::string_view("qwen4-bpe")
                                                       : std::string_view("byte-fallback")));
    line.append("\",\"mtp_depth\":");
    line.append(std::to_string(mtp_depth));
    line.append(",\"max_batch_size\":");
    line.append(std::to_string(max_batch_size));
    line.append(",\"enable_mixed_batch\":");
    line.append(enable_mixed_batch ? "true" : "false");
    line.append(",\"max_prefill_chunk\":");
    line.append(std::to_string(max_prefill_chunk));
    line.append(",\"decode_grace_steps\":");
    line.append(std::to_string(decode_grace_steps));
    line.append(",\"prewarm_small_graphs\":");
    line.append(prewarm_small_graphs ? "true" : "false");
    line.append(",\"enable_tree_mtp\":");
    line.append(enable_tree_mtp ? "true" : "false");
    line.append(",\"enable_mixed_mtp\":");
    line.append(enable_mixed_mtp ? "true" : "false");
    line.append(",\"enable_tool_spec\":");
    line.append(enable_tool_spec ? "true" : "false");
    if (dflash_enabled) {
        line.append(",\"dflash_model\":\"DFlash2\",\"dflash_block_size\":");
        line.append(std::to_string(dflash_block_size));
    }
    if (startup_ms.has_value() && std::isfinite(*startup_ms)) {
        char ms_buf[32];
        const int n = std::snprintf(ms_buf, sizeof(ms_buf), "%.1f", *startup_ms);
        line.append(",\"startup_ms\":");
        if (n > 0) {
            line.append(ms_buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(ms_buf) - 1))));
        } else {
            line.append("0.0");
        }
    }
    line.append(",\"max_connections\":");
    line.append(std::to_string(max_connections));
    line.append(",\"auth\":\"");
    line.append(auth_enabled ? "bearer" : "disabled");
    line.append("\",\"cors_origin\":\"");
    json_escape_log_into(line, cors_origin.empty() ? std::string_view("disabled") : cors_origin);
    line.append("\",\"log_format\":\"json\"}");
    return line;
}

} // namespace q4::engine::serve

#ifndef Q4_SERVE_NO_MAIN
int main(int argc, char** argv) {
    using namespace q4::engine;
    // Install SIGINT/SIGTERM/SIGPIPE handlers before model loading so early signals exit cleanly.
    cli_common::install_signal_handlers();
    cli_common::register_builtin_backends();

    serve::ServeOptions opts;
    std::string err;
    if (!serve::parse_serve_args(argc, argv, opts, err)) {
        std::cerr << "q4_serve error: " << err << "\n";
        serve::print_usage(std::cerr);
        return 2;
    }
    if (opts.help) {
        serve::print_usage(std::cout);
        return 0;
    }

    // Resolve Q4_LOG_FORMAT before emitting any lifecycle logs (CLI --log-format takes precedence).
    if (!opts.log_format_from_cli) {
        if (const char* env_log_fmt = std::getenv("Q4_LOG_FORMAT");
            env_log_fmt != nullptr && env_log_fmt[0] != '\0') {
            if (!parse_log_format(env_log_fmt, opts.log_format)) {
                std::cerr << "q4_serve error: invalid Q4_LOG_FORMAT: " << env_log_fmt
                          << " (expected 'text' or 'json')\n";
                return 2;
            }
        }
    }

    auto emit_lifecycle = [&](FILE* stream, std::string_view level, std::string_view event,
                              std::string_view msg, std::string_view err_type = {}) {
        const auto safe_message = cli_common::redact_paths(
            msg, {opts.model_dir, opts.dflash_model_dir, opts.index_path});
        if (opts.log_format == LogFormat::Json) {
            LogRecord rec{};
            rec.level = level;
            rec.event = event;
            rec.error_type = err_type;
            rec.message = safe_message;
            write_log_line(stream, format_log_json(rec));
        } else if (stream == stderr) {
            std::cerr << safe_message << "\n";
        } else {
            std::cout << safe_message << std::endl;
        }
    };

    // Validate and resolve all environment variables upfront via emit_lifecycle.
    if (!opts.gpu_mem_util_from_cli) {
        if (const char* env_util = std::getenv("Q4_GPU_MEMORY_UTILIZATION");
            env_util != nullptr && env_util[0] != '\0') {
            double u = 0.0;
            if (!cli_common::parse_double_arg(env_util, u, err, "Q4_GPU_MEMORY_UTILIZATION",
                                              /*allow_negative=*/false) ||
                u < 0.10 || u > 0.98) {
                emit_lifecycle(
                    stderr, "error", "startup_error",
                    std::string("q4_serve error: Q4_GPU_MEMORY_UTILIZATION must be in [0.10, 0.98]: ") +
                        env_util,
                    "invalid_config");
                return 2;
            }
            opts.gpu_memory_utilization = u;
        }
    }
    if (!opts.kv_tier.l2_kv_cache_gb_from_cli) {
        if (const char* env_l2 = std::getenv("Q4_L2_KV_CACHE_GB");
            env_l2 != nullptr && env_l2[0] != '\0') {
            double gb = 0.0;
            if (!cli_common::parse_double_arg(env_l2, gb, err, "Q4_L2_KV_CACHE_GB",
                                              /*allow_negative=*/false) ||
                gb < 0.0 || gb > 1024.0) {
                emit_lifecycle(
                    stderr, "error", "startup_error",
                    std::string("q4_serve error: Q4_L2_KV_CACHE_GB must be in [0.0, 1024.0]: ") +
                        env_l2,
                    "invalid_config");
                return 2;
            }
            opts.kv_tier.l2_kv_cache_gb = gb;
        }
    }
    if (!opts.cors_origin_from_cli) {
        if (const char* env_cors = std::getenv("Q4_CORS_ORIGIN");
            env_cors != nullptr && env_cors[0] != '\0') {
            const std::string_view sv(env_cors);
            if (sv.find('\r') != std::string_view::npos ||
                sv.find('\n') != std::string_view::npos) {
                emit_lifecycle(
                    stderr, "error", "startup_error",
                    "q4_serve error: Q4_CORS_ORIGIN must not contain CR or LF characters",
                    "invalid_config");
                return 2;
            }
            opts.cors_origin = std::string(sv);
        }
    }
    if (!opts.api_key_from_cli) {
        if (const char* env_key = std::getenv("Q4_API_KEY");
            env_key != nullptr && env_key[0] != '\0') {
            opts.api_key = env_key;
        }
    }
    if (!opts.host_from_cli) {
        if (const char* env_host = std::getenv("Q4_HOST");
            env_host != nullptr && env_host[0] != '\0') {
            const std::string_view sv(env_host);
            if (sv.find('\r') == std::string_view::npos &&
                sv.find('\n') == std::string_view::npos) {
                opts.host = std::string(sv);
            }
        }
    }
    if (!opts.port_from_cli) {
        if (const char* env_port = std::getenv("Q4_PORT");
            env_port != nullptr && env_port[0] != '\0') {
            size_t p = 0;
            std::string port_err;
            if (cli_common::parse_size_arg(env_port, p, port_err, "Q4_PORT") && p <= 65535) {
                opts.port = static_cast<uint16_t>(p);
            }
        }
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

    if (!opts.dry_run && opts.model_dir.empty()) {
        emit_lifecycle(stderr, "error", "startup_error",
                       "q4_serve error: missing model directory: pass --model <dir> or set Q4_MODEL_DIR",
                       "invalid_config");
        return 2;
    }

    if (const int sig = cli_common::received_signal(); sig != 0) {
        emit_lifecycle(stdout, "info", "server_stopped",
                       "q4_serve interrupted by signal " + std::to_string(sig) + " before startup.");
        return 0;
    }

    StartupTimer startup_timer;
    ColdStartProfile startup_profile{};
    std::string spec_warn;
    const ModelSpec spec = resolve_model_spec(opts.model_dir, opts.architecture, &spec_warn);
    startup_profile.config_ms = startup_timer.lap_ms();
    if (dflash_model_from_env &&
        (spec.arch == ModelArchitecture::Hy41Flash ||
         spec.arch == ModelArchitecture::MuseGlimmer)) {
        // Do not inherit Q4_DFLASH_MODEL_DIR into Hy4.1 or Muse unless explicitly passed.
        opts.dflash_model_dir.clear();
        opts.dflash_model_dir_explicit = false;
    }
    if (!spec_warn.empty()) {
        emit_lifecycle(stderr, "warn", "config_warning",
                       "q4_serve warning: " + spec_warn);
    }
    if (opts.kv_cache_dtype_explicit && opts.kv_cache_dtype == "fp8" &&
        spec.arch != ModelArchitecture::Hy41Flash) {
        emit_lifecycle(stderr, "error", "startup_error",
                       "q4_serve error: --kv-cache-dtype must be bf16 or nvfp4 (got fp8)",
                       "invalid_config");
        return 2;
    }

    // Hy4.1 并发服务默认收紧混排预填充块大小并增加解码步间隔，防止长预填充阻塞活跃解码；
    // 单请求无解码竞争时仍按安全分块上限（1536）全速执行。
    if (spec.arch == ModelArchitecture::Hy41Flash) {
        if (!opts.max_prefill_chunk_with_decode_explicit) {
            opts.max_prefill_chunk_with_decode = 512;
        }
        if (!opts.decode_steps_per_prefill_explicit) {
            opts.decode_steps_per_prefill = 3;
        }
    }

    const std::string resolved_model_id = opts.model_id.empty()
                                              ? std::string(cli_common::format_model_budget_label(spec))
                                              : opts.model_id;

    BackendConfig bcfg{};
    bcfg.model_dir = opts.model_dir;
    bcfg.index_path = opts.index_path;
    bcfg.model_id = resolved_model_id;
    bcfg.architecture = opts.architecture;
    if (opts.kv_cache_dtype_explicit) {
        bcfg.kv_cache_dtype = opts.kv_cache_dtype;
    }
    bcfg.dry_run = opts.dry_run;
    bcfg.mtp_depth = opts.mtp_depth;
    bcfg.dflash_model_dir = opts.dflash_model_dir;
    bcfg.dflash_block_size = opts.dflash_block_size;
    bcfg.max_batch_size = opts.max_batch_size;
    bcfg.max_kv_pages = opts.max_kv_pages;
    bcfg.max_kv_pages_explicit = opts.max_kv_pages_explicit;
    bcfg.gpu_memory_utilization = opts.gpu_memory_utilization;
    bcfg.enable_mixed_batch = opts.enable_mixed_batch;
    bcfg.enable_tree_mtp = opts.enable_tree_mtp;
    bcfg.enable_mixed_mtp = opts.enable_mixed_mtp;
    bcfg.enable_tool_spec = opts.enable_tool_spec;
    bcfg.max_prefill_chunk = opts.max_prefill_chunk;
    bcfg.decode_recent_grace_steps = opts.decode_recent_grace_steps;
    bcfg.prewarm_small_graphs = opts.prewarm_small_graphs;
    bcfg.max_prefill_chunk_with_decode = opts.max_prefill_chunk_with_decode;
    bcfg.decode_steps_per_prefill_chunk = opts.decode_steps_per_prefill;
    bcfg.short_prefill_fast_tokens = opts.short_prefill_fast_tokens;
    bcfg.short_prefill_first = opts.short_prefill_first;
    bcfg.force_ple_on_cpu = opts.force_ple_on_cpu;
    bcfg.enable_lpm_admission = opts.enable_lpm_admission;
    bcfg.prefix_coalesce_min_tokens = opts.prefix_coalesce_min_tokens;
    bcfg.kv_admission_watermark = opts.kv_admission_watermark;
    bcfg.max_resident_states = opts.max_resident_states;
    if (opts.max_batch_size >= 64 && !opts.max_resident_states_explicit) {
        const size_t min_resident_states =
            opts.max_batch_size <= std::numeric_limits<size_t>::max() - 2
                ? (opts.max_batch_size + 2)
                : std::numeric_limits<size_t>::max();
        bcfg.max_resident_states = std::max(opts.max_resident_states, min_resident_states);
    }
    bcfg.scratch_arena_bytes = opts.scratch_bytes;
    cli_common::copy_kv_tier_cli_options(bcfg.kv_tier, opts.kv_tier);
    apply_kv_model_revision_from_env(bcfg.kv_tier);

    SamplingParams defaults;
    std::string gen_cfg_err;
    if (!opts.model_dir.empty() &&
        !load_generation_config_sampling(opts.model_dir, defaults, &gen_cfg_err) &&
        !gen_cfg_err.empty()) {
        emit_lifecycle(stderr, "warn", "config_warning",
                       "q4_serve warning: " + gen_cfg_err + "; using fallback default sampling");
    }
    if (opts.default_temperature.has_value()) {
        defaults.temperature = *opts.default_temperature;
    }

    const auto admin_key = serve::runtime_env("Q4_ADMIN_KEY");
    std::optional<serve::RuntimeFile> runtime_file;
    int trace_fd = -1;
    try {
        if (!admin_key.empty() && (admin_key == opts.api_key ||
                                   admin_key.find_first_of(" \t\r\n") != std::string::npos)) {
            throw std::invalid_argument("Q4_ADMIN_KEY must be separate from the API key without whitespace");
        }
        trace_fd = serve::request_trace_fd(bcfg, !admin_key.empty());
        runtime_file.emplace(serve::runtime_env("Q4_RUNTIME_CONFIG"), bcfg, spec);
        if (spec.arch == ModelArchitecture::MuseGlimmer && !opts.watermark_explicit) {
            // Preserve Muse's on-demand allocation until admission control is requested.
            bcfg.kv_admission_watermark = 0;
        }
        serve::RuntimeConfig initial{
            bcfg, defaults, opts.log_format,
            HttpRuntimeOptions{opts.cors_origin, opts.max_body_bytes, opts.read_timeout_ms,
                               opts.write_timeout_ms, opts.shutdown_timeout_ms}};
        initial.patch(runtime_file->settings(), spec.arch);
        bcfg = std::move(initial.backend);
        defaults = std::move(initial.sampling);
        opts.log_format = initial.format;
        opts.cors_origin = std::move(initial.http.cors_origin);
        opts.max_body_bytes = initial.http.max_body_bytes;
        opts.read_timeout_ms = initial.http.read_timeout_ms;
        opts.write_timeout_ms = initial.http.write_timeout_ms;
        opts.shutdown_timeout_ms = initial.http.shutdown_timeout_ms;
        opts.max_batch_size = bcfg.max_batch_size;
        opts.max_prefill_chunk = bcfg.max_prefill_chunk;
        opts.max_prefill_chunk_with_decode = bcfg.max_prefill_chunk_with_decode;
        opts.decode_steps_per_prefill = bcfg.decode_steps_per_prefill_chunk;
        opts.decode_recent_grace_steps = bcfg.decode_recent_grace_steps;
        opts.short_prefill_fast_tokens = bcfg.short_prefill_fast_tokens;
        opts.short_prefill_first = bcfg.short_prefill_first;
        opts.enable_mixed_batch = bcfg.enable_mixed_batch;
        opts.prewarm_small_graphs = bcfg.prewarm_small_graphs;
        opts.enable_lpm_admission = bcfg.enable_lpm_admission;
        opts.prefix_coalesce_min_tokens = bcfg.prefix_coalesce_min_tokens;
        opts.enable_tree_mtp = bcfg.enable_tree_mtp;
        opts.enable_mixed_mtp = bcfg.enable_mixed_mtp;
        opts.enable_tool_spec = bcfg.enable_tool_spec;
        opts.max_resident_states = bcfg.max_resident_states;
        opts.scratch_bytes = bcfg.scratch_arena_bytes;
        opts.dflash_block_size = bcfg.dflash_block_size;
        opts.kv_admission_watermark = bcfg.kv_admission_watermark;
        opts.gpu_memory_utilization = bcfg.gpu_memory_utilization;
        if (!admin_key.empty() || runtime_file->settings().contains("kv_admission_watermark") ||
            (spec.arch == ModelArchitecture::MuseGlimmer && opts.watermark_explicit)) {
            bcfg.live_watermark = std::make_shared<std::atomic<double>>(bcfg.kv_admission_watermark);
        }
    } catch (const std::exception& ex) {
        emit_lifecycle(stderr, "error", "startup_error", ex.what(), "invalid_config");
        return 2;
    }

    const std::filesystem::path tok_path =
        opts.model_dir.empty() ? std::filesystem::path{} : resolve_tokenizer_json_path(opts.model_dir);
    const bool tok_exists = !tok_path.empty() && std::filesystem::exists(tok_path);
    const bool use_qwen4_fast_path = (spec.arch == ModelArchitecture::Qwen4Moe);

    std::unique_ptr<Qwen4Tokenizer> tokenizer;
    std::unique_ptr<IChatTokenizerAdapter> chat_adapter;
    std::string tok_error;
    double tok_load_ms = 0.0;
    std::thread tok_thread;
    if (tok_exists) {
        startup_profile.parallel_tokenizer = true;
        tok_thread = std::thread(
            [use_qwen4_fast_path, &spec, &opts, &tok_path, &tokenizer, &chat_adapter, &tok_error,
             &tok_load_ms]() {
                StartupTimer t;
                try {
                    if (use_qwen4_fast_path) {
                        tokenizer = std::make_unique<Qwen4Tokenizer>(
                            Qwen4Tokenizer::from_file(tok_path.string()));
                    } else {
                        chat_adapter = create_chat_adapter(spec, opts.model_dir, &tok_error);
                    }
                } catch (const std::exception& ex) {
                    tok_error = ex.what();
                } catch (...) {
                    tok_error = "unknown exception loading tokenizer";
                }
                tok_load_ms = t.elapsed_ms();
            });
    }

    cli_common::ThreadJoinGuard tok_join_guard{tok_thread};

    StartupTimer backend_timer;
    std::unique_ptr<IEngineBackend> backend;
    try {
        backend = create_engine_backend(bcfg, &err);
    } catch (const std::exception& ex) {
        err = ex.what();
    }
    startup_profile.weights_h2d_ms = backend_timer.elapsed_ms();

    if (tok_thread.joinable()) {
        tok_thread.join();
    }
    startup_profile.tokenizer_ms = tok_load_ms;

    if (!backend) {
        emit_lifecycle(stderr, "error", "startup_error", "q4_serve error: " + err, "backend_error");
        return 1;
    }

    if (const int sig = cli_common::received_signal(); sig != 0) {
        emit_lifecycle(stdout, "info", "server_stopped",
                       "q4_serve interrupted by signal " + std::to_string(sig) + " during startup.");
        return 0;
    }

    const bool tok_loaded =
        use_qwen4_fast_path ? (tokenizer && tokenizer->is_loaded())
                            : (chat_adapter && chat_adapter->is_loaded());
    const std::string_view active_tok_name =
        !tok_loaded ? std::string_view("byte-fallback")
                    : (use_qwen4_fast_path ? std::string_view("qwen4-bpe")
                                           : chat_adapter->adapter_name());

    if (tok_exists) {
        if (tok_loaded) {
            const size_t loaded_vocab =
                use_qwen4_fast_path ? tokenizer->vocab_size() : chat_adapter->vocab_size();
            const size_t loaded_merges =
                use_qwen4_fast_path ? tokenizer->num_merges() : chat_adapter->num_merges();
            char tok_ms_buf[32];
            const int tok_ms_n = std::snprintf(
                tok_ms_buf, sizeof(tok_ms_buf), "%.1f", startup_profile.tokenizer_ms);
            const std::string_view tok_ms_str =
                tok_ms_n > 0
                    ? std::string_view(
                          tok_ms_buf,
                          static_cast<size_t>(std::min<int>(
                              tok_ms_n, static_cast<int>(sizeof(tok_ms_buf) - 1))))
                    : std::string_view("0.0");
            emit_lifecycle(stdout, "info", "tokenizer_loaded",
                           "q4_serve tokenizer loaded (adapter=" + std::string(active_tok_name) +
                               ", vocab=" + std::to_string(loaded_vocab) +
                               ", merges=" + std::to_string(loaded_merges) +
                               ", load_ms=" + std::string(tok_ms_str) + ")");
        } else {
            if (opts.dry_run) {
                emit_lifecycle(stderr, "warn", "tokenizer_fallback",
                               "q4_serve warning: failed to load tokenizer (" + tok_error + "); dry-run falling back to byte encoder");
            } else {
                emit_lifecycle(stderr, "error", "startup_error",
                               "q4_serve error: failed to load tokenizer: " + tok_error,
                               "tokenizer_error");
                return 1;
            }
        }
    } else if (opts.dry_run) {
        emit_lifecycle(stdout, "info", "tokenizer_fallback",
                       opts.model_dir.empty()
                           ? "q4_serve running dry-run without --model; using byte encoder"
                           : "q4_serve tokenizer not found; dry-run falling back to byte encoder");
    } else {
        emit_lifecycle(stderr, "error", "startup_error",
                       "q4_serve error: tokenizer file not found in the model directory",
                       "tokenizer_error");
        return 1;
    }

    HttpServerConfig scfg{};
    scfg.bind_address = opts.host;
    scfg.port = opts.port;
    scfg.model_id = resolved_model_id;
    scfg.api_key = opts.api_key;
    scfg.cors_origin = opts.cors_origin;
    scfg.log_format = opts.log_format;
    scfg.max_concurrent_connections = opts.max_connections;
    scfg.max_body_bytes = opts.max_body_bytes;
    scfg.read_timeout_ms = opts.read_timeout_ms;
    scfg.write_timeout_ms = opts.write_timeout_ms;
    scfg.shutdown_drain_timeout_ms = opts.shutdown_timeout_ms;
    scfg.default_sampling = std::move(defaults);
    if (backend->model_spec().arch == ModelArchitecture::Hy41Flash) {
        scfg.max_model_len = hy41_serving_context_limit(*backend);
    } else if (backend->model_spec().arch == ModelArchitecture::GptOss) {
        scfg.max_model_len = backend->model_spec().max_position_embeddings;
    }
    HttpServer server(scfg);
    if (!admin_key.empty()) {
        auto controller = std::make_shared<serve::RuntimeController>(
            server, *backend, spec, scfg, std::move(*runtime_file));
        server.set_admin_handler(admin_key, [controller](const HttpRequest& req) {
            return controller->handle(req);
        });
    }
    const size_t startup_pages = backend->budget().max_kv_pages;
    wire_serve_handlers(server, *backend);
    if (tok_loaded) {
        if (use_qwen4_fast_path) {
            serve::wire_tokenized_handlers(server, *backend, *tokenizer);
        } else {
            serve::wire_adapter_handlers(server, *backend, *chat_adapter);
        }
    } else {
        serve::wire_production_observability(server, *backend);
    }

    if (!server.start(&err)) {
        emit_lifecycle(stderr, "error", "startup_error",
                       "q4_serve failed to bind " + opts.host + ":" +
                           std::to_string(opts.port) + ": " + err,
                       "bind_error");
        return 1;
    }

    startup_profile.total_ms = startup_timer.elapsed_ms();
    char startup_ms_buf[32];
    const int startup_ms_n = std::snprintf(
        startup_ms_buf, sizeof(startup_ms_buf), "%.1f", startup_profile.total_ms);
    const std::string_view startup_ms_str =
        startup_ms_n > 0
            ? std::string_view(
                  startup_ms_buf,
                  static_cast<size_t>(std::min<int>(
                      startup_ms_n, static_cast<int>(sizeof(startup_ms_buf) - 1))))
            : std::string_view("0.0");

    if (opts.log_format == LogFormat::Json) {
        const std::string line = serve::format_server_listening_json(
            opts.host,
            server.bound_port(),
            opts.dry_run,
            tok_loaded,
            opts.mtp_depth,
            opts.max_batch_size,
            scfg.max_concurrent_connections,
            !scfg.api_key.empty(),
            scfg.cors_origin,
            {},
            opts.enable_mixed_batch,
            opts.max_prefill_chunk,
            opts.decode_recent_grace_steps,
            opts.prewarm_small_graphs,
            opts.enable_tree_mtp,
            opts.enable_mixed_mtp,
            opts.enable_tool_spec,
            !opts.dflash_model_dir.empty(),
            opts.dflash_block_size,
            startup_profile.total_ms,
            model_architecture_name(spec.arch),
            active_tok_name);
        write_log_line(stdout, line);
    } else {
        std::cout << "q4_serve listening on http://" << opts.host << ":" << server.bound_port()
                  << " (mode=" << (opts.dry_run ? "dry-run" : "cuda")
                  << ", arch=" << model_architecture_name(spec.arch)
                  << ", model_id=" << resolved_model_id
                  << ", tokenizer=" << active_tok_name
                  << ", startup_ms=" << startup_ms_str
                  << ", mtp_depth=" << opts.mtp_depth;
        if (!opts.dflash_model_dir.empty()) {
            std::cout << ", dflash_model=DFlash2"
                      << ", dflash_block_size=" << opts.dflash_block_size;
        }
        std::cout << ", max_batch_size=" << opts.max_batch_size
                  << ", gpu_mem_util=" << opts.gpu_memory_utilization
                  << ", kv_pages=" << startup_pages
                  << ", mixed_batch=" << (opts.enable_mixed_batch ? 1 : 0)
                  << ", tree_mtp=" << (opts.enable_tree_mtp ? 1 : 0)
                  << ", mixed_mtp=" << (opts.enable_mixed_mtp ? 1 : 0)
                  << ", tool_spec=" << (opts.enable_tool_spec ? 1 : 0)
                  << ", pf_chunk=" << opts.max_prefill_chunk
                  << ", dec_grace=" << opts.decode_recent_grace_steps
                  << ", prewarm_graphs=" << (opts.prewarm_small_graphs ? 1 : 0)
                  << ", pf_chunk_dec=" << opts.max_prefill_chunk_with_decode
                  << ", dec_per_pf=" << opts.decode_steps_per_prefill
                  << ", srpt=" << (opts.short_prefill_first ? 1 : 0)
                  << ", ple_cpu=" << (opts.force_ple_on_cpu ? 1 : 0)
                  << ", lpm=" << (opts.enable_lpm_admission ? 1 : 0)
                  << ", coal_min=" << opts.prefix_coalesce_min_tokens
                  << ", kv_wm=" << opts.kv_admission_watermark
                  << ", max_connections=" << scfg.max_concurrent_connections
                  << ", auth=" << (scfg.api_key.empty() ? "disabled" : "bearer")
                  << ", cors_origin=" << (scfg.cors_origin.empty() ? "disabled" : scfg.cors_origin)
                  << ", default_temp=" << scfg.default_sampling.temperature
                  << " default_top_p=" << scfg.default_sampling.top_p
                  << " default_top_k=" << scfg.default_sampling.top_k << ")" << std::endl;
    }

    const int stop_sig = cli_common::wait_for_signal();

    opts.log_format = server.log_format();
    emit_lifecycle(stdout, "info", "server_stopping",
                   "q4_serve received signal " + std::to_string(stop_sig) +
                       ", draining in-flight requests...");
    server.stop();
    if (trace_fd >= 0) {
        bool saved = false;
        try {
            saved = serve::save_request_trace(trace_fd, server);
        } catch (const std::exception&) {
            // The managed process can still exit normally if collection failed.
        }
        if (::close(trace_fd) != 0 || !saved) {
            emit_lifecycle(stderr, "warn", "request_trace_error", "Could not save final request metrics");
        }
    }
    emit_lifecycle(stdout, "info", "server_stopped", "q4_serve stopped cleanly.");
    return 0;
}
#endif // Q4_SERVE_NO_MAIN
