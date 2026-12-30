#pragma once

#include "engine/core/fast_loader.hpp"
#include "engine/core/kv_tier/types.hpp"
#include "engine/core/model_spec.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef Q4_ENGINE_LINK_CUDA
#if __has_include("engine/models/qwen4/backend_register.hpp")
#include "engine/models/qwen4/backend_register.hpp"
#else
namespace q4::engine {
void register_q4_cuda_backend() noexcept;
}
#endif
#if __has_include("engine/models/muse/backend_register.hpp")
#include "engine/models/muse/backend_register.hpp"
#else
namespace q4::engine {
void register_muse_cuda_backend() noexcept;
}
#endif
#if __has_include("engine/models/hy41/backend_register.hpp")
#include "engine/models/hy41/backend_register.hpp"
#else
namespace q4::engine {
void register_hy41_cuda_backend() noexcept;
}
#endif
#if __has_include("engine/models/gptoss/backend_register.hpp")
#include "engine/models/gptoss/backend_register.hpp"
#else
namespace q4::engine {
void register_gptoss_cuda_backend() noexcept;
}
#endif
namespace q4::engine {
class IEngineBackend;
uint64_t get_backend_extra_graph_bucket_hits(const IEngineBackend& backend, size_t bucket)
    __attribute__((weak));
uint64_t get_muse_backend_extra_graph_bucket_hits(const IEngineBackend& backend,
                                                  size_t bucket) noexcept
    __attribute__((weak));
uint64_t get_gptoss_backend_extra_graph_bucket_hits(const IEngineBackend& backend,
                                                    size_t bucket) noexcept
    __attribute__((weak));
std::optional<ColdStartProfile> get_muse_backend_cold_start_profile(
    const IEngineBackend& backend) __attribute__((weak));
std::optional<ColdStartProfile> get_hy41_backend_cold_start_profile(
    const IEngineBackend& backend) __attribute__((weak));
std::optional<ColdStartProfile> get_gptoss_backend_cold_start_profile(
    const IEngineBackend& backend) __attribute__((weak));
} // namespace q4::engine
#else
namespace q4::engine {
class IEngineBackend;
} // namespace q4::engine
#endif

namespace q4::engine::cli_common {

// Register all built-in CUDA model backends linked into this app binary.
// No-op in CPU-only builds (e.g. engine_apps_test).
inline void register_builtin_backends() {
#ifdef Q4_ENGINE_LINK_CUDA
    ::q4::engine::register_q4_cuda_backend();
    ::q4::engine::register_muse_cuda_backend();
    ::q4::engine::register_hy41_cuda_backend();
    ::q4::engine::register_gptoss_cuda_backend();
#endif
}

// Query extended CUDA Graph bucket hits (e.g. B=48/64) from any linked CUDA backend.
inline uint64_t query_extra_graph_bucket_hits(const IEngineBackend& backend, size_t bucket) {
    uint64_t hits = 0;
#ifdef Q4_ENGINE_LINK_CUDA
    if (::q4::engine::get_backend_extra_graph_bucket_hits != nullptr) {
        hits += ::q4::engine::get_backend_extra_graph_bucket_hits(backend, bucket);
    }
    if (::q4::engine::get_muse_backend_extra_graph_bucket_hits != nullptr) {
        hits += ::q4::engine::get_muse_backend_extra_graph_bucket_hits(backend, bucket);
    }
    if (::q4::engine::get_gptoss_backend_extra_graph_bucket_hits != nullptr) {
        hits += ::q4::engine::get_gptoss_backend_extra_graph_bucket_hits(backend, bucket);
    }
#else
    (void)backend;
    (void)bucket;
#endif
    return hits;
}

// Physical AR buckets outside the scheduler's default (padded) bucket list.
struct CompactGraphHits {
    uint64_t b5 = 0;
    uint64_t b7 = 0;

    static CompactGraphHits read(const IEngineBackend& backend) {
        return {query_extra_graph_bucket_hits(backend, 5),
                query_extra_graph_bucket_hits(backend, 7)};
    }

    // Accumulate every physical hit, including smaller groups at the end of a wave.
    // Only the requested width can override the padded bucket in the per-wave row.
    uint64_t accumulate(CompactGraphHits before, CompactGraphHits after, size_t batch) {
        const auto d5 = after.b5 > before.b5 ? after.b5 - before.b5 : 0;
        const auto d7 = after.b7 > before.b7 ? after.b7 - before.b7 : 0;
        b5 += d5;
        b7 += d7;
        return batch == 5 ? d5 : (batch == 7 ? d7 : 0);
    }
};

// Query ColdStartProfile from any linked CUDA backend that exposes one.
inline std::optional<ColdStartProfile> query_cold_start_profile(const IEngineBackend& backend) {
#ifdef Q4_ENGINE_LINK_CUDA
    if (::q4::engine::get_muse_backend_cold_start_profile != nullptr) {
        if (auto cs = ::q4::engine::get_muse_backend_cold_start_profile(backend)) {
            return cs;
        }
    }
    if (::q4::engine::get_hy41_backend_cold_start_profile != nullptr) {
        if (auto cs = ::q4::engine::get_hy41_backend_cold_start_profile(backend)) {
            return cs;
        }
    }
    if (::q4::engine::get_gptoss_backend_cold_start_profile != nullptr) {
        if (auto cs = ::q4::engine::get_gptoss_backend_cold_start_profile(backend)) {
            return cs;
        }
    }
#else
    (void)backend;
#endif
    return std::nullopt;
}

// Unified process-wide SIGINT/SIGTERM/SIGPIPE signal handling across q4_cli, q4_serve, q4_bench.
void install_signal_handlers() noexcept;
int received_signal() noexcept;
// Block cleanly until SIGINT or SIGTERM is received (race-free across all threads via self-pipe).
int wait_for_signal() noexcept;

// Scan argv for "--json" (or "--json=...") prior to full option parsing so parse errors
// can emit structured JSON error envelopes when requested.
bool argv_requests_json(int argc, char** argv) noexcept;

// Hide configured filesystem paths in diagnostics returned by model loaders.
std::string redact_paths(std::string_view message, std::initializer_list<std::string_view> paths);

// Use the architecture label for public metadata and budget headings.
std::string_view format_model_budget_label(const ModelSpec& spec) noexcept;

// Lightweight CLI argument splitting supporting both "--flag value" and "--flag=value".
struct SplitArg {
    std::string_view flag;
    const char* inline_value = nullptr; // non-null iff '=' appeared in "--flag=value"

    bool has_inline_value() const noexcept { return inline_value != nullptr; }
};

// Split a raw argv element: if it starts with "--" and contains '=', splits at the first '='.
// `inline_value` points directly into the NUL-terminated `raw` string.
SplitArg split_cli_arg(const char* raw) noexcept;

// Consume a value for `split.flag`: returns `split.inline_value` if present, otherwise
// advances `index` and returns `argv[index]`. Sets `err` and returns nullptr if missing.
const char* consume_flag_value(const SplitArg& split,
                               int& index,
                               int argc,
                               char** argv,
                               std::string& err);

// Reject an unexpected "=value" attached to a boolean flag (e.g. "--dry-run=1").
bool reject_inline_value(const SplitArg& split, std::string& err);

// Strict unsigned integer parser: rejects nullptr, empty, leading whitespace,
// '+'/'-', any non-ASCII-digit character, and size_t overflow.
bool parse_size_arg(const char* raw, size_t& out) noexcept;
bool parse_size_arg(const char* raw, size_t& out, std::string& err, const char* flag);

// Strict signed 64-bit integer parser: rejects nullptr, empty, leading whitespace,
// trailing garbage, and int64_t overflow.
bool parse_i64_arg(const char* raw, int64_t& out) noexcept;
bool parse_i64_arg(const char* raw, int64_t& out, std::string& err, const char* flag);

// Strict finite floating-point parser: rejects nullptr, empty, leading whitespace,
// trailing garbage, NaN/Inf, range errors, and (when allow_negative == false)
// negative values.
bool parse_double_arg(const char* raw, double& out, bool allow_negative = true) noexcept;
bool parse_double_arg(const char* raw,
                      double& out,
                      std::string& err,
                      const char* flag,
                      bool allow_negative = true);

// Parse --kv-cache-dtype value ("bf16", "fp8", or "nvfp4").
bool parse_kv_cache_dtype(std::string_view dt, bool& is_nvfp4, std::string& err);

// RAII guard joining a std::thread on scope exit if joinable.
class ThreadJoinGuard {
public:
    explicit ThreadJoinGuard(std::thread& thread) noexcept : thread_(thread) {}
    ~ThreadJoinGuard() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    ThreadJoinGuard(const ThreadJoinGuard&) = delete;
    ThreadJoinGuard& operator=(const ThreadJoinGuard&) = delete;

private:
    std::thread& thread_;
};

// Launch `count` worker threads synchronized at a start barrier, invoke `fn(lane_index)`
// concurrently across all lanes, safely join all spawned threads via ThreadJoinGuard even on
// exception, rethrow the first lane exception (if any), and return wall-clock duration in ms.
template <typename Fn>
double run_barrier_wave(size_t count, Fn&& fn) {
    if (count == 0) {
        return 0.0;
    }
    std::vector<std::exception_ptr> errors(count);
    std::mutex bar_mu;
    std::condition_variable bar_cv;
    size_t ready = 0;
    bool go = false;
    std::vector<std::thread> threads;
    threads.reserve(count);

    struct WaveGuard {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& go_flag;
        std::vector<std::thread>& list;
        ~WaveGuard() {
            {
                std::lock_guard<std::mutex> lk(mu);
                go_flag = true;
            }
            cv.notify_all();
            for (auto& th : list) {
                ThreadJoinGuard joiner{th};
            }
        }
    } guard{bar_mu, bar_cv, go, threads};

    for (size_t lane = 0; lane < count; ++lane) {
        threads.emplace_back([&, lane]() {
            {
                std::unique_lock<std::mutex> lk(bar_mu);
                ++ready;
                if (ready == count) {
                    bar_cv.notify_all();
                }
                bar_cv.wait(lk, [&]() { return go; });
            }
            try {
                fn(lane);
            } catch (...) {
                errors[lane] = std::current_exception();
            }
        });
    }

    std::chrono::steady_clock::time_point t0;
    {
        std::unique_lock<std::mutex> lk(bar_mu);
        bar_cv.wait(lk, [&]() { return ready == count; });
        t0 = std::chrono::steady_clock::now();
        go = true;
    }
    bar_cv.notify_all();
    for (auto& th : threads) {
        if (th.joinable()) {
            th.join();
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (const auto& ep : errors) {
        if (ep) {
            std::rethrow_exception(ep);
        }
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Shared CLI options for unified L2/L4 KV-tier flags across q4_cli, q4_serve, and q4_bench.
struct KvTierCliOptions {
    double l2_kv_cache_gb = 0.0;
    bool l2_kv_cache_gb_from_cli = false;
    size_t l2_staging_mb = 256;
    bool l2_write_through = true;
    std::string l4_kv_endpoint;
    double l4_bandwidth_mbps = 100.0;
};

enum class KvTierFlagResult {
    NotMatched,
    Consumed,
    Error,
};

// Parse and validate the 6 shared KV-tier CLI flags (both "--flag value" and "--flag=value"):
//   --l2-kv-cache-gb <float in [0.0, 1024.0]>
//   --l2-staging-mb <N in [16, 4096]>
//   --l2-write-through (后台同步备份到内存缓存)
//   --no-l2-write-through (关闭后台同步备份到内存缓存)
//   --l4-kv-endpoint <host:port>
//   --l4-bandwidth-mbps <float in (0.0, 100000.0]>
// Advances `index` when consuming a separate flag value from `argv`.
KvTierFlagResult apply_kv_tier_cli_flag(const SplitArg& split,
                                        int& index,
                                        int argc,
                                        char** argv,
                                        KvTierCliOptions& opts,
                                        std::string& err);

// Copy validated CLI options into kv_tier::KvTierConfig.
void copy_kv_tier_cli_options(kv_tier::KvTierConfig& dst, const KvTierCliOptions& src);

} // namespace q4::engine::cli_common
