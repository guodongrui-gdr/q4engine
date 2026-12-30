#include "engine/apps/common_cli.hpp"

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <poll.h>
#include <unistd.h>

namespace q4::engine::cli_common {

namespace {

volatile std::sig_atomic_t g_signal_received = 0;
int g_signal_wait_fd = -1;
volatile int g_signal_wake_fd = -1;

void handle_app_signal(int sig) noexcept {
    g_signal_received = sig != 0 ? sig : SIGTERM;
    const int fd = g_signal_wake_fd;
    if (fd >= 0) {
        const int saved_errno = errno;
        const unsigned char byte = static_cast<unsigned char>(sig & 0xFF);
        const ssize_t ignored = ::write(fd, &byte, 1);
        (void)ignored;
        errno = saved_errno;
    }
}

void ensure_signal_pipe() noexcept {
    if (g_signal_wait_fd >= 0 && g_signal_wake_fd >= 0) {
        return;
    }
    int fds[2]{-1, -1};
    if (::pipe2(fds, O_NONBLOCK | O_CLOEXEC) == 0) {
        g_signal_wait_fd = fds[0];
        g_signal_wake_fd = fds[1];
    }
}

} // namespace

void install_signal_handlers() noexcept {
    ensure_signal_pipe();
    struct sigaction sa{};
    sa.sa_handler = handle_app_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // Do not set SA_RESTART so blocking syscalls observe signals promptly.
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
}

int received_signal() noexcept {
    return static_cast<int>(g_signal_received);
}

int wait_for_signal() noexcept {
    while (g_signal_received == 0) {
        if (g_signal_wait_fd >= 0) {
            pollfd pfd{};
            pfd.fd = g_signal_wait_fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 250);
            if (pr > 0 && (pfd.revents & POLLIN)) {
                unsigned char buf[16];
                while (::read(g_signal_wait_fd, buf, sizeof(buf)) > 0) {}
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    return static_cast<int>(g_signal_received);
}

bool argv_requests_json(int argc, char** argv) noexcept {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) continue;
        const std::string_view sv(argv[i]);
        if (sv == "--json") {
            return true;
        }
    }
    return false;
}

std::string redact_paths(std::string_view message, std::initializer_list<std::string_view> paths) {
    std::string out;
    const auto word = [](unsigned char c) { return std::isalnum(c) || c == '_'; };
    for (size_t i = 0; i < message.size();) {
        // The index and draft model may both be nested under the model directory.
        size_t length = 0;
        for (const auto path : paths) {
            if (path.size() <= length || path == "." || path == "/") continue;
            if (!message.substr(i).starts_with(path)) continue;
            // A short relative directory name must not mask parts of ordinary words.
            const size_t end = i + path.size();
            if (i && word(path.front()) && word(message[i - 1])) continue;
            if (end < message.size() && word(path.back()) && word(message[end])) continue;
            length = path.size();
        }
        if (length == 0) {
            out.push_back(message[i++]);
        } else {
            out.append("<path>");
            i += length;
        }
    }
    return out;
}

std::string_view format_model_budget_label(const ModelSpec& spec) noexcept {
    if (spec.arch == ModelArchitecture::Qwen4Moe) {
        return "Qwen4-35B-A3B-FP8";
    }
    if (spec.arch == ModelArchitecture::MuseGlimmer) {
        return "Muse-Glimmer-1.5-30B-NVFP4";
    }
    if (spec.arch == ModelArchitecture::Hy41Flash) {
        return "Hy4.1-flash-INT4";
    }
    if (spec.arch == ModelArchitecture::GptOss) {
        return spec.num_hidden_layers == 36 ? "gpt-oss-120b" : "gpt-oss";
    }
    if (!spec.architecture_class.empty()) {
        return spec.architecture_class;
    }
    return model_architecture_name(spec.arch);
}

SplitArg split_cli_arg(const char* raw) noexcept {
    SplitArg out{};
    if (raw == nullptr) {
        return out;
    }
    const std::string_view sv(raw);
    if (sv.size() > 2 && sv[0] == '-' && sv[1] == '-') {
        const size_t eq = sv.find('=');
        if (eq != std::string_view::npos) {
            out.flag = sv.substr(0, eq);
            out.inline_value = raw + eq + 1;
            return out;
        }
    }
    out.flag = sv;
    out.inline_value = nullptr;
    return out;
}

const char* consume_flag_value(const SplitArg& split,
                               int& index,
                               int argc,
                               char** argv,
                               std::string& err) {
    if (split.has_inline_value()) {
        return split.inline_value;
    }
    if (index + 1 >= argc) {
        err = "missing value for " + std::string(split.flag);
        return nullptr;
    }
    return argv[++index];
}

bool reject_inline_value(const SplitArg& split, std::string& err) {
    if (split.has_inline_value()) {
        err = "flag " + std::string(split.flag) + " does not accept a value";
        return false;
    }
    return true;
}

bool parse_size_arg(const char* raw, size_t& out) noexcept {
    if (raw == nullptr || raw[0] == '\0' || raw[0] == '-' || raw[0] == '+' ||
        std::isspace(static_cast<unsigned char>(raw[0]))) {
        return false;
    }
    for (const char* p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return false;
        }
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0') {
        return false;
    }
    if constexpr (sizeof(unsigned long long) > sizeof(size_t)) {
        if (v > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
            return false;
        }
    }
    out = static_cast<size_t>(v);
    return true;
}

bool parse_size_arg(const char* raw, size_t& out, std::string& err, const char* flag) {
    if (!parse_size_arg(raw, out)) {
        err = std::string("invalid or out-of-range unsigned integer for ") + flag + ": '" +
              (raw ? raw : "") + "'";
        return false;
    }
    return true;
}

bool parse_i64_arg(const char* raw, int64_t& out) noexcept {
    if (raw == nullptr || raw[0] == '\0' ||
        std::isspace(static_cast<unsigned char>(raw[0]))) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0') {
        return false;
    }
    if constexpr (sizeof(long long) > sizeof(int64_t)) {
        if (v < static_cast<long long>(std::numeric_limits<int64_t>::min()) ||
            v > static_cast<long long>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
    }
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_i64_arg(const char* raw, int64_t& out, std::string& err, const char* flag) {
    if (!parse_i64_arg(raw, out)) {
        err = std::string("invalid or out-of-range integer for ") + flag + ": '" +
              (raw ? raw : "") + "'";
        return false;
    }
    return true;
}

bool parse_double_arg(const char* raw, double& out, bool allow_negative) noexcept {
    if (raw == nullptr || raw[0] == '\0' ||
        std::isspace(static_cast<unsigned char>(raw[0]))) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(raw, &end);
    if (errno != 0 || end == raw || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    if (!allow_negative && v < 0.0) {
        return false;
    }
    out = v;
    return true;
}

bool parse_double_arg(const char* raw,
                      double& out,
                      std::string& err,
                      const char* flag,
                      bool allow_negative) {
    if (!parse_double_arg(raw, out, allow_negative)) {
        err = std::string(allow_negative ? "invalid or non-finite float for "
                                         : "invalid non-negative float for ") +
              flag + ": '" + (raw ? raw : "") + "'";
        return false;
    }
    return true;
}

bool parse_kv_cache_dtype(std::string_view dt, bool& is_nvfp4, std::string& err) {
    if (dt == "bf16") {
        is_nvfp4 = false;
        return true;
    }
    if (dt == "nvfp4") {
        is_nvfp4 = true;
        return true;
    }
    err = "--kv-cache-dtype must be bf16 or nvfp4 (got " + std::string(dt) + ")";
    return false;
}

KvTierFlagResult apply_kv_tier_cli_flag(const SplitArg& split,
                                        int& index,
                                        int argc,
                                        char** argv,
                                        KvTierCliOptions& opts,
                                        std::string& err) {
    const std::string_view arg = split.flag;
    auto need_val = [&]() -> const char* {
        return consume_flag_value(split, index, argc, argv, err);
    };

    if (arg == "--l2-kv-cache-gb") {
        const char* v = need_val();
        if (!v) return KvTierFlagResult::Error;
        if (!parse_double_arg(v, opts.l2_kv_cache_gb, err, "--l2-kv-cache-gb")) {
            return KvTierFlagResult::Error;
        }
        if (opts.l2_kv_cache_gb < 0.0 || opts.l2_kv_cache_gb > 1024.0) {
            err = std::string("--l2-kv-cache-gb must be in [0.0, 1024.0] (got ") + v + ")";
            return KvTierFlagResult::Error;
        }
        opts.l2_kv_cache_gb_from_cli = true;
        return KvTierFlagResult::Consumed;
    }
    if (arg == "--l2-staging-mb") {
        const char* v = need_val();
        if (!v) return KvTierFlagResult::Error;
        if (!parse_size_arg(v, opts.l2_staging_mb, err, "--l2-staging-mb")) {
            return KvTierFlagResult::Error;
        }
        if (opts.l2_staging_mb < 16 || opts.l2_staging_mb > 4096) {
            err = std::string("--l2-staging-mb must be in [16, 4096] (got ") + v + ")";
            return KvTierFlagResult::Error;
        }
        return KvTierFlagResult::Consumed;
    }
    if (arg == "--l2-write-through") {
        if (!reject_inline_value(split, err)) return KvTierFlagResult::Error;
        opts.l2_write_through = true;
        return KvTierFlagResult::Consumed;
    }
    if (arg == "--no-l2-write-through") {
        if (!reject_inline_value(split, err)) return KvTierFlagResult::Error;
        opts.l2_write_through = false;
        return KvTierFlagResult::Consumed;
    }
    if (arg == "--l4-kv-endpoint") {
        const char* v = need_val();
        if (!v) return KvTierFlagResult::Error;
        const std::string_view sv(v);
        if (sv.empty() || sv.find(':') == std::string_view::npos) {
            err = "--l4-kv-endpoint must be non-empty host:port";
            return KvTierFlagResult::Error;
        }
        opts.l4_kv_endpoint = std::string(sv);
        return KvTierFlagResult::Consumed;
    }
    if (arg == "--l4-bandwidth-mbps") {
        const char* v = need_val();
        if (!v) return KvTierFlagResult::Error;
        if (!parse_double_arg(v, opts.l4_bandwidth_mbps, err, "--l4-bandwidth-mbps")) {
            return KvTierFlagResult::Error;
        }
        if (opts.l4_bandwidth_mbps <= 0.0 || opts.l4_bandwidth_mbps > 100000.0) {
            err = std::string("--l4-bandwidth-mbps must be in (0.0, 100000.0] (got ") + v + ")";
            return KvTierFlagResult::Error;
        }
        return KvTierFlagResult::Consumed;
    }
    return KvTierFlagResult::NotMatched;
}

void copy_kv_tier_cli_options(kv_tier::KvTierConfig& dst, const KvTierCliOptions& src) {
    dst.l2_capacity_gb = src.l2_kv_cache_gb;
    dst.l2_staging_mb = src.l2_staging_mb;
    dst.l2_write_through = src.l2_write_through;
    dst.l4_endpoint = src.l4_kv_endpoint;
    dst.l4_bandwidth_mbps = src.l4_bandwidth_mbps;
}

} // namespace q4::engine::cli_common
