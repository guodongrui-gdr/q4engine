#include "engine/core/server.hpp"
#include "engine/core/http_codec.hpp"
#include "engine/core/json.hpp"
#include "engine/core/request_trace.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace q4::engine {

using namespace http_detail;

namespace {

bool inference_post(const HttpRequest& req) noexcept {
    return req.method == "POST" &&
           (req.path == "/v1/completions" || req.path == "/v1/chat/completions");
}

// Early rejections may have only a partial header. Recognize the two fixed
// inference targets without parsing, copying or retaining the request bytes.
bool inference_target(std::string_view bytes) noexcept {
    for (std::string_view prefix : {"POST /v1/completions", "POST /v1/chat/completions"}) {
        if (bytes.size() > prefix.size() && bytes.starts_with(prefix) &&
            (bytes[prefix.size()] == ' ' || bytes[prefix.size()] == '?')) return true;
    }
    return false;
}

// Use the TCP peer. A client can supply arbitrary forwarding headers.
ClientEndpoint socket_peer(int fd) {
    sockaddr_storage addr{};
    socklen_t len = sizeof(addr);
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return {};
    char ip[INET6_ADDRSTRLEN]{};
    if (addr.ss_family == AF_INET) {
        const auto& v4 = reinterpret_cast<const sockaddr_in&>(addr);
        if (::inet_ntop(AF_INET, &v4.sin_addr, ip, sizeof(ip))) return {ip, ntohs(v4.sin_port)};
    } else if (addr.ss_family == AF_INET6) {
        const auto& v6 = reinterpret_cast<const sockaddr_in6&>(addr);
        if (::inet_ntop(AF_INET6, &v6.sin6_addr, ip, sizeof(ip))) return {ip, ntohs(v6.sin6_port)};
    }
    return {};
}

bool is_loopback(const ClientEndpoint& peer) noexcept {
    return peer.ip == "127.0.0.1" || peer.ip == "::1" || peer.ip == "::ffff:127.0.0.1";
}

LogRecord request_log(const HttpRequest& req, std::string_view id,
                      std::optional<size_t> prompt_tokens = {}) {
    LogRecord rec{};
    rec.req_id = id;
    rec.method = req.method;
    rec.path = req.path;
    rec.peer = req.peer;
    rec.prompt_tokens = prompt_tokens;
    // Retain only the first product and version, omitting comments and device details.
    const auto ua = trim_ows(req.header("user-agent")).substr(0, 128);
    rec.user_agent = ua.substr(0, ua.find_first_not_of(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._+-/"));
    return rec;
}

void log_generation_stats(LogRecord& rec, const GenerationResult& res) {
    rec.prompt_tokens = res.prompt_tokens;
    rec.completion_tokens = res.completion_tokens;
    rec.prefix_matched = res.prefix_matched_tokens;
    rec.finish_reason = res.finish_reason;
    rec.queue_wait_ms = res.queue_wait_ms;
    rec.prefill_recompute_tokens = res.prefill_recompute_tokens;
    rec.tokenize_ms = res.tokenize_ms;
    rec.first_step_ms = res.first_step_ms;
    rec.first_token_callback_ms = res.first_token_callback_ms;
    if (res.completion_tokens > 0 && res.ttft_ms > 0.0) rec.ttft_ms = res.ttft_ms;
    if (res.completion_tokens > 1 && res.tpot_ms > 0.0) rec.decode_tok_s = 1000.0 / res.tpot_ms;
}

struct StreamErrorSlot {
    int status_code = 0;
    const char* status_text = nullptr;
    std::string message;
};

thread_local StreamErrorSlot* g_stream_error_slot = nullptr;

struct ScopedStreamErrorSlot {
    StreamErrorSlot slot;
    StreamErrorSlot* prev;
    ScopedStreamErrorSlot() : prev(g_stream_error_slot) {
        g_stream_error_slot = &slot;
    }
    ~ScopedStreamErrorSlot() {
        g_stream_error_slot = prev;
    }
};

void set_stream_error(int code, const char* status_text, std::string_view msg) {
    if (g_stream_error_slot != nullptr) {
        g_stream_error_slot->status_code = code;
        g_stream_error_slot->status_text = status_text;
        g_stream_error_slot->message.assign(msg.data(), msg.size());
    }
}

void emit_sse_error(SseWriter& sse, std::string_view msg) {
    if (!sse.ok()) return;
    const std::string escaped = json_escape(msg);
    std::string payload;
    payload.reserve(40 + escaped.size());
    payload.append("{\"error\":{\"message\":\"");
    payload.append(escaped);
    payload.append("\",\"code\":500}}");
    if (sse.send_data(payload) && sse.ok()) {
        sse.send_done();
    }
}

struct QueueGuard {
    std::atomic<uint64_t>& queued_counter;
    bool active = false;

    void enter() noexcept {
        if (!active) {
            active = true;
            queued_counter.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void leave() noexcept {
        if (active) {
            active = false;
            queued_counter.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    ~QueueGuard() noexcept { leave(); }
};

struct ActiveGuard {
    std::atomic<uint64_t>& active;
    ~ActiveGuard() noexcept {
        active.fetch_sub(1, std::memory_order_relaxed);
    }
};

enum class ReadStepStatus : uint8_t {
    NeedMore = 0,
    Ready,
    Error,
};

struct ReadStepOutcome {
    ReadStepStatus status = ReadStepStatus::NeedMore;
    int error_code = 400;
    const char* error_text = "Bad Request";
    std::string error_msg;
};

bool send_nonblocking_best_effort(int fd, std::string_view data) noexcept {
    const char* ptr = data.data();
    size_t remaining = data.size();
    while (remaining > 0) {
        const ssize_t n = ::send(fd, ptr, remaining, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        ptr += n;
        remaining -= static_cast<size_t>(n);
    }
    return true;
}

} // namespace

// Per-connection I/O and HTTP/1.1 framing state shared between the epoll reactor
// (idle keep-alive + non-blocking request reading) and worker threads (request execution).
struct HttpServer::ConnState {
    int fd = -1;
    std::string buffer;
    size_t reqs_served = 0;

    bool reading_started = false;
    bool queued_counted = false;
    size_t header_end = std::string::npos;
    HeaderScanResult scan{};
    ChunkedDecoder chunked_decoder{};
    std::string decoded_chunked_body;
    std::chrono::steady_clock::time_point read_start{};
    std::chrono::steady_clock::time_point deadline{};
    bool has_deadline = false;

    HttpRequest req{};
    size_t body_start = 0;
    size_t body_len = 0;
    size_t consumed_bytes = 0;
    bool framing_unambiguous = true;

    void reset_for_next_request() {
        reading_started = false;
        header_end = std::string::npos;
        scan = HeaderScanResult{};
        chunked_decoder.reset();
        decoded_chunked_body.clear();
        has_deadline = false;
        req = HttpRequest{};
        body_start = 0;
        body_len = 0;
        consumed_bytes = 0;
        framing_unambiguous = true;
    }

    ReadStepOutcome advance_parse(size_t prev_buffer_size,
                                  size_t max_header_bytes,
                                  size_t max_body_bytes) {
        ReadStepOutcome out{};
        auto fail = [&](int code, const char* text, std::string msg) {
            out.status = ReadStepStatus::Error;
            out.error_code = code;
            out.error_text = text;
            out.error_msg = std::move(msg);
            return out;
        };

        if (header_end == std::string::npos) {
            const size_t search_from = (prev_buffer_size >= 3) ? (prev_buffer_size - 3) : 0;
            header_end = buffer.find("\r\n\r\n", search_from);
            if (header_end == std::string::npos) {
                if (buffer.size() > max_header_bytes) {
                    return fail(431, "Request Header Fields Too Large", "headers too large");
                }
                return out; // NeedMore
            }
            if (header_end > max_header_bytes) {
                return fail(431, "Request Header Fields Too Large", "headers too large");
            }
            const std::string_view head(buffer.data(), header_end);
            scan = scan_and_validate_headers(head, max_body_bytes);
            if (!scan.ok) {
                return fail(scan.error_status, scan.error_status_text,
                            std::move(scan.error_message));
            }
            if (scan.has_cl && !scan.is_chunked && scan.content_len > 0) {
                const size_t total_expected = header_end + 4 + scan.content_len;
                if (buffer.capacity() < total_expected) {
                    buffer.reserve(total_expected);
                }
            }
        }

        const size_t body_offset = header_end + 4;
        const size_t body_have = buffer.size() - body_offset;
        bool complete = false;

        if (scan.is_chunked) {
            const int rc = chunked_decoder.advance(
                buffer, body_offset, decoded_chunked_body, max_body_bytes, max_header_bytes);
            if (rc == 1) {
                complete = true;
                consumed_bytes = chunked_decoder.pos;
            } else if (rc == -3) {
                return fail(431, "Request Header Fields Too Large", "chunked trailer exceeds limit");
            } else if (rc == -2) {
                return fail(413, "Payload Too Large", "body exceeds limit");
            } else if (rc == -1) {
                return fail(400, "Bad Request", "malformed chunked request body");
            } else {
                // Still awaiting terminator: guard against unbounded chunk framing overhead.
                if (body_have > max_body_bytes + 65536ULL) {
                    return fail(413, "Payload Too Large", "body exceeds limit");
                }
                return out; // NeedMore
            }
        } else if (scan.has_cl) {
            // content_len <= max_body_bytes was already validated in scan_and_validate_headers.
            // Do NOT compare body_have > max_body_bytes so pipelined trailing requests never trigger 413.
            if (body_have < scan.content_len) {
                return out; // NeedMore
            }
            complete = true;
            body_start = body_offset;
            body_len = scan.content_len;
            consumed_bytes = body_offset + scan.content_len;
        } else {
            // RFC 9112 §6.3: request with neither Content-Length nor Transfer-Encoding has 0-length body.
            complete = true;
            body_start = body_offset;
            body_len = 0;
            consumed_bytes = body_offset;
        }

        if (!complete) return out;

        const std::string_view head(buffer.data(), header_end);
        std::string parse_err;
        const int hdr_rc = parse_http_headers_strict(head, req, parse_err);
        if (hdr_rc != 0) {
            return fail(hdr_rc, hdr_rc == 505 ? "HTTP Version Not Supported" : "Bad Request",
                        std::move(parse_err));
        }
        if (scan.is_chunked) {
            req.body = std::move(decoded_chunked_body);
        }
        framing_unambiguous = true;
        out.status = ReadStepStatus::Ready;
        return out;
    }
};

// -----------------------------------------------------------------------------
// HttpServer
// -----------------------------------------------------------------------------

HttpServer::HttpServer(HttpServerConfig config)
    : cfg_(std::move(config)),
      log_format_(cfg_.log_format),
      model_limit_(cfg_.max_model_len),
      max_body_bytes_(cfg_.max_body_bytes),
      read_timeout_ms_(cfg_.read_timeout_ms),
      write_timeout_ms_(cfg_.write_timeout_ms),
      shutdown_drain_timeout_ms_(cfg_.shutdown_drain_timeout_ms),
      start_time_(std::chrono::steady_clock::now()) {
    const uint64_t ts = static_cast<uint64_t>(
        std::chrono::system_clock::now().time_since_epoch().count());
    instance_nonce_ = ts ^ static_cast<uint64_t>(reinterpret_cast<uintptr_t>(this));
}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::set_admin_handler(std::string key, AdminHandler handler) {
    if (is_running() || key.empty() || key == cfg_.api_key ||
        key.find_first_of(" \t\r\n") != std::string::npos) {
        throw std::invalid_argument("Set a separate admin key before starting the server");
    }
    history_ = handler ? std::make_unique<RequestHistory>(cfg_.model_id) : nullptr;
    admin_key_ = std::move(key);
    admin_handler_ = std::move(handler);
}

std::string_view HttpServer::run_id() const noexcept {
    return history_ ? std::string_view(history_->run_id()) : std::string_view{};
}

std::string HttpServer::shutdown_request_snapshot() const {
    return history_ ? history_->shutdown_snapshot() : std::string{};
}

SamplingParams HttpServer::sampling_defaults() const {
    std::lock_guard lock(callback_mutex_);
    return cfg_.default_sampling;
}

void HttpServer::publish_defaults(const SamplingParams& sampling,
                                  LogFormat format,
                                  size_t limit,
                                  const HttpRuntimeOptions* http) {
    {
        std::lock_guard lock(callback_mutex_);
        cfg_.default_sampling.temperature = sampling.temperature;
        cfg_.default_sampling.top_p = sampling.top_p;
        cfg_.default_sampling.top_k = sampling.top_k;
        if (http != nullptr) {
            cfg_.cors_origin = http->cors_origin;
        }
    }
    log_format_.store(format, std::memory_order_relaxed);
    model_limit_.store(limit, std::memory_order_relaxed);
    if (http != nullptr) {
        max_body_bytes_.store(http->max_body_bytes, std::memory_order_relaxed);
        read_timeout_ms_.store(http->read_timeout_ms, std::memory_order_relaxed);
        write_timeout_ms_.store(http->write_timeout_ms, std::memory_order_relaxed);
        shutdown_drain_timeout_ms_.store(http->shutdown_timeout_ms, std::memory_order_relaxed);
    }
}

void HttpServer::with_drained_backend(const std::function<void()>& apply) {
    if (draining_.exchange(true)) throw std::runtime_error("An update is already running");
    struct Resume {
        std::atomic<bool>& flag;
        ~Resume() { flag.store(false); }
    } resume{draining_};
    std::unique_lock lock(backend_access_, std::defer_lock);
    while (!lock.try_lock_for(std::chrono::milliseconds(100))) {
        if (is_shutting_down()) throw std::runtime_error("Shutdown interrupted the update");
    }
    if (is_shutting_down()) throw std::runtime_error("Server is shutting down");
    apply();
}

void HttpServer::set_completion_handler(CompletionHandler handler) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    completion_handler_ = std::move(handler);
}

void HttpServer::set_chat_completion_handler(ChatCompletionHandler handler) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    chat_handler_ = std::move(handler);
}

void HttpServer::set_chat_reasoning_stream_handler(ChatReasoningCompletionHandler handler) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    chat_reasoning_handler_ = std::move(handler);
}

void HttpServer::set_chat_full_stream_handler(ChatFullCompletionHandler handler) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    chat_full_handler_ = std::move(handler);
}

void HttpServer::set_metrics_provider(MetricsProvider provider) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    metrics_provider_ = std::move(provider);
}

void HttpServer::set_health_provider(HealthProvider provider) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    health_provider_ = std::move(provider);
}

void HttpServer::set_ready_provider(HealthProvider provider) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    ready_provider_ = std::move(provider);
}

ServerMetrics HttpServer::metrics_snapshot() const {
    ServerMetrics m{};
    m.requests_total = requests_total_.load(std::memory_order_relaxed);
    m.requests_active = requests_active_.load(std::memory_order_relaxed);
    m.requests_queued = requests_queued_.load(std::memory_order_relaxed);
    m.requests_error = requests_error_.load(std::memory_order_relaxed);
    m.requests_cancelled = requests_cancelled_.load(std::memory_order_relaxed);
    m.requests_rejected_503 = requests_rejected_503_.load(std::memory_order_relaxed);
    m.connections_active = connections_active_.load(std::memory_order_relaxed);
    m.connections_max = cfg_.max_concurrent_connections;
    m.prompt_tokens_total = prompt_tokens_total_.load(std::memory_order_relaxed);
    m.completion_tokens_total = completion_tokens_total_.load(std::memory_order_relaxed);
    const uint64_t pf = prefill_tokens_total_.load(std::memory_order_relaxed);
    const uint64_t dc = decode_tokens_total_.load(std::memory_order_relaxed);
    m.prefill_tokens_total = pf > 0 ? pf : m.prompt_tokens_total;
    m.decode_tokens_total = dc > 0 ? dc : m.completion_tokens_total;
    m.prefix_hit_tokens_total = prefix_hit_tokens_total_.load(std::memory_order_relaxed);
    m.mtp_accepted_tokens_total = mtp_accepted_tokens_total_.load(std::memory_order_relaxed);
    m.mtp_rejected_tokens_total = mtp_rejected_tokens_total_.load(std::memory_order_relaxed);
    m.resident_tail_hits_total = resident_tail_hits_total_.load(std::memory_order_relaxed);
    m.ttft_samples = ttft_samples_.load(std::memory_order_relaxed);
    m.ttft_ms_sum = static_cast<double>(ttft_us_sum_.load(std::memory_order_relaxed)) / 1000.0;
    m.tpot_samples = tpot_samples_.load(std::memory_order_relaxed);
    m.tpot_ms_sum = static_cast<double>(tpot_us_sum_.load(std::memory_order_relaxed)) / 1000.0;
    m.uptime_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
    return m;
}

void HttpServer::record_prefix_hits(uint64_t tokens, uint64_t tail_hits) {
    if (tokens) prefix_hit_tokens_total_.fetch_add(tokens, std::memory_order_relaxed);
    if (tail_hits) resident_tail_hits_total_.fetch_add(tail_hits, std::memory_order_relaxed);
}

void HttpServer::record_mtp_stats(uint64_t accepted, uint64_t rejected) {
    if (accepted) mtp_accepted_tokens_total_.fetch_add(accepted, std::memory_order_relaxed);
    if (rejected) mtp_rejected_tokens_total_.fetch_add(rejected, std::memory_order_relaxed);
}

void HttpServer::record_latency_stats(double ttft_ms, double tpot_ms) {
    if (std::isfinite(ttft_ms) && ttft_ms >= 0.0) {
        ttft_samples_.fetch_add(1, std::memory_order_relaxed);
        ttft_us_sum_.fetch_add(
            static_cast<uint64_t>(std::llround(ttft_ms * 1000.0)), std::memory_order_relaxed);
    }
    if (std::isfinite(tpot_ms) && tpot_ms >= 0.0) {
        tpot_samples_.fetch_add(1, std::memory_order_relaxed);
        tpot_us_sum_.fetch_add(
            static_cast<uint64_t>(std::llround(tpot_ms * 1000.0)), std::memory_order_relaxed);
    }
}

void HttpServer::record_prefill_decode_tokens(uint64_t prefill_tokens, uint64_t decode_tokens) {
    if (prefill_tokens) {
        prefill_tokens_total_.fetch_add(prefill_tokens, std::memory_order_relaxed);
    }
    if (decode_tokens) {
        decode_tokens_total_.fetch_add(decode_tokens, std::memory_order_relaxed);
    }
}

std::string HttpServer::format_metrics_prometheus() const {
    const ServerMetrics m = metrics_snapshot();
    auto append_f64 = [](std::string& dst, double v) {
        char buf[64];
        const double safe_v = std::isfinite(v) ? v : 0.0;
        auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), safe_v, std::chars_format::fixed, 6);
        if (ec == std::errc{}) {
            dst.append(buf, static_cast<size_t>(p - buf));
        } else {
            dst.append("0.000000");
        }
    };

    const uint64_t mtp_total = m.mtp_accepted_tokens_total + m.mtp_rejected_tokens_total;
    const double mtp_accept_rate =
        mtp_total > 0 ? static_cast<double>(m.mtp_accepted_tokens_total) / static_cast<double>(mtp_total)
                      : 0.0;
    const double ttft_ms_avg =
        m.ttft_samples > 0 ? m.ttft_ms_sum / static_cast<double>(m.ttft_samples) : 0.0;
    const double tpot_ms_avg =
        m.tpot_samples > 0 ? m.tpot_ms_sum / static_cast<double>(m.tpot_samples) : 0.0;

    std::string out;
    out.reserve(2560);
    out.append(
        "# HELP q4engine_requests_total Total HTTP requests handled.\n"
        "# TYPE q4engine_requests_total counter\n"
        "q4engine_requests_total ");
    append_u64(out, m.requests_total);
    out.append(
        "\n# HELP q4engine_requests_active Currently active requests.\n"
        "# TYPE q4engine_requests_active gauge\n"
        "q4engine_requests_active ");
    append_u64(out, m.requests_active);
    out.append(
        "\n# HELP q4engine_requests_queued Currently queued requests waiting for dispatch.\n"
        "# TYPE q4engine_requests_queued gauge\n"
        "q4engine_requests_queued ");
    append_u64(out, m.requests_queued);
    out.append(
        "\n# HELP q4engine_requests_error_total Total failed HTTP requests.\n"
        "# TYPE q4engine_requests_error_total counter\n"
        "q4engine_requests_error_total ");
    append_u64(out, m.requests_error);
    out.append(
        "\n# HELP q4engine_requests_cancelled_total Total client-cancelled or shutdown-cancelled requests.\n"
        "# TYPE q4engine_requests_cancelled_total counter\n"
        "q4engine_requests_cancelled_total ");
    append_u64(out, m.requests_cancelled);
    out.append(
        "\n# HELP q4engine_requests_rejected_503_total Total requests rejected with HTTP 503 backpressure.\n"
        "# TYPE q4engine_requests_rejected_503_total counter\n"
        "q4engine_requests_rejected_503_total ");
    append_u64(out, m.requests_rejected_503);
    out.append(
        "\n# HELP q4engine_connections_active Currently open client connections.\n"
        "# TYPE q4engine_connections_active gauge\n"
        "q4engine_connections_active ");
    append_u64(out, m.connections_active);
    out.append(
        "\n# HELP q4engine_connections_max Configured maximum concurrent connections.\n"
        "# TYPE q4engine_connections_max gauge\n"
        "q4engine_connections_max ");
    append_u64(out, m.connections_max);
    out.append(
        "\n# HELP q4engine_prompt_tokens_total Total prompt tokens processed.\n"
        "# TYPE q4engine_prompt_tokens_total counter\n"
        "q4engine_prompt_tokens_total ");
    append_u64(out, m.prompt_tokens_total);
    out.append(
        "\n# HELP q4engine_completion_tokens_total Total completion tokens committed.\n"
        "# TYPE q4engine_completion_tokens_total counter\n"
        "q4engine_completion_tokens_total ");
    append_u64(out, m.completion_tokens_total);
    out.append(
        "\n# HELP q4engine_prefill_tokens_total Total prefill tokens processed.\n"
        "# TYPE q4engine_prefill_tokens_total counter\n"
        "q4engine_prefill_tokens_total ");
    append_u64(out, m.prefill_tokens_total);
    out.append(
        "\n# HELP q4engine_decode_tokens_total Total decode tokens generated.\n"
        "# TYPE q4engine_decode_tokens_total counter\n"
        "q4engine_decode_tokens_total ");
    append_u64(out, m.decode_tokens_total);
    out.append(
        "\n# HELP q4engine_prefix_hit_tokens_total Total tokens reused from prefix/tail cache.\n"
        "# TYPE q4engine_prefix_hit_tokens_total counter\n"
        "q4engine_prefix_hit_tokens_total ");
    append_u64(out, m.prefix_hit_tokens_total);
    out.append(
        "\n# HELP q4engine_resident_tail_hits_total Total exact resident tail cache hits.\n"
        "# TYPE q4engine_resident_tail_hits_total counter\n"
        "q4engine_resident_tail_hits_total ");
    append_u64(out, m.resident_tail_hits_total);
    out.append(
        "\n# HELP q4engine_mtp_accepted_tokens_total Total accepted MTP draft tokens.\n"
        "# TYPE q4engine_mtp_accepted_tokens_total counter\n"
        "q4engine_mtp_accepted_tokens_total ");
    append_u64(out, m.mtp_accepted_tokens_total);
    out.append(
        "\n# HELP q4engine_mtp_rejected_tokens_total Total rejected MTP draft tokens.\n"
        "# TYPE q4engine_mtp_rejected_tokens_total counter\n"
        "q4engine_mtp_rejected_tokens_total ");
    append_u64(out, m.mtp_rejected_tokens_total);
    out.append(
        "\n# HELP q4engine_mtp_accept_rate Ratio of accepted MTP draft tokens to total drafted.\n"
        "# TYPE q4engine_mtp_accept_rate gauge\n"
        "q4engine_mtp_accept_rate ");
    append_f64(out, mtp_accept_rate);
    out.append(
        "\n# HELP q4engine_ttft_seconds_sum Cumulative time-to-first-token in seconds.\n"
        "# TYPE q4engine_ttft_seconds_sum counter\n"
        "q4engine_ttft_seconds_sum ");
    append_f64(out, m.ttft_ms_sum / 1000.0);
    out.append(
        "\n# HELP q4engine_ttft_seconds_count Number of TTFT observations.\n"
        "# TYPE q4engine_ttft_seconds_count counter\n"
        "q4engine_ttft_seconds_count ");
    append_u64(out, m.ttft_samples);
    out.append(
        "\n# HELP q4engine_ttft_ms_avg Mean time-to-first-token in milliseconds.\n"
        "# TYPE q4engine_ttft_ms_avg gauge\n"
        "q4engine_ttft_ms_avg ");
    append_f64(out, ttft_ms_avg);
    out.append(
        "\n# HELP q4engine_tpot_seconds_sum Cumulative time-per-output-token in seconds.\n"
        "# TYPE q4engine_tpot_seconds_sum counter\n"
        "q4engine_tpot_seconds_sum ");
    append_f64(out, m.tpot_ms_sum / 1000.0);
    out.append(
        "\n# HELP q4engine_tpot_seconds_count Number of TPOT observations.\n"
        "# TYPE q4engine_tpot_seconds_count counter\n"
        "q4engine_tpot_seconds_count ");
    append_u64(out, m.tpot_samples);
    out.append(
        "\n# HELP q4engine_tpot_ms_avg Mean time-per-output-token in milliseconds.\n"
        "# TYPE q4engine_tpot_ms_avg gauge\n"
        "q4engine_tpot_ms_avg ");
    append_f64(out, tpot_ms_avg);
    out.append(
        "\n# HELP q4engine_uptime_seconds Server uptime in seconds.\n"
        "# TYPE q4engine_uptime_seconds gauge\n"
        "q4engine_uptime_seconds ");
    append_f64(out, m.uptime_seconds);
    out.push_back('\n');
    return out;
}

bool HttpServer::backend_healthy() const {
    HealthProvider hp;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        hp = health_provider_;
    }
    return !hp || hp();
}

HttpResponse HttpServer::handle_health() const {
    const bool ready = !is_shutting_down() && backend_healthy();
    HttpResponse r;
    r.status_code = ready ? 200 : 503;
    r.status_text = ready ? "OK" : "Service Unavailable";
    r.content_type = "application/json";
    r.body.reserve(80 + cfg_.model_id.size());
    r.body.append(ready ? "{\"status\":\"ok\",\"model\":\""
                        : "{\"status\":\"unavailable\",\"model\":\"");
    json_escape_into(r.body, cfg_.model_id);
    r.body.append(ready ? "\",\"ready\":true}" : "\",\"ready\":false}");
    return r;
}

HttpResponse HttpServer::handle_ready() const {
    HealthProvider rp;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        rp = ready_provider_ ? ready_provider_ : health_provider_;
    }
    const bool shutting_down = shutting_down_.load(std::memory_order_acquire);
    const bool ready = !shutting_down && (rp ? rp() : true);
    HttpResponse r;
    r.status_code = ready ? 200 : 503;
    r.status_text = ready ? "OK" : "Service Unavailable";
    r.content_type = "application/json";
    if (!ready) {
        r.extra_headers.emplace_back(
            "Retry-After", std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
    }
    r.body.reserve(96 + cfg_.model_id.size());
    r.body.append(ready ? "{\"status\":\"ready\",\"model\":\""
                        : "{\"status\":\"not_ready\",\"model\":\"");
    json_escape_into(r.body, cfg_.model_id);
    r.body.append("\",\"ready\":");
    r.body.append(ready ? "true" : "false");
    r.body.append(",\"shutting_down\":");
    r.body.append(shutting_down ? "true" : "false");
    r.body.push_back('}');
    return r;
}

HttpResponse HttpServer::handle_version() const {
    HttpResponse r;
    r.status_code = 200;
    r.status_text = "OK";
    r.content_type = "application/json";
    r.body = "{\"version\":\"q4engine-sm120\"}";
    return r;
}

HttpResponse HttpServer::handle_models() const {
    HttpResponse r;
    r.status_code = 200;
    r.status_text = "OK";
    r.content_type = "application/json";
    if (const size_t limit = model_limit_.load(); limit > 0) {
        r.body = "{\"object\":\"list\",\"data\":[" +
                 build_model_object_json(cfg_.model_id, cfg_.model_id, unix_now(), limit) + "]}";
        return r;
    }
    r.body = "{\"object\":\"list\",\"data\":[" +
             build_model_object_json(cfg_.model_id, cfg_.model_id, unix_now()) + "]}";
    return r;
}

HttpResponse HttpServer::handle_model_by_id(std::string_view id) {
    std::string decoded;
    const bool decoded_ok = percent_decode(id, decoded);
    if (id != cfg_.model_id && !(decoded_ok && decoded == cfg_.model_id)) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        if (decoded_ok) {
            return json_error(404, "Not Found", "model not found: " + decoded);
        }
        return json_error(404, "Not Found", "model not found");
    }
    HttpResponse r;
    r.status_code = 200;
    r.status_text = "OK";
    if (const size_t limit = model_limit_.load(); limit > 0) {
        r.content_type = "application/json";
        r.body = build_model_object_json(cfg_.model_id, cfg_.model_id, unix_now(), limit);
        return r;
    }
    r.content_type = "application/json";
    r.body = build_model_object_json(cfg_.model_id, cfg_.model_id, unix_now());
    return r;
}

HttpResponse HttpServer::handle_options(const HttpRequest& req) const {
    HttpResponse r;
    r.status_code = 204;
    r.status_text = "No Content";
    r.default_cors_wildcard = false;
    bool emit_vary = false;
    const std::string origin = resolve_cors_origin(&req, emit_vary);
    if (!origin.empty()) {
        r.extra_headers.emplace_back("Access-Control-Allow-Origin", origin);
        r.extra_headers.emplace_back("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS");
        r.extra_headers.emplace_back(
            "Access-Control-Allow-Headers", "Content-Type, Authorization, X-Request-Id");
        r.extra_headers.emplace_back("Access-Control-Max-Age", "86400");
    }
    if (emit_vary) {
        r.extra_headers.emplace_back("Vary", "Origin");
    }
    return r;
}

bool HttpServer::is_auth_exempt(const HttpRequest& req) const noexcept {
    if (req.method == "OPTIONS") return true;
    if ((req.path == "/health" || req.path == "/ping" || req.path == "/ready") &&
        (req.method == "GET" || req.method == "HEAD")) {
        return true;
    }
    return false;
}

bool HttpServer::is_authorized(const HttpRequest& req) const noexcept {
    if (cfg_.api_key.empty()) return true;
    const std::string_view auth = req.header("authorization");
    if (auth.size() < 7) return false;
    if (!ascii_iequals(auth.substr(0, 6), "bearer")) return false;
    if (auth[6] != ' ' && auth[6] != '\t') return false;
    std::string_view token = trim_ows(auth.substr(7));
    if (token.empty()) return false;
    return constant_time_equals(token, cfg_.api_key);
}

HttpResponse HttpServer::make_unauthorized_response() const {
    HttpResponse r = json_error(401, "Unauthorized", "invalid or missing API key");
    r.extra_headers.emplace_back("WWW-Authenticate", "Bearer");
    return r;
}

std::string HttpServer::generate_request_id() {
    const uint64_t seq = request_id_seq_.fetch_add(1, std::memory_order_relaxed);
    std::string out;
    out.reserve(32);
    out.append("req-");
    char hex_buf[16];
    const uint32_t nonce32 = static_cast<uint32_t>(instance_nonce_ ^ (instance_nonce_ >> 32));
    auto [p, ec] = std::to_chars(hex_buf, hex_buf + sizeof(hex_buf), nonce32, 16);
    if (ec == std::errc{}) {
        out.append(hex_buf, static_cast<size_t>(p - hex_buf));
    } else {
        out.append("0");
    }
    out.push_back('-');
    append_u64(out, seq);
    return out;
}

std::string HttpServer::resolve_request_id(const HttpRequest& req) {
    const std::string_view hdr = trim_ws(req.header("x-request-id"));
    if (is_valid_request_id(hdr)) {
        return std::string(hdr);
    }
    return generate_request_id();
}

std::string HttpServer::resolve_cors_origin(const HttpRequest* req, bool& emit_vary) const {
    emit_vary = false;
    if (req && req->path.starts_with("/admin/")) return {};
    std::string cors_copy;
    {
        std::lock_guard lock(callback_mutex_);
        cors_copy = cfg_.cors_origin;
    }
    const std::string_view configured = trim_ws(cors_copy);
    if (configured.empty()) {
        return {};
    }
    if (configured == "*") {
        return "*";
    }
    emit_vary = true;
    const std::string_view req_origin = req ? trim_ws(req->header("origin")) : std::string_view{};
    if (configured.find(',') == std::string_view::npos) {
        if (req_origin.empty() || req_origin == configured) {
            return std::string(configured);
        }
        return {};
    }
    if (req_origin.empty()) {
        return {};
    }
    size_t pos = 0;
    while (pos <= configured.size()) {
        const size_t comma = configured.find(',', pos);
        const std::string_view item = trim_ws(comma == std::string_view::npos
                                                  ? configured.substr(pos)
                                                  : configured.substr(pos, comma - pos));
        if (item == "*") {
            emit_vary = false;
            return "*";
        }
        if (!item.empty() && item == req_origin) {
            return std::string(item);
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return {};
}

void HttpServer::finalize_response(const HttpRequest* req,
                                   HttpResponse& resp,
                                   std::string_view request_id) const {
    resp.default_cors_wildcard = false;
    if (!request_id.empty() && !has_header_ci(resp.extra_headers, "x-request-id")) {
        resp.extra_headers.emplace_back("X-Request-Id", std::string(request_id));
    }
    if (!has_header_ci(resp.extra_headers, "access-control-allow-origin")) {
        bool emit_vary = false;
        const std::string origin = resolve_cors_origin(req, emit_vary);
        if (!origin.empty()) {
            resp.extra_headers.emplace_back("Access-Control-Allow-Origin", origin);
            if (!has_header_ci(resp.extra_headers, "access-control-expose-headers")) {
                resp.extra_headers.emplace_back(
                    "Access-Control-Expose-Headers", "X-Request-Id, X-Response-Format-Valid");
            }
        }
        if (emit_vary && !has_header_ci(resp.extra_headers, "vary")) {
            resp.extra_headers.emplace_back("Vary", "Origin");
        }
    }
}

void HttpServer::emit_log(const LogRecord& rec, std::string_view text_fallback) const {
    const bool hide_details = history_ &&
        (rec.event == "handler_error" || rec.event == "connection_error");
    if (log_format() == LogFormat::Json) {
        if (hide_details) {
            auto sanitized = rec;
            sanitized.message = {};
            write_log_line(stderr, format_log_json(sanitized));
        } else {
            write_log_line(stderr, format_log_json(rec));
        }
    } else if (!text_fallback.empty()) {
        write_log_line(stderr, hide_details ? "[http] request handling failed" : text_fallback);
    }
}

HttpResponse HttpServer::handle_metrics() const {
    MetricsProvider mp;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        mp = metrics_provider_;
    }
    HttpResponse r;
    r.status_code = 200;
    r.status_text = "OK";
    r.content_type = "text/plain; version=0.0.4; charset=utf-8";
    r.body = mp ? mp() : format_metrics_prometheus();
    return r;
}

HttpResponse HttpServer::handle_completions_sync(const HttpRequest& req,
                                                 RequestScope& trace,
                                                 void* pre_parsed_json,
                                                 int client_fd,
                                                 std::string_view request_id) {
    CompletionRequest parsed;
    const auto req_t0 = std::chrono::steady_clock::now();
    auto log_sync_cmpl = [&](const HttpResponse& resp,
                             const GenerationResult* res_ptr = nullptr,
                             std::string_view err_type_override = {}) {
        trace.result(resp.status_code, res_ptr);
        if (log_format() != LogFormat::Json) return;
        LogRecord rec = request_log(req, request_id, parsed.log_prompt_tokens);
        rec.level = level_for_status(resp.status_code);
        rec.event = "request";
        rec.status = resp.status_code;
        rec.latency_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0)
                .count();
        rec.stream = false;
        if (res_ptr != nullptr) {
            log_generation_stats(rec, *res_ptr);
        }
        if (!err_type_override.empty()) {
            rec.error_type = err_type_override;
        } else if (resp.status_code >= 400) {
            rec.error_type = default_error_type(resp.status_code);
        }
        emit_log(rec);
    };
    parsed.sampling = sampling_defaults();
    parsed.request_id.assign(request_id.data(), request_id.size());
    std::string err;
    int err_status = 400;
    const bool ok_parse =
        pre_parsed_json != nullptr
            ? parse_completion_root(*static_cast<json::Value*>(pre_parsed_json),
                                    cfg_.model_id, cfg_.max_tokens_limit, parsed, err, &err_status)
            : parse_completion_json(req.body, cfg_.model_id, cfg_.max_tokens_limit, parsed, err,
                                    &err_status);
    if (!ok_parse) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        HttpResponse r = json_error(err_status,
                                    err_status == 422 ? "Unprocessable Entity" : "Bad Request", err);
        log_sync_cmpl(r);
        return r;
    }
    parsed.progress = trace.progress();
    CompletionHandler handler;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        handler = completion_handler_;
    }
    if (!handler) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        HttpResponse r = json_error(503, "Service Unavailable", "completion handler not configured");
        r.extra_headers.emplace_back(
            "Retry-After", std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
        log_sync_cmpl(r);
        return r;
    }
    parsed.is_cancelled = [this, client_fd]() -> bool {
        return force_cancel_.load(std::memory_order_acquire) ||
               (client_fd >= 0 && is_fd_broken(client_fd));
    };
    const auto t0 = std::chrono::steady_clock::now();
    if (parsed.progress) parsed.progress->tokenizing(false, t0);
    GenerationResult res;
    try {
        res = handler(parsed, StreamCallback{});
    } catch (const std::invalid_argument& e) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        auto r = json_error(400, "Bad Request", e.what());
        log_sync_cmpl(r);
        return r;
    } catch (const std::exception& e) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = 500;
        erec.error_type = "server_error";
        erec.message = e.what();
        emit_log(erec, std::string("[http] handler exception: ") + e.what());
        HttpResponse r = json_error(500, "Internal Server Error", e.what());
        log_sync_cmpl(r);
        return r;
    } catch (...) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = 500;
        erec.error_type = "server_error";
        erec.message = "unknown exception";
        emit_log(erec, "[http] handler exception: unknown exception");
        HttpResponse r = json_error(500, "Internal Server Error", "unknown handler exception");
        log_sync_cmpl(r);
        return r;
    }
    const double wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (res.id.empty()) {
        res.id = "cmpl-" + std::to_string(request_seq_.fetch_add(1, std::memory_order_relaxed));
    }
    if (res.created == 0) res.created = unix_now();
    prompt_tokens_total_.fetch_add(res.prompt_tokens, std::memory_order_relaxed);
    completion_tokens_total_.fetch_add(res.completion_tokens, std::memory_order_relaxed);
    if (res.finish_reason == "cancelled") {
        requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
    }
    const double ttft_ms = res.ttft_ms > 0.0 ? res.ttft_ms : wall_ms;
    const double tpot_ms =
        res.tpot_ms > 0.0 ? res.tpot_ms
                          : (res.completion_tokens > 0
                                 ? wall_ms / static_cast<double>(res.completion_tokens)
                                 : -1.0);
    record_latency_stats(ttft_ms, tpot_ms);
    HttpResponse r;
    r.status_code = 200;
    r.status_text = "OK";
    r.content_type = "application/json";
    r.body = build_completion_json(parsed.model, res);
    log_sync_cmpl(r, &res);
    return r;
}

HttpResponse HttpServer::handle_chat_completions_sync(const HttpRequest& req,
                                                      RequestScope& trace,
                                                      void* pre_parsed_json,
                                                      int client_fd,
                                                      std::string_view request_id) {
    ChatCompletionRequest parsed;
    const auto req_t0 = std::chrono::steady_clock::now();
    auto log_sync_chat = [&](const HttpResponse& resp,
                             const GenerationResult* res_ptr = nullptr,
                             std::string_view err_type_override = {}) {
        trace.result(resp.status_code, res_ptr);
        if (log_format() != LogFormat::Json) return;
        LogRecord rec = request_log(req, request_id, parsed.log_prompt_tokens);
        rec.level = level_for_status(resp.status_code);
        rec.event = "request";
        rec.status = resp.status_code;
        rec.latency_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0)
                .count();
        rec.stream = false;
        if (res_ptr != nullptr) {
            log_generation_stats(rec, *res_ptr);
            rec.tool_calls = res_ptr->tool_calls.size();
        }
        if (!err_type_override.empty()) {
            rec.error_type = err_type_override;
        } else if (resp.status_code >= 400) {
            rec.error_type = default_error_type(resp.status_code);
        }
        emit_log(rec);
    };
    parsed.sampling = sampling_defaults();
    parsed.request_id.assign(request_id.data(), request_id.size());
    std::string err;
    int err_status = 400;
    const bool ok_parse =
        pre_parsed_json != nullptr
            ? parse_chat_root(*static_cast<json::Value*>(pre_parsed_json),
                              cfg_.model_id, cfg_.max_tokens_limit, parsed, err, &err_status)
            : parse_chat_json(req.body, cfg_.model_id, cfg_.max_tokens_limit, parsed, err,
                              &err_status);
    if (!ok_parse) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        HttpResponse r = json_error(err_status,
                                    err_status == 422 ? "Unprocessable Entity" : "Bad Request", err);
        log_sync_chat(r);
        return r;
    }
    parsed.progress = trace.progress();
    ChatFullCompletionHandler full_handler;
    ChatReasoningCompletionHandler reasoning_handler;
    ChatCompletionHandler handler;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        full_handler = chat_full_handler_;
        reasoning_handler = chat_reasoning_handler_;
        handler = chat_handler_;
    }
    if (!full_handler && !reasoning_handler && !handler) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        HttpResponse r =
            json_error(503, "Service Unavailable", "chat completion handler not configured");
        r.extra_headers.emplace_back(
            "Retry-After", std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
        log_sync_chat(r);
        return r;
    }
    parsed.is_cancelled = [this, client_fd]() -> bool {
        return force_cancel_.load(std::memory_order_acquire) ||
               (client_fd >= 0 && is_fd_broken(client_fd));
    };
    const auto t0 = std::chrono::steady_clock::now();
    if (parsed.progress) parsed.progress->tokenizing(false, t0);
    GenerationResult res;
    try {
        res = full_handler ? full_handler(parsed, ChatFullStreamCallback{})
                           : (reasoning_handler
                                  ? reasoning_handler(parsed, ReasoningStreamCallback{})
                                  : handler(parsed, StreamCallback{}));
    } catch (const std::invalid_argument& e) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        auto r = json_error(400, "Bad Request", e.what());
        log_sync_chat(r);
        return r;
    } catch (const std::exception& e) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = 500;
        erec.error_type = "server_error";
        erec.message = e.what();
        emit_log(erec, std::string("[http] handler exception: ") + e.what());
        HttpResponse r = json_error(500, "Internal Server Error", e.what());
        log_sync_chat(r);
        return r;
    } catch (...) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = 500;
        erec.error_type = "server_error";
        erec.message = "unknown exception";
        emit_log(erec, "[http] handler exception: unknown exception");
        HttpResponse r = json_error(500, "Internal Server Error", "unknown handler exception");
        log_sync_chat(r);
        return r;
    }
    const double wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (res.id.empty()) {
        res.id = "chatcmpl-" + std::to_string(request_seq_.fetch_add(1, std::memory_order_relaxed));
    }
    if (res.created == 0) res.created = unix_now();
    prompt_tokens_total_.fetch_add(res.prompt_tokens, std::memory_order_relaxed);
    completion_tokens_total_.fetch_add(res.completion_tokens, std::memory_order_relaxed);
    if (res.finish_reason == "cancelled") {
        requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
    }
    const double ttft_ms = res.ttft_ms > 0.0 ? res.ttft_ms : wall_ms;
    const double tpot_ms =
        res.tpot_ms > 0.0 ? res.tpot_ms
                          : (res.completion_tokens > 0
                                 ? wall_ms / static_cast<double>(res.completion_tokens)
                                 : -1.0);
    record_latency_stats(ttft_ms, tpot_ms);
    HttpResponse r;
    r.status_code = 200;
    r.status_text = "OK";
    r.content_type = "application/json";
    if (parsed.response_format.type == "json_object") {
        const bool json_valid = is_valid_json_object(res.text);
        res.response_format_valid = json_valid;
        r.extra_headers.emplace_back("X-Response-Format", "json_object");
        r.extra_headers.emplace_back("X-Response-Format-Valid", json_valid ? "true" : "false");
    }
    r.body = build_chat_json(parsed.model, res);
    log_sync_chat(r, &res);
    return r;
}

void HttpServer::handle_completions_stream(const HttpRequest& req,
                                           RequestScope& trace,
                                           SseWriter& sse,
                                           void* pre_parsed_json,
                                           int client_fd,
                                           std::string_view request_id) {
    CompletionRequest parsed;
    const auto req_t0 = std::chrono::steady_clock::now();
    auto log_stream_cmpl = [&](int status,
                               const GenerationResult* res_ptr = nullptr,
                               std::string_view err_type_override = {},
                               std::string_view level_override = {}) {
        trace.result(status, res_ptr, !err_type_override.empty());
        if (log_format() != LogFormat::Json) return;
        LogRecord rec = request_log(req, request_id, parsed.log_prompt_tokens);
        rec.level = level_override.empty() ? level_for_status(status) : level_override;
        rec.event = "request";
        rec.status = status;
        rec.latency_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0)
                .count();
        rec.stream = true;
        if (res_ptr != nullptr) {
            log_generation_stats(rec, *res_ptr);
        }
        if (!err_type_override.empty()) {
            rec.error_type = err_type_override;
        } else if (status >= 400) {
            rec.error_type = default_error_type(status);
        }
        emit_log(rec);
    };
    parsed.sampling = sampling_defaults();
    parsed.request_id.assign(request_id.data(), request_id.size());
    std::string err;
    int err_status = 400;
    const bool ok_parse =
        pre_parsed_json != nullptr
            ? parse_completion_root(*static_cast<json::Value*>(pre_parsed_json),
                                    cfg_.model_id, cfg_.max_tokens_limit, parsed, err, &err_status)
            : parse_completion_json(req.body, cfg_.model_id, cfg_.max_tokens_limit, parsed, err,
                                    &err_status);
    if (!ok_parse) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        set_stream_error(err_status,
                         err_status == 422 ? "Unprocessable Entity" : "Bad Request", err);
        log_stream_cmpl(err_status);
        return;
    }
    parsed.progress = trace.progress();
    CompletionHandler handler;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        handler = completion_handler_;
    }
    if (!handler) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        set_stream_error(503, "Service Unavailable", "completion handler not configured");
        log_stream_cmpl(503);
        return;
    }
    const std::string id =
        "cmpl-" + std::to_string(request_seq_.fetch_add(1, std::memory_order_relaxed));
    const int64_t created = unix_now();
    const auto t0 = std::chrono::steady_clock::now();
    if (parsed.progress) parsed.progress->tokenizing(true, t0);
    std::chrono::steady_clock::time_point first_tok_t{};
    bool saw_first_tok = false;

    auto last_poll_t = std::make_shared<std::chrono::steady_clock::time_point>(
        std::chrono::steady_clock::now());
    static constexpr auto kStreamPollInterval = std::chrono::milliseconds(25);
    auto poll_disconnected_throttled = [this, client_fd, last_poll_t]() -> bool {
        if (client_fd < 0) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now - *last_poll_t < kStreamPollInterval) return false;
        *last_poll_t = now;
        return is_fd_broken(client_fd);
    };

    parsed.is_cancelled = [this, &sse, poll_disconnected_throttled]() -> bool {
        return !sse.ok() || force_cancel_.load(std::memory_order_acquire) ||
               poll_disconnected_throttled();
    };

    std::string chunk_buf;
    chunk_buf.reserve(512);
    append_completion_chunk_prefix(chunk_buf, id, created, parsed.model);
    const size_t prefix_len = chunk_buf.size();
    auto send_comp_chunk = [&](std::string_view delta, std::string_view finish_reason) -> bool {
        if (!sse.ok() || force_cancel_.load(std::memory_order_acquire)) {
            return false;
        }
        chunk_buf.resize(prefix_len);
        if (!delta.empty()) json_escape_into(chunk_buf, delta);
        if (finish_reason.empty()) {
            chunk_buf.append("\",\"finish_reason\":null}]}");
        } else {
            chunk_buf.append("\",\"finish_reason\":\"");
            json_escape_into(chunk_buf, finish_reason);
            chunk_buf.append("\"}]}");
        }
        return sse.send_data(chunk_buf);
    };

    bool emitted_any = false;
    GenerationResult res;
    try {
        res = handler(parsed, [&](std::string_view delta) -> bool {
            if (!saw_first_tok) {
                saw_first_tok = true;
                first_tok_t = std::chrono::steady_clock::now();
            }
            emitted_any = true;
            return send_comp_chunk(delta, "");
        });
    } catch (const std::exception& e) {
        if (!sse.headers_sent() && dynamic_cast<const std::invalid_argument*>(&e)) {
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            set_stream_error(400, "Bad Request", e.what());
            log_stream_cmpl(400);
            return;
        }
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = sse.headers_sent() ? 200 : 500;
        erec.error_type = "server_error";
        erec.message = e.what();
        emit_log(erec, std::string("[http] /v1/completions stream exception: ") + e.what());
        if (!sse.headers_sent()) {
            set_stream_error(500, "Internal Server Error", e.what());
            log_stream_cmpl(500);
        } else {
            emit_sse_error(sse, e.what());
            log_stream_cmpl(200, nullptr, "server_error", "error");
        }
        return;
    } catch (...) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = sse.headers_sent() ? 200 : 500;
        erec.error_type = "server_error";
        erec.message = "unknown exception";
        emit_log(erec, "[http] /v1/completions stream exception: unknown exception");
        if (!sse.headers_sent()) {
            set_stream_error(500, "Internal Server Error", "unknown handler exception");
            log_stream_cmpl(500);
        } else {
            emit_sse_error(sse, "unknown handler exception");
            log_stream_cmpl(200, nullptr, "server_error", "error");
        }
        return;
    }
    const auto t_end = std::chrono::steady_clock::now();
    const bool cancelled =
        !sse.ok() || res.finish_reason == "cancelled" ||
        force_cancel_.load(std::memory_order_acquire) ||
        (client_fd >= 0 && is_fd_broken(client_fd));
    if (cancelled) {
        requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
    }
    if (sse.ok() && !force_cancel_.load(std::memory_order_acquire)) {
        if (!emitted_any && !res.text.empty()) {
            send_comp_chunk(res.text, "");
        }
        send_comp_chunk("", res.finish_reason.empty() ? std::string_view("stop")
                                                      : std::string_view(res.finish_reason));
        if (parsed.include_usage && sse.ok()) {
            append_usage_chunk_into(chunk_buf, id, "text_completion", created, parsed.model,
                                    res.prompt_tokens, res.completion_tokens);
            sse.send_data(chunk_buf);
        }
        if (sse.ok()) sse.send_done();
    }
    prompt_tokens_total_.fetch_add(res.prompt_tokens, std::memory_order_relaxed);
    completion_tokens_total_.fetch_add(res.completion_tokens, std::memory_order_relaxed);
    const double ttft_ms =
        res.ttft_ms > 0.0
            ? res.ttft_ms
            : std::chrono::duration<double, std::milli>((saw_first_tok ? first_tok_t : t_end) - t0)
                  .count();
    double tpot_ms = -1.0;
    if (res.tpot_ms > 0.0) {
        tpot_ms = res.tpot_ms;
    } else if (res.completion_tokens > 1 && saw_first_tok) {
        tpot_ms = std::chrono::duration<double, std::milli>(t_end - first_tok_t).count() /
                  static_cast<double>(res.completion_tokens - 1);
    } else if (res.completion_tokens == 1) {
        tpot_ms = ttft_ms;
    }
    record_latency_stats(ttft_ms, tpot_ms);
    if (saw_first_tok) {
        res.ttft_ms = ttft_ms;
        res.tpot_ms = tpot_ms;
    }
    const int final_status =
        (!sse.headers_sent() && force_cancel_.load(std::memory_order_acquire)) ? 503 : 200;
    if (cancelled || !sse.ok()) trace.transport_error(false);
    log_stream_cmpl(final_status, &res);
}

void HttpServer::handle_chat_completions_stream(const HttpRequest& req,
                                                RequestScope& trace,
                                                SseWriter& sse,
                                                void* pre_parsed_json,
                                                int client_fd,
                                                std::string_view request_id) {
    ChatCompletionRequest parsed;
    const auto req_t0 = std::chrono::steady_clock::now();
    auto log_stream_chat = [&](int status,
                               const GenerationResult* res_ptr = nullptr,
                               std::string_view err_type_override = {},
                               std::string_view level_override = {}) {
        trace.result(status, res_ptr, !err_type_override.empty());
        if (log_format() != LogFormat::Json) return;
        LogRecord rec = request_log(req, request_id, parsed.log_prompt_tokens);
        rec.level = level_override.empty() ? level_for_status(status) : level_override;
        rec.event = "request";
        rec.status = status;
        rec.latency_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0)
                .count();
        rec.stream = true;
        if (res_ptr != nullptr) {
            log_generation_stats(rec, *res_ptr);
            rec.tool_calls = res_ptr->tool_calls.size();
        }
        if (!err_type_override.empty()) {
            rec.error_type = err_type_override;
        } else if (status >= 400) {
            rec.error_type = default_error_type(status);
        }
        emit_log(rec);
    };
    parsed.sampling = sampling_defaults();
    parsed.request_id.assign(request_id.data(), request_id.size());
    std::string err;
    int err_status = 400;
    const bool ok_parse =
        pre_parsed_json != nullptr
            ? parse_chat_root(*static_cast<json::Value*>(pre_parsed_json),
                              cfg_.model_id, cfg_.max_tokens_limit, parsed, err, &err_status)
            : parse_chat_json(req.body, cfg_.model_id, cfg_.max_tokens_limit, parsed, err,
                              &err_status);
    if (!ok_parse) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        set_stream_error(err_status,
                         err_status == 422 ? "Unprocessable Entity" : "Bad Request", err);
        log_stream_chat(err_status);
        return;
    }
    parsed.progress = trace.progress();
    ChatFullCompletionHandler full_handler;
    ChatReasoningCompletionHandler reasoning_handler;
    ChatCompletionHandler handler;
    {
        std::lock_guard<std::mutex> lock(callback_mutex_);
        full_handler = chat_full_handler_;
        reasoning_handler = chat_reasoning_handler_;
        handler = chat_handler_;
    }
    if (!full_handler && !reasoning_handler && !handler) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        set_stream_error(503, "Service Unavailable", "chat completion handler not configured");
        log_stream_chat(503);
        return;
    }
    const std::string id =
        "chatcmpl-" + std::to_string(request_seq_.fetch_add(1, std::memory_order_relaxed));
    const int64_t created = unix_now();
    const auto t0 = std::chrono::steady_clock::now();
    if (parsed.progress) parsed.progress->tokenizing(true, t0);
    std::chrono::steady_clock::time_point first_tok_t{};
    bool saw_first_tok = false;

    auto last_poll_t = std::make_shared<std::chrono::steady_clock::time_point>(
        std::chrono::steady_clock::now());
    static constexpr auto kStreamPollInterval = std::chrono::milliseconds(25);
    auto poll_disconnected_throttled = [this, client_fd, last_poll_t]() -> bool {
        if (client_fd < 0) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now - *last_poll_t < kStreamPollInterval) return false;
        *last_poll_t = now;
        return is_fd_broken(client_fd);
    };

    parsed.is_cancelled = [this, &sse, poll_disconnected_throttled]() -> bool {
        return !sse.ok() || force_cancel_.load(std::memory_order_acquire) ||
               poll_disconnected_throttled();
    };

    std::string chunk_buf;
    chunk_buf.reserve(512);
    append_chat_chunk_prefix(chunk_buf, id, created, parsed.model);
    const size_t prefix_len = chunk_buf.size();
    auto send_chat_chunk = [&](std::string_view content_delta,
                               std::string_view reasoning_delta,
                               std::string_view finish_reason,
                               const ToolCall* tool_call = nullptr,
                               size_t tool_call_index = 0) -> bool {
        if (!sse.ok() || force_cancel_.load(std::memory_order_acquire)) {
            return false;
        }
        append_chat_chunk_body(chunk_buf, prefix_len, content_delta, reasoning_delta,
                               finish_reason, tool_call, tool_call_index);
        return sse.send_data(chunk_buf);
    };

    // Count backend callbacks before text decoding combines or hides tokens.
    // Keep the usage frame separate so the cached chat prefix remains intact.
    std::optional<double> decode_ms;
    std::chrono::steady_clock::time_point first_generated{}, last_update{};
    size_t generated = 0;
    std::string usage_buf;
    if (parsed.include_usage && parsed.continuous_usage_stats) {
        parsed.on_generated_token = [&]() -> bool {
            const auto now = std::chrono::steady_clock::now();
            if (++generated == 1) first_generated = now;
            decode_ms = std::chrono::duration<double, std::milli>(now - first_generated).count();
            if (generated > 1 && now - last_update < std::chrono::milliseconds(100)) return true;
            last_update = now;
            append_usage_chunk_into(usage_buf, id, "chat.completion.chunk", created, parsed.model,
                                    parsed.log_prompt_tokens.value_or(0), generated, decode_ms);
            return sse.send_data(usage_buf);
        };
    }

    bool emitted_any_text = false;
    bool emitted_any_tools = false;
    GenerationResult res;
    try {
        if (full_handler) {
            res = full_handler(parsed, [&](const ChatStreamEvent& ev) -> bool {
                const bool has_text = !ev.content_delta.empty() || !ev.reasoning_delta.empty();
                const bool has_tool = (ev.tool_call != nullptr);
                if (!has_text && !has_tool) {
                    return sse.ok() && !force_cancel_.load(std::memory_order_acquire) &&
                           !poll_disconnected_throttled();
                }
                if (!saw_first_tok) {
                    saw_first_tok = true;
                    first_tok_t = std::chrono::steady_clock::now();
                }
                if (!sse.ok()) return false;
                bool ok = true;
                if (has_text) {
                    emitted_any_text = true;
                    ok = send_chat_chunk(ev.content_delta, ev.reasoning_delta, "");
                    if (!ok) return false;
                }
                if (has_tool) {
                    emitted_any_tools = true;
                    ok = send_chat_chunk("", "", "", ev.tool_call, ev.tool_call_index);
                }
                return ok;
            });
        } else if (reasoning_handler) {
            res = reasoning_handler(
                parsed, [&](std::string_view content_delta, std::string_view reasoning_delta) -> bool {
                    if (content_delta.empty() && reasoning_delta.empty()) {
                        return sse.ok() && !force_cancel_.load(std::memory_order_acquire) &&
                               !poll_disconnected_throttled();
                    }
                    if (!saw_first_tok) {
                        saw_first_tok = true;
                        first_tok_t = std::chrono::steady_clock::now();
                    }
                    emitted_any_text = true;
                    return send_chat_chunk(content_delta, reasoning_delta, "");
                });
        } else {
            res = handler(parsed, [&](std::string_view delta) -> bool {
                if (!saw_first_tok) {
                    saw_first_tok = true;
                    first_tok_t = std::chrono::steady_clock::now();
                }
                emitted_any_text = true;
                return send_chat_chunk(delta, "", "");
            });
        }
    } catch (const std::exception& e) {
        if (!sse.headers_sent() && dynamic_cast<const std::invalid_argument*>(&e)) {
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            set_stream_error(400, "Bad Request", e.what());
            log_stream_chat(400);
            return;
        }
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = sse.headers_sent() ? 200 : 500;
        erec.error_type = "server_error";
        erec.message = e.what();
        emit_log(erec, std::string("[http] /v1/chat/completions stream exception: ") + e.what());
        if (!sse.headers_sent()) {
            set_stream_error(500, "Internal Server Error", e.what());
            log_stream_chat(500);
        } else {
            emit_sse_error(sse, e.what());
            log_stream_chat(200, nullptr, "server_error", "error");
        }
        return;
    } catch (...) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id, parsed.log_prompt_tokens);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = sse.headers_sent() ? 200 : 500;
        erec.error_type = "server_error";
        erec.message = "unknown exception";
        emit_log(erec, "[http] /v1/chat/completions stream exception: unknown exception");
        if (!sse.headers_sent()) {
            set_stream_error(500, "Internal Server Error", "unknown handler exception");
            log_stream_chat(500);
        } else {
            emit_sse_error(sse, "unknown handler exception");
            log_stream_chat(200, nullptr, "server_error", "error");
        }
        return;
    }
    const auto t_end = std::chrono::steady_clock::now();
    const bool cancelled =
        !sse.ok() || res.finish_reason == "cancelled" ||
        force_cancel_.load(std::memory_order_acquire) ||
        (client_fd >= 0 && is_fd_broken(client_fd));
    if (cancelled) {
        requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
    }
    if (sse.ok() && !force_cancel_.load(std::memory_order_acquire)) {
        if (!emitted_any_text) {
            if (!res.reasoning_text.empty()) {
                send_chat_chunk("", res.reasoning_text, "");
            }
            if (!res.text.empty()) {
                send_chat_chunk(res.text, "", "");
            }
        }
        if (!emitted_any_tools && !res.tool_calls.empty()) {
            for (size_t i = 0; i < res.tool_calls.size(); ++i) {
                send_chat_chunk("", "", "", &res.tool_calls[i], i);
            }
        }
        std::string_view finish_reason = res.finish_reason.empty()
                                             ? std::string_view("stop")
                                             : std::string_view(res.finish_reason);
        if (!res.tool_calls.empty() && finish_reason != "length" && finish_reason != "cancelled") {
            finish_reason = "tool_calls";
        }
        send_chat_chunk("", "", finish_reason);
        if (parsed.include_usage && sse.ok()) {
            append_usage_chunk_into(chunk_buf, id, "chat.completion.chunk", created, parsed.model,
                                    res.prompt_tokens, res.completion_tokens, decode_ms);
            sse.send_data(chunk_buf);
        }
        if (sse.ok()) sse.send_done();
    }
    prompt_tokens_total_.fetch_add(res.prompt_tokens, std::memory_order_relaxed);
    completion_tokens_total_.fetch_add(res.completion_tokens, std::memory_order_relaxed);
    const double ttft_ms =
        res.ttft_ms > 0.0
            ? res.ttft_ms
            : std::chrono::duration<double, std::milli>((saw_first_tok ? first_tok_t : t_end) - t0)
                  .count();
    double tpot_ms = -1.0;
    if (res.tpot_ms > 0.0) {
        tpot_ms = res.tpot_ms;
    } else if (res.completion_tokens > 1 && saw_first_tok) {
        tpot_ms = std::chrono::duration<double, std::milli>(t_end - first_tok_t).count() /
                  static_cast<double>(res.completion_tokens - 1);
    } else if (res.completion_tokens == 1) {
        tpot_ms = ttft_ms;
    }
    record_latency_stats(ttft_ms, tpot_ms);
    if (saw_first_tok) {
        res.ttft_ms = ttft_ms;
        res.tpot_ms = tpot_ms;
    }
    const int final_status =
        (!sse.headers_sent() && force_cancel_.load(std::memory_order_acquire)) ? 503 : 200;
    if (cancelled || !sse.ok()) trace.transport_error(false);
    log_stream_chat(final_status, &res);
}

HttpResponse HttpServer::handle_request(const HttpRequest& req) {
    requests_total_.fetch_add(1, std::memory_order_relaxed);
    requests_active_.fetch_add(1, std::memory_order_relaxed);
    ActiveGuard guard{requests_active_};

    RequestScope trace(history_ && inference_post(req) ? history_.get() : nullptr);
    const auto req_t0 = std::chrono::steady_clock::now();
    const std::string request_id = resolve_request_id(req);
    auto finish = [&](HttpResponse resp, bool emit_req_log = true) -> HttpResponse {
        trace.status(resp.status_code);
        finalize_response(&req, resp, request_id);
        if (emit_req_log && log_format() == LogFormat::Json) {
            LogRecord rec = request_log(req, request_id);
            rec.level = level_for_status(resp.status_code);
            rec.event = "request";
            rec.status = resp.status_code;
            rec.latency_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0)
                    .count();
            if (resp.status_code >= 400) {
                rec.error_type = default_error_type(resp.status_code);
            }
            emit_log(rec);
        }
        return resp;
    };

    try {
        if (req.body.size() > max_body_bytes_.load(std::memory_order_relaxed)) {
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            return finish(json_error(413, "Payload Too Large", "body exceeds limit"));
        }
        if (req.path.starts_with("/admin/")) {
            if (!admin_handler_ || !is_loopback(req.peer)) {
                requests_error_.fetch_add(1, std::memory_order_relaxed);
                return finish(json_error(404, "Not Found", "unknown endpoint"));
            }
            const auto auth = req.header("authorization");
            if (!auth.starts_with("Bearer ") || !constant_time_equals(auth.substr(7), admin_key_)) {
                requests_error_.fetch_add(1, std::memory_order_relaxed);
                return finish(make_unauthorized_response());
            }
            if (req.method == "GET" && req.path == "/admin/requests") {
                return finish(history_->read(req.query));
            }
            return finish(admin_handler_(req));
        }
        if (req.method == "OPTIONS") {
            return finish(handle_options(req));
        }
        std::shared_lock access(backend_access_, std::defer_lock);
        if (admin_handler_ && (draining_.load() || !access.try_lock() || blocked_.load())) {
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            requests_rejected_503_.fetch_add(1, std::memory_order_relaxed);
            auto busy = json_error(503, "Service Unavailable",
                                   blocked_.load() ? "backend unavailable" : "configuration update in progress");
            busy.extra_headers.emplace_back("Retry-After", "1");
            return finish(std::move(busy));
        }
        if (!is_auth_exempt(req) && !is_authorized(req)) {
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            return finish(make_unauthorized_response());
        }
        if (req.path == "/health" || req.path == "/ping") {
            if (req.method == "GET") return finish(handle_health());
            if (req.method == "HEAD") {
                HttpResponse r = handle_health();
                r.content_length_override = r.body.size();
                r.body.clear();
                return finish(std::move(r));
            }
            return finish(json_error(405, "Method Not Allowed", "expected GET or HEAD"));
        }
        if (req.path == "/ready") {
            if (req.method == "GET") return finish(handle_ready());
            if (req.method == "HEAD") {
                HttpResponse r = handle_ready();
                r.content_length_override = r.body.size();
                r.body.clear();
                return finish(std::move(r));
            }
            return finish(json_error(405, "Method Not Allowed", "expected GET or HEAD"));
        }
        if (req.path == "/version") {
            if (req.method != "GET") return finish(json_error(405, "Method Not Allowed", "expected GET"));
            return finish(handle_version());
        }
        if (req.path == "/v1/models") {
            if (req.method != "GET") return finish(json_error(405, "Method Not Allowed", "expected GET"));
            return finish(handle_models());
        }
        static constexpr std::string_view kModelsPrefix = "/v1/models/";
        if (req.path.size() > kModelsPrefix.size() &&
            std::string_view(req.path).substr(0, kModelsPrefix.size()) == kModelsPrefix) {
            if (req.method != "GET") return finish(json_error(405, "Method Not Allowed", "expected GET"));
            return finish(handle_model_by_id(std::string_view(req.path).substr(kModelsPrefix.size())));
        }
        if (req.path == "/metrics") {
            if (req.method != "GET") return finish(json_error(405, "Method Not Allowed", "expected GET"));
            return finish(handle_metrics());
        }
        if (inference_post(req) && (is_shutting_down() || !backend_healthy())) {
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            requests_rejected_503_.fetch_add(1, std::memory_order_relaxed);
            auto resp = json_error(503, "Service Unavailable",
                                   is_shutting_down() ? "server is shutting down" : "backend unavailable");
            resp.extra_headers.emplace_back(
                "Retry-After", std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
            return finish(std::move(resp));
        }
        if (req.path == "/v1/completions") {
            if (req.method != "POST") return finish(json_error(405, "Method Not Allowed", "expected POST"));
            return finish(handle_completions_sync(req, trace, nullptr, -1, request_id), false);
        }
        if (req.path == "/v1/chat/completions") {
            if (req.method != "POST") return finish(json_error(405, "Method Not Allowed", "expected POST"));
            return finish(handle_chat_completions_sync(req, trace, nullptr, -1, request_id), false);
        }
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        return finish(json_error(404, "Not Found", "unknown endpoint"));
    } catch (const std::exception& e) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = 500;
        erec.error_type = "server_error";
        erec.message = e.what();
        emit_log(erec, std::string("[http] handler exception: ") + e.what());
        return finish(json_error(500, "Internal Server Error", e.what()));
    } catch (...) {
        requests_error_.fetch_add(1, std::memory_order_relaxed);
        LogRecord erec = request_log(req, request_id);
        erec.level = "error";
        erec.event = "handler_error";
        erec.status = 500;
        erec.error_type = "server_error";
        erec.message = "unknown exception";
        emit_log(erec, "[http] handler exception: unknown exception");
        return finish(json_error(500, "Internal Server Error", "unknown handler exception"));
    }
}

bool HttpServer::is_fd_broken(int fd) const noexcept {
    if (fd < 0) return false;
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLRDHUP | POLLIN;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        return true;
    }
    if ((pfd.revents & (POLLRDHUP | POLLIN)) != 0) {
        // On AF_UNIX sockets (e.g. socketpair unit tests), the kernel distinguishes
        // half-close (SHUT_WR -> POLLRDHUP only) from full peer close (close() -> POLLHUP).
        // Keep AF_UNIX half-close readable while treating TCP FIN (POLLRDHUP / recv==0) as broken.
        int domain = AF_UNSPEC;
        socklen_t dlen = sizeof(domain);
        if (::getsockopt(fd, SOL_SOCKET, SO_DOMAIN, &domain, &dlen) == 0 &&
            domain == AF_UNIX) {
            return false;
        }
        if ((pfd.revents & POLLRDHUP) != 0) {
            return true;
        }
        char b = 0;
        const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return true;
        }
    }
    return false;
}

bool HttpServer::send_all(int fd, std::string_view data, RequestScope* trace) const {
    const char* ptr = data.data();
    size_t remaining = data.size();
    const uint32_t write_timeout_ms = write_timeout_ms_.load(std::memory_order_relaxed);
    const bool has_timeout = write_timeout_ms > 0;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(write_timeout_ms);
    while (remaining > 0) {
        const ssize_t n = ::send(fd, ptr, remaining, MSG_NOSIGNAL);
        if (n > 0) {
            ptr += n;
            remaining -= static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (force_cancel_.load(std::memory_order_acquire)) return false;
            int wait_ms = 50;
            if (has_timeout) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    if (trace) trace->transport_error(true);
                    return false;
                }
                const auto rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
                wait_ms = static_cast<int>(std::clamp<int64_t>(rem, 1, 50));
            }
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLOUT;
            const int prc = ::poll(&pfd, 1, wait_ms);
            if (prc < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (prc > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                return false;
            }
            continue;
        }
        return false;
    }
    return true;
}

void HttpServer::record_aborted_read(const ConnState& conn) {
    if (conn.buffer.empty()) return;
    requests_total_.fetch_add(1, std::memory_order_relaxed);
    requests_cancelled_.fetch_add(1, std::memory_order_relaxed);
    if (history_ && inference_target(conn.buffer)) {
        history_->incomplete(std::nullopt, conn.read_start);
    }
}

void HttpServer::send_early_response(int fd,
                                     HttpResponse resp,
                                     const ConnState& conn,
                                     bool non_blocking_best_effort) {
    const auto read_start = conn.read_start;
    if (history_ && inference_target(conn.buffer)) history_->incomplete(resp.status_code, read_start);
    const std::string rid = generate_request_id();
    finalize_response(nullptr, resp, rid);
    if (log_format() == LogFormat::Json) {
        LogRecord rec{};
        rec.level = level_for_status(resp.status_code);
        rec.event = "request";
        rec.req_id = rid;
        rec.peer = socket_peer(fd);
        rec.status = resp.status_code;
        rec.latency_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - read_start)
                .count();
        if (resp.status_code >= 400) {
            rec.error_type = default_error_type(resp.status_code);
        }
        emit_log(rec);
    }
    const std::string wire = format_http_response(resp);
    if (non_blocking_best_effort) {
        // Drain a bounded slice of buffered rx bytes first so closing after 413/431/400
        // does not emit TCP RST before the peer reads the response.
        char drain[1024];
        for (int i = 0; i < 4; ++i) {
            const ssize_t n = ::recv(fd, drain, sizeof(drain), MSG_DONTWAIT);
            if (n <= 0) break;
        }
        (void)send_nonblocking_best_effort(fd, wire);
        (void)::shutdown(fd, SHUT_WR);
    } else {
        (void)send_all(fd, wire);
    }
}

void HttpServer::reject_connection_503(int fd, std::string_view reason, const ConnState* conn) {
    requests_total_.fetch_add(1, std::memory_order_relaxed);
    requests_error_.fetch_add(1, std::memory_order_relaxed);
    requests_rejected_503_.fetch_add(1, std::memory_order_relaxed);

    if (history_ && conn && inference_target(conn->buffer)) history_->incomplete(503, conn->read_start);
    char drain[1024];
    for (int i = 0; i < 4; ++i) {
        const ssize_t n = ::recv(fd, drain, sizeof(drain), MSG_DONTWAIT);
        if (n <= 0) break;
        if (history_ && !conn && i == 0 && inference_target({drain, static_cast<size_t>(n)})) {
            history_->incomplete(503, std::chrono::steady_clock::now());
        }
    }

    HttpResponse r = json_error(503, "Service Unavailable", reason);
    r.extra_headers.emplace_back(
        "Retry-After", std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
    const std::string rid = generate_request_id();
    finalize_response(nullptr, r, rid);
    if (log_format() == LogFormat::Json) {
        LogRecord rec{};
        rec.level = "error";
        rec.event = "request";
        rec.req_id = rid;
        rec.peer = socket_peer(fd);
        rec.status = 503;
        rec.error_type = default_error_type(503);
        rec.message = reason;
        emit_log(rec);
    }
    const std::string wire = format_http_response(r);
    (void)send_nonblocking_best_effort(fd, wire);
    (void)::shutdown(fd, SHUT_WR);
}

bool HttpServer::dispatch_connection_request(ConnState& conn) {
    const int fd = conn.fd;
    HttpRequest& req = conn.req;
    if (log_format() == LogFormat::Json || req.path.starts_with("/admin/")) req.peer = socket_peer(fd);
    const std::string_view body_view =
        conn.scan.is_chunked
            ? std::string_view(req.body)
            : std::string_view(conn.buffer.data() + conn.body_start, conn.body_len);

    const bool inference = inference_post(req);
    RequestScope trace(inference ? history_.get() : nullptr, conn.read_start);
    const auto finish_or_keep_alive = [&](HttpResponse& resp) -> bool {
        trace.status(resp.status_code);
        const bool bad_status = resp.status_code == 400 || resp.status_code == 408 ||
                                resp.status_code == 413 || resp.status_code == 431 ||
                                resp.status_code == 503;
        const bool keep = conn.framing_unambiguous && !bad_status &&
                          should_keep_alive_http(
                              req, cfg_, conn.reqs_served + 1,
                              shutting_down_.load(std::memory_order_acquire));
        resp.keep_alive = keep;
        resp.keep_alive_timeout_seconds =
            std::max<uint32_t>(1u, cfg_.keep_alive_timeout_ms / 1000u);
        resp.keep_alive_max_requests =
            cfg_.keep_alive_max_requests > (conn.reqs_served + 1)
                ? (cfg_.keep_alive_max_requests - (conn.reqs_served + 1))
                : 0u;
        if (!send_all(fd, format_http_response(resp), &trace)) {
            trace.transport_error(false);
            return false;
        }
        if (!keep) return false;
        if (conn.consumed_bytes < conn.buffer.size()) {
            conn.buffer.erase(0, conn.consumed_bytes);
        } else {
            conn.buffer.clear();
        }
        ++conn.reqs_served;
        conn.reset_for_next_request();
        return true;
    };

    // Single-pass JSON parse for completion endpoints (zero-copy view into rx buffer).
    if (inference) {
        const std::string request_id = resolve_request_id(req);
        if (!is_authorized(req)) {
            requests_total_.fetch_add(1, std::memory_order_relaxed);
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            HttpResponse unauth = make_unauthorized_response();
            finalize_response(&req, unauth, request_id);
            if (log_format() == LogFormat::Json) {
                LogRecord rec = request_log(req, request_id);
                rec.level = "warn";
                rec.event = "request";
                rec.status = 401;
                rec.latency_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               conn.read_start)
                        .count();
                rec.error_type = "authentication_error";
                emit_log(rec);
            }
            return finish_or_keep_alive(unauth);
        }
        // Hold through the final SSE callback. The admin thread can only
        // replace device resources after every request has released its lease.
        std::shared_lock access(backend_access_, std::defer_lock);
        const bool updating = admin_handler_ && (draining_.load() || !access.try_lock() || blocked_.load());
        if (updating || is_shutting_down() || !backend_healthy()) {
            requests_total_.fetch_add(1, std::memory_order_relaxed);
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            requests_rejected_503_.fetch_add(1, std::memory_order_relaxed);
            auto resp = json_error(503, "Service Unavailable",
                                   is_shutting_down() ? "server is shutting down" : "backend unavailable");
            resp.extra_headers.emplace_back(
                "Retry-After", std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
            finalize_response(&req, resp, request_id);
            if (log_format() == LogFormat::Json) {
                auto rec = request_log(req, request_id);
                rec.level = "error";
                rec.status = 503;
                rec.error_type = default_error_type(503);
                emit_log(rec);
            }
            return finish_or_keep_alive(resp);
        }
        json::Value root;
        std::string jerr;
        const bool parsed_ok = json::parse(body_view, root, &jerr);
        if (!parsed_ok || !root.is_object()) {
            requests_total_.fetch_add(1, std::memory_order_relaxed);
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            const std::string_view err_msg =
                parsed_ok ? std::string_view("request body must be a JSON object")
                          : std::string_view(jerr);
            HttpResponse bad = json_error(400, "Bad Request", err_msg);
            finalize_response(&req, bad, request_id);
            if (log_format() == LogFormat::Json) {
                LogRecord rec = request_log(req, request_id);
                rec.level = level_for_status(400);
                rec.event = "request";
                rec.status = 400;
                rec.latency_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               conn.read_start)
                        .count();
                rec.stream = false;
                rec.error_type = default_error_type(400);
                emit_log(rec);
            }
            return finish_or_keep_alive(bad);
        }
        {
            requests_total_.fetch_add(1, std::memory_order_relaxed);
            requests_active_.fetch_add(1, std::memory_order_relaxed);
            ActiveGuard guard{requests_active_};

            const auto* sv = root.find("stream");
            const bool is_stream = (sv && sv->is_bool() && *sv->as_bool());
            if (trace.progress() && (!sv || sv->is_bool())) trace.progress()->set_stream(is_stream);
            if (log_format() == LogFormat::Json) {
                auto rec = request_log(req, request_id);
                rec.event = "request_started";
                rec.stream = is_stream;
                emit_log(rec);
            }
            if (is_stream) {
                SseWriter sse([this, fd, &trace](std::string_view sv_data) {
                                  return send_all(fd, sv_data, &trace);
                              },
                              true);
                bool emit_vary = false;
                const std::string cors_origin = resolve_cors_origin(&req, emit_vary);
                sse.set_cors_origin(cors_origin);
                if (!cors_origin.empty()) {
                    sse.add_header("Access-Control-Expose-Headers", "X-Request-Id");
                }
                if (emit_vary) {
                    sse.add_header("Vary", "Origin");
                }
                sse.add_header("X-Request-Id", request_id);
                if (history_ && req.path == "/v1/chat/completions" &&
                    history_->allows_trace_headers(req.header("x-q4-trace-grant")) &&
                    is_loopback(socket_peer(fd))) {
                    sse.add_header("X-Q4-Run-Id", history_->run_id());
                    sse.add_header("X-Q4-Request-Id", std::to_string(trace.progress()->request_id()));
                }
                ScopedStreamErrorSlot stream_err;
                if (req.path == "/v1/completions") {
                    handle_completions_stream(req, trace, sse, &root, fd, request_id);
                } else {
                    handle_chat_completions_stream(req, trace, sse, &root, fd, request_id);
                }
                if (!sse.headers_sent() && !force_cancel_.load(std::memory_order_acquire)) {
                    const int code =
                        stream_err.slot.status_code != 0 ? stream_err.slot.status_code : 400;
                    const char* text = stream_err.slot.status_text != nullptr
                                           ? stream_err.slot.status_text
                                           : "Bad Request";
                    const std::string_view msg =
                        stream_err.slot.message.empty()
                            ? std::string_view("stream request failed")
                            : std::string_view(stream_err.slot.message);
                    HttpResponse err_resp = json_error(code, text, msg);
                    if (code == 503) {
                        err_resp.extra_headers.emplace_back(
                            "Retry-After",
                            std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
                    }
                    finalize_response(&req, err_resp, request_id);
                    (void)send_all(fd, format_http_response(err_resp));
                }
                return false;
            }
            HttpResponse resp = (req.path == "/v1/completions")
                                    ? handle_completions_sync(req, trace, &root, fd, request_id)
                                    : handle_chat_completions_sync(req, trace, &root, fd, request_id);
            finalize_response(&req, resp, request_id);
            return finish_or_keep_alive(resp);
        }
    }

    if (!conn.scan.is_chunked && !body_view.empty()) {
        req.body.assign(body_view.data(), body_view.size());
    }
    HttpResponse resp = handle_request(req);
    return finish_or_keep_alive(resp);
}

void HttpServer::serve_connection(int fd) {
    serve_connection_impl(fd, -1);
}

void HttpServer::serve_connection_impl(int fd, int wake_fd) {
    int nodelay = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    const uint32_t initial_read_timeout_ms = read_timeout_ms_.load(std::memory_order_relaxed);
    if (initial_read_timeout_ms > 0) {
        timeval rtv{};
        rtv.tv_sec = static_cast<time_t>(initial_read_timeout_ms / 1000);
        rtv.tv_usec = static_cast<suseconds_t>((initial_read_timeout_ms % 1000) * 1000);
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    }
    const uint32_t initial_write_timeout_ms = write_timeout_ms_.load(std::memory_order_relaxed);
    if (initial_write_timeout_ms > 0) {
        timeval wtv{};
        wtv.tv_sec = static_cast<time_t>(initial_write_timeout_ms / 1000);
        wtv.tv_usec = static_cast<suseconds_t>((initial_write_timeout_ms % 1000) * 1000);
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &wtv, sizeof(wtv));
    }

    QueueGuard queue_guard{requests_queued_};
    ConnState conn;
    conn.fd = fd;
    conn.buffer.reserve(4096);
    char small_chunk[8192];
    std::unique_ptr<char[]> big_chunk;
    static constexpr size_t kBigChunkSize = 65536;

    for (;;) {
        conn.read_start = std::chrono::steady_clock::now();
        const bool waiting_keep_alive = (conn.reqs_served > 0 && conn.buffer.empty());
        const uint32_t cur_read_timeout_ms = read_timeout_ms_.load(std::memory_order_relaxed);
        const size_t cur_max_body_bytes = max_body_bytes_.load(std::memory_order_relaxed);
        uint32_t active_timeout_ms =
            waiting_keep_alive ? cfg_.keep_alive_timeout_ms : cur_read_timeout_ms;
        conn.has_deadline = active_timeout_ms > 0;
        conn.deadline = conn.read_start + std::chrono::milliseconds(active_timeout_ms);
        bool switched_from_keep_alive = !waiting_keep_alive;

        bool ready = false;
        if (!conn.buffer.empty()) {
            queue_guard.enter();
            const auto outcome =
                conn.advance_parse(0, cfg_.max_header_bytes, cur_max_body_bytes);
            if (outcome.status == ReadStepStatus::Error) {
                requests_total_.fetch_add(1, std::memory_order_relaxed);
                requests_error_.fetch_add(1, std::memory_order_relaxed);
                send_early_response(
                    fd, json_error(outcome.error_code, outcome.error_text, outcome.error_msg),
                    conn, false);
                return;
            }
            if (outcome.status == ReadStepStatus::Ready) {
                ready = true;
            }
        }

        while (!ready) {
            if (shutting_down_.load(std::memory_order_acquire)) {
                if (conn.buffer.empty()) {
                    return;
                }
                HttpResponse r = json_error(503, "Service Unavailable", "server is shutting down");
                r.extra_headers.emplace_back(
                    "Retry-After",
                    std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
                send_early_response(fd, std::move(r), conn, false);
                return;
            }
            int poll_ms = 50;
            if (conn.has_deadline) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= conn.deadline) {
                    if (conn.buffer.empty()) {
                        return;
                    }
                    requests_total_.fetch_add(1, std::memory_order_relaxed);
                    requests_error_.fetch_add(1, std::memory_order_relaxed);
                    send_early_response(
                        fd, json_error(408, "Request Timeout", "request read timed out"),
                        conn, false);
                    return;
                }
                const auto rem_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(conn.deadline - now)
                        .count();
                poll_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 50));
            }

            pollfd pfds[2]{};
            pfds[0].fd = fd;
            pfds[0].events = POLLIN;
            nfds_t nfds = 1;
            if (wake_fd >= 0) {
                pfds[1].fd = wake_fd;
                pfds[1].events = POLLIN;
                nfds = 2;
            }
            const int prc = ::poll(pfds, nfds, poll_ms);
            if (prc < 0) {
                if (errno == EINTR) continue;
                record_aborted_read(conn);
                return;
            }
            if (prc == 0) continue;
            if (nfds == 2 && (pfds[1].revents & POLLIN)) {
                if (shutting_down_.load(std::memory_order_acquire)) {
                    if (conn.buffer.empty()) {
                        return;
                    }
                    HttpResponse r =
                        json_error(503, "Service Unavailable", "server is shutting down");
                    r.extra_headers.emplace_back(
                        "Retry-After",
                        std::to_string(std::max<uint32_t>(1, cfg_.retry_after_seconds)));
                    send_early_response(fd, std::move(r), conn, false);
                    return;
                }
            }
            if ((pfds[0].revents & (POLLERR | POLLNVAL)) && !(pfds[0].revents & POLLIN)) {
                record_aborted_read(conn);
                return;
            }
            if (!(pfds[0].revents & (POLLIN | POLLHUP))) {
                continue;
            }

            char* rx_ptr = small_chunk;
            size_t rx_cap = sizeof(small_chunk);
            if (conn.header_end != std::string::npos &&
                (conn.scan.is_chunked ||
                 (conn.scan.has_cl && conn.scan.content_len > sizeof(small_chunk)))) {
                if (!big_chunk) {
                    big_chunk = std::make_unique<char[]>(kBigChunkSize);
                }
                rx_ptr = big_chunk.get();
                rx_cap = kBigChunkSize;
            }
            const ssize_t n = ::recv(fd, rx_ptr, rx_cap, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                record_aborted_read(conn);
                return;
            }
            if (n == 0) break;
            const size_t prev_size = conn.buffer.size();
            if (prev_size == 0) {
                queue_guard.enter();
                conn.read_start = std::chrono::steady_clock::now();
                if (!switched_from_keep_alive) {
                    switched_from_keep_alive = true;
                    active_timeout_ms = read_timeout_ms_.load(std::memory_order_relaxed);
                    conn.has_deadline = active_timeout_ms > 0;
                    conn.deadline =
                        conn.read_start + std::chrono::milliseconds(active_timeout_ms);
                }
            }
            conn.buffer.append(rx_ptr, static_cast<size_t>(n));
            const auto outcome = conn.advance_parse(
                prev_size, cfg_.max_header_bytes, max_body_bytes_.load(std::memory_order_relaxed));
            if (outcome.status == ReadStepStatus::Error) {
                requests_total_.fetch_add(1, std::memory_order_relaxed);
                requests_error_.fetch_add(1, std::memory_order_relaxed);
                send_early_response(
                    fd, json_error(outcome.error_code, outcome.error_text, outcome.error_msg),
                    conn, false);
                return;
            }
            if (outcome.status == ReadStepStatus::Ready) {
                ready = true;
                break;
            }
        }

        if (!ready) {
            if (conn.buffer.empty()) return;
            requests_total_.fetch_add(1, std::memory_order_relaxed);
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            const char* msg = (conn.header_end == std::string::npos)
                                  ? "incomplete HTTP header block"
                                  : (conn.scan.is_chunked ? "incomplete chunked request body"
                                                          : "incomplete HTTP body");
            send_early_response(fd, json_error(400, "Bad Request", msg), conn, false);
            return;
        }

        queue_guard.leave();
        if (!dispatch_connection_request(conn)) {
            return;
        }
    }
}

void HttpServer::wake_reactor() noexcept {
    if (wake_pipe_[1] >= 0) {
        const char b = 1;
        const ssize_t ignored = ::write(wake_pipe_[1], &b, 1);
        (void)ignored;
    }
}

bool HttpServer::start(std::string* error) {
    std::lock_guard<std::mutex> stop_lock(stop_mutex_);
    if (running_.load(std::memory_order_acquire)) return true;
    force_cancel_.store(false, std::memory_order_release);
    shutting_down_.store(false, std::memory_order_release);

    struct StartCleanup {
        HttpServer* self;
        bool active = true;
        void dismiss() noexcept { active = false; }
        ~StartCleanup() noexcept {
            if (!active) return;
            self->running_.store(false, std::memory_order_release);
            self->bound_port_.store(0, std::memory_order_release);
            if (self->epoll_fd_ >= 0) {
                ::close(self->epoll_fd_);
                self->epoll_fd_ = -1;
            }
            if (self->listen_fd_ >= 0) {
                ::close(self->listen_fd_);
                self->listen_fd_ = -1;
            }
            if (self->wake_pipe_[0] >= 0) {
                ::close(self->wake_pipe_[0]);
                self->wake_pipe_[0] = -1;
            }
            if (self->wake_pipe_[1] >= 0) {
                ::close(self->wake_pipe_[1]);
                self->wake_pipe_[1] = -1;
            }
        }
    } cleanup{this};

    if (::pipe2(wake_pipe_, O_CLOEXEC | O_NONBLOCK) != 0) {
        if (error) *error = std::string("pipe2 failed: ") + std::strerror(errno);
        return false;
    }

    epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
    if (epoll_fd_ < 0) {
        if (error) *error = std::string("epoll_create1 failed: ") + std::strerror(errno);
        return false;
    }

    // Resolve IPv4 / IPv6 bind address via getaddrinfo (supports 127.0.0.1, 0.0.0.0, ::1, ::).
    std::string bind_host = cfg_.bind_address;
    if (bind_host.size() >= 2 && bind_host.front() == '[' && bind_host.back() == ']') {
        bind_host = bind_host.substr(1, bind_host.size() - 2);
    }
    const std::string port_str = std::to_string(cfg_.port);
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE | AI_NUMERICHOST;

    addrinfo* res = nullptr;
    const char* host_cstr = bind_host.empty() ? nullptr : bind_host.c_str();
    int gai_rc = ::getaddrinfo(host_cstr, port_str.c_str(), &hints, &res);
    if (gai_rc == EAI_NONAME && ascii_iequals(bind_host, "localhost")) {
        hints.ai_flags = AI_PASSIVE;
        gai_rc = ::getaddrinfo(host_cstr, port_str.c_str(), &hints, &res);
    }
    if (gai_rc != 0 || res == nullptr) {
        if (error) *error = "invalid bind_address: " + cfg_.bind_address;
        return false;
    }

    int last_errno = 0;
    bool bound_ok = false;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        const int fd = ::socket(rp->ai_family,
                                rp->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC,
                                rp->ai_protocol);
        if (fd < 0) {
            last_errno = errno;
            continue;
        }
        int opt = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (::bind(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
            listen_fd_ = fd;
            bound_ok = true;
            break;
        }
        last_errno = errno;
        ::close(fd);
    }
    ::freeaddrinfo(res);

    if (!bound_ok || listen_fd_ < 0) {
        if (error) *error = std::string("bind failed: ") + std::strerror(last_errno);
        return false;
    }

    sockaddr_storage actual{};
    socklen_t actual_len = sizeof(actual);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&actual), &actual_len) == 0) {
        if (actual.ss_family == AF_INET) {
            bound_port_.store(ntohs(reinterpret_cast<const sockaddr_in*>(&actual)->sin_port));
        } else if (actual.ss_family == AF_INET6) {
            bound_port_.store(ntohs(reinterpret_cast<const sockaddr_in6*>(&actual)->sin6_port));
        }
    }

    if (::listen(listen_fd_, cfg_.listen_backlog) != 0) {
        if (error) *error = std::string("listen failed: ") + std::strerror(errno);
        return false;
    }

    epoll_event ev_listen{};
    ev_listen.events = EPOLLIN;
    ev_listen.data.fd = listen_fd_;
    if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, listen_fd_, &ev_listen) != 0) {
        if (error) *error = std::string("epoll_ctl listen failed: ") + std::strerror(errno);
        return false;
    }

    epoll_event ev_wake{};
    ev_wake.events = EPOLLIN;
    ev_wake.data.fd = wake_pipe_[0];
    if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, wake_pipe_[0], &ev_wake) != 0) {
        if (error) *error = std::string("epoll_ctl wake failed: ") + std::strerror(errno);
        return false;
    }

    start_time_ = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        pool_stopping_ = false;
    }
    running_.store(true, std::memory_order_release);
    try {
        accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    } catch (const std::exception& e) {
        if (error) *error = std::string("accept thread spawn failed: ") + e.what();
        return false;
    }
    cleanup.dismiss();
    return true;
}

void HttpServer::WorkerSlot::set_fd(int fd) noexcept {
    std::lock_guard<std::mutex> lock(fd_mutex);
    active_fd = fd;
}

void HttpServer::WorkerSlot::force_shutdown() noexcept {
    std::lock_guard<std::mutex> lock(fd_mutex);
    if (active_fd >= 0) {
        (void)::shutdown(active_fd, SHUT_RDWR);
    }
}

void HttpServer::WorkerSlot::close_fd() noexcept {
    std::lock_guard<std::mutex> lock(fd_mutex);
    if (active_fd >= 0) {
        ::close(active_fd);
        active_fd = -1;
    }
}

void HttpServer::stop() {
    std::lock_guard<std::mutex> stop_lock(stop_mutex_);
    shutting_down_.store(true, std::memory_order_release);
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        // Direct handle_request()/serve_connection() calls need no listener.
        force_cancel_.store(true, std::memory_order_release);
        return;
    }
    wake_reactor();
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
    if (epoll_fd_ >= 0) {
        ::close(epoll_fd_);
        epoll_fd_ = -1;
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }

    // Drain any queued unstarted ready requests and wake idle pool workers to exit.
    std::deque<std::unique_ptr<ConnState>> unstarted;
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        pool_stopping_ = true;
        unstarted.swap(pending_conns_);
    }
    pool_cv_.notify_all();
    for (auto& conn : unstarted) {
        if (!conn) continue;
        if (conn->queued_counted) {
            conn->queued_counted = false;
            requests_queued_.fetch_sub(1, std::memory_order_relaxed);
        }
        if (conn->fd >= 0) {
            reject_connection_503(conn->fd, "server is shutting down", conn.get());
            ::close(conn->fd);
            conn->fd = -1;
            connections_active_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    // Keep existing handlers and SSE writers live until the grace period expires.
    const auto drain_deadline =
        std::chrono::steady_clock::now() +
        std::chrono::milliseconds(shutdown_drain_timeout_ms_.load(std::memory_order_relaxed));
    {
        std::unique_lock<std::mutex> lock(pool_mutex_);
        (void)pool_cv_.wait_until(
            lock, drain_deadline, [&]() { return busy_workers_ == 0; });
        force_cancel_.store(true, std::memory_order_release);
        for (const auto& slot : workers_) {
            if (slot) {
                slot->force_shutdown();
            }
        }
    }

    std::vector<std::unique_ptr<WorkerSlot>> workers;
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        workers.swap(workers_);
    }
    for (auto& slot : workers) {
        if (slot && slot->thread.joinable()) {
            slot->thread.join();
        }
    }

    // Safety drain for any keep-alive connection returned just as accept_loop exited.
    std::deque<std::unique_ptr<ConnState>> leftover_returned;
    {
        std::lock_guard<std::mutex> lock(returned_mutex_);
        leftover_returned.swap(returned_conns_);
    }
    for (auto& conn : leftover_returned) {
        if (!conn) continue;
        if (conn->queued_counted) {
            conn->queued_counted = false;
            requests_queued_.fetch_sub(1, std::memory_order_relaxed);
        }
        if (conn->fd >= 0) {
            if (!conn->buffer.empty()) {
                reject_connection_503(conn->fd, "server is shutting down", conn.get());
            }
            ::close(conn->fd);
            conn->fd = -1;
            connections_active_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    if (wake_pipe_[0] >= 0) {
        ::close(wake_pipe_[0]);
        wake_pipe_[0] = -1;
    }
    if (wake_pipe_[1] >= 0) {
        ::close(wake_pipe_[1]);
        wake_pipe_[1] = -1;
    }
    bound_port_.store(0);
}

size_t HttpServer::tracked_connection_threads() const {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    return busy_workers_ + pending_conns_.size();
}

size_t HttpServer::worker_pool_size() const {
    std::lock_guard<std::mutex> lock(pool_mutex_);
    return workers_.size();
}

void HttpServer::worker_loop(WorkerSlot* slot) {
    for (;;) {
        std::unique_ptr<ConnState> conn;
        {
            std::unique_lock<std::mutex> lock(pool_mutex_);
            pool_cv_.wait(lock, [&]() {
                return pool_stopping_ || !pending_conns_.empty();
            });
            if (pending_conns_.empty()) {
                break;
            }
            conn = std::move(pending_conns_.front());
            pending_conns_.pop_front();
            ++busy_workers_;
            slot->set_fd(conn ? conn->fd : -1);
        }

        if (conn && conn->queued_counted) {
            conn->queued_counted = false;
            requests_queued_.fetch_sub(1, std::memory_order_relaxed);
        }

        bool keep_alive = false;
        if (conn && conn->fd >= 0) {
            try {
                keep_alive = dispatch_connection_request(*conn);
            } catch (const std::exception& e) {
                requests_error_.fetch_add(1, std::memory_order_relaxed);
                LogRecord erec{};
                erec.level = "error";
                erec.event = "connection_error";
                erec.error_type = "server_error";
                erec.message = e.what();
                emit_log(erec, std::string("[http] connection exception: ") + e.what());
            } catch (...) {
                requests_error_.fetch_add(1, std::memory_order_relaxed);
                LogRecord erec{};
                erec.level = "error";
                erec.event = "connection_error";
                erec.error_type = "server_error";
                erec.message = "unknown exception";
                emit_log(erec, "[http] connection exception: unknown exception");
            }
        }

        if (keep_alive && conn && conn->fd >= 0 &&
            !shutting_down_.load(std::memory_order_acquire) &&
            running_.load(std::memory_order_acquire)) {
            // Hand the idle/pipelined Keep-Alive connection back to the epoll reactor
            // without closing the socket or pinning a worker thread.
            slot->set_fd(-1);
            {
                std::lock_guard<std::mutex> rlock(returned_mutex_);
                returned_conns_.push_back(std::move(conn));
            }
            wake_reactor();
        } else {
            slot->close_fd();
            if (conn) conn->fd = -1;
            connections_active_.fetch_sub(1, std::memory_order_acq_rel);
        }

        {
            std::lock_guard<std::mutex> lock(pool_mutex_);
            --busy_workers_;
            if (pool_stopping_ && busy_workers_ == 0) {
                pool_cv_.notify_all();
            }
        }
    }
}

void HttpServer::accept_loop() {
    const size_t pool_cap =
        cfg_.max_concurrent_connections > 0 ? cfg_.max_concurrent_connections : 128u;
    const size_t max_queue_cap =
        cfg_.max_concurrent_connections > 0 ? cfg_.max_concurrent_connections : (pool_cap * 4u);

    std::unordered_map<int, std::unique_ptr<ConnState>> io_conns;
    char small_chunk[8192];
    std::unique_ptr<char[]> big_chunk;
    static constexpr size_t kBigChunkSize = 65536;
    static constexpr int kMaxEpollEvents = 64;
    std::array<epoll_event, kMaxEpollEvents> events{};

    auto enter_queue = [&](ConnState& c) noexcept {
        if (!c.queued_counted) {
            c.queued_counted = true;
            requests_queued_.fetch_add(1, std::memory_order_relaxed);
        }
    };
    auto leave_queue = [&](ConnState& c) noexcept {
        if (c.queued_counted) {
            c.queued_counted = false;
            requests_queued_.fetch_sub(1, std::memory_order_relaxed);
        }
    };

    auto close_io_conn = [&](std::unique_ptr<ConnState> conn, bool remove_from_epoll) {
        if (!conn) return;
        leave_queue(*conn);
        if (conn->fd >= 0) {
            if (remove_from_epoll && epoll_fd_ >= 0) {
                (void)::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, conn->fd, nullptr);
            }
            ::close(conn->fd);
            conn->fd = -1;
            connections_active_.fetch_sub(1, std::memory_order_acq_rel);
        }
    };

    auto dispatch_ready_conn = [&](std::unique_ptr<ConnState> conn) {
        if (!conn) return;
        bool rejected_overload = false;
        bool rejected_no_worker = false;
        {
            std::lock_guard<std::mutex> lock(pool_mutex_);
            if (pending_conns_.size() >= max_queue_cap) {
                rejected_overload = true;
            } else {
                pending_conns_.push_back(std::move(conn));
                const size_t desired_workers =
                    std::min(pool_cap, busy_workers_ + pending_conns_.size());
                while (workers_.size() < desired_workers) {
                    auto slot = std::make_unique<WorkerSlot>();
                    WorkerSlot* raw_slot = slot.get();
                    try {
                        slot->thread = std::thread(&HttpServer::worker_loop, this, raw_slot);
                        workers_.push_back(std::move(slot));
                    } catch (const std::exception& e) {
                        LogRecord erec{};
                        erec.level = "error";
                        erec.event = "thread_spawn_failed";
                        erec.error_type = "server_error";
                        erec.message = e.what();
                        emit_log(erec, std::string("[http] thread spawn failed: ") + e.what());
                        break;
                    }
                }
                if (workers_.empty() && !pending_conns_.empty()) {
                    conn = std::move(pending_conns_.back());
                    pending_conns_.pop_back();
                    rejected_no_worker = true;
                }
            }
        }
        if (rejected_overload) {
            leave_queue(*conn);
            reject_connection_503(conn->fd,
                                  "server overloaded: max concurrent connections reached", conn.get());
            ::close(conn->fd);
            conn->fd = -1;
            connections_active_.fetch_sub(1, std::memory_order_acq_rel);
        } else if (rejected_no_worker) {
            leave_queue(*conn);
            reject_connection_503(conn->fd, "server overloaded: worker thread unavailable", conn.get());
            ::close(conn->fd);
            conn->fd = -1;
            connections_active_.fetch_sub(1, std::memory_order_acq_rel);
        } else {
            pool_cv_.notify_one();
        }
    };

    auto add_to_epoll = [&](std::unique_ptr<ConnState> conn) {
        epoll_event ev{};
        ev.events = EPOLLIN | EPOLLRDHUP;
        ev.data.fd = conn->fd;
        if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, conn->fd, &ev) != 0) {
            close_io_conn(std::move(conn), false);
            return;
        }
        const int fd = conn->fd;
        io_conns.emplace(fd, std::move(conn));
    };

    auto arm_returned_conn = [&](std::unique_ptr<ConnState> conn) {
        if (!conn || conn->fd < 0) return;
        const auto now = std::chrono::steady_clock::now();
        conn->read_start = now;
        if (shutting_down_.load(std::memory_order_acquire)) {
            if (!conn->buffer.empty()) {
                reject_connection_503(conn->fd, "server is shutting down", conn.get());
            }
            close_io_conn(std::move(conn), false);
            return;
        }
        if (conn->buffer.empty()) {
            conn->reading_started = false;
            conn->has_deadline = (cfg_.keep_alive_timeout_ms > 0);
            conn->deadline = now + std::chrono::milliseconds(cfg_.keep_alive_timeout_ms);
            add_to_epoll(std::move(conn));
            return;
        }
        // Pipelined bytes already buffered from previous request: parse immediately!
        conn->reading_started = true;
        enter_queue(*conn);
        const uint32_t read_timeout_ms = read_timeout_ms_.load(std::memory_order_relaxed);
        conn->has_deadline = (read_timeout_ms > 0);
        conn->deadline = now + std::chrono::milliseconds(read_timeout_ms);
        const auto outcome = conn->advance_parse(
            0, cfg_.max_header_bytes, max_body_bytes_.load(std::memory_order_relaxed));
        if (outcome.status == ReadStepStatus::Ready) {
            dispatch_ready_conn(std::move(conn));
        } else if (outcome.status == ReadStepStatus::Error) {
            requests_total_.fetch_add(1, std::memory_order_relaxed);
            requests_error_.fetch_add(1, std::memory_order_relaxed);
            send_early_response(
                conn->fd, json_error(outcome.error_code, outcome.error_text, outcome.error_msg),
                *conn, true);
            close_io_conn(std::move(conn), false);
        } else {
            add_to_epoll(std::move(conn));
        }
    };

    auto drain_returned_conns = [&]() {
        std::deque<std::unique_ptr<ConnState>> batch;
        {
            std::lock_guard<std::mutex> lock(returned_mutex_);
            batch.swap(returned_conns_);
        }
        for (auto& conn : batch) {
            arm_returned_conn(std::move(conn));
        }
    };

    auto handle_conn_readable = [&](int fd, uint32_t ev_mask) {
        auto it = io_conns.find(fd);
        if (it == io_conns.end()) return;
        ConnState& conn = *it->second;

        if ((ev_mask & (EPOLLERR | EPOLLHUP)) != 0 && (ev_mask & EPOLLIN) == 0) {
            auto owned = std::move(it->second);
            io_conns.erase(it);
            if (ev_mask & EPOLLERR) {
                record_aborted_read(*owned);
            } else if (!owned->buffer.empty()) {
                requests_total_.fetch_add(1, std::memory_order_relaxed);
                requests_error_.fetch_add(1, std::memory_order_relaxed);
                const char* msg = (owned->header_end == std::string::npos)
                                      ? "incomplete HTTP header block"
                                      : (owned->scan.is_chunked ? "incomplete chunked request body"
                                                                : "incomplete HTTP body");
                send_early_response(fd, json_error(400, "Bad Request", msg), *owned,
                                    true);
            }
            close_io_conn(std::move(owned), true);
            return;
        }

        for (;;) {
            char* rx_ptr = small_chunk;
            size_t rx_cap = sizeof(small_chunk);
            if (conn.header_end != std::string::npos &&
                (conn.scan.is_chunked ||
                 (conn.scan.has_cl && conn.scan.content_len > sizeof(small_chunk)))) {
                if (!big_chunk) {
                    big_chunk = std::make_unique<char[]>(kBigChunkSize);
                }
                rx_ptr = big_chunk.get();
                rx_cap = kBigChunkSize;
            }
            const ssize_t n = ::recv(fd, rx_ptr, rx_cap, MSG_DONTWAIT);
            if (n > 0) {
                const size_t prev_size = conn.buffer.size();
                if (!conn.reading_started) {
                    conn.reading_started = true;
                    conn.read_start = std::chrono::steady_clock::now();
                    enter_queue(conn);
                    // Switch from keep_alive_timeout_ms to read_timeout_ms once first byte arrives.
                    const uint32_t read_timeout_ms =
                        read_timeout_ms_.load(std::memory_order_relaxed);
                    conn.has_deadline = (read_timeout_ms > 0);
                    conn.deadline =
                        conn.read_start + std::chrono::milliseconds(read_timeout_ms);
                }
                conn.buffer.append(rx_ptr, static_cast<size_t>(n));
                const auto outcome = conn.advance_parse(
                    prev_size, cfg_.max_header_bytes,
                    max_body_bytes_.load(std::memory_order_relaxed));
                if (outcome.status == ReadStepStatus::Ready) {
                    auto owned = std::move(it->second);
                    io_conns.erase(it);
                    (void)::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, nullptr);
                    dispatch_ready_conn(std::move(owned));
                    return;
                }
                if (outcome.status == ReadStepStatus::Error) {
                    auto owned = std::move(it->second);
                    io_conns.erase(it);
                    requests_total_.fetch_add(1, std::memory_order_relaxed);
                    requests_error_.fetch_add(1, std::memory_order_relaxed);
                    send_early_response(
                        fd, json_error(outcome.error_code, outcome.error_text, outcome.error_msg),
                        *owned, true);
                    close_io_conn(std::move(owned), true);
                    return;
                }
                continue;
            }
            if (n == 0) {
                auto owned = std::move(it->second);
                io_conns.erase(it);
                if (!owned->buffer.empty()) {
                    requests_total_.fetch_add(1, std::memory_order_relaxed);
                    requests_error_.fetch_add(1, std::memory_order_relaxed);
                    const char* msg = (owned->header_end == std::string::npos)
                                          ? "incomplete HTTP header block"
                                          : (owned->scan.is_chunked
                                                 ? "incomplete chunked request body"
                                                 : "incomplete HTTP body");
                    send_early_response(fd, json_error(400, "Bad Request", msg), *owned,
                                        true);
                }
                close_io_conn(std::move(owned), true);
                return;
            }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            auto owned = std::move(it->second);
            io_conns.erase(it);
            record_aborted_read(*owned);
            close_io_conn(std::move(owned), true);
            return;
        }
    };

    while (running_.load(std::memory_order_acquire)) {
        drain_returned_conns();

        int wait_ms = 50;
        if (!io_conns.empty()) {
            const auto now = std::chrono::steady_clock::now();
            int64_t min_rem = 50;
            for (const auto& [fd, c] : io_conns) {
                (void)fd;
                if (!c->has_deadline) continue;
                const int64_t rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(c->deadline - now)
                        .count();
                if (rem <= 0) {
                    min_rem = 0;
                    break;
                }
                if (rem < min_rem) min_rem = rem;
            }
            wait_ms =
                (min_rem == 0) ? 0 : static_cast<int>(std::clamp<int64_t>(min_rem, 1, 50));
        }

        const int n_ev = ::epoll_wait(epoll_fd_, events.data(), kMaxEpollEvents, wait_ms);
        if (n_ev < 0) {
            if (errno == EINTR) continue;
            break;
        }

        for (int i = 0; i < n_ev; ++i) {
            const int ev_fd = events[static_cast<size_t>(i)].data.fd;
            const uint32_t ev_mask = events[static_cast<size_t>(i)].events;

            if (ev_fd == wake_pipe_[0]) {
                char drain[64];
                while (::read(wake_pipe_[0], drain, sizeof(drain)) > 0) {}
                drain_returned_conns();
                continue;
            }

            if (ev_fd == listen_fd_) {
                while (running_.load(std::memory_order_acquire)) {
                    const int client_fd =
                        ::accept4(listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                    if (client_fd < 0) {
                        if (errno == EINTR) continue;
                        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                        break;
                    }
                    if (shutting_down_.load(std::memory_order_acquire)) {
                        reject_connection_503(client_fd, "server is shutting down");
                        ::close(client_fd);
                        continue;
                    }
                    if (cfg_.max_concurrent_connections > 0) {
                        const uint64_t cur = connections_active_.load(std::memory_order_acquire);
                        if (cur >= cfg_.max_concurrent_connections) {
                            reject_connection_503(
                                client_fd,
                                "server overloaded: max concurrent connections reached");
                            ::close(client_fd);
                            continue;
                        }
                    }
                    int nodelay = 1;
                    (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay,
                                       sizeof(nodelay));
                    connections_active_.fetch_add(1, std::memory_order_acq_rel);

                    auto conn = std::make_unique<ConnState>();
                    conn->fd = client_fd;
                    conn->buffer.reserve(4096);
                    conn->read_start = std::chrono::steady_clock::now();
                    const uint32_t read_timeout_ms =
                        read_timeout_ms_.load(std::memory_order_relaxed);
                    conn->has_deadline = (read_timeout_ms > 0);
                    conn->deadline =
                        conn->read_start + std::chrono::milliseconds(read_timeout_ms);
                    add_to_epoll(std::move(conn));
                }
                continue;
            }

            handle_conn_readable(ev_fd, ev_mask);
        }

        // Sweep idle keep-alive and read timeouts across epoll-managed connections.
        if (!io_conns.empty()) {
            const auto now = std::chrono::steady_clock::now();
            std::vector<int> expired_fds;
            for (const auto& [fd, c] : io_conns) {
                if (c->has_deadline && now >= c->deadline) {
                    expired_fds.push_back(fd);
                }
            }
            for (int fd : expired_fds) {
                auto it = io_conns.find(fd);
                if (it == io_conns.end()) continue;
                auto owned = std::move(it->second);
                io_conns.erase(it);
                if (!owned->buffer.empty()) {
                    // Slow connection / partial header or body read timeout (慢速连接拖延读取超时) -> 408 Request Timeout.
                    requests_total_.fetch_add(1, std::memory_order_relaxed);
                    requests_error_.fetch_add(1, std::memory_order_relaxed);
                    send_early_response(
                        fd, json_error(408, "Request Timeout", "request read timed out"),
                        *owned, true);
                }
                // RFC 9112 §9.8: 0-byte preconnect or idle keep-alive closes silently without 408.
                close_io_conn(std::move(owned), true);
            }
        }
    }

    // Graceful shutdown cleanup for all epoll-managed connections:
    // - Idle keep-alive / 0-byte connections (buffer.empty()) close SILENTLY (no spurious 503).
    // - In-progress partial requests (!buffer.empty()) receive 503 Service Unavailable.
    for (auto& [fd, conn] : io_conns) {
        (void)fd;
        if (!conn) continue;
        if (!conn->buffer.empty()) {
            reject_connection_503(conn->fd, "server is shutting down", conn.get());
        }
        close_io_conn(std::move(conn), true);
    }
    io_conns.clear();
}

} // namespace q4::engine
