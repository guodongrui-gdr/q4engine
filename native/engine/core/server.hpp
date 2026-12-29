#pragma once

#include "engine/core/chat_types.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4::engine {

class RequestHistory;
class RequestScope;

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
    size_t operator()(const char* s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct TransparentStringEqual {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

struct ClientEndpoint {
    std::string ip;
    uint16_t port = 0;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string version = "HTTP/1.1";
    // Header keys stored lowercased for case-insensitive lookup.
    std::unordered_map<std::string, std::string, TransparentStringHash, TransparentStringEqual>
        headers;
    std::string body;
    ClientEndpoint peer{};

    std::string_view header(std::string_view key) const;
};

struct HttpResponse {
    int status_code = 200;
    std::string status_text = "OK";
    std::string content_type = "application/json";
    std::string body;
    std::vector<std::pair<std::string, std::string>> extra_headers;
    // When set (e.g. for HEAD responses), emits this Content-Length header with empty body.
    std::optional<size_t> content_length_override;
    // When false, format_http_response will not inject a fallback wildcard ACAO header.
    bool default_cors_wildcard = true;
    // When true, emits Connection: keep-alive (and optional Keep-Alive header).
    bool keep_alive = false;
    uint32_t keep_alive_timeout_seconds = 5;
    size_t keep_alive_max_requests = 100;
};

enum class LogFormat {
    Text,
    Json,
};

struct LogRecord {
    std::string_view level = "info";
    std::string_view event = "request";
    std::string_view req_id{};
    std::string_view method{};
    std::string_view path{};
    std::optional<int> status{};
    std::optional<double> latency_ms{};
    std::optional<size_t> prompt_tokens{};
    std::optional<size_t> completion_tokens{};
    std::optional<size_t> prefix_matched{};
    std::string_view finish_reason{};
    std::optional<bool> stream{};
    std::optional<size_t> tool_calls{};
    std::string_view error_type{};
    std::string_view message{};
    ClientEndpoint peer{};
    std::string_view user_agent{};
    std::optional<double> queue_wait_ms{};
    std::optional<double> ttft_ms{};
    std::optional<double> decode_tok_s{};
    std::optional<size_t> prefill_recompute_tokens{};
    std::optional<double> tokenize_ms{};
    std::optional<double> first_step_ms{};
    std::optional<double> first_token_callback_ms{};
};

bool parse_log_format(std::string_view value, LogFormat& out) noexcept;
std::string_view log_format_name(LogFormat fmt) noexcept;
std::string format_log_timestamp_iso8601();
std::string format_log_json(const LogRecord& rec, std::string_view ts = {});
void write_log_line(FILE* stream, std::string_view line);

struct ServerMetrics {
    uint64_t requests_total = 0;
    uint64_t requests_active = 0;
    uint64_t requests_queued = 0;
    uint64_t requests_error = 0;
    uint64_t requests_cancelled = 0;
    uint64_t requests_rejected_503 = 0;
    uint64_t connections_active = 0;
    uint64_t connections_max = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t completion_tokens_total = 0;
    uint64_t prefill_tokens_total = 0;
    uint64_t decode_tokens_total = 0;
    uint64_t prefix_hit_tokens_total = 0;
    uint64_t mtp_accepted_tokens_total = 0;
    uint64_t mtp_rejected_tokens_total = 0;
    uint64_t resident_tail_hits_total = 0;
    uint64_t ttft_samples = 0;
    double ttft_ms_sum = 0.0;
    uint64_t tpot_samples = 0;
    double tpot_ms_sum = 0.0;
    double uptime_seconds = 0.0;
};

// Lightweight SSE writer over a POSIX fd or string sink (for unit testing).
class SseWriter {
public:
    using SendFn = std::function<bool(std::string_view)>;

    explicit SseWriter(SendFn send_fn, bool chunked_transfer = true);

    void set_cors_origin(std::string origin);
    void add_header(std::string name, std::string value);

    bool send_headers(int status_code = 200, std::string_view status_text = "OK");
    bool send_data(std::string_view json_payload, std::string_view event = "");
    bool send_done();
    bool ok() const { return ok_; }
    bool headers_sent() const { return headers_sent_; }

private:
    bool write_raw(std::string_view data);

    SendFn send_fn_;
    bool chunked_transfer_ = true;
    bool headers_sent_ = false;
    bool finished_ = false;
    bool ok_ = true;
    std::string cors_origin_ = "*";
    std::vector<std::pair<std::string, std::string>> extra_headers_;
    std::string scratch_; // reusable zero-alloc-per-token SSE framing buffer
};

struct HttpServerConfig {
    std::string bind_address = "127.0.0.1";
    // Default bind port; use 0 for ephemeral loopback port in tests.
    uint16_t port = 8080;
    std::string model_id = "Qwen4-35B-A3B-FP8";
    std::string model_root;  // Local configuration only. HTTP metadata uses the public model_id.
    SamplingParams default_sampling{};
    std::string api_key;           // optional Bearer API key; empty disables auth
    std::string cors_origin = "*"; // optional CORS allowed origin(s); empty disables ACAO
    LogFormat log_format = LogFormat::Text; // text (default) or single-line json
    size_t max_body_bytes = 16ULL * 1024ULL * 1024ULL;
    size_t max_header_bytes = 64ULL * 1024ULL;
    size_t max_concurrent_connections = 128;
    uint32_t read_timeout_ms = 30000;
    uint32_t write_timeout_ms = 30000;
    uint32_t shutdown_drain_timeout_ms = 5000;
    uint32_t retry_after_seconds = 1;
    bool enable_keep_alive = true;
    uint32_t keep_alive_timeout_ms = 5000;
    size_t keep_alive_max_requests = 100;
    size_t max_tokens_limit = 1048576;
    int listen_backlog = 64;
    size_t max_model_len = 1048576;
};

struct HttpRuntimeOptions {
    std::string cors_origin = "*";
    size_t max_body_bytes = 16ULL * 1024ULL * 1024ULL;
    uint32_t read_timeout_ms = 30000;
    uint32_t write_timeout_ms = 30000;
    uint32_t shutdown_timeout_ms = 5000;
};

// Load default SamplingParams from <model_dir>/generation_config.json.
// Returns true on success; returns false (leaving `out` untouched) if missing or invalid.
bool load_generation_config_sampling(const std::string& model_dir,
                                     SamplingParams& out,
                                     std::string* error = nullptr);

// Low-level HTTP/1.1 & SSE helpers (exposed for direct CPU/socketpair testing).
bool is_valid_utf8(std::string_view input) noexcept;
bool is_valid_json_object(std::string_view input);
bool constant_time_equals(std::string_view a, std::string_view b) noexcept;
bool parse_http_request(std::string_view raw, HttpRequest& out, std::string& error);
bool should_keep_alive_http(const HttpRequest& req,
                            const HttpServerConfig& cfg,
                            size_t requests_served_on_conn,
                            bool shutting_down) noexcept;
std::string format_http_response(const HttpResponse& response);
std::string format_sse_event(std::string_view data, std::string_view event = "");
void json_escape_into(std::string& dst, std::string_view input);
void json_escape_log_into(std::string& dst, std::string_view input);
std::string json_escape(std::string_view input);

// Lightweight C++20 POSIX-socket HTTP/1.1 + SSE server implementing:
//   GET/HEAD /health, GET/HEAD /ping, GET/HEAD /ready
//   GET      /version
//   GET      /v1/models, GET /v1/models/<id>
//   POST     /v1/completions
//   POST     /v1/chat/completions
//   GET      /metrics
//   OPTIONS  *
// Zero external web framework dependencies.
class HttpServer {
public:
    using StreamCallback = std::function<bool(std::string_view delta_text)>;
    using ReasoningStreamCallback =
        std::function<bool(std::string_view content_delta, std::string_view reasoning_delta)>;
    using ChatFullStreamCallback = std::function<bool(const ChatStreamEvent& event)>;
    using CompletionHandler = std::function<GenerationResult(
        const CompletionRequest& req, const StreamCallback& on_delta)>;
    using ChatCompletionHandler = std::function<GenerationResult(
        const ChatCompletionRequest& req, const StreamCallback& on_delta)>;
    using ChatReasoningCompletionHandler = std::function<GenerationResult(
        const ChatCompletionRequest& req, const ReasoningStreamCallback& on_delta)>;
    using ChatFullCompletionHandler = std::function<GenerationResult(
        const ChatCompletionRequest& req, const ChatFullStreamCallback& on_event)>;
    using MetricsProvider = std::function<std::string()>;
    using HealthProvider = std::function<bool()>;

    explicit HttpServer(HttpServerConfig config = {});
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void set_completion_handler(CompletionHandler handler);
    void set_chat_completion_handler(ChatCompletionHandler handler);
    void set_chat_reasoning_stream_handler(ChatReasoningCompletionHandler handler);
    void set_chat_full_stream_handler(ChatFullCompletionHandler handler);
    // Register before start. Administration requires a separate key and a loopback peer.
    using AdminHandler = std::function<HttpResponse(const HttpRequest&)>;
    void set_admin_handler(std::string key, AdminHandler handler);
    std::string_view run_id() const noexcept;
    std::string shutdown_request_snapshot() const;
    void block_backend() noexcept { blocked_.store(true); }
    void with_drained_backend(const std::function<void()>& apply);
    void publish_defaults(const SamplingParams& sampling,
                          LogFormat format,
                          size_t model_limit,
                          const HttpRuntimeOptions* http = nullptr);
    void set_metrics_provider(MetricsProvider provider);
    void set_health_provider(HealthProvider provider);
    void set_ready_provider(HealthProvider provider);

    // Dispatch a parsed request directly (no sockets required).
    HttpResponse handle_request(const HttpRequest& req);

    // Serve a single HTTP/1.1 connection (including keep-alive & SSE streaming) over an open
    // POSIX fd (works with socketpair() or accepted TCP sockets).
    void serve_connection(int fd);

    // Start/stop non-blocking epoll loopback/TCP listener loop on a background thread.
    // Returns false with error description on bind/listen failure.
    bool start(std::string* error = nullptr);
    void stop();
    bool is_running() const { return running_.load(std::memory_order_acquire); }
    bool is_shutting_down() const { return shutting_down_.load(std::memory_order_acquire); }
    LogFormat log_format() const noexcept { return log_format_.load(); }
    uint16_t bound_port() const { return bound_port_.load(); }
    // Number of currently active/queued worker request tasks (0 when idle or stopped).
    size_t tracked_connection_threads() const;
    // Number of persistent worker threads currently alive in the bounded pool.
    size_t worker_pool_size() const;

    ServerMetrics metrics_snapshot() const;
    void record_prefix_hits(uint64_t tokens, uint64_t tail_hits = 0);
    void record_mtp_stats(uint64_t accepted, uint64_t rejected);
    void record_latency_stats(double ttft_ms, double tpot_ms);
    void record_prefill_decode_tokens(uint64_t prefill_tokens, uint64_t decode_tokens);

    // Format default Prometheus metrics text.
    std::string format_metrics_prometheus() const;

private:
    struct ConnState;

    bool backend_healthy() const;
    HttpResponse handle_health() const;
    HttpResponse handle_ready() const;
    HttpResponse handle_version() const;
    HttpResponse handle_models() const;
    HttpResponse handle_model_by_id(std::string_view id);
    HttpResponse handle_options(const HttpRequest& req) const;
    HttpResponse handle_metrics() const;
    HttpResponse handle_completions_sync(const HttpRequest& req,
                                         RequestScope& trace,
                                         void* pre_parsed_json = nullptr,
                                         int client_fd = -1,
                                         std::string_view request_id = {});
    HttpResponse handle_chat_completions_sync(const HttpRequest& req,
                                              RequestScope& trace,
                                              void* pre_parsed_json = nullptr,
                                              int client_fd = -1,
                                              std::string_view request_id = {});
    void handle_completions_stream(const HttpRequest& req,
                                   RequestScope& trace,
                                   SseWriter& sse,
                                   void* pre_parsed_json = nullptr,
                                   int client_fd = -1,
                                   std::string_view request_id = {});
    void handle_chat_completions_stream(const HttpRequest& req,
                                        RequestScope& trace,
                                        SseWriter& sse,
                                        void* pre_parsed_json = nullptr,
                                        int client_fd = -1,
                                        std::string_view request_id = {});

    bool is_auth_exempt(const HttpRequest& req) const noexcept;
    bool is_authorized(const HttpRequest& req) const noexcept;
    HttpResponse make_unauthorized_response() const;
    std::string generate_request_id();
    std::string resolve_request_id(const HttpRequest& req);
    std::string resolve_cors_origin(const HttpRequest* req, bool& emit_vary) const;
    void finalize_response(const HttpRequest* req,
                           HttpResponse& resp,
                           std::string_view request_id) const;
    void emit_log(const LogRecord& rec, std::string_view text_fallback = {}) const;

    struct WorkerSlot {
        std::mutex fd_mutex;
        int active_fd = -1;
        std::thread thread;

        void set_fd(int fd) noexcept;
        void force_shutdown() noexcept;
        void close_fd() noexcept;
    };

    void wake_reactor() noexcept;
    void accept_loop();
    void worker_loop(WorkerSlot* slot);
    void serve_connection_impl(int fd, int wake_fd);
    bool dispatch_connection_request(ConnState& conn);
    void record_aborted_read(const ConnState& conn);
    void send_early_response(int fd,
                             HttpResponse resp,
                             const ConnState& conn,
                             bool non_blocking_best_effort);
    void reject_connection_503(int fd, std::string_view reason, const ConnState* conn = nullptr);
    bool send_all(int fd, std::string_view data, RequestScope* trace = nullptr) const;
    bool is_fd_broken(int fd) const noexcept;

    SamplingParams sampling_defaults() const;
    HttpServerConfig cfg_;
    std::atomic<LogFormat> log_format_;
    std::atomic<size_t> model_limit_;
    std::atomic<size_t> max_body_bytes_;
    std::atomic<uint32_t> read_timeout_ms_;
    std::atomic<uint32_t> write_timeout_ms_;
    std::atomic<uint32_t> shutdown_drain_timeout_ms_;
    std::string admin_key_;
    AdminHandler admin_handler_;
    std::unique_ptr<RequestHistory> history_;
    std::shared_timed_mutex backend_access_;
    std::atomic<bool> blocked_{false};
    std::atomic<bool> draining_{false};
    std::chrono::steady_clock::time_point start_time_;
    mutable std::mutex callback_mutex_;
    CompletionHandler completion_handler_;
    ChatCompletionHandler chat_handler_;
    ChatReasoningCompletionHandler chat_reasoning_handler_;
    ChatFullCompletionHandler chat_full_handler_;
    MetricsProvider metrics_provider_;
    HealthProvider health_provider_;
    HealthProvider ready_provider_;

    // Lock-free counters eliminate mutex contention under concurrent B=4..16 clients.
    std::atomic<uint64_t> requests_total_{0};
    std::atomic<uint64_t> requests_active_{0};
    std::atomic<uint64_t> requests_queued_{0};
    std::atomic<uint64_t> requests_error_{0};
    std::atomic<uint64_t> requests_cancelled_{0};
    std::atomic<uint64_t> requests_rejected_503_{0};
    std::atomic<uint64_t> connections_active_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> completion_tokens_total_{0};
    std::atomic<uint64_t> prefill_tokens_total_{0};
    std::atomic<uint64_t> decode_tokens_total_{0};
    std::atomic<uint64_t> prefix_hit_tokens_total_{0};
    std::atomic<uint64_t> mtp_accepted_tokens_total_{0};
    std::atomic<uint64_t> mtp_rejected_tokens_total_{0};
    std::atomic<uint64_t> resident_tail_hits_total_{0};
    std::atomic<uint64_t> ttft_samples_{0};
    std::atomic<uint64_t> ttft_us_sum_{0};
    std::atomic<uint64_t> tpot_samples_{0};
    std::atomic<uint64_t> tpot_us_sum_{0};
    std::atomic<uint64_t> request_seq_{1};
    std::atomic<uint64_t> request_id_seq_{1};
    uint64_t instance_nonce_ = 0;

    std::atomic<bool> running_{false};
    // Stop admission immediately, then cancel active handlers only after the deadline.
    std::atomic<bool> shutting_down_{false};
    std::atomic<bool> force_cancel_{false};
    std::atomic<uint16_t> bound_port_{0};
    int listen_fd_ = -1;
    int epoll_fd_ = -1;
    int wake_pipe_[2]{-1, -1};
    std::thread accept_thread_;
    mutable std::mutex stop_mutex_;
    mutable std::mutex pool_mutex_;
    std::condition_variable pool_cv_;
    std::deque<std::unique_ptr<ConnState>> pending_conns_;
    std::vector<std::unique_ptr<WorkerSlot>> workers_;
    size_t busy_workers_ = 0;
    bool pool_stopping_ = false;

    std::mutex returned_mutex_;
    std::deque<std::unique_ptr<ConnState>> returned_conns_;
};

} // namespace q4::engine
