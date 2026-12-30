#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4::engine {

struct GenerationResult;
struct HttpResponse;

// A trace contains only counters, timings and fixed status values. In particular
// the ID is allocated here, independently of any client-supplied request header.
class RequestHistory;
class RequestScope;
struct RequestSample;

class RequestProgress {
public:
    using Clock = std::chrono::steady_clock;
    RequestProgress(int64_t request_id, Clock::time_point read_start);
    int64_t request_id() const noexcept { return id_; }
    void set_stream(bool stream) noexcept;
    void tokenizing(bool stream, Clock::time_point started = Clock::now()) noexcept;
    void tokenized(size_t count, std::optional<double> duration_ms) noexcept;
    void submitted() noexcept;
    void admitted(double queue_ms, size_t matched, size_t recompute) noexcept;
    void prefill_started() noexcept;
    void prefill_processed(size_t count, bool last) noexcept;
    void token() noexcept;
    void verified(size_t drafted_total, size_t accepted_total) noexcept;

private:
    friend class RequestHistory;
    friend class RequestScope;

    int64_t elapsed_ns() const noexcept;
    RequestSample snapshot() const noexcept;

    const int64_t id_;
    const Clock::time_point start_;
    const int64_t started_at_ms_;
    // The scheduler and HTTP caller each publish their own counters. A reader
    // never locks the scheduler or reads a mutable backend request object.
    std::atomic<int> stream_{-1};
    std::atomic<int64_t> tokenize_start_{-1}, tokenize_ns_{-1}, prompt_{-1};
    std::atomic<int64_t> submitted_{-1}, admitted_{-1}, matched_{-1}, recompute_{-1};
    std::atomic<int64_t> chunk_start_{-1}, chunk_end_{-1}, chunk_wait_{0};
    std::atomic<int64_t> prefill_tokens_{0}, prefill_end_{-1};
    std::atomic<int64_t> first_token_{-1}, generated_{0};
    std::atomic<int64_t> drafted_{0}, accepted_{0}, verify_steps_{0};
};

// One scope per dispatched inference request, including rejected requests and
// streams that fail after sending HTTP 200. Other routes never enter the history.
class RequestScope {
public:
    explicit RequestScope(RequestHistory* history, RequestProgress::Clock::time_point read_start = {});
    ~RequestScope();
    RequestScope(const RequestScope&) = delete;
    RequestScope& operator=(const RequestScope&) = delete;

    const std::shared_ptr<RequestProgress>& progress() const noexcept { return progress_; }
    void status(int code) noexcept { status_ = code; }
    void transport_error(bool timeout) noexcept;
    void result(int status, const GenerationResult* res, bool failed = false) noexcept;

private:
    RequestHistory* history_;
    std::shared_ptr<RequestProgress> progress_;
    int status_ = 500;
    bool failed_ = false;
    bool cancelled_ = false;
    bool timeout_ = false;
    const char* reason_ = nullptr;
    int64_t completion_tokens_ = -1;
    double ttft_ms_ = -1;
    double tpot_ms_ = -1;
    double queue_ms_ = -1;
};

class RequestHistory {
public:
    explicit RequestHistory(std::string model_id);
    ~RequestHistory();
    const std::string& run_id() const noexcept { return run_id_; }
    void incomplete(std::optional<int> status, RequestProgress::Clock::time_point read_start);
    HttpResponse read(std::string_view query) const;
    bool allows_trace_headers(std::string_view grant) const noexcept;
    std::string shutdown_snapshot() const;

private:
    friend class RequestScope;
    std::shared_ptr<RequestProgress> begin(RequestProgress::Clock::time_point read_start);
    void finish(const RequestSample& sample);
    std::string page(int64_t after, size_t limit) const;

    const std::string run_id_;
    const std::string trace_grant_;
    const std::string model_id_;
    mutable std::mutex mutex_;
    int64_t request_id_ = 0;
    int64_t latest_ = 0;
    std::unordered_map<int64_t, std::shared_ptr<RequestProgress>> active_;
    std::vector<RequestSample> completed_;
};

} // namespace q4::engine
