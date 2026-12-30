#include "engine/core/request_trace.hpp"

#include "engine/core/http_codec.hpp"
#include "engine/core/json.hpp"
#include "engine/core/server.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <unistd.h>

namespace q4::engine {

namespace {

constexpr int64_t kRetainedRequests = 4096;
constexpr double kNsPerMs = 1e6;
constexpr auto relaxed = std::memory_order_relaxed;

int64_t unix_ms() noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string random_hex_id() {
    unsigned char bytes[16];
    if (::getentropy(bytes, sizeof(bytes)) != 0) {
        throw std::runtime_error("Could not initialize request tracking");
    }
    constexpr char digits[] = "0123456789abcdef";
    std::string id;
    id.reserve(2 * sizeof(bytes));
    for (const auto byte : bytes) {
        id.push_back(digits[byte >> 4]);
        id.push_back(digits[byte & 15u]);
    }
    return id;
}

bool parse_page(std::string_view query, int64_t& after, int64_t& limit) {
    bool seen_after = false, seen_limit = false;
    while (!query.empty()) {
        const auto end = query.find('&');
        const auto pair = query.substr(0, end);
        const auto equals = pair.find('=');
        if (equals == std::string_view::npos) return false;
        const auto key = pair.substr(0, equals);
        const auto number = pair.substr(equals + 1);
        if (number.empty() || number.front() < '0' || number.front() > '9') return false;
        int64_t value;
        const auto last = number.data() + number.size();
        const auto [ptr, ec] = std::from_chars(number.data(), last, value);
        if (ec != std::errc{} || ptr != last) return false;
        if (key == "after" && !seen_after) {
            seen_after = true;
            after = value;
        } else if (key == "limit" && !seen_limit && value >= 1 && value <= 1024) {
            seen_limit = true;
            limit = value;
        } else {
            return false;
        }
        if (end == std::string_view::npos) break;
        query.remove_prefix(end + 1);
        if (query.empty()) return false;
    }
    return true;
}

const char* finish_reason(std::string_view value) noexcept {
    if (value.empty() || value == "stop") return "stop";
    if (value == "length") return "length";
    if (value == "tool_calls") return "tool_calls";
    return "other";
}

} // namespace

struct RequestSample {
    int64_t request_id = 0;
    int64_t seq = 0;
    int64_t started_at_ms = 0;
    int64_t ended_at_ms = -1;
    int stream = -1;
    const char* phase = "received";
    const char* reason = nullptr;
    int status = -1;
    double elapsed_ms = 0;
    double tokenize_ms = -1, queue_wait_ms = -1, prefill_wait_ms = -1, prefill_ms = -1;
    double ttft_ms = -1, decode_ms = -1, tpot_ms = -1;
    int64_t prompt_tokens = -1, prefill_tokens = -1, completion_tokens = -1;
    int64_t matched = -1, recompute = -1;
    int64_t drafted = -1, accepted = -1, verify_steps = -1;

    json::Value json() const {
        auto metric = [](auto value) {
            return value >= 0 && std::isfinite(value) ? json::Value(value) : json::Value{};
        };
        return json::Value::Object{
            {"request_id", request_id}, {"seq", seq ? json::Value(seq) : json::Value{}},
            {"started_at_ms", started_at_ms}, {"ended_at_ms", metric(ended_at_ms)},
            {"stream", stream < 0 ? json::Value{} : json::Value(stream != 0)},
            {"phase", phase}, {"http_status", metric(status)},
            {"finish_reason", reason ? json::Value(reason) : json::Value{}},
            {"elapsed_ms", elapsed_ms}, {"tokenize_ms", metric(tokenize_ms)},
            {"queue_wait_ms", metric(queue_wait_ms)}, {"prefill_wait_ms", metric(prefill_wait_ms)},
            {"prefill_ms", metric(prefill_ms)}, {"ttft_ms", metric(ttft_ms)},
            {"decode_ms", metric(decode_ms)}, {"tpot_ms", metric(tpot_ms)},
            {"decode_tok_s", tpot_ms > 0 ? metric(1000.0 / tpot_ms) : json::Value{}},
            {"prompt_tokens", metric(prompt_tokens)}, {"prefill_tokens", metric(prefill_tokens)},
            {"completion_tokens", metric(completion_tokens)},
            {"prefix_matched_tokens", metric(matched)}, {"prefill_recompute_tokens", metric(recompute)},
            {"drafted_tokens", metric(drafted)}, {"accepted_tokens", metric(accepted)},
            {"accept_rate", drafted > 0 ? metric(static_cast<double>(accepted) / drafted) : json::Value{}},
            {"verify_steps", metric(verify_steps)}};
    }
};

RequestProgress::RequestProgress(int64_t id, Clock::time_point read_start)
    : id_(id),
      start_(read_start == Clock::time_point{} ? Clock::now() : read_start),
      started_at_ms_(unix_ms() - elapsed_ns() / 1'000'000) {}

int64_t RequestProgress::elapsed_ns() const noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count();
}

void RequestProgress::set_stream(bool stream) noexcept {
    stream_.store(stream, relaxed);
}

void RequestProgress::tokenizing(bool stream, Clock::time_point started) noexcept {
    set_stream(stream);
    tokenize_start_.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(started - start_).count(), relaxed);
}

void RequestProgress::tokenized(size_t count, std::optional<double> ms) noexcept {
    prompt_.store(static_cast<int64_t>(count), relaxed);
    tokenize_ns_.store(ms ? static_cast<int64_t>(*ms * kNsPerMs)
                          : elapsed_ns() - tokenize_start_.load(relaxed), relaxed);
}

void RequestProgress::submitted() noexcept {
    submitted_.store(elapsed_ns(), relaxed);
}

void RequestProgress::admitted(double queue_ms, size_t matched, size_t recompute) noexcept {
    matched_.store(static_cast<int64_t>(matched), relaxed);
    recompute_.store(static_cast<int64_t>(recompute), relaxed);
    const auto at = submitted_.load(relaxed) + static_cast<int64_t>(queue_ms * kNsPerMs);
    admitted_.store(std::min(at, elapsed_ns()), std::memory_order_release);
}

void RequestProgress::prefill_started() noexcept {
    const auto previous = std::max(admitted_.load(relaxed), chunk_end_.load(relaxed));
    const auto now = elapsed_ns();
    chunk_wait_.store(chunk_wait_.load(relaxed) + now - previous, relaxed);
    chunk_start_.store(now, std::memory_order_release);
}

void RequestProgress::prefill_processed(size_t count, bool last) noexcept {
    const auto end = elapsed_ns();
    prefill_tokens_.store(prefill_tokens_.load(relaxed) + static_cast<int64_t>(count), relaxed);
    if (last) prefill_end_.store(end, relaxed);
    chunk_end_.store(end, std::memory_order_release);
}

void RequestProgress::token() noexcept {
    const auto count = generated_.load(relaxed);
    if (!count) first_token_.store(elapsed_ns(), relaxed);
    generated_.store(count + 1, std::memory_order_release);
}

void RequestProgress::verified(size_t drafted_total, size_t accepted_total) noexcept {
    drafted_.store(static_cast<int64_t>(drafted_total), relaxed);
    accepted_.store(static_cast<int64_t>(accepted_total), relaxed);
    verify_steps_.store(verify_steps_.load(relaxed) + 1, std::memory_order_release);
}

RequestSample RequestProgress::snapshot() const noexcept {
    RequestSample out{};
    out.request_id = id_;
    out.started_at_ms = started_at_ms_;
    out.stream = stream_.load(relaxed);
    const auto now = elapsed_ns();
    out.elapsed_ms = now / kNsPerMs;
    const auto tokenize = tokenize_start_.load(relaxed);
    if (tokenize < 0) return out;
    out.phase = "tokenize";
    const auto tokenized = tokenize_ns_.load(relaxed);
    out.tokenize_ms = (tokenized < 0 ? now - tokenize : tokenized) / kNsPerMs;
    out.prompt_tokens = prompt_.load(relaxed);
    const auto submitted = submitted_.load(relaxed);
    if (submitted < 0) return out;
    out.phase = "admission";
    out.completion_tokens = generated_.load(std::memory_order_acquire);
    const auto first = first_token_.load(relaxed);
    const auto admitted = admitted_.load(std::memory_order_acquire);
    out.queue_wait_ms = ((admitted < 0 ? now : admitted) - submitted) / kNsPerMs;
    if (admitted >= 0) {
        out.matched = matched_.load(relaxed);
        out.recompute = recompute_.load(relaxed);
        out.prefill_tokens = prefill_tokens_.load(relaxed);
        out.verify_steps = verify_steps_.load(std::memory_order_acquire);
        out.accepted = accepted_.load(relaxed);
        out.drafted = std::max(out.accepted, drafted_.load(relaxed));
        // The scheduler can pause between Prefill chunks to serve Decode.
        // Charge these gaps to waiting, never to executed Prefill time.
        const auto started = chunk_start_.load(std::memory_order_acquire);
        const auto ended = chunk_end_.load(std::memory_order_acquire);
        const auto done = prefill_end_.load(relaxed);
        const bool processing = started > ended;
        out.phase = (done >= 0 || out.recompute == 0) ? "decode"
                  : processing ? "prefill" : "waiting_prefill";
        const auto until = std::min(done < 0 ? now : done, first < 0 ? now : first);
        const auto span = out.recompute == 0 ? 0 : std::max<int64_t>(0, until - admitted);
        auto waited = chunk_wait_.load(relaxed);
        if (done < 0 && !processing) waited += until - std::max(admitted, ended);
        waited = std::clamp<int64_t>(waited, 0, span);
        out.prefill_wait_ms = waited / kNsPerMs;
        if (started >= 0 || out.recompute == 0) out.prefill_ms = (span - waited) / kNsPerMs;
    }
    if (first >= 0) {
        out.phase = "decode";
        // Total time includes the upload and HTTP queue. TTFT starts at the
        // generation handler, matching the engine's latency counters.
        out.ttft_ms = (first - tokenize) / kNsPerMs;
        out.decode_ms = std::max<int64_t>(0, now - first) / kNsPerMs;
        if (out.completion_tokens > 1) out.tpot_ms = out.decode_ms / (out.completion_tokens - 1);
    }
    return out;
}

RequestScope::RequestScope(RequestHistory* history, RequestProgress::Clock::time_point read_start)
    : history_(history), progress_(history ? history->begin(read_start) : nullptr) {}

void RequestScope::transport_error(bool timeout) noexcept {
    timeout_ |= timeout;
    cancelled_ = true;
}

void RequestScope::result(int status, const GenerationResult* res, bool failed) noexcept {
    if (!progress_) return;
    status_ = status;
    failed_ = failed;
    if (!res) return;
    cancelled_ |= res->finish_reason == "cancelled";
    reason_ = finish_reason(res->finish_reason);
    progress_->prompt_.store(static_cast<int64_t>(res->prompt_tokens), relaxed);
    completion_tokens_ = static_cast<int64_t>(res->completion_tokens);
    if (res->completion_tokens && res->ttft_ms > 0) ttft_ms_ = res->ttft_ms;
    if (res->completion_tokens > 1 && res->tpot_ms > 0) tpot_ms_ = res->tpot_ms;
    if (res->queue_wait_ms) queue_ms_ = *res->queue_wait_ms;
}

RequestScope::~RequestScope() {
    if (!progress_) return;
    auto sample = progress_->snapshot();
    sample.ended_at_ms = unix_ms();
    sample.status = status_;
    if (completion_tokens_ >= 0) sample.completion_tokens = completion_tokens_;
    if (queue_ms_ >= 0) sample.queue_wait_ms = queue_ms_;
    if (sample.ttft_ms < 0 && ttft_ms_ >= 0) sample.ttft_ms = ttft_ms_;
    if (sample.completion_tokens == 0) sample.ttft_ms = sample.decode_ms = -1;
    if (sample.completion_tokens < 2) sample.tpot_ms = -1;
    if (tpot_ms_ >= 0) {
        sample.tpot_ms = tpot_ms_;
        sample.decode_ms = tpot_ms_ * (sample.completion_tokens - 1);
    }
    if (timeout_ || status_ == 408 || status_ == 504) {
        sample.phase = sample.reason = "timeout";
    } else if (failed_ || (status_ >= 500 && status_ != 503)) {
        sample.phase = "failed";
        sample.reason = "server_error";
    } else if (cancelled_) {
        sample.phase = sample.reason = "cancelled";
    } else if (status_ >= 400) {
        sample.phase = sample.reason = "rejected";
    } else {
        sample.phase = "completed";
        sample.reason = reason_ ? reason_ : "stop";
    }
    history_->finish(sample);
}

RequestHistory::RequestHistory(std::string model_id)
    : run_id_(random_hex_id()), trace_grant_(random_hex_id()), model_id_(std::move(model_id)),
      completed_(kRetainedRequests) {}

RequestHistory::~RequestHistory() = default;

std::shared_ptr<RequestProgress> RequestHistory::begin(RequestProgress::Clock::time_point read_start) {
    std::lock_guard lock(mutex_);
    auto entry = std::make_shared<RequestProgress>(++request_id_, read_start);
    active_.emplace(request_id_, entry);
    return entry;
}

void RequestHistory::finish(const RequestSample& sample) {
    std::lock_guard lock(mutex_);
    auto& stored = completed_[latest_ % kRetainedRequests];
    stored = sample;
    if (sample.request_id) active_.erase(sample.request_id);
    else stored.request_id = ++request_id_;
    stored.seq = ++latest_;
}

void RequestHistory::incomplete(std::optional<int> status, RequestProgress::Clock::time_point read_start) {
    RequestSample sample;
    sample.ended_at_ms = unix_ms();
    sample.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - read_start).count();
    sample.started_at_ms = sample.ended_at_ms - static_cast<int64_t>(sample.elapsed_ms);
    sample.status = status.value_or(-1);
    sample.phase = sample.reason = !status ? "cancelled" : status == 408 ? "timeout" : "rejected";
    finish(sample);
}

std::string RequestHistory::page(int64_t after, size_t limit) const {
    std::vector<RequestSample> ended;
    std::vector<std::shared_ptr<RequestProgress>> active;
    int64_t latest, oldest, next, lost;
    {
        std::lock_guard lock(mutex_);
        latest = latest_;
        oldest = std::max<int64_t>(1, latest - kRetainedRequests + 1);
        lost = std::max<int64_t>(0, oldest - 1 - after);
        next = std::clamp(after, oldest - 1, latest);
        const auto count = std::min<size_t>(limit, static_cast<size_t>(latest - next));
        ended.reserve(count);
        for (size_t i = 0; i < count; ++i) ended.push_back(completed_[next++ % kRetainedRequests]);
        active.reserve(active_.size());
        for (const auto& item : active_) active.push_back(item.second);
    }
    // Take the active and completed membership at one cursor, then serialize
    // without holding any lock needed to accept or retire a request.
    json::Value::Array pending;
    pending.reserve(active.size());
    for (const auto& progress : active) pending.push_back(progress->snapshot().json());
    json::Value::Array done;
    done.reserve(ended.size());
    for (const auto& sample : ended) done.push_back(sample.json());
    json::Value out = json::Value::make_object();
    out.set("run_id", run_id_);
    out.set("model_id", model_id_);
    out.set("oldest_seq", oldest);
    out.set("latest_seq", latest);
    out.set("next_seq", next);
    out.set("has_more", next < latest);
    out.set("lost", lost);
    out.set("active", std::move(pending));
    out.set("completed", std::move(done));
    return json::dump(out);
}

HttpResponse RequestHistory::read(std::string_view query) const {
    int64_t after = 0, limit = 256;
    if (!parse_page(query, after, limit)) {
        return http_detail::json_error(400, "Bad Request", "Expected after >= 0 and limit in [1, 1024]");
    }
    HttpResponse response;
    response.body = page(after, static_cast<size_t>(limit));
    response.extra_headers.emplace_back("Cache-Control", "no-store");
    // Console can link its own streams to traces without sending the admin key
    // to the inference route. The grant expires when this process exits.
    response.extra_headers.emplace_back("X-Q4-Trace-Grant", trace_grant_);
    return response;
}

bool RequestHistory::allows_trace_headers(std::string_view grant) const noexcept {
    return grant.size() == trace_grant_.size() && constant_time_equals(grant, trace_grant_);
}

std::string RequestHistory::shutdown_snapshot() const {
    return page(0, kRetainedRequests);
}

} // namespace q4::engine
