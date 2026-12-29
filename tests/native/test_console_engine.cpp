#include "engine/core/json.hpp"
#include "engine/core/request_trace.hpp"
#include "engine/core/scheduler.hpp"
#include "engine/core/server.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

using namespace q4::engine;

namespace {

void check(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

json::Value read(const HttpResponse& response) {
    check(response.status_code == 200, "expected success");
    json::Value page;
    check(json::parse(response.body, page, nullptr, 8, true), "metric page is invalid JSON");
    return page;
}

const json::Value& field(const json::Value& row, std::string_view key) {
    const auto* value = row.find(key);
    check(value, "missing metric field");
    return *value;
}

int64_t count(const json::Value& row, std::string_view key) {
    return field(row, key).to_int().value();
}

const json::Value::Array& rows(const json::Value& page, std::string_view key) {
    const auto* array = field(page, key).as_array();
    check(array, "expected an array");
    return *array;
}

void test_scheduler_timings() {
    RequestHistory history("test-model");
    double ttft_ms = 0;
    auto active = [&] {
        const auto page = read(history.read(""));
        check(rows(page, "active").size() == 1 && rows(page, "completed").empty(),
              "only one active request expected");
        return rows(page, "active").front();
    };
    {
        RequestScope scope(&history, std::chrono::steady_clock::now() - std::chrono::seconds(1));
        const auto& progress = scope.progress();
        check(field(active(), "phase") == "received", "initial request stage");
        progress->tokenizing(true);
        check(field(active(), "phase") == "tokenize", "tokenizer stage");
        progress->tokenized(6, {});
        progress->submitted();
        check(field(active(), "phase") == "admission", "admission stage");
        progress->admitted(0, 2, 4);
        SchedulerConfig config;
        config.max_prefill_chunk = 2;
        Scheduler scheduler(config);
        check(scheduler.enqueue(1, 1, {1, 2, 3, 4, 5, 6}, 3, 2, {}, RequestPriority::Normal,
                                0, progress) == ScheduleStatus::Ok, "enqueue");
        check(field(active(), "phase") == "waiting_prefill", "prefill queue");
        const auto step = scheduler.schedule_step();
        check(step.prefill_tokens == 2 && field(active(), "phase") == "prefill", "first chunk");
        check(scheduler.on_step_complete(1, 2, 0), "first chunk complete");
        check(count(active(), "prefill_tokens") == 2, "chunk progress");
        check(field(active(), "phase") == "waiting_prefill", "wait between chunks");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        check(scheduler.schedule_step().prefill_tokens == 2, "second chunk");
        check(scheduler.on_step_complete(1, 2, 1), "second chunk complete");
        progress->token();
        const auto first = active();
        check(field(first, "phase") == "decode", "decode stage");
        check(count(first, "prefill_tokens") == 4 && count(first, "prompt_tokens") == 6,
              "cached prefix excluded from Prefill work");
        check(field(first, "prefill_wait_ms").to_double().value() >= 1., "chunk gap counted");
        check(field(first, "ttft_ms").is_number() && field(first, "tpot_ms").is_null(),
              "one token has no TPOT");
        ttft_ms = field(first, "ttft_ms").to_double().value();
        check(field(first, "elapsed_ms").to_double().value() - ttft_ms >= 999.,
              "upload time must not inflate TTFT");
        check(field(first, "finish_reason").is_null(), "active requests have no finish reason");
        progress->verified(2, 1);
        progress->token();
        progress->token();
        check(field(active(), "accept_rate").to_double() == 0.5, "accept rate");
        GenerationResult result;
        result.prompt_tokens = 6;
        result.completion_tokens = 3;
        result.finish_reason = "untrusted-finish-reason";
        result.text = "hidden-response";
        result.reasoning_text = "hidden-reasoning";
        result.ttft_ms = ttft_ms + 10;
        result.tpot_ms = 0.5;
        scope.result(200, &result);
    }
    const auto response = history.read("");
    check(response.body.find("hidden-") == std::string::npos &&
              response.body.find("untrusted") == std::string::npos, "untrusted text leaked");
    const auto page = read(response);
    check(rows(page, "active").empty() && rows(page, "completed").size() == 1, "retirement");
    const auto& row = rows(page, "completed").front();
    check(count(row, "seq") == 1 && count(row, "completion_tokens") == 3, "completion count");
    check(field(row, "finish_reason") == "other" && field(row, "phase") == "completed",
          "unrecognized finish reason sanitized");
    check(field(row, "decode_tok_s").to_double() == 2000., "speed in tokens per second");
    check(field(row, "ttft_ms").to_double() == ttft_ms, "first token time changed at retirement");
}

void test_cursor_overrun() {
    RequestHistory history("test-model");
    for (int i = 0; i < 4101; ++i) {
        RequestScope scope(&history);
        scope.status(503);
    }
    const auto page = read(history.read("after=2&limit=3"));
    check(count(page, "oldest_seq") == 6 && count(page, "latest_seq") == 4101,
          "bounded retained range");
    check(count(page, "next_seq") == 8 && count(page, "lost") == 3 &&
              field(page, "has_more") == true, "prior cursor and retention gap");
    const auto& completed = rows(page, "completed");
    check(completed.size() == 3 && count(completed.front(), "seq") == 6 &&
              count(completed.back(), "seq") == 8, "ordered page");
    const auto last = read(history.read("limit=2&after=4100"));
    check(count(last, "lost") == 0 && count(last, "next_seq") == 4101 &&
              field(last, "has_more") == false, "last page");
    check(rows(read(history.read("after=9223372036854775807")), "completed").empty(),
          "cursor beyond latest");
    for (const char* query : {"after=X", "after=-1", "limit=0", "limit=1025", "limit=2&limit=3",
                              "after=1&", "after=9223372036854775808", "unknown=1"}) {
        check(history.read(query).status_code == 400, "invalid page must fail");
    }
}

void test_concurrent_polling() {
    RequestHistory history("test-model");
    constexpr int workers = 4, per_worker = 80;
    std::atomic<bool> begin{false};
    std::vector<std::jthread> producers;
    for (int i = 0; i < workers; ++i) {
        producers.emplace_back([&] {
            begin.wait(false);
            for (int j = 0; j < per_worker; ++j) {
                RequestScope scope(&history);
                const auto& progress = scope.progress();
                progress->tokenizing(true);
                progress->tokenized(10, {});
                progress->submitted();
                progress->admitted(0, 0, 10);
                progress->prefill_started();
                progress->prefill_processed(10, true);
                for (int k = 0; k < 80; ++k) {
                    progress->verified(k * 2, k);
                    progress->token();
                }
                scope.status(200);
            }
        });
    }
    begin.store(true);
    begin.notify_all();
    int64_t cursor = 0;
    std::unordered_set<int64_t> seen;
    while (cursor < workers * per_worker) {
        const auto page = read(history.read("limit=13&after=" + std::to_string(cursor)));
        for (const auto& row : rows(page, "completed")) {
            check(count(row, "seq") == ++cursor && count(row, "completion_tokens") == 80,
                  "concurrent completion not atomically published");
            check(seen.emplace(count(row, "request_id")).second, "duplicate completion");
        }
        for (const auto& row : rows(page, "active")) {
            check(!seen.contains(count(row, "request_id")), "completed request remained active");
        }
        check(count(page, "next_seq") == cursor, "invalid concurrent cursor");
    }
}

void test_stream_failure() {
    HttpServer server;
    server.set_admin_handler("test-admin", [](const auto&) { return HttpResponse{}; });
    server.set_completion_handler([](const CompletionRequest&, const auto& emit) -> GenerationResult {
        emit("hidden-delta");
        throw std::runtime_error("hidden-error");
    });
    int sockets[2]{};
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0, "socketpair");
    std::string body = R"({"prompt":"hidden-prompt","stream":true,"max_tokens":4})";
    std::string wire = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "X-Request-Id: hidden-header\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n\r\n" + body;
    check(::send(sockets[0], wire.data(), wire.size(), 0) == static_cast<ssize_t>(wire.size()),
          "send SSE request");
    ::shutdown(sockets[0], SHUT_WR);
    server.serve_connection(sockets[1]);
    ::close(sockets[1]);
    ::close(sockets[0]);
    HttpRequest request;
    request.method = "GET";
    request.path = "/admin/requests";
    request.headers["authorization"] = "Bearer test-admin";
    request.peer.ip = "192.0.2.5";
    request.headers["x-forwarded-for"] = "127.0.0.1";
    check(server.handle_request(request).status_code == 404, "loopback only");
    request.peer.ip = "::1";
    const auto response = server.handle_request(request);
    check(response.body.find("hidden-") == std::string::npos, "stream content leaked");
    const auto page = read(response);
    check(rows(page, "completed").size() == 1, "one SSE record");
    const auto& row = rows(page, "completed").front();
    check(count(row, "http_status") == 200 && field(row, "phase") == "failed" &&
          field(row, "finish_reason") == "server_error", "HTTP 200 stream failure");
}

} // namespace

int main() {
    try {
        test_scheduler_timings();
        test_cursor_overrun();
        test_concurrent_polling();
        test_stream_failure();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Request tracing failed: %s\n", e.what());
        return 1;
    }
}
