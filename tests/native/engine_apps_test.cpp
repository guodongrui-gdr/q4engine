#include "engine/core/app_backend.hpp"
#include "test_common.hpp"
#define Q4_SERVE_NO_MAIN 1
#include "engine/apps/serve.cpp"
#undef Q4_SERVE_NO_MAIN

#include <algorithm>
#include <arpa/inet.h>
#include <barrier>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<int> g_checks{0};

void check(bool cond, const std::string& msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        throw q4::test::TestFailure("FAIL: " + msg);
    }
}

struct CmdResult {
    int exit_code = -1;
    std::string output;
};

CmdResult run_cmd(const std::string& cmd) {
    CmdResult res{};
    FILE* pipe = popen((cmd + " 2>&1").c_str(), "r");
    if (!pipe) return res;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), pipe)) {
        res.output.append(buf, n);
    }
    const int status = pclose(pipe);
    if (WIFEXITED(status)) {
        res.exit_code = WEXITSTATUS(status);
    }
    return res;
}

std::string http_exchange(uint16_t port, const std::string& request) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    check(fd >= 0, "socket() succeeded");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    check(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton 127.0.0.1");
    check(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
          "connect() to ephemeral loopback port");

    size_t sent = 0;
    while (sent < request.size()) {
        const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL);
        check(n > 0, "send() succeeded");
        sent += static_cast<size_t>(n);
    }

    std::string resp;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            resp.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    ::close(fd);
    return resp;
}

void test_budget_and_dry_run_backend() {
    using namespace q4::engine;

    BackendConfig cfg{};
    cfg.dry_run = true;
    cfg.mtp_depth = 2;
    cfg.max_kv_pages = 512;
    cfg.max_resident_states = 64;
    cfg.scratch_arena_bytes = 256ULL * 1024ULL * 1024ULL;

    std::string err;
    auto backend = create_engine_backend(cfg, &err);
    check(backend != nullptr, "create_engine_backend dry-run succeeds");
    check(backend->is_dry_run(), "backend is dry-run");
    check(backend->is_ready(), "backend is ready");

    // Verify exact WeightBudget integration.
    LoadOptions lo{};
    lo.ple_max_staging_tokens = cfg.ple_max_staging_tokens;
    lo.scratch_arena_bytes = cfg.scratch_arena_bytes;
    lo.load_experts = true;
    const WeightBudget exact = calculate_weight_budget(lo);
    const BudgetSnapshot snap = backend->budget();
    check(snap.weights.dense_bf16_aligned_bytes == exact.dense_bf16_aligned_bytes,
          "budget dense_bf16 matches calculate_weight_budget()");
    check(snap.weights.fp8_expert_weights_aligned_bytes == exact.fp8_expert_weights_aligned_bytes,
          "budget fp8 experts matches calculate_weight_budget()");
    check(snap.weights.fp32_expert_scales_aligned_bytes == exact.fp32_expert_scales_aligned_bytes,
          "budget fp32 scales matches calculate_weight_budget()");
    check(snap.kv_cache_bytes == 512ULL * SessionGeometry::kKvPageBytes,
          "budget kv_cache_bytes exact");
    check(snap.resident_state_bytes == 64ULL * SessionGeometry::kResidentStateBytes,
          "budget resident_state_bytes exact");
    check(snap.total_vram_bytes() > exact.total_vram_bytes(),
          "total_vram_bytes includes KV + resident states + graph overhead");

    const std::string budget_text = format_budget_text(snap);
    check(budget_text.find("dense_bf16_aligned:") != std::string::npos, "budget text has dense");
    check(budget_text.find("fp8_expert_weights:") != std::string::npos, "budget text has fp8");
    const std::string budget_json = format_budget_json(snap);
    check(budget_json.find("\"total_vram_bytes\":") != std::string::npos, "budget json schema");
    check(budget_json.find("\"headroom_96gb_bytes\":") != std::string::npos, "budget json headroom");

    // Test determinism + MTP draft/verify/rollback simulation.
    GenerationRequest req1{};
    req1.prompt_ids.resize(2500);
    for (size_t i = 0; i < req1.prompt_ids.size(); ++i) {
        req1.prompt_ids[i] = static_cast<int32_t>(1 + (i % 997));
    }
    req1.max_tokens = 12;
    req1.greedy = true;
    req1.mtp_depth = 2;

    size_t callback_tokens = 0;
    const auto sum1 = backend->generate(req1, [&](const GenerationToken& t) {
        ++callback_tokens;
        check(t.token_id > 0 && static_cast<size_t>(t.token_id) < kVocab, "token id in vocab");
        return true;
    });
    check(sum1.completion_tokens == 12, "sum1 emitted 12 tokens");
    check(callback_tokens == 12, "callback saw 12 tokens");
    check(sum1.mtp_drafted_tokens > 0, "MTP drafted tokens");
    check(sum1.mtp_accepted_tokens > 0, "MTP accepted tokens");
    check(sum1.mtp_rejected_tokens > 0, "MTP exercised rejection/rollback path");
    check(sum1.prefix_match_kind == PrefixMatchKind::Miss, "first prompt is miss");

    // Incremental append should hit ExactResidentTail and save 2500 % 2176 = 324 tokens.
    GenerationRequest req2 = req1;
    req2.session_id = sum1.session_id;
    for (int i = 0; i < 64; ++i) req2.prompt_ids.push_back(777 + i);
    req2.max_tokens = 4;
    const auto sum2 = backend->generate(req2);
    check(sum2.prefix_match_kind == PrefixMatchKind::ExactResidentTail,
          "incremental append hits exact resident tail");
    check(sum2.prefix_matched_tokens == 2500, "matched full 2500 base tokens");
    check(sum2.prefill_recompute_tokens == 64, "recomputed only 64 appended tokens");
    check(sum2.resident_tail_saved_tokens == (2500 % SessionGeometry::kVllmAlignTokens),
          "exact resident tail saved tokens vs 2176 alignment");

    // Dynamic kMaxMtpDepth bounds in DryRunBackend constructor and generate().
    {
        BackendConfig max_cfg = cfg;
        max_cfg.mtp_depth = kMaxMtpDepth;
        DryRunBackend max_backend(max_cfg);
        GenerationRequest max_req{};
        max_req.prompt_ids = {1, 2, 3, 4};
        max_req.max_tokens = 2;
        max_req.mtp_depth = kMaxMtpDepth;
        const auto s = max_backend.generate(max_req);
        check(s.completion_tokens == 2, "DryRunBackend accepts mtp_depth == kMaxMtpDepth");

        const std::string expected_range = "[0, " + std::to_string(kMaxMtpDepth) + "]";
        bool ctor_threw = false;
        try {
            BackendConfig over_cfg = cfg;
            over_cfg.mtp_depth = kMaxMtpDepth + 1;
            DryRunBackend over_backend(over_cfg);
        } catch (const std::invalid_argument& e) {
            ctor_threw = std::string(e.what()).find(expected_range) != std::string::npos;
        }
        check(ctor_threw, "DryRunBackend rejects mtp_depth > kMaxMtpDepth with dynamic range");

        bool gen_threw = false;
        try {
            GenerationRequest over_req = max_req;
            over_req.mtp_depth = kMaxMtpDepth + 1;
            (void)max_backend.generate(over_req);
        } catch (const std::invalid_argument& e) {
            gen_threw = std::string(e.what()).find(expected_range) != std::string::npos;
        }
        check(gen_threw, "DryRunBackend::generate rejects mtp_depth > kMaxMtpDepth with dynamic range");
    }

    // Non-dry-run CPU-only factory must fail cleanly with informative error.
    BackendConfig cuda_cfg = cfg;
    cuda_cfg.dry_run = false;
    err.clear();
    auto live = create_engine_backend(cuda_cfg, &err);
    check(live == nullptr, "CPU-only build returns null for non-dry-run");
    check(!err.empty(), "CPU-only factory provides error message");

    // Custom registered factory hook test.
    cuda_cfg.model_dir = "/models/mock-qwen4";
    static bool hook_called = false;
    register_cuda_backend_factory([](const BackendConfig& c, std::string*) -> std::unique_ptr<IEngineBackend> {
        hook_called = true;
        return std::make_unique<DryRunBackend>(c);
    });
    auto hooked = create_engine_backend(cuda_cfg, &err);
    check(hook_called && hooked != nullptr, "registered factory hook invoked cleanly");
    register_cuda_backend_factory(nullptr);
}

void test_dry_run_prefill_cancellation() {
    using namespace q4::engine;
    BackendConfig cfg{};
    cfg.max_prefill_chunk = SessionGeometry::kPageTokens;
    DryRunBackend backend(cfg);
    GenerationRequest req{};
    req.request_id = 42;
    req.prompt_ids.assign(4 * cfg.max_prefill_chunk + 17, 31);
    req.max_tokens = 4;
    req.is_cancelled = [] { return true; };
    const auto early = backend.generate(req);
    check(early.finish_reason == "cancelled" && early.session_id == kInvalidSession &&
              backend.metrics().scheduler_stats.total_enqueued == 0,
          "already cancelled request skips session allocation and scheduler admission");

    // One poll before admission, one before the first chunk, then stop.
    size_t polls = 0;
    size_t tokens = 0;
    req.is_cancelled = [&] { return ++polls >= 3; };
    const auto cancelled = backend.generate(req, [&](const GenerationToken&) {
        ++tokens;
        return true;
    });
    const auto m = backend.metrics();
    check(cancelled.finish_reason == "cancelled" && cancelled.scheduler_steps == 1 &&
              m.prefill_tokens_total == cfg.max_prefill_chunk &&
              m.decode_tokens_total == 0 && tokens == 0,
          "prefill cancellation stops after one chunk before any token callback");
    check(m.requests_active == 0 && m.scheduler_stats.total_cancelled == 1 &&
              m.scheduler_stats.active_requests == 0 && m.scheduler_stats.waiting_requests == 0 &&
              m.scheduler_stats.decoding_requests == 0,
          "cancelled prefill leaves no request in the scheduler");
    check(m.session_stats.used_pages == 0 && m.session_stats.used_state_slots == 0 &&
              m.session_stats.active_sessions == 0 && m.session_stats.idle_sessions == 0 &&
              m.session_stats.prefix_entries == 0 && m.session_stats.cached_unreferenced_pages == 0,
          "cancelled prompt releases the session and leaves no cached full pages");

    req.is_cancelled = {};
    const auto retry = backend.generate(req);
    check(retry.prefix_match_kind == PrefixMatchKind::Miss &&
              retry.prefill_recompute_tokens == req.prompt_ids.size() &&
              retry.completion_tokens == req.max_tokens,
          "same request ID retries cleanly and recomputes the entire cancelled prompt");

    const auto committed = backend.metrics().session_stats;
    req.session_id = retry.session_id;
    req.prompt_ids.insert(req.prompt_ids.end(), 3 * cfg.max_prefill_chunk, 19);
    req.max_tokens = 0;
    polls = 0;
    req.is_cancelled = [&] { return ++polls >= 3; };
    const auto extension = backend.generate(req);
    const auto after = backend.metrics().session_stats;
    check(extension.finish_reason == "cancelled" && extension.scheduler_steps == 1 &&
              extension.prefix_matched_tokens == retry.prompt_tokens,
          "prefill-only request can cancel while extending a resident prefix");
    check(after.used_pages == committed.used_pages &&
              after.used_state_slots == committed.used_state_slots &&
              after.prefix_entries == committed.prefix_entries &&
              after.idle_sessions == committed.idle_sessions,
          "cancelling an extension preserves only the previously committed prefix");
    req.is_cancelled = {};
    const auto resumed = backend.generate(req);
    check(resumed.prefix_matched_tokens == retry.prompt_tokens &&
              resumed.prefill_recompute_tokens == 3 * cfg.max_prefill_chunk,
          "retry can reuse the original resident prefix but must recompute the extension");
}

void test_dry_run_resident_reuse_and_callbacks() {
    using namespace q4::engine;
    for (const auto& spec : {ModelSpec::qwen4_35b_a3b_fp8(),
                             ModelSpec::muse_glimmer_1_5_30b_nvfp4()}) {
        BackendConfig cfg{};
        cfg.max_seq_len = spec.session_geometry.page_tokens + 17;
        DryRunBackend backend(cfg, spec);
        GenerationRequest req{};
        req.request_id = 42;
        req.prompt_ids.assign(cfg.max_seq_len, 12);
        req.max_tokens = 0;
        const auto full = backend.generate(req);
        check(full.completion_tokens == 0 && full.scheduler_steps > 0 &&
                  full.prefill_recompute_tokens == cfg.max_seq_len,
              "zero-generation prefill may use the entire context");
        const auto warm = backend.metrics().session_stats;
        for (int i = 0; i < 12; ++i) {
            const auto hit = backend.generate(req);
            check(hit.session_id == full.session_id && hit.scheduler_steps == 0 &&
                      hit.prefix_match_kind == PrefixMatchKind::ExactResidentTail,
                  "exact prompt borrows the original session");
        }
        size_t polls = 0;
        req.is_cancelled = [&] {
            check(backend.metrics().requests_active == 1,
                  "cancellation probe can read metrics during generation");
            return ++polls == 2;
        };
        const auto cancelled = backend.generate(req);
        check(cancelled.finish_reason == "cancelled" && cancelled.scheduler_steps == 0,
              "zero-step cache hit observes cancellation before returning");
        req.is_cancelled = {};
        const auto hit = backend.generate(req);
        const auto after = backend.metrics().session_stats;
        check(hit.session_id == full.session_id && after.idle_sessions == 1 &&
                  after.active_sessions == 0 && after.used_pages == warm.used_pages &&
                  after.used_state_slots == warm.used_state_slots,
              "repeated hits and cancellation retain just one original session");
    }

    DryRunBackend backend;
    GenerationRequest req{};
    req.request_id = 17;
    req.prompt_ids.assign(SessionGeometry::kPageTokens + 1, 9);
    req.max_tokens = 1;
    bool abort = false;
    req.is_cancelled = [&] { return abort; };
    const auto late = backend.generate(req, [&](const GenerationToken&) {
        check(backend.metrics().requests_active == 1,
              "token callback can read in-flight backend metrics");
        abort = true;
        return true;
    });
    check(late.finish_reason == "cancelled" && backend.metrics().session_stats.idle_sessions == 0,
          "cancellation during final token delivery suppresses cache publication");
    req.is_cancelled = {};
    const auto saved = backend.generate(req);
    check(saved.prefix_match_kind == PrefixMatchKind::Miss,
          "late cancellation did not publish even the aligned prefix");
    req.mtp_depth = 2;
    req.max_tokens = 4;
    req.commit_to_cache = false;
    const auto stopped = backend.generate(req, [](const GenerationToken&) { return false; });
    check(stopped.finish_reason == "cancelled" && stopped.session_id == saved.session_id,
          "token cancellation borrows the existing prefix");
    bool threw = false;
    try {
        backend.generate(req, [](const GenerationToken&) -> bool {
            throw std::runtime_error("delivery failed");
        });
    } catch (const std::runtime_error& e) {
        threw = std::string_view(e.what()) == "delivery failed";
    }
    const auto clean = backend.metrics();
    check(threw && clean.requests_active == 0 && clean.scheduler_stats.active_requests == 0 &&
              clean.session_stats.active_sessions == 0 && clean.session_stats.idle_sessions == 1 &&
              clean.session_stats.used_state_slots == 1,
          "callback exception releases scheduler and scratch state but preserves the cache");
    check(backend.generate(req).session_id == saved.session_id,
          "same request ID and resident prefix work after callback exception");

    std::atomic<bool> reset_started{false};
    std::thread resetter;
    backend.generate(req, [&](const GenerationToken&) {
        resetter = std::thread([&] {
            reset_started.store(true);
            backend.reset_session_cache();
        });
        while (!reset_started.load()) std::this_thread::yield();
        check(backend.metrics().requests_active == 1,
              "concurrent reset waits for generation without blocking metrics");
        return false;
    });
    resetter.join();
    check(backend.metrics().session_stats.idle_sessions == 0,
          "reset runs after callback and generation cleanup");
}

void test_csv_and_port_guards() {
    using namespace q4::engine;

    std::vector<int32_t> ids;
    std::string err;
    check(parse_csv_token_ids("1, 2, 42, 248319", ids, err), "parse valid CSV IDs");
    check(ids.size() == 4 && ids[0] == 1 && ids[3] == 248319, "parsed values match");
    check(!parse_csv_token_ids("", ids, err), "reject empty CSV");
    check(!parse_csv_token_ids("1,abc,3", ids, err), "reject non-integer CSV");
    check(!parse_csv_token_ids("-1,2", ids, err), "reject negative token id");
    check(!parse_csv_token_ids("248320", ids, err), "reject out-of-vocab token id");

    check(kDefaultServePort == 31004, "default serve port is 31004");
#ifdef Q4_SERVE_BIN
    {
        const auto h = run_cmd(std::string(Q4_SERVE_BIN) + " --help");
        check(h.exit_code == 0, "q4_serve --help exits 0");
        check(h.output.find("--allow-prod-port") == std::string::npos,
              "q4_serve --help has no hardcoded prod-port flag");
        check(h.output.find("Q4_PORT") != std::string::npos &&
                  h.output.find("Q4_MODEL_DIR") != std::string::npos,
              "q4_serve --help documents Q4_PORT and Q4_MODEL_DIR");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --port 65536").exit_code == 2,
              "q4_serve rejects out-of-range --port 65536");
    }
#endif

    // Prefix-preserving text encoding check.
    const auto a = encode_text_prefix_preserving("hello world");
    const auto b = encode_text_prefix_preserving("hello world!!!");
    check(a.size() < b.size(), "longer text produces longer ID vector");
    for (size_t i = 0; i < a.size(); ++i) {
        check(a[i] == b[i], "prefix-preserving encoding keeps identical prefix IDs");
    }

    // Multi-EOS stop token helper defaults to <|endoftext|> (248044) and <|im_end|> (248046).
    GenerationRequest greq{};
    check(is_generation_stop_token(greq, 248044), "default stop includes 248044");
    check(is_generation_stop_token(greq, 248046), "default stop includes 248046");
    check(!is_generation_stop_token(greq, 248045), "default stop excludes 248045");
    greq.stop_token_ids = {42, 99};
    check(is_generation_stop_token(greq, 42), "custom stop includes 42");
    check(!is_generation_stop_token(greq, 248046), "custom stop overrides default");
}

void test_serve_loopback_ephemeral() {
    using namespace q4::engine;

    BackendConfig bcfg{};
    bcfg.dry_run = true;
    bcfg.mtp_depth = 1;
    bcfg.max_kv_pages = 64;
    bcfg.max_resident_states = 16;
    bcfg.model_id = "Qwen4-35B-A3B-FP8";
    DryRunBackend backend(bcfg);

    HttpServerConfig scfg{};
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0; // Ephemeral port assigned by the OS.
    scfg.model_id = bcfg.model_id;

    HttpServer server(scfg);
    wire_serve_handlers(server, backend);

    std::string err;
    check(server.start(&err), "HttpServer started on 127.0.0.1:0: " + err);
    const uint16_t port = server.bound_port();
    check(port != 0, "bound valid ephemeral port");

    // 1) GET /health
    const std::string health = http_exchange(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    check(health.find("200 OK") != std::string::npos, "/health returns 200 OK");
    check(health.find("\"ready\":true") != std::string::npos, "/health ready=true");

    // 2) GET /v1/models
    const std::string models = http_exchange(
        port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    check(models.find("200 OK") != std::string::npos, "/v1/models returns 200 OK");
    check(models.find("Qwen4-35B-A3B-FP8") != std::string::npos, "/v1/models lists model id");

    // 3) POST /v1/completions with SSE streaming
    const std::string body =
        R"({"model":"Qwen4-35B-A3B-FP8","prompt":"hello q4","max_tokens":5,"stream":true,"temperature":0.0})";
    std::ostringstream req;
    req << "POST /v1/completions HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    const std::string sse = http_exchange(port, req.str());
    check(sse.find("200 OK") != std::string::npos, "/v1/completions SSE returns 200 OK");
    check(sse.find("text/event-stream") != std::string::npos, "SSE content-type header");
    check(sse.find("data: {") != std::string::npos, "SSE emits JSON chunk");
    check(sse.find("data: [DONE]") != std::string::npos, "SSE emits [DONE]");

    // 4) GET /metrics
    const std::string metrics = http_exchange(
        port, "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    check(metrics.find("200 OK") != std::string::npos, "/metrics returns 200 OK");
    check(metrics.find("q4engine_requests_total") != std::string::npos, "/metrics has requests_total");
    check(metrics.find("q4engine_vram_budget_bytes") != std::string::npos, "/metrics has vram budget");
    check(metrics.find("q4engine_cuda_graph_bucket_hits_total") != std::string::npos,
          "/metrics has graph bucket hits");
    check(metrics.find("q4engine_cuda_graph_bucket_hits_total{bucket=\"12\"}") != std::string::npos &&
              metrics.find("q4engine_cuda_graph_bucket_hits_total{bucket=\"24\"}") != std::string::npos,
          "/metrics exports intermediate bucket=12 and bucket=24 counters");
    check(metrics.find("q4engine_dflash_verify_steps_total") != std::string::npos,
          "/metrics exports q4engine_dflash_verify_steps_total");
    check(metrics.find("q4engine_dry_run 1") != std::string::npos, "/metrics reports dry_run");

    // 5) OPTIONS * HTTP/1.1 -> 204 No Content
    const std::string opt_star = http_exchange(
        port, "OPTIONS * HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    check(opt_star.find("204 No Content") != std::string::npos, "OPTIONS * returns 204 No Content");
    check(opt_star.find("Access-Control-Allow-Origin: *") != std::string::npos,
          "OPTIONS * includes CORS header");

    // 6) Tool-calling chat handler preserves finish_reason="length" and supports non-empty content + tool_calls.
    server.set_chat_full_stream_handler(
        [](const ChatCompletionRequest& creq,
           const HttpServer::ChatFullStreamCallback& on_event) -> GenerationResult {
            check(creq.tools.size() == 1 && creq.tools[0].name == "lookup", "parsed tool definition");
            GenerationResult res;
            res.id = "chatcmpl-len-tc";
            res.text = "partial";
            res.finish_reason = "length";
            res.prompt_tokens = 12;
            res.completion_tokens = 64;
            ToolCall tc;
            tc.id = "call_len_0";
            tc.type = "function";
            tc.name = "lookup";
            tc.arguments = R"({"q":"abc"})";
            res.tool_calls.push_back(tc);
            if (on_event) {
                (void)on_event(ChatStreamEvent{.content_delta = "partial"});
                (void)on_event(ChatStreamEvent{.tool_call = &res.tool_calls[0], .tool_call_index = 0});
            }
            return res;
        });
    const std::string tc_body =
        R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"find abc"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}],"stream":false})";
    std::ostringstream tc_req;
    tc_req << "POST /v1/chat/completions HTTP/1.1\r\n"
           << "Host: 127.0.0.1\r\n"
           << "Content-Type: application/json\r\n"
           << "Content-Length: " << tc_body.size() << "\r\n"
           << "Connection: close\r\n\r\n"
           << tc_body;
    const std::string tc_resp = http_exchange(port, tc_req.str());
    check(tc_resp.find("200 OK") != std::string::npos, "tool chat sync returns 200 OK");
    check(tc_resp.find(R"("content":"partial")") != std::string::npos,
          "tool chat keeps non-empty content");
    check(tc_resp.find(R"("finish_reason":"length")") != std::string::npos,
          "tool chat preserves finish_reason=length");
    check(tc_resp.find(R"("name":"lookup")") != std::string::npos,
          "tool chat emits tool_calls entry");

    // 7) 验证快速 json_escape_into 在控制字符、引号、反斜杠与 UTF-8 上与 json_escape 结果完全一致。
    {
        const std::string sample = std::string("a\"b\\c\nd\re\tf\bg\fh\x00i\x1fj中🚀", 26);
        std::string via_into;
        json_escape_into(via_into, sample);
        check(via_into == json_escape(sample), "json_escape_into matches json_escape");
        check(via_into.find("\\u0000") != std::string::npos, "json_escape_into escapes NUL");
        check(via_into.find("\\u001f") != std::string::npos, "json_escape_into escapes 0x1f");
        check(via_into.find("中🚀") != std::string::npos, "json_escape_into preserves UTF-8");
    }

    // 8) SseWriter emits each chunk in a single write call with exact chunked framing.
    {
        std::vector<std::string> writes;
        SseWriter w([&](std::string_view sv) {
            writes.emplace_back(sv);
            return true;
        }, /*chunked_transfer=*/true);
        check(w.send_headers(), "SseWriter send_headers ok");
        check(writes.size() == 1, "SseWriter headers in single write");
        check(w.send_data(R"({"x":1})"), "SseWriter send_data ok");
        check(writes.size() == 2, "SseWriter chunked data in single write");
        // "data: {\"x\":1}\n\n" -> 15 bytes = 0xf
        check(writes[1] == "f\r\ndata: {\"x\":1}\n\n\r\n",
              "SseWriter exact chunked wire frame");
        check(w.send_done(), "SseWriter send_done ok");
        check(writes.back() == "0\r\n\r\n", "SseWriter final zero chunk");
    }

    // 9) Concurrent B=16 SSE streaming burst checks lock-free metrics & zero dropped frames.
    {
        const ServerMetrics before = server.metrics_snapshot();
        constexpr int kBatch = 16;
        std::vector<std::string> responses(kBatch);
        std::vector<std::thread> clients;
        clients.reserve(kBatch);
        const std::string stream_body =
            R"({"model":"Qwen4-35B-A3B-FP8","prompt":"burst test","max_tokens":4,"stream":true,"stream_options":{"include_usage":true},"temperature":0.0})";
        std::ostringstream req_ss;
        req_ss << "POST /v1/completions HTTP/1.1\r\n"
               << "Host: 127.0.0.1\r\n"
               << "Content-Type: application/json\r\n"
               << "Content-Length: " << stream_body.size() << "\r\n"
               << "Connection: close\r\n\r\n"
               << stream_body;
        const std::string req_str = req_ss.str();
        for (int i = 0; i < kBatch; ++i) {
            clients.emplace_back([&, i]() {
                responses[static_cast<size_t>(i)] = http_exchange(port, req_str);
            });
        }
        for (auto& t : clients) t.join();
        for (int i = 0; i < kBatch; ++i) {
            const auto& r = responses[static_cast<size_t>(i)];
            check(r.find("200 OK") != std::string::npos, "B=16 SSE 200 OK");
            check(r.find("\"usage\":{") != std::string::npos, "B=16 SSE include_usage");
            check(r.find("data: [DONE]") != std::string::npos, "B=16 SSE [DONE]");
        }
        const ServerMetrics after = server.metrics_snapshot();
        check(after.requests_total == before.requests_total + kBatch,
              "atomic requests_total exact after B=16 burst");
        check(after.requests_active == 0, "atomic requests_active returns to 0 after B=16 burst");
        check(after.completion_tokens_total == before.completion_tokens_total + kBatch * 4,
              "atomic completion_tokens_total exact after B=16 burst");
    }

    // 10) OpenAI compat endpoints: HEAD /health, GET /ping, GET /version, GET /v1/models/<id>.
    {
        const std::string head_h = http_exchange(
            port, "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        check(head_h.find("200 OK") != std::string::npos, "HEAD /health returns 200 OK");
        const auto hdr_end = head_h.find("\r\n\r\n");
        check(hdr_end != std::string::npos && hdr_end + 4 == head_h.size(),
              "HEAD /health returns empty body");
        const std::string ping = http_exchange(
            port, "GET /ping HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        check(ping.find("200 OK") != std::string::npos, "GET /ping returns 200 OK");
        const std::string ver = http_exchange(
            port, "GET /version HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        check(ver.find("200 OK") != std::string::npos &&
                  ver.find("\"version\":\"q4engine-sm120\"") != std::string::npos,
              "GET /version returns version JSON");
        const std::string model_one = http_exchange(
            port,
            "GET /v1/models/Qwen4-35B-A3B-FP8 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        check(model_one.find("200 OK") != std::string::npos &&
                  model_one.find("\"max_model_len\":1048576") != std::string::npos,
              "GET /v1/models/<id> returns model object");
    }

    server.stop();
}

void test_serve_tool_call_fallbacks_logging_and_max_tokens() {
    using namespace q4::engine;

    auto build_tool_tokenizer_json = []() -> std::string {
        auto append_u = [](std::string& s, uint32_t cp) {
            if (cp <= 0x7Fu) {
                if (cp == '"' || cp == '\\') s.push_back('\\');
                s.push_back(static_cast<char>(cp));
            } else {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };
        auto b2cp = [](uint32_t b) -> uint32_t {
            if ((b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) ||
                (b >= 0xAEu && b <= 0xFFu)) {
                return b;
            }
            uint32_t idx = 0;
            for (uint32_t k = 0; k < 256u; ++k) {
                const bool printable = (k >= 0x21u && k <= 0x7Eu) ||
                                       (k >= 0xA1u && k <= 0xACu) ||
                                       (k >= 0xAEu && k <= 0xFFu);
                if (!printable) {
                    if (k == b) return 256u + idx;
                    ++idx;
                }
            }
            return 0;
        };
        std::string j = "{\"version\":\"1.0\",\"added_tokens\":[";
        j += "{\"id\":248044,\"content\":\"<|endoftext|>\",\"special\":true},";
        j += "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},";
        j += "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},";
        j += "{\"id\":248058,\"content\":\"<tool_call>\",\"special\":true},";
        j += "{\"id\":248059,\"content\":\"</tool_call>\",\"special\":true},";
        j += "{\"id\":248068,\"content\":\"<think>\",\"special\":true},";
        j += "{\"id\":248069,\"content\":\"</think>\",\"special\":true}";
        j += "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":false,\"vocab\":{";
        for (uint32_t b = 0; b < 256u; ++b) {
            if (b) j += ",";
            j += "\"";
            append_u(j, b2cp(b));
            j += "\":" + std::to_string(b);
        }
        j += "},\"merges\":[]}}";
        return j;
    };

    struct ScriptedBackend final : public IEngineBackend {
        BackendConfig cfg{};
        HttpServer* stop_before_first_token = nullptr;
        std::vector<int32_t> tokens;
        std::string finish_reason = "stop";
        size_t last_max_tokens = 0;
        uint64_t seq = 1;

        ScriptedBackend() {
            cfg.dry_run = true;
            cfg.model_id = "Qwen4-35B-A3B-FP8";
        }
        const BackendConfig& config() const noexcept override { return cfg; }
        bool is_dry_run() const noexcept override { return true; }
        bool is_ready() const noexcept override { return true; }
        BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
        BackendMetrics metrics() const override { return BackendMetrics{}; }
        void reset_session_cache() override {}

        GenerationSummary generate(const GenerationRequest& req,
                                   const TokenCallback& on_token) override {
            last_max_tokens = req.max_tokens;
            GenerationSummary sum{};
            sum.request_id = seq++;
            sum.prompt_tokens = req.prompt_ids.size();
            if (stop_before_first_token) {
                check(req.is_cancelled && !req.is_cancelled(), "HTTP passes live cancellation probe");
                stop_before_first_token->stop();
                check(req.is_cancelled(), "HTTP shutdown reaches backend before first token");
                sum.finish_reason = "cancelled";
                return sum;
            }
            sum.prefix_match_kind = PrefixMatchKind::ExactResidentTail;
            sum.prefix_matched_tokens = req.prompt_ids.size() > 2 ? req.prompt_ids.size() - 2 : 0;
            sum.mtp_accepted_tokens = 2;
            sum.mtp_drafted_tokens = 3;
            bool aborted = false;
            for (size_t i = 0; i < tokens.size(); ++i) {
                const int32_t tid = tokens[i];
                sum.output_ids.push_back(tid);
                GenerationToken gt{};
                gt.token_id = tid;
                gt.step_index = i;
                gt.position = sum.prompt_tokens + i;
                gt.is_eos = (tid == 248044 || tid == 248046);
                if (on_token && !on_token(gt)) {
                    aborted = true;
                    break;
                }
            }
            sum.completion_tokens = sum.output_ids.size();
            sum.finish_reason = aborted ? "cancelled" : finish_reason;
            return sum;
        }
    };

    auto push_ascii = [](std::vector<int32_t>& out, std::string_view s) {
        for (unsigned char c : s) out.push_back(static_cast<int32_t>(c));
    };

    auto capture_stderr = [](auto&& fn) -> std::string {
        int pipefd[2]{-1, -1};
        check(::pipe(pipefd) == 0, "pipe() for stderr capture");
        std::fflush(stderr);
        const int saved = ::dup(STDERR_FILENO);
        check(saved >= 0, "dup(STDERR_FILENO)");
        check(::dup2(pipefd[1], STDERR_FILENO) >= 0, "dup2(stderr)");
        ::close(pipefd[1]);
        fn();
        std::fflush(stderr);
        check(::dup2(saved, STDERR_FILENO) >= 0, "restore stderr");
        ::close(saved);
        std::string out;
        char buf[1024];
        while (true) {
            const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
            if (n > 0) out.append(buf, static_cast<size_t>(n));
            else break;
        }
        ::close(pipefd[0]);
        return out;
    };

    auto make_post = [](std::string_view path, std::string_view body) {
        std::ostringstream ss;
        ss << "POST " << path << " HTTP/1.1\r\n"
           << "Host: 127.0.0.1\r\n"
           << "Content-Type: application/json\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n\r\n"
           << body;
        return ss.str();
    };

    const Qwen4Tokenizer tok = Qwen4Tokenizer::from_json_string(build_tool_tokenizer_json());
    check(tok.is_loaded(), "synthetic tool tokenizer loaded");
    check(tok.eos_token_id() == 248044, "synthetic EOS id is 248044");
    check(tok.im_end_id() == 248046, "synthetic im_end id is 248046");

    // Direct dispatch avoids timing and socket dependencies while exercising
    // both dry-run and tokenized HTTP handlers before any decode callback.
    for (bool tokenized : {false, true}) {
        for (bool chat : {false, true}) {
            HttpServer direct(HttpServerConfig{});
            ScriptedBackend probe;
            probe.stop_before_first_token = &direct;
            if (tokenized) {
                serve::wire_tokenized_handlers(direct, probe, tok);
            } else {
                wire_serve_handlers(direct, probe);
            }
            HttpRequest request{};
            request.method = "POST";
            request.path = chat ? "/v1/chat/completions" : "/v1/completions";
            request.body = chat ? R"({"messages":[{"role":"user","content":"test"}]})"
                                : R"({"prompt":"test"})";
            const auto response = direct.handle_request(request);
            check(response.status_code == 200 && direct.metrics_snapshot().requests_cancelled == 1,
                  "HTTP counts backend cancellation without a token callback");
        }
    }

    ScriptedBackend backend;
    HttpServerConfig scfg{};
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0;
    scfg.model_id = "Qwen4-35B-A3B-FP8";
    HttpServer server(scfg);
    serve::wire_tokenized_handlers(server, backend, tok);

    std::string err;
    check(server.start(&err), "tool test HttpServer started: " + err);
    const uint16_t port = server.bound_port();

    const std::string kToolsJson =
        R"([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"},"n":{"type":"integer"}}}}},{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"host":{"type":"string"}}}}}])";

    // A) Default max_tokens = 16384 when omitted/null; explicit value honored (chat & completions).
    {
        backend.tokens.clear();
        push_ascii(backend.tokens, "ok");
        backend.tokens.push_back(248046);
        backend.finish_reason = "stop";

        const std::string chat_omitted =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"SECRET_PROMPT_XYZ"}],"chat_template_kwargs":{"enable_thinking":false},"stream":false})";
        std::string resp;
        const std::string log_line = capture_stderr([&]() {
            resp = http_exchange(port, make_post("/v1/chat/completions", chat_omitted));
        });
        check(resp.find("200 OK") != std::string::npos, "chat omitted max_tokens 200 OK");
        check(backend.last_max_tokens == 16384, "chat omitted max_tokens defaults to 16384");
        check(log_line.find("[req] id=chatcmpl-") != std::string::npos, "log has [req] id=chatcmpl-");
        check(log_line.find("max_tok=16384") != std::string::npos, "log records max_tok=16384");
        check(log_line.find("stream=0") != std::string::npos, "log records stream=0");
        check(log_line.find("effort=off") != std::string::npos, "log records effort=off");
        check(log_line.find("temp=0.00 top_p=1.00 top_k=-1") != std::string::npos,
              "log records default sampling params: " + log_line);
        check(log_line.find("last_ids=[111,107,248046]") != std::string::npos,
              "log records last_ids including EOS: " + log_line);
        check(log_line.find("kind=exact_resident_tail") != std::string::npos,
              "log records prefix kind");
        check(log_line.find("mtp_acc=2/3") != std::string::npos, "log records mtp_acc=2/3");
        check(log_line.find("wall_ms=") != std::string::npos, "log records wall_ms");
        check(log_line.find("SECRET_PROMPT_XYZ") == std::string::npos,
              "log NEVER leaks prompt text");

        // Null max_tokens + null max_completion_tokens -> 16384.
        const std::string chat_null =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"hi"}],"max_tokens":null,"max_completion_tokens":null,"chat_template_kwargs":{"enable_thinking":false}})";
        (void)http_exchange(port, make_post("/v1/chat/completions", chat_null));
        check(backend.last_max_tokens == 16384, "chat null max_tokens defaults to 16384");

        // Explicit max_tokens honored.
        const std::string chat_explicit =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"hi"}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}})";
        (void)http_exchange(port, make_post("/v1/chat/completions", chat_explicit));
        check(backend.last_max_tokens == 256, "chat explicit max_tokens=256 honored");

        // Explicit max_completion_tokens honored.
        const std::string chat_mct =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":512,"chat_template_kwargs":{"enable_thinking":false}})";
        (void)http_exchange(port, make_post("/v1/chat/completions", chat_mct));
        check(backend.last_max_tokens == 512, "chat explicit max_completion_tokens=512 honored");

        // /v1/completions omitted -> 16384 and logs [req] id=cmpl-
        const std::string cmpl_omitted =
            R"({"model":"Qwen4-35B-A3B-FP8","prompt":"SECRET_CMPL_PROMPT","stream":false})";
        const std::string cmpl_log = capture_stderr([&]() {
            resp = http_exchange(port, make_post("/v1/completions", cmpl_omitted));
        });
        check(resp.find("200 OK") != std::string::npos, "completions omitted max_tokens 200 OK");
        check(backend.last_max_tokens == 16384, "completions omitted max_tokens defaults to 16384");
        check(cmpl_log.find("[req] id=cmpl-") != std::string::npos, "completions log has [req]");
        check(cmpl_log.find("temp=0.00 top_p=1.00 top_k=-1") != std::string::npos,
              "completions log records default sampling params: " + cmpl_log);
        check(cmpl_log.find("SECRET_CMPL_PROMPT") == std::string::npos,
              "completions log NEVER leaks prompt text");
    }

    // B) Unclosed <tool_call> at EOS & length falls back cleanly without swallowing text.
    {
        backend.tokens.clear();
        push_ascii(backend.tokens, "before ");
        backend.tokens.push_back(248058); // <tool_call>
        push_ascii(backend.tokens, "\n<function=lookup>\n<parameter=q>\nabc");
        backend.tokens.push_back(248046);
        backend.finish_reason = "stop";

        const std::string body =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
            kToolsJson + R"(,"stream":false})";
        std::string resp;
        const std::string log_line = capture_stderr([&]() {
            resp = http_exchange(port, make_post("/v1/chat/completions", body));
        });
        check(resp.find("before <tool_call>\\n<function=lookup>\\n<parameter=q>\\nabc") !=
                  std::string::npos,
              "unclosed <tool_call> at EOS emits raw fallback without swallowing: " + resp);
        check(resp.find(R"("tool_calls":)") == std::string::npos,
              "unclosed truncated <tool_call> does not emit tool_calls");
        check(resp.find(R"("finish_reason":"stop")") != std::string::npos,
              "unclosed truncated <tool_call> at EOS keeps finish_reason=stop");
        check(log_line.find("unclosed_tool=1") != std::string::npos,
              "log records unclosed_tool=1");
        check(log_line.find("tool_parse_fail=1") != std::string::npos,
              "log records tool_parse_fail=1");

        // Same unclosed <tool_call> hitting max_tokens (finish_reason=length) over SSE.
        backend.tokens.pop_back(); // remove EOS
        backend.finish_reason = "length";
        const std::string sse_body =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
            kToolsJson + R"(,"stream":true})";
        std::string sse_resp;
        const std::string sse_log = capture_stderr([&]() {
            sse_resp = http_exchange(port, make_post("/v1/chat/completions", sse_body));
        });
        check(sse_resp.find("<tool_call>\\n<function=lookup>\\n<parameter=q>\\nabc") !=
                  std::string::npos,
              "unclosed <tool_call> at length SSE emits raw fallback: " + sse_resp);
        check(sse_resp.find(R"("finish_reason":"length")") != std::string::npos,
              "unclosed <tool_call> at length keeps finish_reason=length");
        check(sse_log.find("stream=1") != std::string::npos &&
                  sse_log.find("unclosed_tool=1") != std::string::npos &&
                  sse_log.find("tool_parse_fail=1") != std::string::npos,
              "SSE unclosed log flags exact");

        // Unclosed raw-text <tool_call> with partial closing tag "</tool_c" held in raw_text_buf.
        backend.tokens.clear();
        push_ascii(backend.tokens, "<tool_call><function=lookup></tool_c");
        backend.tokens.push_back(248046);
        backend.finish_reason = "stop";
        const std::string raw_unclosed_log = capture_stderr([&]() {
            resp = http_exchange(port, make_post("/v1/chat/completions", body));
        });
        check(resp.find("<tool_call><function=lookup></tool_c") != std::string::npos,
              "unclosed raw-text <tool_call> preserves partial </tool_c tail: " + resp);
        check(raw_unclosed_log.find("unclosed_tool=1") != std::string::npos &&
                  raw_unclosed_log.find("tool_parse_fail=1") != std::string::npos,
              "raw-text unclosed log flags exact");

        // Unclosed <tool_call> where ONLY </tool_call> was truncated recovers valid tool call.
        backend.tokens.clear();
        backend.tokens.push_back(248058);
        push_ascii(backend.tokens, "\n<function=lookup>\n<parameter=q>\nhello\n</parameter>\n</function>\n");
        backend.tokens.push_back(248046);
        backend.finish_reason = "stop";
        const std::string recover_log = capture_stderr([&]() {
            resp = http_exchange(port, make_post("/v1/chat/completions", body));
        });
        check(resp.find(R"("name":"lookup")") != std::string::npos,
              "truncated </tool_call> recovers valid tool call: " + resp);
        check(resp.find(R"("finish_reason":"tool_calls")") != std::string::npos,
              "recovered tool call emits finish_reason=tool_calls");
        check(recover_log.find("unclosed_tool=1") != std::string::npos &&
                  recover_log.find("tool_parse_fail=0") != std::string::npos &&
                  recover_log.find("tool_calls=1") != std::string::npos,
              "recovered tool call log flags exact");
    }

    // C) Malformed <tool_call>...</tool_call> falls back cleanly without swallowing text.
    {
        backend.tokens.clear();
        push_ascii(backend.tokens, "lead ");
        backend.tokens.push_back(248058);
        push_ascii(backend.tokens, "MALFORMED_XML_BODY");
        backend.tokens.push_back(248059);
        push_ascii(backend.tokens, " tail");
        backend.tokens.push_back(248046);
        backend.finish_reason = "stop";

        const std::string body =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
            kToolsJson + R"(,"stream":false})";
        std::string resp;
        const std::string log_line = capture_stderr([&]() {
            resp = http_exchange(port, make_post("/v1/chat/completions", body));
        });
        check(resp.find("lead <tool_call>MALFORMED_XML_BODY</tool_call> tail") != std::string::npos,
              "malformed <tool_call>...</tool_call> falls back verbatim: " + resp);
        check(resp.find(R"("tool_calls":)") == std::string::npos,
              "malformed <tool_call> emits no tool_calls");
        check(log_line.find("tool_parse_fail=1") != std::string::npos &&
                  log_line.find("unclosed_tool=0") != std::string::npos,
              "malformed log records tool_parse_fail=1 unclosed_tool=0");

        // Raw-text malformed <tool_call>...</tool_call> over SSE.
        backend.tokens.clear();
        push_ascii(backend.tokens, "<tool_call>RAW_BAD</tool_call>");
        backend.tokens.push_back(248046);
        const std::string sse_body =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
            kToolsJson + R"(,"stream":true})";
        std::string sse_resp;
        const std::string sse_log = capture_stderr([&]() {
            sse_resp = http_exchange(port, make_post("/v1/chat/completions", sse_body));
        });
        check(sse_resp.find("<tool_call>RAW_BAD</tool_call>") != std::string::npos,
              "raw malformed <tool_call> SSE falls back verbatim: " + sse_resp);
        check(sse_log.find("tool_parse_fail=1") != std::string::npos &&
                  sse_log.find("unclosed_tool=0") != std::string::npos,
              "raw malformed SSE log records tool_parse_fail=1, got: " + sse_log +
                  " resp: " + sse_resp);
    }

    // D) Valid single & parallel XML tool calls emit finish_reason="tool_calls" (sync + SSE).
    {
        auto push_valid_call = [&](std::string_view fn_body) {
            backend.tokens.push_back(248058);
            push_ascii(backend.tokens, fn_body);
            backend.tokens.push_back(248059);
        };
        const std::string sync_body =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
            kToolsJson + R"(,"stream":false})";
        const std::string sse_body =
            R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
            kToolsJson + R"(,"stream":true})";

        // Single valid tool call.
        backend.tokens.clear();
        push_valid_call("\n<function=lookup>\n<parameter=q>\ntest\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n");
        backend.tokens.push_back(248046);
        backend.finish_reason = "stop";

        const std::string s1 = http_exchange(port, make_post("/v1/chat/completions", sync_body));
        check(s1.find(R"("finish_reason":"tool_calls")") != std::string::npos,
              "single tool call sync finish_reason=tool_calls");
        check(s1.find(R"("name":"lookup")") != std::string::npos, "single tool call sync name");
        check(s1.find(R"(\"n\":3)") != std::string::npos, "single tool call sync integer coercion");

        const std::string e1 = http_exchange(port, make_post("/v1/chat/completions", sse_body));
        check(e1.find(R"("finish_reason":"tool_calls")") != std::string::npos,
              "single tool call SSE finish_reason=tool_calls");
        check(e1.find(R"("name":"lookup")") != std::string::npos, "single tool call SSE name");
        check(e1.find("data: [DONE]") != std::string::npos, "single tool call SSE [DONE]");

        // Parallel valid tool calls (2 calls).
        backend.tokens.clear();
        push_valid_call("\n<function=lookup>\n<parameter=q>\nalpha\n</parameter>\n</function>\n");
        push_valid_call("\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n");
        backend.tokens.push_back(248046);

        std::string sp;
        const std::string sp_log = capture_stderr([&]() {
            sp = http_exchange(port, make_post("/v1/chat/completions", sync_body));
        });
        check(sp.find(R"("finish_reason":"tool_calls")") != std::string::npos,
              "parallel tool calls sync finish_reason=tool_calls");
        check(sp.find(R"("name":"lookup")") != std::string::npos &&
                  sp.find(R"("name":"ping")") != std::string::npos,
              "parallel tool calls sync contains both calls");
        check(sp_log.find("tool_calls=2") != std::string::npos &&
                  sp_log.find("tool_parse_fail=0") != std::string::npos &&
                  sp_log.find("unclosed_tool=0") != std::string::npos,
              "parallel tool calls log records tool_calls=2");

        const std::string ep = http_exchange(port, make_post("/v1/chat/completions", sse_body));
        check(ep.find(R"("finish_reason":"tool_calls")") != std::string::npos,
              "parallel tool calls SSE finish_reason=tool_calls");
        check(ep.find(R"("index":0)") != std::string::npos &&
                  ep.find(R"("index":1)") != std::string::npos,
              "parallel tool calls SSE emits indices 0 and 1");
        check(ep.find(R"("name":"lookup")") != std::string::npos &&
                  ep.find(R"("name":"ping")") != std::string::npos,
              "parallel tool calls SSE contains both calls");
        check(ep.find("data: [DONE]") != std::string::npos, "parallel tool calls SSE [DONE]");

        // Valid raw-text <tool_call>...</tool_call> closes properly with unclosed_tool=0.
        backend.tokens.clear();
        push_ascii(backend.tokens, "<tool_call>\n<function=ping>\n<parameter=host>\nlocalhost\n</parameter>\n</function>\n</tool_call>");
        backend.tokens.push_back(248046);
        std::string sr;
        const std::string sr_log = capture_stderr([&]() {
            sr = http_exchange(port, make_post("/v1/chat/completions", sync_body));
        });
        check(sr.find(R"("finish_reason":"tool_calls")") != std::string::npos &&
                  sr.find(R"("name":"ping")") != std::string::npos &&
                  sr.find(R"(localhost)") != std::string::npos,
              "raw-text valid <tool_call> emits structured tool call: " + sr);
        check(sr_log.find("tool_calls=1") != std::string::npos &&
                  sr_log.find("tool_parse_fail=0") != std::string::npos &&
                  sr_log.find("unclosed_tool=0") != std::string::npos,
              "raw-text valid <tool_call> log flags exact: " + sr_log);

        // Special-token <tool_call> with literal "</tool_call>" in a parameter value stays intact.
        backend.tokens.clear();
        push_valid_call("\n<function=lookup>\n<parameter=q>\na</tool_call>b\n</parameter>\n</function>\n");
        backend.tokens.push_back(248046);
        const std::string sl = http_exchange(port, make_post("/v1/chat/completions", sync_body));
        check(sl.find(R"("finish_reason":"tool_calls")") != std::string::npos &&
                  sl.find(R"(a</tool_call>b)") != std::string::npos,
              "special-token <tool_call> preserves literal </tool_call> in arg: " + sl);
    }

    server.stop();
}

void test_serve_default_sampling_and_log() {
    using namespace q4::engine;

    auto build_byte_tok = []() -> std::string {
        auto append_u = [](std::string& s, uint32_t cp) {
            if (cp <= 0x7Fu) {
                if (cp == '"' || cp == '\\') s.push_back('\\');
                s.push_back(static_cast<char>(cp));
            } else {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };
        auto b2cp = [](uint32_t b) -> uint32_t {
            if ((b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) ||
                (b >= 0xAEu && b <= 0xFFu)) {
                return b;
            }
            uint32_t idx = 0;
            for (uint32_t k = 0; k < 256u; ++k) {
                const bool printable = (k >= 0x21u && k <= 0x7Eu) ||
                                       (k >= 0xA1u && k <= 0xACu) ||
                                       (k >= 0xAEu && k <= 0xFFu);
                if (!printable) {
                    if (k == b) return 256u + idx;
                    ++idx;
                }
            }
            return 0;
        };
        std::string j = "{\"version\":\"1.0\",\"added_tokens\":[";
        j += "{\"id\":248044,\"content\":\"<|endoftext|>\",\"special\":true},";
        j += "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},";
        j += "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},";
        j += "{\"id\":248058,\"content\":\"<tool_call>\",\"special\":true},";
        j += "{\"id\":248059,\"content\":\"</tool_call>\",\"special\":true},";
        j += "{\"id\":248068,\"content\":\"<think>\",\"special\":true},";
        j += "{\"id\":248069,\"content\":\"</think>\",\"special\":true}";
        j += "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":false,\"vocab\":{";
        for (uint32_t b = 0; b < 256u; ++b) {
            if (b) j += ",";
            j += "\"";
            append_u(j, b2cp(b));
            j += "\":" + std::to_string(b);
        }
        j += "},\"merges\":[]}}";
        return j;
    };

    struct RecordingBackend final : public IEngineBackend {
        BackendConfig cfg{};
        double last_temp = -1.0;
        double last_top_p = -1.0;
        int64_t last_top_k = -999;
        bool last_greedy = false;
        uint64_t seq = 1;

        RecordingBackend() {
            cfg.dry_run = true;
            cfg.model_id = "Qwen4-35B-A3B-FP8";
        }
        const BackendConfig& config() const noexcept override { return cfg; }
        bool is_dry_run() const noexcept override { return true; }
        bool is_ready() const noexcept override { return true; }
        BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
        BackendMetrics metrics() const override { return BackendMetrics{}; }
        void reset_session_cache() override {}

        GenerationSummary generate(const GenerationRequest& req,
                                   const TokenCallback& on_token) override {
            last_temp = req.temperature;
            last_top_p = req.top_p;
            last_top_k = req.top_k;
            last_greedy = req.greedy;
            GenerationSummary sum{};
            sum.request_id = seq++;
            sum.prompt_tokens = req.prompt_ids.size();
            const std::string_view reply = "SECRET_RESP_9876";
            for (size_t i = 0; i < reply.size(); ++i) {
                const int32_t tid = static_cast<int32_t>(static_cast<unsigned char>(reply[i]));
                sum.output_ids.push_back(tid);
                GenerationToken gt{};
                gt.token_id = tid;
                gt.step_index = i;
                gt.position = sum.prompt_tokens + i;
                gt.is_eos = false;
                if (on_token && !on_token(gt)) break;
            }
            {
                const int32_t eos_tid = 248046;
                sum.output_ids.push_back(eos_tid);
                GenerationToken gt{};
                gt.token_id = eos_tid;
                gt.step_index = reply.size();
                gt.position = sum.prompt_tokens + reply.size();
                gt.is_eos = true;
                if (on_token) (void)on_token(gt);
            }
            sum.completion_tokens = sum.output_ids.size();
            sum.finish_reason = "stop";
            return sum;
        }
    };

    auto capture_stderr = [](auto&& fn) -> std::string {
        int pipefd[2]{-1, -1};
        check(::pipe(pipefd) == 0, "pipe() for stderr capture");
        std::fflush(stderr);
        const int saved = ::dup(STDERR_FILENO);
        check(saved >= 0, "dup(STDERR_FILENO)");
        check(::dup2(pipefd[1], STDERR_FILENO) >= 0, "dup2(stderr)");
        ::close(pipefd[1]);
        fn();
        std::fflush(stderr);
        check(::dup2(saved, STDERR_FILENO) >= 0, "restore stderr");
        ::close(saved);
        std::string out;
        char buf[1024];
        while (true) {
            const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
            if (n > 0) out.append(buf, static_cast<size_t>(n));
            else break;
        }
        ::close(pipefd[0]);
        return out;
    };

    auto make_post = [](std::string_view path, std::string_view body) {
        std::ostringstream ss;
        ss << "POST " << path << " HTTP/1.1\r\n"
           << "Host: 127.0.0.1\r\n"
           << "Content-Type: application/json\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n\r\n"
           << body;
        return ss.str();
    };

    HttpServerConfig scfg{};
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0;
    scfg.model_id = "Qwen4-35B-A3B-FP8";
    const char* env_q4_model = std::getenv("Q4_MODEL_DIR");
    const std::string q4_model_dir =
        (env_q4_model != nullptr && env_q4_model[0] != '\0') ? std::string(env_q4_model)
                                                             : std::string{};
    if (!q4_model_dir.empty() &&
        ::access((q4_model_dir + "/generation_config.json").c_str(), R_OK) == 0) {
        std::string err;
        check(load_generation_config_sampling(q4_model_dir,
                                              scfg.default_sampling, &err),
              "load_generation_config_sampling succeeds on Q4_MODEL_DIR: " + err);
        check(std::fabs(scfg.default_sampling.temperature - 1.0) < 1e-12 &&
                  std::fabs(scfg.default_sampling.top_p - 0.95) < 1e-12 &&
                  scfg.default_sampling.top_k == 20,
              "Qwen4 generation_config defaults match temp=1.0 top_p=0.95 top_k=20");
    } else {
        scfg.default_sampling.temperature = 1.0;
        scfg.default_sampling.top_p = 0.95;
        scfg.default_sampling.top_k = 20;
    }

    const Qwen4Tokenizer tok = Qwen4Tokenizer::from_json_string(build_byte_tok());
    check(tok.is_loaded(), "default sampling test tokenizer loaded");
    RecordingBackend backend;
    HttpServer server(scfg);
    serve::wire_tokenized_handlers(server, backend, tok);

    std::string err;
    check(server.start(&err), "default sampling HttpServer started: " + err);
    const uint16_t port = server.bound_port();

    // 1. Omitted fields inherit server default_sampling (chat + completions).
    {
        std::string resp;
        const std::string log = capture_stderr([&]() {
            resp = http_exchange(
                port,
                make_post("/v1/chat/completions",
                          R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"TOP_SECRET_USER_MSG"}],"chat_template_kwargs":{"enable_thinking":false}})"));
        });
        check(resp.find("200 OK") != std::string::npos, "chat omitted sampling 200 OK");
        check(!backend.last_greedy && std::fabs(backend.last_temp - 1.0) < 1e-12 &&
                  std::fabs(backend.last_top_p - 0.95) < 1e-12 && backend.last_top_k == 20,
              "chat omitted sampling passed defaults to backend");
        check(log.find("temp=1.00 top_p=0.95 top_k=20") != std::string::npos,
              "chat log emits temp=1.00 top_p=0.95 top_k=20: " + log);
        check(log.find("TOP_SECRET_USER_MSG") == std::string::npos,
              "chat log never leaks prompt content");
        check(log.find("SECRET_RESP_9876") == std::string::npos,
              "chat log never leaks response content");
    }

    // 2. Explicit JSON nulls do not overwrite defaults (completions SSE).
    {
        std::string resp;
        const std::string log = capture_stderr([&]() {
            resp = http_exchange(
                port,
                make_post("/v1/completions",
                          R"({"model":"Qwen4-35B-A3B-FP8","prompt":"SECRET_PROMPT_NULLS","temperature":null,"top_p":null,"top_k":null,"stream":true})"));
        });
        check(resp.find("200 OK") != std::string::npos, "completions null sampling 200 OK");
        check(!backend.last_greedy && std::fabs(backend.last_temp - 1.0) < 1e-12 &&
                  std::fabs(backend.last_top_p - 0.95) < 1e-12 && backend.last_top_k == 20,
              "completions null sampling keeps defaults");
        check(log.find("temp=1.00 top_p=0.95 top_k=20") != std::string::npos,
              "completions log emits temp=1.00 top_p=0.95 top_k=20: " + log);
        check(log.find("SECRET_PROMPT_NULLS") == std::string::npos,
              "completions log never leaks prompt content");
    }

    // 3. Explicit temperature: 0 overrides to greedy 0.0 while keeping top_p/top_k.
    {
        std::string resp;
        const std::string log = capture_stderr([&]() {
            resp = http_exchange(
                port,
                make_post("/v1/chat/completions",
                          R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"SECRET_GREEDY"}],"temperature":0,"chat_template_kwargs":{"enable_thinking":false}})"));
        });
        check(resp.find("200 OK") != std::string::npos, "chat greedy override 200 OK");
        check(backend.last_greedy && backend.last_temp == 0.0 &&
                  std::fabs(backend.last_top_p - 0.95) < 1e-12 && backend.last_top_k == 20,
              "chat temperature=0 sets greedy=true and temp=0.0");
        check(log.find("temp=0.00 top_p=0.95 top_k=20") != std::string::npos,
              "chat greedy log emits temp=0.00 top_p=0.95 top_k=20: " + log);
        check(log.find("SECRET_GREEDY") == std::string::npos,
              "chat greedy log never leaks prompt content");
    }

    server.stop();
}

void test_cli_serve_bench_binaries() {
    using q4::engine::kMaxMtpDepth;
    check(q4::engine::cli_common::redact_paths(
              "model m failed to load /test/weights/index.tsv",
              {"m", "/test/weights", "/test/weights/index.tsv", ""}) ==
              "model <path> failed to load <path>",
          "path redaction masks nested paths and preserves diagnostic text");
    const std::string max_depth_str = std::to_string(kMaxMtpDepth);
    const std::string over_depth_str = std::to_string(kMaxMtpDepth + 1);
    const std::string help_range_str = "<0.." + max_depth_str + ">";
    const std::string err_range_str = "[0, " + max_depth_str + "]";
#if defined(Q4_CLI_BIN) || defined(Q4_BENCH_BIN)
    auto shell_quote = [](std::string_view s) {
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') {
                out += "'\\''";
            } else {
                out.push_back(c);
            }
        }
        out.push_back('\'');
        return out;
    };
    const char* env_q4_model = std::getenv("Q4_MODEL_DIR");
    const std::string q4_model_dir =
        (env_q4_model != nullptr && env_q4_model[0] != '\0') ? std::string(env_q4_model)
                                                             : std::string{};
#endif
#ifdef Q4_CLI_BIN
    {
        const auto h = run_cmd(std::string(Q4_CLI_BIN) + " --help");
        check(h.exit_code == 0, "q4_cli --help exits 0");
        check(h.output.find("--mtp-depth " + help_range_str) != std::string::npos,
              "q4_cli --help documents dynamic --mtp-depth " + help_range_str);
    }
    {
        const auto r = run_cmd(std::string(Q4_CLI_BIN) + " --dry-run --print-budget");
        check(r.exit_code == 0, "q4_cli --dry-run --print-budget exits 0");
        check(r.output.find("VRAM & Host RAM Budget") != std::string::npos,
              "q4_cli prints VRAM budget");
        check(r.output.find("output_ids=") != std::string::npos, "q4_cli prints output_ids");
    }
    {
        const auto r = run_cmd(std::string(Q4_CLI_BIN) +
                               " --dry-run --print-budget --json --ids 1,2,3,4 --max-tokens 6 --mtp-depth " +
                               max_depth_str);
        check(r.exit_code == 0, "q4_cli --json exits 0 at kMaxMtpDepth");
        check(r.output.find("\"mode\":\"dry-run\"") != std::string::npos, "cli json mode");
        check(r.output.find("\"completion_tokens\":6") != std::string::npos, "cli json tokens");
        check(r.output.find("\"mtp_depth\":" + max_depth_str) != std::string::npos,
              "cli json mtp_depth matches kMaxMtpDepth");
        check(r.output.find("\"budget\":{") != std::string::npos, "cli json budget");
    }
    {
        const auto budget = run_cmd("Q4_WEIGHTS_INDEX='' " + std::string(Q4_CLI_BIN) +
                                    " --model /nonexistent-test/target --print-budget --json");
        check(budget.exit_code == 0 &&
                  budget.output.find(R"("index":"auto")") != std::string::npos &&
                  budget.output.find("/nonexistent-test") == std::string::npos,
              "budget report uses automatic discovery without exposing the model directory");
        const auto report = run_cmd(std::string(Q4_CLI_BIN) +
                                    " --dry-run --json --ids 1 --max-tokens 1"
                                    " --model /nonexistent-test/target --index /nonexistent-test/weights.tsv"
                                    " --dflash-model /nonexistent-test/draft");
        check(report.exit_code == 0 &&
                  report.output.find(R"("model":"Qwen4-35B-A3B-FP8")") != std::string::npos &&
                  report.output.find(R"("index":"explicit")") != std::string::npos &&
                  report.output.find(R"("dflash_model":"DFlash2")") != std::string::npos &&
                  report.output.find("/nonexistent-test") == std::string::npos,
              "CLI reports model, index source and draft type without local paths");
    }
    {
        const auto r = run_cmd(std::string(Q4_CLI_BIN) +
                               " --dry-run --mtp-depth " + over_depth_str);
        check(r.exit_code == 2, "q4_cli rejects invalid --mtp-depth kMaxMtpDepth+1 with exit 2");
        check(r.output.find(err_range_str) != std::string::npos,
              "q4_cli error reports dynamic range " + err_range_str);
    }
    {
        const auto r = run_cmd(std::string(Q4_CLI_BIN) +
                               " --dry-run --model /nonexistent-q4-model --prompt \"hello\"");
        check(r.exit_code != 0, "q4_cli --prompt fails cleanly when tokenizer absent");
        check(r.output.find("tokenizer") != std::string::npos,
              "q4_cli missing-tokenizer error mentions tokenizer");
        check(r.output.find("/nonexistent-q4-model") == std::string::npos,
              "tokenizer errors hide the model directory");
    }
    {
        const auto r = run_cmd(std::string(Q4_CLI_BIN) +
                               " --dry-run --ids 1,2 --prompt \"hello\"");
        check(r.exit_code != 0, "q4_cli rejects mutually exclusive --ids and --prompt");
    }
    if (!q4_model_dir.empty() &&
        ::access((q4_model_dir + "/tokenizer-compat/tokenizer.json").c_str(), R_OK) == 0) {
        const auto r = run_cmd(std::string(Q4_CLI_BIN) +
                               " --dry-run --model " + shell_quote(q4_model_dir) +
                               " --json --prompt \"Hello world\" --max-tokens 4");
        check(r.exit_code == 0, "q4_cli --dry-run --json --prompt exits 0");
        check(r.output.find("\"output_text\":") != std::string::npos,
              "q4_cli --prompt --json emits output_text");
        check(r.output.find("\"completion_tokens\":4") != std::string::npos,
              "q4_cli --prompt --json emits 4 tokens");
    }
#endif

#ifdef Q4_SERVE_BIN
    {
        const auto bad_port = run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --port 65536");
        check(bad_port.exit_code == 2, "q4_serve rejects out-of-range --port 65536 with exit 2");
        check(bad_port.output.find("--port") != std::string::npos,
              "q4_serve out-of-range --port error mentions --port");
    }
    {
        const auto h = run_cmd(std::string(Q4_SERVE_BIN) + " --help");
        check(h.exit_code == 0, "q4_serve --help exits 0");
        check(h.output.find("--default-temperature") != std::string::npos,
              "q4_serve --help documents --default-temperature");
        check(h.output.find("--mtp-depth " + help_range_str) != std::string::npos,
              "q4_serve --help documents dynamic --mtp-depth " + help_range_str);
        const auto bad_mtp = run_cmd(std::string(Q4_SERVE_BIN) +
                                     " --dry-run --mtp-depth " + over_depth_str);
        check(bad_mtp.exit_code == 2,
              "q4_serve rejects --mtp-depth kMaxMtpDepth+1 with exit 2");
        check(bad_mtp.output.find(err_range_str) != std::string::npos,
              "q4_serve error reports dynamic range " + err_range_str);
        const auto bad = run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --default-temperature -0.5");
        check(bad.exit_code == 2, "q4_serve rejects negative --default-temperature");
        const auto bad2 = run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --default-temperature nan");
        check(bad2.exit_code == 2, "q4_serve rejects nan --default-temperature");
    }
#endif

#ifdef Q4_BENCH_BIN
    {
        const auto h = run_cmd(std::string(Q4_BENCH_BIN) + " --help");
        check(h.exit_code == 0, "q4_bench --help exits 0");
        check(h.output.find("--mtp-depth " + help_range_str) != std::string::npos,
              "q4_bench --help documents dynamic --mtp-depth " + help_range_str);
        check(h.output.find("--temperature") != std::string::npos,
              "q4_bench --help documents --temperature");
        check(h.output.find("--top-p") != std::string::npos,
              "q4_bench --help documents --top-p");
        check(h.output.find("--top-k") != std::string::npos,
              "q4_bench --help documents --top-k");
        const auto bad_mtp = run_cmd(std::string(Q4_BENCH_BIN) +
                                     " --dry-run --mtp-depth " + over_depth_str);
        check(bad_mtp.exit_code == 2,
              "q4_bench rejects --mtp-depth kMaxMtpDepth+1 with exit 2");
        check(bad_mtp.output.find(err_range_str) != std::string::npos,
              "q4_bench error reports dynamic range " + err_range_str);
    }
    {
        const auto r = run_cmd(std::string(Q4_BENCH_BIN) +
                               " --dry-run --json --decode-steps 4 --mtp-depth " + max_depth_str +
                               " --temperature 1.0 --top-p 0.95 --top-k 20");
        check(r.exit_code == 0, "q4_bench --dry-run --json exits 0");
        check(r.output.find("\"dry_run\":true") != std::string::npos, "bench json dry_run");
        check(r.output.find("\"vram_budget\":{") != std::string::npos, "bench json vram_budget");
        check(r.output.find("\"cold_prefill\":[") != std::string::npos, "bench json cold_prefill");
        check(r.output.find("\"128K\"") != std::string::npos, "bench includes 128K cold");
        check(r.output.find("\"incremental_prefill\":[") != std::string::npos,
              "bench json incremental_prefill");
        check(r.output.find("\"128K+512\"") != std::string::npos, "bench includes 128K+512");
        check(r.output.find("\"512K+512\"") != std::string::npos, "bench includes 512K+512");
        check(r.output.find("\"resident_tail_saved_tokens\":512") != std::string::npos,
              "128K+512 saves 512 tokens vs 2176 alignment");
        check(r.output.find("\"resident_tail_saved_tokens\":2048") != std::string::npos,
              "512K+512 saves 2048 tokens vs 2176 alignment");
        check(r.output.find("\"decode_sweep\":[") != std::string::npos, "bench json decode_sweep");
        check(r.output.find("\"batch_size\":32") != std::string::npos, "bench decode sweep B=32");
        check(r.output.find("\"cuda_graph_bucket_hits\":{") != std::string::npos,
              "bench json cuda_graph_bucket_hits");
        check(r.output.find("\"per_req_tok_s\":") != std::string::npos, "bench json per_req_tok_s");
        check(r.output.find("\"decode_tok_s\":") != std::string::npos, "bench json decode_tok_s");
        check(r.output.find("\"mtp_drafted\":") != std::string::npos, "bench json mtp_drafted");
        check(r.output.find("\"mtp_accepted\":") != std::string::npos, "bench json mtp_accepted");
        check(r.output.find("\"mtp_accept_rate\":") != std::string::npos, "bench json mtp_accept_rate");
        check(r.output.find("\"wall_ms\":") != std::string::npos, "bench json wall_ms");
    }
    {
        const auto r = run_cmd(std::string(Q4_BENCH_BIN) +
                               " --batches 1,4,8 --prompt-len 64 --warmup-steps 2 --dry-run --json --decode-steps 4");
        check(r.exit_code == 0, "q4_bench custom --batches/--prompt-len/--warmup-steps exits 0");
        check(r.output.find("\"dry_run\":true") != std::string::npos, "bench custom json dry_run");
        check(r.output.find("\"batch_size\":1") != std::string::npos, "bench custom has B=1");
        check(r.output.find("\"batch_size\":4") != std::string::npos, "bench custom has B=4");
        check(r.output.find("\"batch_size\":8") != std::string::npos, "bench custom has B=8");
        check(r.output.find("\"batch_size\":2") == std::string::npos, "bench custom omits B=2");
        check(r.output.find("\"batch_size\":16") == std::string::npos, "bench custom omits B=16");
        check(r.output.find("\"batch_size\":32") == std::string::npos, "bench custom omits B=32");
        check(r.output.find("\"per_req_tok_s\":") != std::string::npos, "bench custom per_req_tok_s");
        check(r.output.find("\"decode_tok_s\":") != std::string::npos, "bench custom decode_tok_s");
        check(r.output.find("\"wall_ms\":") != std::string::npos, "bench custom wall_ms");
    }
    {
        for (const char* bad : {"\"\"", "0", "1,0,4", "1,abc,4", "-1", "1,,4", ",1", "1,"}) {
            const auto r = run_cmd(std::string(Q4_BENCH_BIN) + " --dry-run --batches " + bad);
            check(r.exit_code == 2, std::string("q4_bench rejects invalid --batches ") + bad + " with exit 2");
        }
        const auto r_plen = run_cmd(std::string(Q4_BENCH_BIN) + " --dry-run --prompt-len 0");
        check(r_plen.exit_code == 2, "q4_bench rejects --prompt-len 0 with exit 2");
        for (const char* bad_args : {
                 "--temperature -0.5",
                 "--temperature nan",
                 "--temperature inf",
                 "--top-p 0",
                 "--top-p 1.5",
                 "--top-p nan",
                 "--top-k -2",
                 "--top-k abc",
             }) {
            const auto r = run_cmd(std::string(Q4_BENCH_BIN) + " --dry-run " + bad_args);
            check(r.exit_code == 2,
                  std::string("q4_bench rejects invalid sampling flag '") + bad_args + "'");
        }
    }
    if (!q4_model_dir.empty() &&
        ::access((q4_model_dir + "/tokenizer-compat/tokenizer.json").c_str(), R_OK) == 0) {
        const std::string model_flag = " --model " + shell_quote(q4_model_dir);
        const auto r_def = run_cmd(std::string(Q4_BENCH_BIN) + model_flag +
                                   " --dry-run --mode mtp-real --json --decode-steps 4 --batches 1");
        check(r_def.exit_code == 0, "q4_bench mtp-real dry-run default sampling exits 0");
        check(r_def.output.find("\"temperature\":0.000") != std::string::npos,
              "q4_bench mtp-real json default temperature=0.000");
        check(r_def.output.find("\"top_p\":1.000") != std::string::npos,
              "q4_bench mtp-real json default top_p=1.000");
        check(r_def.output.find("\"top_k\":-1") != std::string::npos,
              "q4_bench mtp-real json default top_k=-1");

        const auto r_stoch = run_cmd(std::string(Q4_BENCH_BIN) + model_flag +
                                     " --dry-run --mode mtp-real --json --decode-steps 4 --batches 1"
                                     " --mtp-depth " + max_depth_str +
                                     " --temperature 1.0 --top-p 0.95 --top-k 20");
        check(r_stoch.exit_code == 0, "q4_bench mtp-real dry-run stochastic exits 0");
        check(r_stoch.output.find("\"mtp_depth\":" + max_depth_str) != std::string::npos,
              "q4_bench mtp-real json mtp_depth matches kMaxMtpDepth");
        check(r_stoch.output.find("\"temperature\":1.000") != std::string::npos,
              "q4_bench mtp-real json temperature=1.000");
        check(r_stoch.output.find("\"top_p\":0.950") != std::string::npos,
              "q4_bench mtp-real json top_p=0.950");
        check(r_stoch.output.find("\"top_k\":20") != std::string::npos,
              "q4_bench mtp-real json top_k=20");

        const auto tiny = run_cmd(std::string(Q4_BENCH_BIN) + model_flag +
            " --dry-run --mode mtp-real --json --decode-steps 2 --batches 1"
            " --temperature 0.0001 --top-p 0.0001 --top-k 20");
        check(tiny.exit_code == 0 && tiny.output.find("\"temperature\":0.0001") != std::string::npos &&
                  tiny.output.find("\"top_p\":0.0001") != std::string::npos,
              "tiny nonzero sampling parameters survive JSON formatting");

        const auto r_stoch_txt = run_cmd(std::string(Q4_BENCH_BIN) + model_flag +
                                         " --dry-run --mode mtp-real --decode-steps 4 --batches 1"
                                         " --mtp-depth " + max_depth_str +
                                         " --temperature 1.0 --top-p 0.95 --top-k 20");
        check(r_stoch_txt.exit_code == 0, "q4_bench mtp-real text stochastic exits 0");
        check(r_stoch_txt.output.find("[STOCH]") != std::string::npos,
              "q4_bench mtp-real text marks stochastic mode [STOCH]");
        check(r_stoch_txt.output.find("[MISMATCH]") == std::string::npos,
              "q4_bench mtp-real text stochastic does not mark [MISMATCH]");
    }
    {
        // Live mode without --model / Q4_MODEL_DIR must fail cleanly with exit 2.
        const auto r_missing = run_cmd("Q4_MODEL_DIR='' CUDA_VISIBLE_DEVICES='' " +
                                       std::string(Q4_BENCH_BIN) +
                                       " --decode-steps 2 --batches 1");
        check(r_missing.exit_code == 2 &&
                  r_missing.output.find("missing model directory") != std::string::npos,
              "q4_bench live mode requires --model or Q4_MODEL_DIR");
        // Live mode CPU-only guard must fail cleanly with exit 1 when no GPU is visible.
        const auto r = run_cmd("CUDA_VISIBLE_DEVICES='' " + std::string(Q4_BENCH_BIN) +
                               " --model /models/mock-qwen4 --decode-steps 2 --batches 1");
        check(r.exit_code == 1, "q4_bench live mode exits 1 on CPU-only / no visible CUDA device");
        check(r.output.find("error:") != std::string::npos,
              "q4_bench live guard prints error message");
    }
#endif
}

void test_prod_hardening_adversarial_and_observability() {
    using namespace q4::engine;

    auto make_post = [](std::string_view path, std::string_view body) {
        std::ostringstream ss;
        ss << "POST " << path << " HTTP/1.1\r\n"
           << "Host: 127.0.0.1\r\n"
           << "Content-Type: application/json\r\n"
           << "Content-Length: " << body.size() << "\r\n"
           << "Connection: close\r\n\r\n"
           << body;
        return ss.str();
    };

    auto make_get = [](std::string_view path, std::string_view method = "GET") {
        std::ostringstream ss;
        ss << method << " " << path << " HTTP/1.1\r\n"
           << "Host: 127.0.0.1\r\n"
           << "Connection: close\r\n\r\n";
        return ss.str();
    };

    auto connect_loopback = [](uint16_t port) -> int {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        check(fd >= 0, "connect_loopback socket()");
        const timeval timeout{10, 0};
        check(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0,
              "set loopback receive timeout");
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        check(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton");
        check(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
              "connect() to ephemeral port");
        return fd;
    };

    auto build_byte_tok_json = []() -> std::string {
        auto append_u = [](std::string& s, uint32_t cp) {
            if (cp <= 0x7Fu) {
                if (cp == '"' || cp == '\\') s.push_back('\\');
                s.push_back(static_cast<char>(cp));
            } else {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };
        auto b2cp = [](uint32_t b) -> uint32_t {
            if ((b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) ||
                (b >= 0xAEu && b <= 0xFFu)) {
                return b;
            }
            uint32_t idx = 0;
            for (uint32_t k = 0; k < 256u; ++k) {
                const bool printable = (k >= 0x21u && k <= 0x7Eu) ||
                                       (k >= 0xA1u && k <= 0xACu) ||
                                       (k >= 0xAEu && k <= 0xFFu);
                if (!printable) {
                    if (k == b) return 256u + idx;
                    ++idx;
                }
            }
            return 0;
        };
        std::string j = "{\"version\":\"1.0\",\"added_tokens\":[";
        j += "{\"id\":248044,\"content\":\"<|endoftext|>\",\"special\":true},";
        j += "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},";
        j += "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},";
        j += "{\"id\":248058,\"content\":\"<tool_call>\",\"special\":true},";
        j += "{\"id\":248059,\"content\":\"</tool_call>\",\"special\":true},";
        j += "{\"id\":248068,\"content\":\"<think>\",\"special\":true},";
        j += "{\"id\":248069,\"content\":\"</think>\",\"special\":true}";
        j += "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":false,\"vocab\":{";
        for (uint32_t b = 0; b < 256u; ++b) {
            if (b) j += ",";
            j += "\"";
            append_u(j, b2cp(b));
            j += "\":" + std::to_string(b);
        }
        j += "},\"merges\":[]}}";
        return j;
    };

    // 1) Strict UTF-8 validation helper unit checks.
    check(is_valid_utf8("hello ASCII 123"), "valid ASCII UTF-8");
    check(is_valid_utf8("中文🚀é"), "valid multibyte UTF-8");
    check(!is_valid_utf8(std::string_view("\x80", 1)), "reject stray continuation byte");
    check(!is_valid_utf8(std::string_view("\xC0\xAF", 2)), "reject overlong 2-byte UTF-8");
    check(!is_valid_utf8(std::string_view("\xE2\x82", 2)), "reject truncated 3-byte UTF-8");
    check(!is_valid_utf8(std::string_view("\xED\xA0\x80", 3)), "reject UTF-16 surrogate in UTF-8");
    check(!is_valid_utf8(std::string_view("\xF4\x90\x80\x80", 4)), "reject codepoint > U+10FFFF");

    // 2) Malformed JSON, invalid UTF-8, invalid/extreme sampling params, empty messages, 413 body limit.
    {
        BackendConfig bcfg{};
        bcfg.dry_run = true;
        bcfg.max_kv_pages = 32;
        bcfg.max_resident_states = 8;
        bcfg.model_id = "Qwen4-35B-A3B-FP8";
        DryRunBackend backend(bcfg);

        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = bcfg.model_id;
        scfg.max_body_bytes = 512;
        scfg.max_header_bytes = 1024;
        scfg.max_tokens_limit = 4096;
        scfg.read_timeout_ms = 250;
        scfg.write_timeout_ms = 2000;

        HttpServer server(scfg);
        wire_serve_handlers(server, backend);
        serve::wire_production_observability(server, backend);
        std::string err;
        check(server.start(&err), "hardening server started: " + err);
        const uint16_t port = server.bound_port();

        // Malformed JSON -> 400 with clean JSON error envelope.
        for (const std::string& bad_json : std::vector<std::string>{
                 "",
                 "{not json",
                 "[1, 2, 3]",
                 R"({"prompt":"hi","temperature":01})",
                 R"({"prompt":"hi","temperature":1e9999})",
                 R"({"prompt":"\uD800"})",
                 R"({"prompt":"\uDC00"})",
                 std::string("{\"prompt\":\"bad\xffutf8\"}"),
                 std::string("{\"prompt\":\"surr\xED\xA0\x80\"}"),
             }) {
            const std::string r = http_exchange(port, make_post("/v1/completions", bad_json));
            check(r.find("HTTP/1.1 400 Bad Request") != std::string::npos,
                  "malformed/invalid-utf8 JSON returns 400: " + r);
            check(r.find("\"error\":{") != std::string::npos &&
                      r.find("\"type\":\"invalid_request_error\"") != std::string::npos &&
                      r.find("\"code\":400") != std::string::npos,
                  "400 response has clean JSON error envelope: " + r);
        }

        // Invalid/extreme sampling params & empty messages (both sync and stream:true) -> 422.
        for (const std::pair<std::string, std::string>& bad_case :
             std::vector<std::pair<std::string, std::string>>{
                 {"/v1/completions", R"({"prompt":"hi","temperature":-0.1})"},
                 {"/v1/completions", R"({"prompt":"hi","temperature":101.0,"stream":true})"},
                 {"/v1/completions", R"({"prompt":"hi","temperature":"hot"})"},
                 {"/v1/completions", R"({"prompt":"hi","top_p":0.0})"},
                 {"/v1/completions", R"({"prompt":"hi","top_p":-0.5,"stream":true})"},
                 {"/v1/completions", R"({"prompt":"hi","top_p":1.05})"},
                 {"/v1/completions", R"({"prompt":"hi","top_k":-2})"},
                 {"/v1/completions", R"({"prompt":"hi","top_k":1.5})"},
                 {"/v1/completions", R"({"prompt":"hi","repetition_penalty":0.0})"},
                 {"/v1/completions", R"({"prompt":"hi","frequency_penalty":2.5})"},
                 {"/v1/completions", R"({"prompt":"hi","presence_penalty":-2.5})"},
                 {"/v1/completions", R"({"prompt":"hi","max_tokens":0})"},
                 {"/v1/completions", R"({"prompt":"hi","max_tokens":-10})"},
                 {"/v1/completions", R"({"prompt":"hi","max_tokens":12.5})"},
                 {"/v1/completions", R"({"prompt":"hi","max_tokens":99999999,"stream":true})"},
                 {"/v1/completions", R"({"prompt":"hi","stream":"yes"})"},
                 {"/v1/completions", R"({"prompt":"hi","stop":123})"},
                 {"/v1/completions", R"({"prompt":"hi","stop":["ok",42]})"},
                 {"/v1/completions", R"({"model":"Qwen4-35B-A3B-FP8"})"},
                 {"/v1/chat/completions", R"({"messages":[]})"},
                 {"/v1/chat/completions", R"({"messages":[],"stream":true})"},
                 {"/v1/chat/completions", R"({"messages":["not-obj"]})"},
                 {"/v1/chat/completions", R"({"messages":[{"role":"","content":"hi"}]})"},
                 {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"temperature":-1,"stream":true})"},
                 {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":5000})"},
             }) {
            const std::string r = http_exchange(port, make_post(bad_case.first, bad_case.second));
            check(r.find("HTTP/1.1 422 Unprocessable Entity") != std::string::npos,
                  "invalid param returns 422 for " + bad_case.second + ", got: " + r);
            check(r.find("\"error\":{") != std::string::npos &&
                      r.find("\"code\":422") != std::string::npos,
                  "422 has clean JSON error envelope: " + r);
        }

        // 413 Payload Too Large (Content-Length > max_body_bytes = 512).
        {
            const std::string big_body =
                std::string(R"({"prompt":")") + std::string(600, 'A') + R"("})";
            const std::string r413 = http_exchange(port, make_post("/v1/completions", big_body));
            check(r413.find("HTTP/1.1 413 Payload Too Large") != std::string::npos,
                  "oversized Content-Length returns 413: " + r413);
            check(r413.find("\"code\":413") != std::string::npos, "413 JSON envelope");
        }

        // 413 Payload Too Large on chunked transfer encoding, and 200 on valid chunked body.
        {
            const std::string ok_json = R"({"prompt":"chunked ok","max_tokens":2})";
            std::ostringstream ok_chunked;
            ok_chunked << "POST /v1/completions HTTP/1.1\r\n"
                       << "Host: 127.0.0.1\r\n"
                       << "Transfer-Encoding: chunked\r\n"
                       << "Connection: close\r\n\r\n"
                       << std::hex << ok_json.size() << "\r\n"
                       << ok_json << "\r\n0\r\n\r\n";
            const std::string rok = http_exchange(port, ok_chunked.str());
            check(rok.find("HTTP/1.1 200 OK") != std::string::npos,
                  "valid chunked POST returns 200 OK: " + rok);

            const std::string big_chunk(600, 'B');
            std::ostringstream bad_chunked;
            bad_chunked << "POST /v1/completions HTTP/1.1\r\n"
                        << "Host: 127.0.0.1\r\n"
                        << "Transfer-Encoding: chunked\r\n"
                        << "Connection: close\r\n\r\n"
                        << std::hex << big_chunk.size() << "\r\n"
                        << big_chunk << "\r\n0\r\n\r\n";
            const std::string r413c = http_exchange(port, bad_chunked.str());
            check(r413c.find("HTTP/1.1 413 Payload Too Large") != std::string::npos,
                  "oversized chunked body returns 413: " + r413c);
        }

        // Conflicting duplicate Content-Length -> 400 Bad Request.
        {
            const std::string smuggle =
                "POST /v1/completions HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Content-Length: 5\r\n"
                "Content-Length: 10\r\n\r\n"
                "{\"a\":1}";
            const std::string r400 = http_exchange(port, smuggle);
            check(r400.find("HTTP/1.1 400 Bad Request") != std::string::npos,
                  "conflicting Content-Length returns 400: " + r400);
        }

        // 431 Request Header Fields Too Large.
        {
            const std::string big_hdr =
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " +
                std::string(1200, 'H') + "\r\n\r\n";
            const std::string r431 = http_exchange(port, big_hdr);
            check(r431.find("HTTP/1.1 431 Request Header Fields Too Large") != std::string::npos,
                  "oversized headers return 431: " + r431);
        }

        // 慢速连接拖延读取超时：约 250ms 内应返回 408 Request Timeout。
        {
            const int sfd = connect_loopback(port);
            const std::string partial = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n";
            check(::send(sfd, partial.data(), partial.size(), MSG_NOSIGNAL) ==
                      static_cast<ssize_t>(partial.size()),
                  "send partial headers");
            std::string resp;
            char buf[1024];
            const auto t0 = std::chrono::steady_clock::now();
            while (true) {
                const ssize_t n = ::recv(sfd, buf, sizeof(buf), 0);
                if (n > 0) resp.append(buf, static_cast<size_t>(n));
                else break;
            }
            ::close(sfd);
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
            check(resp.find("HTTP/1.1 408 Request Timeout") != std::string::npos,
                  "stalled partial request times out with 408: " + resp);
            check(elapsed_ms < 2000, "read timeout completes promptly");
        }

        // RFC 9112 §9.8: 0-byte idle speculative/preconnect TCP socket must NOT occupy
        // requests_queued_, must NOT log/return 408, and must NOT increment requests_error_total!
        {
            const auto parse_metric = [](const std::string& body, const std::string& key) -> long long {
                const std::string needle = "\n" + key + " ";
                const auto pos = body.find(needle);
                if (pos == std::string::npos) return -1;
                return std::stoll(body.substr(pos + needle.size()));
            };
            const std::string m_before = http_exchange(port, make_get("/metrics"));
            const long long err_before = parse_metric(m_before, "q4engine_requests_error_total");
            check(err_before >= 0, "metrics exposes q4engine_requests_error_total");

            const int idle_fd = connect_loopback(port);
            // Send 0 bytes; while open, requests_queued must stay 0!
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            const std::string m_during = http_exchange(port, make_get("/metrics"));
            const long long queued_during = parse_metric(m_during, "q4engine_requests_queued");
            check(queued_during == 0,
                  "0-byte idle preconnect socket does not inflate q4engine_requests_queued");

            // Wait for server read_timeout_ms (250ms): must silently close (0 bytes, no 408).
            std::string idle_resp;
            char buf[256];
            while (true) {
                const ssize_t n = ::recv(idle_fd, buf, sizeof(buf), 0);
                if (n > 0) idle_resp.append(buf, static_cast<size_t>(n));
                else break;
            }
            ::close(idle_fd);
            check(idle_resp.empty(),
                  "0-byte idle preconnect closes silently without 408: " + idle_resp);

            const std::string m_after = http_exchange(port, make_get("/metrics"));
            const long long err_after = parse_metric(m_after, "q4engine_requests_error_total");
            check(err_after == err_before,
                  "0-byte idle preconnect timeout does not increment q4engine_requests_error_total");
        }

        // /health, /ready, HEAD /ready, and readiness flip -> 503 + Retry-After.
        {
            std::atomic<bool> ready_flag{true};
            server.set_health_provider([&]() { return ready_flag.load(); });
            server.set_ready_provider([&]() { return ready_flag.load(); });

            const std::string r_ok = http_exchange(port, make_get("/ready"));
            check(r_ok.find("HTTP/1.1 200 OK") != std::string::npos &&
                      r_ok.find("\"status\":\"ready\"") != std::string::npos &&
                      r_ok.find("\"ready\":true") != std::string::npos,
                  "GET /ready returns 200 ready=true: " + r_ok);

            const std::string hr_ok = http_exchange(port, make_get("/ready", "HEAD"));
            check(hr_ok.find("HTTP/1.1 200 OK") != std::string::npos, "HEAD /ready 200 OK");
            const auto hsep = hr_ok.find("\r\n\r\n");
            check(hsep != std::string::npos && hsep + 4 == hr_ok.size(), "HEAD /ready empty body");

            ready_flag.store(false);
            const std::string r_503 = http_exchange(port, make_get("/ready"));
            check(r_503.find("HTTP/1.1 503 Service Unavailable") != std::string::npos &&
                      r_503.find("Retry-After:") != std::string::npos &&
                      r_503.find("\"ready\":false") != std::string::npos,
                  "GET /ready returns 503 + Retry-After when not ready: " + r_503);
            const std::string h_503 = http_exchange(port, make_get("/health"));
            check(h_503.find("HTTP/1.1 503 Service Unavailable") != std::string::npos,
                  "GET /health returns 503 when not ready");
            ready_flag.store(true);
        }

        // Direct handle_request 413 check.
        {
            HttpRequest big_req;
            big_req.method = "POST";
            big_req.path = "/v1/completions";
            big_req.body.assign(600, 'X');
            const HttpResponse r = server.handle_request(big_req);
            check(r.status_code == 413, "direct handle_request enforces max_body_bytes (413)");
        }

        server.stop();
    }

    // 3) Bounded max concurrent connections -> clean HTTP 503 with Retry-After (no thread/FD exhaustion).
    {
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";
        scfg.max_concurrent_connections = 2;
        scfg.retry_after_seconds = 3;

        HttpServer server(scfg);
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        int entered = 0;
        bool release = false;

        server.set_completion_handler(
            [&](const CompletionRequest&, const HttpServer::StreamCallback&) -> GenerationResult {
                {
                    std::unique_lock<std::mutex> lk(gate_mu);
                    ++entered;
                    gate_cv.notify_all();
                    gate_cv.wait(lk, [&]() { return release; });
                }
                GenerationResult res;
                res.id = "cmpl-ok";
                res.text = "ok";
                res.prompt_tokens = 3;
                res.completion_tokens = 1;
                res.finish_reason = "stop";
                return res;
            });

        std::string err;
        check(server.start(&err), "backpressure server started: " + err);
        const uint16_t port = server.bound_port();

        const std::string slow_req =
            make_post("/v1/completions", R"({"prompt":"hold","max_tokens":1,"stream":false})");
        std::string r1, r2;
        std::thread t1([&]() { r1 = http_exchange(port, slow_req); });
        std::thread t2([&]() { r2 = http_exchange(port, slow_req); });

        {
            std::unique_lock<std::mutex> lk(gate_mu);
            check(gate_cv.wait_for(lk, std::chrono::seconds(3), [&]() { return entered == 2; }),
                  "both worker slots occupied");
        }

        // 3rd and 4th connections must get immediate 503 + Retry-After: 3.
        const std::string r3 = http_exchange(port, slow_req);
        const std::string r4 = http_exchange(port, slow_req);
        check(r3.find("HTTP/1.1 503 Service Unavailable") != std::string::npos,
              "3rd concurrent conn gets 503: " + r3);
        check(r3.find("Retry-After: 3") != std::string::npos,
              "503 includes Retry-After header: " + r3);
        check(r3.find("\"code\":503") != std::string::npos,
              "503 includes JSON error envelope: " + r3);
        check(r4.find("HTTP/1.1 503 Service Unavailable") != std::string::npos,
              "4th concurrent conn gets 503: " + r4);

        {
            std::lock_guard<std::mutex> lk(gate_mu);
            release = true;
        }
        gate_cv.notify_all();
        t1.join();
        t2.join();
        check(r1.find("HTTP/1.1 200 OK") != std::string::npos, "slot 1 completed 200 OK");
        check(r2.find("HTTP/1.1 200 OK") != std::string::npos, "slot 2 completed 200 OK");

        // Wait briefly for worker threads to decrement active connections, then verify recovery.
        for (int attempt = 0; attempt < 50 && server.metrics_snapshot().connections_active > 0; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const std::string r5 = http_exchange(port, slow_req);
        check(r5.find("HTTP/1.1 200 OK") != std::string::npos,
              "server recovers cleanly after load drops: " + r5);
        check(server.metrics_snapshot().requests_rejected_503 >= 2,
              "metrics record >=2 503 backpressure rejections");

        server.stop();
    }

    // Embedders may dispatch directly without creating a listener or worker pool.
    {
        HttpServer server(HttpServerConfig{});
        bool cancelled = false;
        server.set_completion_handler([&](const auto& req, const HttpServer::StreamCallback&) {
            check(!req.is_cancelled(), "direct request admitted");
            server.stop();
            cancelled = req.is_cancelled();
            return GenerationResult{};
        });
        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = R"({"prompt":"test"})";
        (void)server.handle_request(req);
        check(cancelled, "stop cancels direct requests without a listener");
    }

    // In-flight requests may complete during shutdown. Synchronize on the first
    // chunk so that stop() always races with an active handler, never admission.
    for (const bool chat : {false, true}) {
        HttpServerConfig scfg{};
        scfg.port = 0;
        HttpServer server(scfg);
        auto handler = [&](const auto& req, const HttpServer::StreamCallback& emit) {
            check(emit("first"), "first chunk sent before shutdown");
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!server.is_shutting_down() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            check(server.is_shutting_down(), "shutdown started while request active");
            check(!req.is_cancelled(), "draining does not cancel in-flight work");
            check(emit("last"), "last chunk delivered while draining");
            GenerationResult result;
            result.prompt_tokens = 1;
            result.completion_tokens = 2;
            return result;
        };
        server.set_chat_completion_handler(handler);
        server.set_completion_handler(handler);
        std::string err;
        check(server.start(&err), "start drain test server: " + err);
        const int fd = connect_loopback(server.bound_port());
        const auto request = chat
            ? make_post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"test"}],"stream":true,"stream_options":{"include_usage":true}})")
            : make_post("/v1/completions", R"({"prompt":"test","stream":true,"stream_options":{"include_usage":true}})");
        check(::send(fd, request.data(), request.size(), MSG_NOSIGNAL) ==
                  static_cast<ssize_t>(request.size()), "send drain test request");
        char buf[1024];
        std::string response;
        while (response.find("first") == std::string::npos) {
            const auto n = ::recv(fd, buf, sizeof(buf), 0);
            check(n > 0, "receive first chunk");
            response.append(buf, static_cast<size_t>(n));
        }
        server.stop();
        for (;;) {
            const auto n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            response.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        const auto finish = response.find(R"("finish_reason":"stop")");
        const auto usage = response.find(R"("completion_tokens":2)");
        const auto done = response.find("data: [DONE]");
        check(response.find("last") < finish && finish < usage && usage < done &&
                  done != std::string::npos, "complete SSE response during shutdown: " + response);
        check(server.metrics_snapshot().requests_cancelled == 0, "drain is not cancellation");
        HttpRequest next;
        next.method = "POST";
        next.path = "/v1/completions";
        next.body = R"({"prompt":"test"})";
        check(server.handle_request(next).status_code == 503, "reject new work after shutdown");
        const auto metrics = server.metrics_snapshot();
        check(metrics.requests_rejected_503 == 1 && metrics.requests_error == 1,
              "shutdown rejection counted once");
    }

    // 4) Mid-stream SSE client disconnect cancellation propagation, stop-sequence boundary splits,
    //    parallel/nested tool calls + <think> interleaving, and full Prometheus /metrics observability.
    {
        struct AdvBackend final : public IEngineBackend {
            BackendConfig cfg{};
            std::vector<int32_t> tokens;
            std::string finish_reason = "stop";
            std::atomic<int> per_token_delay_ms{0};
            std::atomic<int> active_calls{0};
            std::atomic<size_t> emitted_tokens{0};
            std::atomic<bool> saw_abort{false};
            std::atomic<uint64_t> seq{1};

            AdvBackend() {
                cfg.dry_run = true;
                cfg.model_id = "Qwen4-35B-A3B-FP8";
                cfg.max_kv_pages = 64;
                cfg.max_resident_states = 16;
            }
            const BackendConfig& config() const noexcept override { return cfg; }
            bool is_dry_run() const noexcept override { return true; }
            bool is_ready() const noexcept override { return true; }
            BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
            BackendMetrics metrics() const override {
                BackendMetrics bm{};
                bm.budget = budget();
                bm.session_stats.used_pages = 7;
                bm.prefill_tokens_total = 123;
                bm.decode_tokens_total = 45;
                bm.session_stats.max_pages = cfg.max_kv_pages;
                bm.session_stats.used_state_slots = 3;
                bm.session_stats.max_state_slots = cfg.max_resident_states;
                bm.scheduler_stats.waiting_requests = 0;
                bm.scheduler_stats.active_requests = 0;
                return bm;
            }
            void reset_session_cache() override {}

            GenerationSummary generate(const GenerationRequest& req,
                                       const TokenCallback& on_token) override {
                struct ActiveGuard {
                    std::atomic<int>& counter;
                    explicit ActiveGuard(std::atomic<int>& c) : counter(c) {
                        counter.fetch_add(1, std::memory_order_acq_rel);
                    }
                    ~ActiveGuard() { counter.fetch_sub(1, std::memory_order_release); }
                } active_guard(active_calls);
                emitted_tokens.store(0, std::memory_order_relaxed);
                saw_abort.store(false, std::memory_order_relaxed);
                GenerationSummary sum{};
                sum.request_id = seq.fetch_add(1, std::memory_order_relaxed);
                sum.prompt_tokens = req.prompt_ids.size();
                sum.mtp_accepted_tokens = 3;
                sum.mtp_rejected_tokens = 1;
                sum.mtp_drafted_tokens = 4;
                bool aborted = false;
                for (size_t i = 0; i < tokens.size(); ++i) {
                    const int delay = per_token_delay_ms.load(std::memory_order_relaxed);
                    if (delay > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
                    }
                    const int32_t tid = tokens[i];
                    sum.output_ids.push_back(tid);
                    emitted_tokens.fetch_add(1, std::memory_order_relaxed);
                    GenerationToken gt{};
                    gt.token_id = tid;
                    gt.step_index = i;
                    gt.position = sum.prompt_tokens + i;
                    gt.is_eos = (tid == 248044 || tid == 248046);
                    if (on_token && !on_token(gt)) {
                        aborted = true;
                        saw_abort.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
                sum.completion_tokens = sum.output_ids.size();
                sum.finish_reason = aborted ? "cancelled" : finish_reason;
                return sum;
            }
        };

        auto push_ascii = [](std::vector<int32_t>& out, std::string_view s) {
            for (unsigned char c : s) out.push_back(static_cast<int32_t>(c));
        };

        const Qwen4Tokenizer tok = Qwen4Tokenizer::from_json_string(build_byte_tok_json());
        check(tok.is_loaded(), "adversarial tokenizer loaded");
        AdvBackend backend;
        HttpServerConfig scfg{};
        scfg.shutdown_drain_timeout_ms = 100;
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";
        HttpServer server(scfg);
        serve::wire_tokenized_handlers(server, backend, tok);
        std::string err;
        check(server.start(&err), "adversarial server started: " + err);
        const uint16_t port = server.bound_port();

        const std::string kToolsJson =
            R"([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}},{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"host":{"type":"string"}}}}}])";

        // 4a) Mid-stream SSE client disconnect propagates cancellation immediately (no SIGPIPE).
        {
            backend.tokens.clear();
            for (int i = 0; i < 400; ++i) {
                backend.tokens.push_back(static_cast<int32_t>('a' + (i % 26)));
            }
            backend.tokens.push_back(248046);
            backend.per_token_delay_ms = 3;

            const int cfd = connect_loopback(port);
            const std::string req = make_post(
                "/v1/chat/completions",
                R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"stream long"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":400,"stream":true})");
            check(::send(cfd, req.data(), req.size(), MSG_NOSIGNAL) ==
                      static_cast<ssize_t>(req.size()),
                  "send SSE request for mid-stream disconnect");

            // Read until first SSE data chunk arrives, then abruptly close socket.
            std::string initial;
            char buf[512];
            while (initial.find("data: {") == std::string::npos) {
                const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                check(n > 0, "received first SSE chunk before disconnect");
                initial.append(buf, static_cast<size_t>(n));
            }
            ::close(cfd);

            // Wait for backend to abort quickly (well before all 400 tokens).
            for (int w = 0; w < 100 && !backend.saw_abort.load(); ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            check(backend.saw_abort.load(), "mid-stream client disconnect aborted backend");
            check(backend.emitted_tokens.load() < 150,
                  "backend cancelled well before generating all 400 tokens (emitted=" +
                      std::to_string(backend.emitted_tokens.load()) + ")");
            for (int w = 0; w < 50 && server.metrics_snapshot().requests_cancelled == 0; ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            check(server.metrics_snapshot().requests_cancelled >= 1,
                  "requests_cancelled counter incremented on client disconnect");
            for (int w = 0; w < 100 && backend.active_calls.load(std::memory_order_acquire) > 0; ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            backend.per_token_delay_ms.store(0, std::memory_order_relaxed);
        }

        // 4b) Stop-sequence boundary splits across SSE chunks (multi-token, partial-token,
        //     false-alarm prefix, and stop before <tool_call>).
        {
            // Multi-token split: "hello <|STOP|> trailing" with stop=["<|STOP|>"]
            backend.tokens.clear();
            push_ascii(backend.tokens, "hello <|STOP|> trailing");
            backend.tokens.push_back(248046);
            const std::string body =
                R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"stop":["<|STOP|>"],"stream":true})";
            const std::string resp = http_exchange(port, make_post("/v1/chat/completions", body));
            check(resp.find("HTTP/1.1 200 OK") != std::string::npos, "stop split SSE 200 OK");
            check(resp.find("<|STOP|>") == std::string::npos, "stop sequence stripped from SSE");
            check(resp.find("trailing") == std::string::npos, "post-stop text never emitted");
            check(resp.find(R"("finish_reason":"stop")") != std::string::npos,
                  "stop split finish_reason=stop");
            check(backend.emitted_tokens.load() <= 14,
                  "generation halted immediately at stop sequence boundary");

            // False-alarm partial prefix "xabac" followed by real match "abab!" with stop=["abab"].
            backend.tokens.clear();
            push_ascii(backend.tokens, "xabacabab!more");
            backend.tokens.push_back(248046);
            const std::string body2 =
                R"({"model":"Qwen4-35B-A3B-FP8","prompt":"go","stop":["abab"],"stream":false})";
            const std::string resp2 = http_exchange(port, make_post("/v1/completions", body2));
            check(resp2.find(R"("text":"xabac")") != std::string::npos,
                  "false-alarm partial prefix flushed & real stop trimmed: " + resp2);
            check(resp2.find(R"("finish_reason":"stop")") != std::string::npos,
                  "completions stop finish_reason=stop");

            // Stop sequence right before <tool_call> must halt cleanly without firing tool call.
            backend.tokens.clear();
            push_ascii(backend.tokens, "preDONE<tool_call>\n<function=ping>\n<parameter=host>\nx\n</parameter>\n</function>\n</tool_call>");
            backend.tokens.push_back(248046);
            const std::string body3 =
                R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
                kToolsJson + R"(,"stop":["DONE"],"stream":false})";
            const std::string resp3 = http_exchange(port, make_post("/v1/chat/completions", body3));
            check(resp3.find(R"("content":"pre")") != std::string::npos,
                  "stop before <tool_call> keeps pre-stop text: " + resp3);
            check(resp3.find(R"("tool_calls":)") == std::string::npos,
                  "stop before <tool_call> suppresses post-stop tool call: " + resp3);

            // Direct partial-token (mid-token) & overlapping multi-char chunk StopStringFilter checks.
            {
                serve::StopStringFilter mid_filter({"END"});
                std::string out;
                auto emit = [&](std::string_view s) {
                    out.append(s);
                    return true;
                };
                check(!mid_filter.push("abcENDxyz", emit), "mid-token stop halts immediately");
                check(mid_filter.stopped(), "mid-token filter marked stopped");
                mid_filter.flush(emit);
                check(out == "abc", "mid-token stop strips stop+suffix exactly: " + out);

                serve::StopStringFilter overlap_filter({"END", "ND"});
                std::string out2;
                auto emit2 = [&](std::string_view s) {
                    out2.append(s);
                    return true;
                };
                check(overlap_filter.push("hi E", emit2), "overlapping holds prefix E");
                check(out2 == "hi ", "safe prefix flushed before hold");
                check(!overlap_filter.push("ND!rest", emit2), "earliest overlapping stop matches");
                overlap_filter.flush(emit2);
                check(out2 == "hi ", "earliest stop wins over later suffix stop: " + out2);
            }
        }

        // 4c) Parallel & nested tool calls + <think> reasoning interleaving (sync + SSE).
        {
            // Interleaved: <think>r1 with literal <tool_call></think> <tool_call>c0</tool_call>
            //              <think>r2</think> <tool_call>c1</tool_call> final_txt
            backend.tokens.clear();
            push_ascii(backend.tokens, "plan1 <tool_call>ignored");
            backend.tokens.push_back(248069); // </think>
            backend.tokens.push_back(248058); // <tool_call>
            push_ascii(backend.tokens, "\n<function=lookup>\n<parameter=q>\nfirst\n</parameter>\n</function>\n");
            backend.tokens.push_back(248059); // </tool_call>
            backend.tokens.push_back(248068); // <think> (second interleaved reasoning block!)
            push_ascii(backend.tokens, " plan2");
            backend.tokens.push_back(248069); // </think>
            backend.tokens.push_back(248058); // <tool_call>
            push_ascii(backend.tokens, "\n<function=ping>\n<parameter=host>\n192.0.2.1\n</parameter>\n</function>\n");
            backend.tokens.push_back(248059); // </tool_call>
            push_ascii(backend.tokens, "done");
            backend.tokens.push_back(248046); // <|im_end|>

            const std::string sync_body =
                R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"multi"}],"tools":)" +
                kToolsJson + R"(,"stream":false})";
            const std::string rs = http_exchange(port, make_post("/v1/chat/completions", sync_body));
            check(rs.find(R"("reasoning_content":"plan1 <tool_call>ignored plan2")") != std::string::npos,
                  "interleaved <think> keeps both reasoning segments & ignores literal <tool_call> inside <think>: " + rs);
            check(rs.find(R"("content":"done")") != std::string::npos,
                  "interleaved <think> does not leak plan2 into content: " + rs);
            check(rs.find(R"("name":"lookup")") != std::string::npos &&
                      rs.find(R"("name":"ping")") != std::string::npos,
                  "interleaved parallel tool calls emit both calls: " + rs);
            check(rs.find(R"("finish_reason":"tool_calls")") != std::string::npos,
                  "interleaved parallel tool calls finish_reason=tool_calls");

            const std::string sse_body =
                R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"multi"}],"tools":)" +
                kToolsJson + R"(,"stream":true})";
            const std::string re = http_exchange(port, make_post("/v1/chat/completions", sse_body));
            check(re.find(R"("index":0)") != std::string::npos &&
                      re.find(R"("index":1)") != std::string::npos,
                  "interleaved SSE emits tool_call index 0 and 1");
            check(re.find(R"("finish_reason":"tool_calls")") != std::string::npos,
                  "interleaved SSE finish_reason=tool_calls");

            // Nested / back-to-back unclosed <tool_call> recovers BOTH tool calls without wiping first!
            backend.tokens.clear();
            backend.tokens.push_back(248058); // <tool_call> #1 (missing </tool_call>)
            push_ascii(backend.tokens, "\n<function=lookup>\n<parameter=q>\n\n</parameter>\n</function>\n");
            backend.tokens.push_back(248058); // <tool_call> #2 directly nested
            push_ascii(backend.tokens, "\n<function=ping></function>\n");
            backend.tokens.push_back(248059); // </tool_call>
            backend.tokens.push_back(248046);
            const std::string nested_body =
                R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"nested"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
                kToolsJson + R"(,"stream":false})";
            const std::string rn = http_exchange(port, make_post("/v1/chat/completions", nested_body));
            check(rn.find(R"("name":"lookup")") != std::string::npos &&
                      rn.find(R"("name":"ping")") != std::string::npos,
                  "nested/back-to-back <tool_call> recovers both calls without wiping: " + rn);

            // Empty parameter value "<parameter=q>\n</parameter>" and zero-newline "<function=ping></function>".
            ToolCall parsed_empty{};
            check(parse_qwen4_tool_call_body(
                      "\n<function=lookup>\n<parameter=q>\n</parameter>\n</function>\n", {}, parsed_empty) &&
                      parsed_empty.name == "lookup" && parsed_empty.arguments == R"({"q":""})",
                  "parse_qwen4_tool_call_body handles empty parameter value");
            ToolCall parsed_compact{};
            check(parse_qwen4_tool_call_body("<function=ping></function>", {}, parsed_compact) &&
                      parsed_compact.name == "ping" && parsed_compact.arguments == "{}",
                  "parse_qwen4_tool_call_body handles compact zero-param function");
        }

        // 4d) Full Prometheus /metrics observability check.
        {
            const std::string met = http_exchange(port, make_get("/metrics"));
            check(met.find("HTTP/1.1 200 OK") != std::string::npos, "/metrics 200 OK");
            for (const char* metric_name : {
                     "q4engine_requests_total",
                     "q4engine_requests_active",
                     "q4engine_requests_queued",
                     "q4engine_requests_error_total",
                     "q4engine_requests_cancelled_total",
                     "q4engine_requests_rejected_503_total",
                     "q4engine_connections_active",
                     "q4engine_connections_max",
                     "q4engine_prefill_tokens_total",
                     "q4engine_decode_tokens_total",
                     "q4engine_ttft_seconds_sum",
                     "q4engine_ttft_seconds_count",
                     "q4engine_ttft_ms_avg",
                     "q4engine_tpot_seconds_sum",
                     "q4engine_tpot_seconds_count",
                     "q4engine_tpot_ms_avg",
                     "q4engine_mtp_accept_rate 0.750000",
                     "q4engine_kv_pages_used 7",
                     "q4engine_backend_prefill_tokens_total 123",
                     "q4engine_backend_decode_tokens_total 45",
                     "q4engine_kv_pages_total 64",
                     "q4engine_resident_states_used 3",
                     "q4engine_resident_states_total 16",
                     "q4engine_uptime_seconds ",
                 }) {
                check(met.find(metric_name) != std::string::npos,
                      std::string("/metrics missing expected metric: ") + metric_name);
            }
        }

        // 4e) Graceful shutdown with both an idle stalled client AND an active slow stream in-flight.
        {
            backend.tokens.clear();
            for (int i = 0; i < 500; ++i) backend.tokens.push_back('z');
            backend.tokens.push_back(248046);
            backend.per_token_delay_ms = 5;

            const int idle_fd = connect_loopback(port);
            const std::string partial = "GET /health HTTP/1.1\r\n";
            (void)::send(idle_fd, partial.data(), partial.size(), MSG_NOSIGNAL);

            const int stream_fd = connect_loopback(port);
            const std::string sreq = make_post(
                "/v1/completions",
                R"({"prompt":"shutdown drain","max_tokens":500,"stream":true})");
            (void)::send(stream_fd, sreq.data(), sreq.size(), MSG_NOSIGNAL);
            // Wait for first SSE bytes to confirm request is actively generating.
            char sbuf[256];
            check(::recv(stream_fd, sbuf, sizeof(sbuf), 0) > 0, "receive first SSE bytes");

            const auto stop_t0 = std::chrono::steady_clock::now();
            server.stop();
            const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - stop_t0)
                                     .count();
            ::close(idle_fd);
            ::close(stream_fd);
            check(!server.is_running(), "server stopped");
            check(backend.saw_abort.load(), "overdue stream cancelled after drain deadline");
            check(server.tracked_connection_threads() == 0,
                  "all worker threads joined cleanly on stop()");
            check(stop_ms >= 90 && stop_ms < 2000,
                  "graceful stop() drained & cancelled in-flight requests quickly (ms=" +
                      std::to_string(stop_ms) + ")");
        }
    }

    // 5) Real q4_serve process graceful shutdown via SIGTERM and SIGINT.
#ifdef Q4_SERVE_BIN
    for (int sig : {SIGTERM, SIGINT}) {
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe for q4_serve child stdout");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for q4_serve signal test");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* argv_child[] = {
                Q4_SERVE_BIN,
                "--dry-run",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--model",
                "/nonexistent-q4-model-dryrun",
                "--max-connections",
                "8",
                nullptr,
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(argv_child));
            _exit(127);
        }
        ::close(out_pipe[1]);

        std::string child_log;
        uint16_t child_port = 0;
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (child_port == 0 && std::chrono::steady_clock::now() < wait_deadline) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 100) > 0 && (pfd.revents & POLLIN)) {
                char buf[512];
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                child_log.append(buf, static_cast<size_t>(n));
                const size_t pos = child_log.find("listening on http://127.0.0.1:");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + std::strlen("listening on http://127.0.0.1:");
                    const size_t pend = child_log.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        child_port = static_cast<uint16_t>(
                            std::stoul(child_log.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(child_port > 0,
              "q4_serve bound ephemeral port in child process: " + child_log);

        const std::string ready_resp = http_exchange(child_port, make_get("/ready"));
        check(ready_resp.find("HTTP/1.1 200 OK") != std::string::npos &&
                  ready_resp.find("\"ready\":true") != std::string::npos,
              "q4_serve /ready returns 200 OK");
        const std::string met_resp = http_exchange(child_port, make_get("/metrics"));
        check(met_resp.find("q4engine_kv_pages_total") != std::string::npos &&
                  met_resp.find("q4engine_uptime_seconds") != std::string::npos,
              "q4_serve /metrics exposes production observability metrics");

        check(::kill(pid, sig) == 0, "send graceful shutdown signal to q4_serve");
        int wstatus = 0;
        bool exited = false;
        const auto exit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < exit_deadline) {
            const pid_t w = ::waitpid(pid, &wstatus, WNOHANG);
            if (w == pid) {
                exited = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!exited) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &wstatus, 0);
        }
        ::close(out_pipe[0]);
        check(exited, "q4_serve exited promptly on signal " + std::to_string(sig));
        check(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0,
              "q4_serve exited cleanly with code 0 on signal " + std::to_string(sig));
    }
#endif
}

void test_prod_openai_features_and_verifier_fixes() {
    using namespace q4::engine;

    auto make_req = [](std::string_view method,
                       std::string_view path,
                       std::string_view extra_headers = {},
                       std::string_view body = {}) {
        std::ostringstream ss;
        ss << method << " " << path << " HTTP/1.1\r\n"
           << "Host: 127.0.0.1\r\n";
        if (!extra_headers.empty()) {
            ss << extra_headers;
        }
        if (!body.empty()) {
            ss << "Content-Type: application/json\r\n"
               << "Content-Length: " << body.size() << "\r\n";
        }
        ss << "Connection: close\r\n\r\n"
           << body;
        return ss.str();
    };

    auto extract_header = [](std::string_view resp, std::string_view key) -> std::string {
        const size_t head_end = resp.find("\r\n\r\n");
        const std::string_view head =
            head_end == std::string_view::npos ? resp : resp.substr(0, head_end);
        std::string needle;
        needle.reserve(key.size() + 1);
        for (unsigned char c : key) needle.push_back(static_cast<char>(std::tolower(c)));
        needle.push_back(':');
        size_t pos = head.find("\r\n");
        while (pos != std::string_view::npos) {
            const size_t start = pos + 2;
            const size_t next = head.find("\r\n", start);
            const std::string_view line =
                next == std::string_view::npos ? head.substr(start) : head.substr(start, next - start);
            if (line.size() >= needle.size()) {
                bool match = true;
                for (size_t i = 0; i < needle.size(); ++i) {
                    if (std::tolower(static_cast<unsigned char>(line[i])) !=
                        static_cast<unsigned char>(needle[i])) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    std::string_view val = line.substr(needle.size());
                    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
                        val.remove_prefix(1);
                    }
                    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) {
                        val.remove_suffix(1);
                    }
                    return std::string(val);
                }
            }
            pos = next;
        }
        return {};
    };

    // 1) Pure helper checks: constant_time_equals & is_valid_json_object.
    {
        check(constant_time_equals("", ""), "constant_time_equals empty");
        check(constant_time_equals("test-only-123", "test-only-123"), "constant_time_equals match");
        check(!constant_time_equals("test-only-123", "test-only-124"), "constant_time_equals last byte");
        check(!constant_time_equals("xest-only-123", "test-only-123"), "constant_time_equals first byte");
        check(!constant_time_equals("test-only", "test-only-123"), "constant_time_equals shorter");
        check(!constant_time_equals("test-only-1234", "test-only-123"), "constant_time_equals longer");
        check(!constant_time_equals("", "a"), "constant_time_equals empty vs non-empty");

        check(is_valid_json_object("{}"), "valid empty JSON object");
        check(is_valid_json_object("  \n\t{\"k\":1,\"arr\":[true,null,\"中\"]}\r\n "),
              "valid nested JSON object with whitespace");
        check(!is_valid_json_object(""), "empty string is not JSON object");
        check(!is_valid_json_object("[1,2,3]"), "JSON array is not JSON object");
        check(!is_valid_json_object("\"hello\""), "JSON string is not JSON object");
        check(!is_valid_json_object("42"), "JSON number is not JSON object");
        check(!is_valid_json_object("null"), "JSON null is not JSON object");
        check(!is_valid_json_object("{bad}"), "malformed JSON object rejected");
        check(!is_valid_json_object("{} trailing"), "trailing garbage after JSON object rejected");
        check(!is_valid_json_object(std::string("{\"a\":\"\xFF\"}")), "invalid UTF-8 rejected");
    }

    // 2) Verifier note 1(b): raw-text <tool_call> with partial "</tool" fragment closed by special
    //    token 248059, nested 248058, and StopStringFilter ordering on malformed tool call,
    //    PLUS prompt-independent response_format={"type":"json_object"} with zero prompt mutation.
    {
        auto build_byte_tok_json = []() -> std::string {
            auto append_u = [](std::string& s, uint32_t cp) {
                if (cp <= 0x7Fu) {
                    if (cp == '"' || cp == '\\') s.push_back('\\');
                    s.push_back(static_cast<char>(cp));
                } else {
                    s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                }
            };
            auto b2cp = [](uint32_t b) -> uint32_t {
                if ((b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) ||
                    (b >= 0xAEu && b <= 0xFFu)) {
                    return b;
                }
                uint32_t idx = 0;
                for (uint32_t k = 0; k < 256u; ++k) {
                    const bool printable = (k >= 0x21u && k <= 0x7Eu) ||
                                           (k >= 0xA1u && k <= 0xACu) ||
                                           (k >= 0xAEu && k <= 0xFFu);
                    if (!printable) {
                        if (k == b) return 256u + idx;
                        ++idx;
                    }
                }
                return 0;
            };
            std::string j = "{\"version\":\"1.0\",\"added_tokens\":[";
            j += "{\"id\":248044,\"content\":\"<|endoftext|>\",\"special\":true},";
            j += "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},";
            j += "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},";
            j += "{\"id\":248058,\"content\":\"<tool_call>\",\"special\":true},";
            j += "{\"id\":248059,\"content\":\"</tool_call>\",\"special\":true},";
            j += "{\"id\":248068,\"content\":\"<think>\",\"special\":true},";
            j += "{\"id\":248069,\"content\":\"</think>\",\"special\":true}";
            j += "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":false,\"vocab\":{";
            for (uint32_t b = 0; b < 256u; ++b) {
                if (b) j += ",";
                j += "\"";
                append_u(j, b2cp(b));
                j += "\":" + std::to_string(b);
            }
            j += "},\"merges\":[]}}";
            return j;
        };

        struct CaptureBackend final : public IEngineBackend {
            BackendConfig cfg{};
            std::vector<int32_t> tokens;
            std::vector<int32_t> last_prompt_ids;
            uint64_t seq = 1;

            CaptureBackend() {
                cfg.dry_run = true;
                cfg.model_id = "org/Qwen4-35B";
            }
            const BackendConfig& config() const noexcept override { return cfg; }
            bool is_dry_run() const noexcept override { return true; }
            bool is_ready() const noexcept override { return true; }
            BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
            BackendMetrics metrics() const override { return BackendMetrics{}; }
            void reset_session_cache() override {}

            GenerationSummary generate(const GenerationRequest& req,
                                       const TokenCallback& on_token) override {
                last_prompt_ids = req.prompt_ids;
                GenerationSummary sum{};
                sum.request_id = seq++;
                sum.prompt_tokens = req.prompt_ids.size();
                bool aborted = false;
                for (size_t i = 0; i < tokens.size(); ++i) {
                    const int32_t tid = tokens[i];
                    sum.output_ids.push_back(tid);
                    GenerationToken gt{};
                    gt.token_id = tid;
                    gt.step_index = i;
                    gt.position = sum.prompt_tokens + i;
                    gt.is_eos = (tid == 248044 || tid == 248046);
                    if (on_token && !on_token(gt)) {
                        aborted = true;
                        break;
                    }
                }
                sum.completion_tokens = sum.output_ids.size();
                sum.finish_reason = aborted ? "cancelled" : "stop";
                return sum;
            }
        };

        auto push_ascii = [](std::vector<int32_t>& out, std::string_view s) {
            for (unsigned char c : s) out.push_back(static_cast<int32_t>(c));
        };

        auto capture_stderr = [](auto&& fn) -> std::string {
            int pipefd[2]{-1, -1};
            check(::pipe(pipefd) == 0, "pipe for stderr capture");
            std::fflush(stderr);
            const int saved = ::dup(STDERR_FILENO);
            check(saved >= 0, "dup stderr");
            check(::dup2(pipefd[1], STDERR_FILENO) >= 0, "dup2 stderr");
            ::close(pipefd[1]);
            fn();
            std::fflush(stderr);
            check(::dup2(saved, STDERR_FILENO) >= 0, "restore stderr");
            ::close(saved);
            std::string out;
            char buf[1024];
            while (true) {
                const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                if (n > 0) out.append(buf, static_cast<size_t>(n));
                else break;
            }
            ::close(pipefd[0]);
            return out;
        };

        const Qwen4Tokenizer tok = Qwen4Tokenizer::from_json_string(build_byte_tok_json());
        CaptureBackend backend;
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "org/Qwen4-35B";
        HttpServer server(scfg);
        serve::wire_tokenized_handlers(server, backend, tok);
        std::string err;
        check(server.start(&err), "openai features test server started: " + err);
        const uint16_t port = server.bound_port();

        const std::string kToolsJson =
            R"([{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}])";

        // 2a) Raw-text <tool_call> with partial "</tool" closed by special token 248059 preserves "</tool".
        {
            backend.tokens.clear();
            push_ascii(backend.tokens, "<tool_call><function=lookup></tool");
            backend.tokens.push_back(248059); // </tool_call>
            backend.tokens.push_back(248046); // <|im_end|>
            const std::string body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
                kToolsJson + R"(,"stream":false})";
            const std::string resp = http_exchange(port, make_req("POST", "/v1/chat/completions", "", body));
            check(resp.find("HTTP/1.1 200 OK") != std::string::npos, "raw-tool + 248059 returns 200");
            check(resp.find("<tool_call><function=lookup></tool</tool_call>") != std::string::npos,
                  "raw-text <tool_call> closed by special 248059 preserves partial </tool fragment: " + resp);
        }

        // 2b) Raw-text <tool_call> with partial "</tool" followed by nested special 248058 + valid call.
        {
            backend.tokens.clear();
            push_ascii(backend.tokens, "<tool_call><function=lookup></tool");
            backend.tokens.push_back(248058); // nested <tool_call>
            push_ascii(backend.tokens, "\n<function=lookup>\n<parameter=q>\nok\n</parameter>\n</function>\n");
            backend.tokens.push_back(248059); // </tool_call>
            backend.tokens.push_back(248046);
            const std::string body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"tools":)" +
                kToolsJson + R"(,"stream":false})";
            std::string resp;
            const std::string log_line = capture_stderr([&]() {
                resp = http_exchange(port, make_req("POST", "/v1/chat/completions", "", body));
            });
            check(resp.find(R"("content":"<tool_call><function=lookup></tool",)") != std::string::npos,
                  "nested 248058 preserves exact content without duplicate finalize: " + resp);
            check(resp.find(R"("name":"lookup")") != std::string::npos,
                  "nested 248058 still parses subsequent valid tool call: " + resp);
            check(log_line.find("tool_calls=1 tool_parse_fail=1 unclosed_tool=1") != std::string::npos,
                  "nested 248058 logs exact tool_calls=1 tool_parse_fail=1 unclosed_tool=1: " + log_line);
        }

        // 2c) Pending StopStringFilter prefix before malformed <tool_call>...</tool_call> keeps exact order.
        {
            backend.tokens.clear();
            push_ascii(backend.tokens, "hi ST");
            backend.tokens.push_back(248058);
            push_ascii(backend.tokens, "BAD");
            backend.tokens.push_back(248059);
            push_ascii(backend.tokens, " tail");
            backend.tokens.push_back(248046);
            const std::string body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"go"}],"chat_template_kwargs":{"enable_thinking":false},"stop":["STOP"],"tools":)" +
                kToolsJson + R"(,"stream":false})";
            const std::string resp = http_exchange(port, make_req("POST", "/v1/chat/completions", "", body));
            check(resp.find(R"("content":"hi ST<tool_call>BAD</tool_call> tail")") != std::string::npos,
                  "StopStringFilter pending prefix stays strictly ordered before malformed tool fallback: " + resp);
        }

        // 2d) GET /v1/models/{id}: matching (plain + percent-encoded), unknown -> 404 JSON, wrong method -> 405.
        {
            const std::string ok_plain = http_exchange(port, make_req("GET", "/v1/models/org/Qwen4-35B"));
            check(ok_plain.find("HTTP/1.1 200 OK") != std::string::npos &&
                      ok_plain.find(R"("id":"org/Qwen4-35B")") != std::string::npos,
                  "GET /v1/models/{id} exact match returns 200: " + ok_plain);

            const std::string ok_enc = http_exchange(port, make_req("GET", "/v1/models/org%2FQwen4-35B"));
            check(ok_enc.find("HTTP/1.1 200 OK") != std::string::npos &&
                      ok_enc.find(R"("id":"org/Qwen4-35B")") != std::string::npos,
                  "GET /v1/models/{id} percent-encoded match returns 200: " + ok_enc);

            const std::string miss = http_exchange(port, make_req("GET", "/v1/models/unknown-model-404"));
            check(miss.find("HTTP/1.1 404 Not Found") != std::string::npos &&
                      miss.find(R"("type":"not_found_error")") != std::string::npos &&
                      miss.find(R"("code":404)") != std::string::npos &&
                      miss.find("unknown-model-404") != std::string::npos,
                  "GET /v1/models/{unknown} returns clean 404 JSON error: " + miss);

            const std::string trailing = http_exchange(port, make_req("GET", "/v1/models/"));
            check(trailing.find("HTTP/1.1 404 Not Found") != std::string::npos &&
                      trailing.find(R"("code":404)") != std::string::npos,
                  "GET /v1/models/ returns 404 JSON error");

            const std::string bad_utf8_enc = http_exchange(port, make_req("GET", "/v1/models/%FF%FE"));
            check(bad_utf8_enc.find("HTTP/1.1 404 Not Found") != std::string::npos &&
                      is_valid_utf8(bad_utf8_enc) &&
                      bad_utf8_enc.find(R"("message":"model not found")") != std::string::npos,
                  "GET /v1/models/%FF%FE returns valid UTF-8 404 JSON without echoing invalid bytes");

            const std::string bad_utf8_raw =
                http_exchange(port, make_req("GET", std::string("/v1/models/\xFF\xFE", 13)));
            check(bad_utf8_raw.find("HTTP/1.1 404 Not Found") != std::string::npos &&
                      is_valid_utf8(bad_utf8_raw) &&
                      bad_utf8_raw.find(R"("message":"model not found")") != std::string::npos,
                  "GET /v1/models/<raw invalid UTF-8> returns valid UTF-8 404 JSON");

            const std::string bad_method = http_exchange(port, make_req("POST", "/v1/models/org/Qwen4-35B"));
            check(bad_method.find("HTTP/1.1 405 Method Not Allowed") != std::string::npos,
                  "POST /v1/models/{id} returns 405");
        }

        // 2e) response_format strict 422 validation + prompt-independent clean check (no prompt mutation).
        {
            const char* bad_rf_payloads[] = {
                R"({"messages":[{"role":"user","content":"hi"}],"response_format":"json_object"})",
                R"({"messages":[{"role":"user","content":"hi"}],"response_format":{}})",
                R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":123}})",
                R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":""}})",
                R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x"}}})",
                R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}})",
                R"({"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"},"stream":true})",
            };
            for (const char* p : bad_rf_payloads) {
                const std::string r = http_exchange(port, make_req("POST", "/v1/chat/completions", "", p));
                check(r.find("HTTP/1.1 422 Unprocessable Entity") != std::string::npos &&
                          r.find(R"("code":422)") != std::string::npos,
                      std::string("invalid response_format rejected with 422: ") + p + " -> " + r);
            }

            // Capture baseline prompt_ids WITHOUT response_format (prompt does NOT mention JSON).
            backend.tokens.clear();
            push_ascii(backend.tokens, R"({"answer":42,"ok":true})");
            backend.tokens.push_back(248046);
            const std::string base_body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"compute answer"}],"chat_template_kwargs":{"enable_thinking":false},"stream":false})";
            const std::string base_resp =
                http_exchange(port, make_req("POST", "/v1/chat/completions", "", base_body));
            check(base_resp.find("HTTP/1.1 200 OK") != std::string::npos, "baseline chat 200");
            check(extract_header(base_resp, "X-Response-Format-Valid").empty(),
                  "baseline chat omits X-Response-Format-Valid");
            const std::vector<int32_t> baseline_prompt_ids = backend.last_prompt_ids;

            // With response_format={"type":"text"} -> 200 OK, exact same prompt_ids, no json header.
            const std::string text_rf_body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"compute answer"}],"chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"text"},"stream":false})";
            const std::string text_rf_resp =
                http_exchange(port, make_req("POST", "/v1/chat/completions", "", text_rf_body));
            check(text_rf_resp.find("HTTP/1.1 200 OK") != std::string::npos, "response_format=text 200");
            check(backend.last_prompt_ids == baseline_prompt_ids,
                  "response_format=text does not mutate prompt");
            check(extract_header(text_rf_resp, "X-Response-Format-Valid").empty(),
                  "response_format=text omits X-Response-Format-Valid");

            // With response_format={"type":"json_object"} and valid JSON object output:
            const std::string json_rf_body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"compute answer"}],"chat_template_kwargs":{"enable_thinking":false},"response_format":{"type":"json_object"},"stream":false})";
            std::string json_ok_resp;
            const std::string json_ok_log = capture_stderr([&]() {
                json_ok_resp = http_exchange(port, make_req("POST", "/v1/chat/completions", "", json_rf_body));
            });
            check(json_ok_resp.find("HTTP/1.1 200 OK") != std::string::npos,
                  "response_format=json_object valid output returns 200");
            check(backend.last_prompt_ids == baseline_prompt_ids,
                  "response_format=json_object NEVER mutates user/system prompt");
            check(extract_header(json_ok_resp, "X-Response-Format") == "json_object",
                  "response_format=json_object sets X-Response-Format header");
            check(extract_header(json_ok_resp, "X-Response-Format-Valid") == "true",
                  "response_format=json_object reports X-Response-Format-Valid: true");
            check(json_ok_log.find("resp_fmt=json_object json_valid=1") != std::string::npos,
                  "stderr log records resp_fmt=json_object json_valid=1: " + json_ok_log);
            check(json_ok_log.find("answer") == std::string::npos,
                  "stderr log never leaks JSON response content");

            // With response_format={"type":"json_object"} and non-object/malformed output:
            backend.tokens.clear();
            push_ascii(backend.tokens, "not valid json");
            backend.tokens.push_back(248046);
            std::string json_bad_resp;
            const std::string json_bad_log = capture_stderr([&]() {
                json_bad_resp = http_exchange(port, make_req("POST", "/v1/chat/completions", "", json_rf_body));
            });
            check(json_bad_resp.find("HTTP/1.1 200 OK") != std::string::npos,
                  "response_format=json_object invalid output returns clean 200");
            check(extract_header(json_bad_resp, "X-Response-Format-Valid") == "false",
                  "response_format=json_object reports X-Response-Format-Valid: false");
            check(json_bad_log.find("resp_fmt=json_object json_valid=0") != std::string::npos,
                  "stderr log records resp_fmt=json_object json_valid=0: " + json_bad_log);

            // JSON array is NOT a json_object -> X-Response-Format-Valid: false.
            backend.tokens.clear();
            push_ascii(backend.tokens, "[1,2,3]");
            backend.tokens.push_back(248046);
            const std::string arr_resp =
                http_exchange(port, make_req("POST", "/v1/chat/completions", "", json_rf_body));
            check(extract_header(arr_resp, "X-Response-Format-Valid") == "false",
                  "JSON array reports X-Response-Format-Valid: false");
        }

        // 2f) stream_options: include_usage=true vs false on chat + completions, plus X-Accel-Buffering: no
        //     and X-Request-Id echo/generation/sanitization.
        {
            backend.tokens.clear();
            push_ascii(backend.tokens, "hello");
            backend.tokens.push_back(248046);

            // Echo client X-Request-Id on SSE chat + include_usage=true + X-Accel-Buffering: no.
            const std::string sse_usage_body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false},"stream":true,"stream_options":{"include_usage":true}})";
            const std::string sse_resp = http_exchange(
                port, make_req("POST", "/v1/chat/completions", "X-Request-Id: trace-chat-001\r\n", sse_usage_body));
            check(sse_resp.find("HTTP/1.1 200 OK") != std::string::npos, "SSE chat 200 OK");
            check(extract_header(sse_resp, "X-Accel-Buffering") == "no",
                  "SSE response sets X-Accel-Buffering: no");
            check(extract_header(sse_resp, "X-Request-Id") == "trace-chat-001",
                  "SSE response echoes X-Request-Id");
            const size_t finish_pos = sse_resp.find(R"("finish_reason":"stop")");
            const size_t usage_pos = sse_resp.find(R"("choices":[],"usage":{"prompt_tokens":)");
            const size_t done_pos = sse_resp.find("data: [DONE]");
            check(finish_pos != std::string::npos && usage_pos != std::string::npos &&
                      done_pos != std::string::npos && finish_pos < usage_pos && usage_pos < done_pos,
                  "SSE include_usage=true emits finish -> usage(choices=[]) -> [DONE]: " + sse_resp);

            // include_usage=false suppresses final usage chunk.
            const std::string sse_nousage_body =
                R"({"model":"org/Qwen4-35B","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false},"stream":true,"stream_options":{"include_usage":false}})";
            const std::string sse_no_resp =
                http_exchange(port, make_req("POST", "/v1/chat/completions", "", sse_nousage_body));
            check(sse_no_resp.find(R"("choices":[],"usage":)") == std::string::npos,
                  "SSE include_usage=false omits usage chunk");
            check(sse_no_resp.find("data: [DONE]") != std::string::npos, "SSE include_usage=false emits [DONE]");
            check(extract_header(sse_no_resp, "X-Request-Id").rfind("req-", 0) == 0,
                  "omitted X-Request-Id generates req-* header on SSE");

            // Invalid stream_options -> 422.
            const std::string bad_so = http_exchange(
                port,
                make_req("POST", "/v1/chat/completions", "",
                         R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":"yes"}})"));
            check(bad_so.find("HTTP/1.1 422 Unprocessable Entity") != std::string::npos,
                  "invalid stream_options returns 422");

            // Generated X-Request-Id uniqueness + sanitization of invalid/too-long client X-Request-Id.
            const std::string g1 = http_exchange(port, make_req("GET", "/health"));
            const std::string g2 = http_exchange(port, make_req("GET", "/health"));
            const std::string id1 = extract_header(g1, "X-Request-Id");
            const std::string id2 = extract_header(g2, "X-Request-Id");
            check(id1.rfind("req-", 0) == 0 && id2.rfind("req-", 0) == 0 && id1 != id2,
                  "generated X-Request-Ids are unique: " + id1 + " vs " + id2);

            const std::string g_echo =
                http_exchange(port, make_req("GET", "/v1/models", "X-Request-Id: custom_id.99\r\n"));
            check(extract_header(g_echo, "X-Request-Id") == "custom_id.99",
                  "GET echoes valid X-Request-Id");

            // Unsafe client X-Request-Id (spaces or >128 chars) is replaced with generated ID.
            const std::string g_bad =
                http_exchange(port, make_req("GET", "/health", "X-Request-Id: has space\r\n"));
            const std::string id_bad = extract_header(g_bad, "X-Request-Id");
            check(id_bad.rfind("req-", 0) == 0 && id_bad != "has space",
                  "unsafe X-Request-Id with spaces replaced by generated ID: " + id_bad);

            // Direct handle_request CRLF injection test on X-Request-Id.
            HttpRequest direct_req;
            direct_req.method = "GET";
            direct_req.path = "/health";
            direct_req.headers["x-request-id"] = "evil\r\nSet-Cookie: pwn=1";
            const HttpResponse direct_resp = server.handle_request(direct_req);
            const std::string direct_wire = format_http_response(direct_resp);
            check(direct_wire.find("Set-Cookie:") == std::string::npos,
                  "CRLF injection in X-Request-Id is sanitized");
            check(extract_header(direct_wire, "X-Request-Id").rfind("req-", 0) == 0,
                  "CRLF X-Request-Id replaced with clean generated ID");
        }

        server.stop();
    }

    // 3) Timing-safe Bearer auth (--api-key) + configurable CORS (--cors-origin) + OPTIONS preflight.
    {
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";
        scfg.api_key = "test-only-bearer";
        scfg.cors_origin = "https://console.example.com";

        HttpServer server(scfg);
        server.set_completion_handler(
            [](const CompletionRequest&, const HttpServer::StreamCallback& on_delta) {
                GenerationResult r;
                r.id = "cmpl-auth";
                r.text = "ok";
                r.prompt_tokens = 2;
                r.completion_tokens = 1;
                r.finish_reason = "stop";
                if (on_delta) (void)on_delta("ok");
                return r;
            });
        server.set_chat_completion_handler(
            [](const ChatCompletionRequest&, const HttpServer::StreamCallback& on_delta) {
                GenerationResult r;
                r.id = "chatcmpl-auth";
                r.text = "ok";
                r.prompt_tokens = 3;
                r.completion_tokens = 1;
                r.finish_reason = "stop";
                if (on_delta) (void)on_delta("ok");
                return r;
            });

        std::string err;
        check(server.start(&err), "auth+cors server started: " + err);
        const uint16_t port = server.bound_port();

        // /health and /ready (GET & HEAD) and OPTIONS preflight are exempt from auth!
        check(http_exchange(port, make_req("GET", "/health")).find("HTTP/1.1 200 OK") != std::string::npos,
              "GET /health exempt from Bearer auth");
        check(http_exchange(port, make_req("HEAD", "/health")).find("HTTP/1.1 200 OK") != std::string::npos,
              "HEAD /health exempt from Bearer auth");
        check(http_exchange(port, make_req("GET", "/ready")).find("HTTP/1.1 200 OK") != std::string::npos,
              "GET /ready exempt from Bearer auth");
        check(http_exchange(port, make_req("HEAD", "/ready")).find("HTTP/1.1 200 OK") != std::string::npos,
              "HEAD /ready exempt from Bearer auth");

        // OPTIONS preflight with allowed origin succeeds without Authorization header.
        const std::string opt_ok = http_exchange(
            port,
            make_req("OPTIONS", "/v1/chat/completions",
                     "Origin: https://console.example.com\r\nAccess-Control-Request-Method: POST\r\n"
                     "X-Request-Id: preflight-1\r\n"));
        check(opt_ok.find("HTTP/1.1 204 No Content") != std::string::npos,
              "OPTIONS preflight returns 204 without auth");
        check(extract_header(opt_ok, "Access-Control-Allow-Origin") == "https://console.example.com",
              "OPTIONS echoes configured CORS origin");
        check(extract_header(opt_ok, "Access-Control-Allow-Headers").find("Authorization") != std::string::npos &&
                  extract_header(opt_ok, "Access-Control-Allow-Headers").find("X-Request-Id") != std::string::npos,
              "OPTIONS allows Authorization and X-Request-Id headers");
        check(extract_header(opt_ok, "Vary") == "Origin", "OPTIONS emits Vary: Origin");
        check(extract_header(opt_ok, "X-Request-Id") == "preflight-1", "OPTIONS echoes X-Request-Id");

        // OPTIONS preflight with disallowed origin omits Access-Control-Allow-Origin.
        const std::string opt_bad = http_exchange(
            port, make_req("OPTIONS", "/v1/chat/completions", "Origin: https://evil.example.com\r\n"));
        check(opt_bad.find("HTTP/1.1 204 No Content") != std::string::npos, "OPTIONS disallowed still 204");
        check(extract_header(opt_bad, "Access-Control-Allow-Origin").empty(),
              "OPTIONS disallowed origin omits Access-Control-Allow-Origin");
        check(extract_header(opt_bad, "Vary") == "Origin", "OPTIONS disallowed still sets Vary: Origin");

        // Protected endpoints return 401 JSON error without/with wrong Authorization.
        const std::string chat_body =
            R"({"messages":[{"role":"user","content":"hi"}],"stream":false})";
        const std::string chat_sse_body =
            R"({"messages":[{"role":"user","content":"hi"}],"stream":true})";
        const std::string cmpl_body = R"({"prompt":"hi","stream":false})";
        const std::string cmpl_sse_body = R"({"prompt":"hi","stream":true})";

        for (const std::string& unauth_req : {
                 make_req("GET", "/v1/models"),
                 make_req("GET", "/v1/models/Qwen4-35B-A3B-FP8"),
                 make_req("GET", "/metrics"),
                 make_req("GET", "/version"),
                 make_req("POST", "/v1/completions", "", cmpl_body),
                 make_req("POST", "/v1/completions", "", cmpl_sse_body),
                 make_req("POST", "/v1/chat/completions", "", chat_body),
                 make_req("POST", "/v1/chat/completions", "", chat_sse_body),
                 make_req("POST", "/v1/chat/completions", "Authorization: Bearer wrong-key\r\n", chat_body),
                 make_req("POST", "/v1/chat/completions", "Authorization: Basic dXNlcjpwYXNz\r\n", chat_body),
                 make_req("POST", "/v1/chat/completions", "Authorization: test-only-bearer\r\n", chat_body),
                 make_req("POST", "/v1/chat/completions", "Authorization: Bearer \r\n", chat_body),
             }) {
            const std::string r = http_exchange(port, unauth_req);
            check(r.find("HTTP/1.1 401 Unauthorized") != std::string::npos &&
                      r.find(R"("type":"authentication_error")") != std::string::npos &&
                      r.find(R"("code":401)") != std::string::npos &&
                      extract_header(r, "WWW-Authenticate") == "Bearer" &&
                      !extract_header(r, "X-Request-Id").empty(),
                  "unauthenticated request returns 401 JSON error + WWW-Authenticate: " + r);
        }

        // Valid Bearer token (including case-insensitive scheme) succeeds on sync & SSE + enforces CORS.
        const std::string auth_hdr =
            "Authorization: Bearer test-only-bearer\r\nOrigin: https://console.example.com\r\n";
        const std::string ok_models = http_exchange(port, make_req("GET", "/v1/models", auth_hdr));
        check(ok_models.find("HTTP/1.1 200 OK") != std::string::npos &&
                  extract_header(ok_models, "Access-Control-Allow-Origin") == "https://console.example.com" &&
                  extract_header(ok_models, "Vary") == "Origin",
              "authenticated GET /v1/models returns 200 + configured CORS origin");

        const std::string ok_chat_sse = http_exchange(
            port, make_req("POST", "/v1/chat/completions",
                           "Authorization: bearer test-only-bearer\r\n"
                           "Origin: https://console.example.com\r\n",
                           chat_sse_body));
        check(ok_chat_sse.find("HTTP/1.1 200 OK") != std::string::npos &&
                  extract_header(ok_chat_sse, "Access-Control-Allow-Origin") == "https://console.example.com" &&
                  extract_header(ok_chat_sse, "X-Accel-Buffering") == "no" &&
                  extract_header(ok_chat_sse, "Vary") == "Origin" &&
                  ok_chat_sse.find("data: [DONE]") != std::string::npos,
              "authenticated SSE chat returns 200 + configured CORS + X-Accel-Buffering: no");

        // Disallowed origin on SSE omits ACAO even when authenticated.
        const std::string evil_sse = http_exchange(
            port, make_req("POST", "/v1/completions",
                           "Authorization: Bearer test-only-bearer\r\n"
                           "Origin: https://evil.example.com\r\n",
                           cmpl_sse_body));
        check(evil_sse.find("HTTP/1.1 200 OK") != std::string::npos &&
                  extract_header(evil_sse, "Access-Control-Allow-Origin").empty() &&
                  extract_header(evil_sse, "Vary") == "Origin",
              "SSE with disallowed Origin omits Access-Control-Allow-Origin");

        server.stop();
    }

    // 4) Comma-separated CORS allowlist & disabled CORS (empty cors_origin).
    {
        HttpServerConfig list_cfg{};
        list_cfg.port = 0;
        list_cfg.cors_origin = "https://a.example.com, https://b.example.com";
        HttpServer list_srv(list_cfg);

        HttpRequest r_b;
        r_b.method = "GET";
        r_b.path = "/v1/models";
        r_b.headers["origin"] = "https://b.example.com";
        const std::string w_b = format_http_response(list_srv.handle_request(r_b));
        check(extract_header(w_b, "Access-Control-Allow-Origin") == "https://b.example.com" &&
                  extract_header(w_b, "Vary") == "Origin",
              "comma-separated CORS allowlist matches second origin");

        HttpRequest r_c;
        r_c.method = "GET";
        r_c.path = "/v1/models";
        r_c.headers["origin"] = "https://c.example.com";
        const std::string w_c = format_http_response(list_srv.handle_request(r_c));
        check(extract_header(w_c, "Access-Control-Allow-Origin").empty() &&
                  extract_header(w_c, "Vary") == "Origin",
              "comma-separated CORS allowlist omits ACAO for unlisted origin");

        HttpServerConfig no_cors_cfg{};
        no_cors_cfg.port = 0;
        no_cors_cfg.cors_origin = "";
        HttpServer no_cors_srv(no_cors_cfg);
        HttpRequest r_nc;
        r_nc.method = "GET";
        r_nc.path = "/v1/models";
        r_nc.headers["origin"] = "https://a.example.com";
        const std::string w_nc = format_http_response(no_cors_srv.handle_request(r_nc));
        check(extract_header(w_nc, "Access-Control-Allow-Origin").empty(),
              "empty cors_origin disables Access-Control-Allow-Origin completely");
    }

    // 5) Verifier note 1(a): Stress test synchronized ConnEntry::close_fd vs force_shutdown under
    //    concurrent short/stalled requests + rapid stop() (verifies zero fd-reuse TOCTOU under ASan).
    {
        for (int iter = 0; iter < 5; ++iter) {
            HttpServerConfig scfg{};
            scfg.bind_address = "127.0.0.1";
            scfg.port = 0;
            scfg.shutdown_drain_timeout_ms = 20;
            scfg.read_timeout_ms = 5000;
            HttpServer server(scfg);
            server.set_completion_handler(
                [](const CompletionRequest&, const HttpServer::StreamCallback&) {
                    GenerationResult r;
                    r.text = "fast";
                    r.prompt_tokens = 1;
                    r.completion_tokens = 1;
                    return r;
                });
            std::string err;
            check(server.start(&err), "TOCTOU stress server started");
            const uint16_t port = server.bound_port();

            // Open 2 stalled sockets and 4 concurrent fast requests racing with stop().
            std::vector<int> stalled_fds;
            for (int k = 0; k < 2; ++k) {
                const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
                check(sfd >= 0, "stalled socket()");
                sockaddr_in addr{};
                addr.sin_family = AF_INET;
                addr.sin_port = htons(port);
                check(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton");
                if (::connect(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                    const std::string partial = "POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{";
                    (void)::send(sfd, partial.data(), partial.size(), MSG_NOSIGNAL);
                    stalled_fds.push_back(sfd);
                } else {
                    ::close(sfd);
                }
            }
            std::vector<std::thread> racers;
            for (int k = 0; k < 4; ++k) {
                racers.emplace_back([port, &make_req]() {
                    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
                    if (sfd < 0) return;
                    sockaddr_in addr{};
                    addr.sin_family = AF_INET;
                    addr.sin_port = htons(port);
                    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
                    if (::connect(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                        const std::string req = make_req("GET", "/health");
                        (void)::send(sfd, req.data(), req.size(), MSG_NOSIGNAL);
                        char b[256];
                        while (::recv(sfd, b, sizeof(b), 0) > 0) {}
                    }
                    ::close(sfd);
                });
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            server.stop();
            for (auto& t : racers) t.join();
            for (int sfd : stalled_fds) ::close(sfd);
            check(server.tracked_connection_threads() == 0,
                  "synchronized close/shutdown joined all threads cleanly");
        }
    }

    // 6) Real q4_serve subprocess test for Q4_API_KEY env var, --api-key CLI override, and --cors-origin.
#ifdef Q4_SERVE_BIN
    {
        // Reject CR/LF in --cors-origin (pass actual CR/LF bytes via execv, not shell quoting).
        {
            const pid_t bad_pid = ::fork();
            check(bad_pid >= 0, "fork() for --cors-origin CRLF check");
            if (bad_pid == 0) {
                const int devnull = ::open("/dev/null", O_WRONLY);
                if (devnull >= 0) {
                    ::dup2(devnull, STDOUT_FILENO);
                    ::dup2(devnull, STDERR_FILENO);
                    ::close(devnull);
                }
                const char* argv_bad[] = {
                    Q4_SERVE_BIN,
                    "--dry-run",
                    "--port",
                    "0",
                    "--cors-origin",
                    "https://a.com\r\nEvil: 1",
                    nullptr,
                };
                ::execv(Q4_SERVE_BIN, const_cast<char* const*>(argv_bad));
                _exit(127);
            }
            int bad_status = 0;
            check(::waitpid(bad_pid, &bad_status, 0) == bad_pid, "waitpid CRLF check");
            check(WIFEXITED(bad_status) && WEXITSTATUS(bad_status) == 2,
                  "q4_serve rejects CR/LF in --cors-origin with exit code 2");
        }

        // Launch q4_serve with Q4_API_KEY env var and --cors-origin.
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe for q4_serve auth/cors test");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for q4_serve auth/cors test");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            ::setenv("Q4_API_KEY", "test-only-env-key", 1);
            const char* argv_child[] = {
                Q4_SERVE_BIN,
                "--dry-run",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--model",
                "/nonexistent-q4-model-dryrun",
                "--cors-origin",
                "https://ui.example.com",
                nullptr,
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(argv_child));
            _exit(127);
        }
        ::close(out_pipe[1]);

        std::string child_log;
        uint16_t child_port = 0;
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (child_port == 0 && std::chrono::steady_clock::now() < wait_deadline) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 100) > 0 && (pfd.revents & POLLIN)) {
                char buf[512];
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                child_log.append(buf, static_cast<size_t>(n));
                const size_t pos = child_log.find("listening on http://127.0.0.1:");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + std::strlen("listening on http://127.0.0.1:");
                    const size_t pend = child_log.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        child_port = static_cast<uint16_t>(
                            std::stoul(child_log.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(child_port > 0,
              "q4_serve bound ephemeral port with Q4_API_KEY: " + child_log);
        check(child_log.find("test-only-env-key") == std::string::npos,
              "q4_serve startup log NEVER prints Q4_API_KEY secret");
        check(child_log.find("auth=bearer") != std::string::npos,
              "q4_serve startup log reports auth=bearer");

        // /health & /ready work without key.
        check(http_exchange(child_port, make_req("GET", "/health")).find("HTTP/1.1 200 OK") !=
                  std::string::npos,
              "q4_serve /health exempt with Q4_API_KEY");
        check(http_exchange(child_port, make_req("GET", "/ready")).find("HTTP/1.1 200 OK") !=
                  std::string::npos,
              "q4_serve /ready exempt with Q4_API_KEY");

        // /v1/models requires Q4_API_KEY.
        check(http_exchange(child_port, make_req("GET", "/v1/models")).find("HTTP/1.1 401 Unauthorized") !=
                  std::string::npos,
              "q4_serve /v1/models rejects missing key under Q4_API_KEY");
        const std::string authed = http_exchange(
            child_port,
            make_req("GET", "/v1/models",
                     "Authorization: Bearer test-only-env-key\r\nOrigin: https://ui.example.com\r\n"));
        check(authed.find("HTTP/1.1 200 OK") != std::string::npos &&
                  extract_header(authed, "Access-Control-Allow-Origin") == "https://ui.example.com",
              "q4_serve accepts Q4_API_KEY and enforces --cors-origin: " + authed);
        check(authed.find(R"("root":"Qwen4-35B-A3B-FP8")") != std::string::npos &&
                  authed.find("nonexistent-q4-model-dryrun") == std::string::npos &&
                  child_log.find("nonexistent-q4-model-dryrun") == std::string::npos,
              "model metadata and startup logs hide the configured directory");

        check(::kill(pid, SIGTERM) == 0, "stop q4_serve auth child");
        int wstatus = 0;
        const auto exit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool exited = false;
        while (std::chrono::steady_clock::now() < exit_deadline) {
            if (::waitpid(pid, &wstatus, WNOHANG) == pid) {
                exited = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!exited) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &wstatus, 0);
        }
        ::close(out_pipe[0]);
        check(exited && WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0,
              "q4_serve auth child exited cleanly");

        // Verify --api-key CLI flag overrides Q4_API_KEY env var and never logs either secret.
        int out_pipe2[2]{-1, -1};
        check(::pipe(out_pipe2) == 0, "pipe for q4_serve --api-key override test");
        const pid_t pid2 = ::fork();
        check(pid2 >= 0, "fork() for q4_serve --api-key override test");
        if (pid2 == 0) {
            ::close(out_pipe2[0]);
            ::dup2(out_pipe2[1], STDOUT_FILENO);
            ::dup2(out_pipe2[1], STDERR_FILENO);
            ::close(out_pipe2[1]);
            ::setenv("Q4_API_KEY", "test-only-overridden", 1);
            const char* argv_child2[] = {
                Q4_SERVE_BIN,
                "--dry-run",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--model",
                "/nonexistent-q4-model-dryrun",
                "--api-key",
                "test-only-cli-key",
                nullptr,
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(argv_child2));
            _exit(127);
        }
        ::close(out_pipe2[1]);

        std::string child_log2;
        uint16_t child_port2 = 0;
        const auto wait_deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (child_port2 == 0 && std::chrono::steady_clock::now() < wait_deadline2) {
            pollfd pfd{};
            pfd.fd = out_pipe2[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 100) > 0 && (pfd.revents & POLLIN)) {
                char buf[512];
                const ssize_t n = ::read(out_pipe2[0], buf, sizeof(buf));
                if (n <= 0) break;
                child_log2.append(buf, static_cast<size_t>(n));
                const size_t pos = child_log2.find("listening on http://127.0.0.1:");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + std::strlen("listening on http://127.0.0.1:");
                    const size_t pend = child_log2.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        child_port2 = static_cast<uint16_t>(
                            std::stoul(child_log2.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(child_port2 > 0,
              "q4_serve bound ephemeral port with --api-key: " + child_log2);
        check(child_log2.find("test-only-cli-key") == std::string::npos &&
                  child_log2.find("test-only-overridden") == std::string::npos,
              "q4_serve startup log NEVER prints --api-key or Q4_API_KEY");
        // Old env key must be rejected; CLI key must succeed.
        check(http_exchange(child_port2,
                            make_req("GET", "/v1/models", "Authorization: Bearer test-only-overridden\r\n"))
                      .find("HTTP/1.1 401 Unauthorized") != std::string::npos,
              "--api-key CLI flag overrides Q4_API_KEY (env key rejected)");
        check(http_exchange(child_port2,
                            make_req("GET", "/v1/models", "Authorization: Bearer test-only-cli-key\r\n"))
                      .find("HTTP/1.1 200 OK") != std::string::npos,
              "--api-key CLI flag accepted");

        check(::kill(pid2, SIGTERM) == 0, "stop q4_serve --api-key child");
        int wstatus2 = 0;
        const auto exit_deadline2 = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool exited2 = false;
        while (std::chrono::steady_clock::now() < exit_deadline2) {
            if (::waitpid(pid2, &wstatus2, WNOHANG) == pid2) {
                exited2 = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!exited2) {
            ::kill(pid2, SIGKILL);
            ::waitpid(pid2, &wstatus2, 0);
        }
        ::close(out_pipe2[0]);
        check(exited2 && WIFEXITED(wstatus2) && WEXITSTATUS(wstatus2) == 0,
              "q4_serve --api-key child exited cleanly");
    }
#endif
}

void test_auto_kv_and_scheduler_cli_flags() {
    using namespace q4::engine;
    // 1. Dry-run BackendConfig auto KV sizing via gpu_memory_utilization.
    {
        BackendConfig bcfg{};
        bcfg.dry_run = true;
        bcfg.max_resident_states = 32;
        bcfg.gpu_memory_utilization = 0.90;
        bcfg.max_prefill_chunk_with_decode = 1024;
        bcfg.decode_steps_per_prefill_chunk = 2;
        bcfg.short_prefill_fast_tokens = 512;
        bcfg.short_prefill_first = true;
        DryRunBackend backend(bcfg);
        const BudgetSnapshot b = backend.budget();
        check(b.max_kv_pages > 1000u, "dry-run gpu_memory_utilization=0.90 auto-sizes >1000 pages");
        check(backend.metrics().session_stats.max_pages == b.max_kv_pages,
              "DryRunBackend SessionPool max_pages matches auto-sized budget");
        check(b.total_vram_bytes() <= static_cast<size_t>(kGpu96GbBytes * 0.90),
              "dry-run auto-sized budget fits within 90% of 96 GiB");

        // Explicit cap limits auto-sized pages.
        bcfg.max_kv_pages = 256;
        bcfg.max_kv_pages_explicit = true;
        DryRunBackend capped(bcfg);
        check(capped.budget().max_kv_pages == 256u,
              "explicit max_kv_pages caps auto-sized dry-run pages");

        // Out-of-range fraction throws.
        bool threw = false;
        try {
            BackendConfig bad{};
            bad.dry_run = true;
            bad.gpu_memory_utilization = 0.99;
            (void)compute_budget_snapshot(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "compute_budget_snapshot rejects gpu_memory_utilization=0.99");
    }

#ifdef Q4_SERVE_BIN
    // 2. CLI --help and invalid-arg exit 2 checks.
    {
        const auto h = run_cmd(std::string(Q4_SERVE_BIN) + " --help");
        check(h.exit_code == 0, "q4_serve --help exits 0 for new flags");
        check(h.output.find("--gpu-memory-utilization") != std::string::npos,
              "q4_serve --help documents --gpu-memory-utilization");
        check(h.output.find("--max-prefill-chunk-with-decode") != std::string::npos,
              "q4_serve --help documents --max-prefill-chunk-with-decode");
        check(h.output.find("--decode-steps-per-prefill") != std::string::npos,
              "q4_serve --help documents --decode-steps-per-prefill");
        check(h.output.find("--short-prefill-fast-tokens") != std::string::npos,
              "q4_serve --help documents --short-prefill-fast-tokens");
        check(h.output.find("--no-short-prefill-first") != std::string::npos,
              "q4_serve --help documents --no-short-prefill-first");
        check(h.output.find("--ple-on-cpu") != std::string::npos,
              "q4_serve --help documents --ple-on-cpu");
        check(h.output.find("--no-lpm-admission") != std::string::npos,
              "q4_serve --help documents --no-lpm-admission");
        check(h.output.find("--prefix-coalesce-min-tokens") != std::string::npos,
              "q4_serve --help documents --prefix-coalesce-min-tokens");
        check(h.output.find("--kv-admission-watermark") != std::string::npos,
              "q4_serve --help documents --kv-admission-watermark");

        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --gpu-memory-utilization 0.05").exit_code == 2,
              "q4_serve rejects --gpu-memory-utilization 0.05");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --gpu-memory-utilization 0.99").exit_code == 2,
              "q4_serve rejects --gpu-memory-utilization 0.99");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --gpu-memory-utilization nan").exit_code == 2,
              "q4_serve rejects --gpu-memory-utilization nan");
        check(run_cmd("Q4_GPU_MEMORY_UTILIZATION=0.99 " + std::string(Q4_SERVE_BIN) + " --dry-run").exit_code == 2,
              "q4_serve rejects invalid Q4_GPU_MEMORY_UTILIZATION env");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --max-prefill-chunk-with-decode -1").exit_code == 2,
              "q4_serve rejects negative --max-prefill-chunk-with-decode");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --decode-steps-per-prefill abc").exit_code == 2,
              "q4_serve rejects non-integer --decode-steps-per-prefill");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --prefix-coalesce-min-tokens -1").exit_code == 2,
              "q4_serve rejects negative --prefix-coalesce-min-tokens");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --kv-admission-watermark 1.2").exit_code == 2,
              "q4_serve rejects --kv-admission-watermark > 1.0");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --kv-admission-watermark -0.1").exit_code == 2,
              "q4_serve rejects negative --kv-admission-watermark");
    }

    // 3. Live dry-run subprocess with --gpu-memory-utilization 0.90 verifies startup log & /metrics.
    {
        int out_pipe[2] = {-1, -1};
        check(::pipe(out_pipe) == 0, "pipe() for auto-kv q4_serve subprocess");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for auto-kv q4_serve subprocess");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* args[] = {
                Q4_SERVE_BIN, "--dry-run", "--host", "127.0.0.1", "--port", "0",
                "--gpu-memory-utilization", "0.90",
                "--max-prefill-chunk-with-decode", "512",
                "--decode-steps-per-prefill", "3",
                "--short-prefill-fast-tokens", "256",
                "--no-short-prefill-first",
                "--ple-on-cpu",
                "--no-lpm-admission",
                "--prefix-coalesce-min-tokens", "8192",
                "--kv-admission-watermark", "0.85",
                nullptr
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(args));
            ::_exit(127);
        }
        ::close(out_pipe[1]);
        std::string captured;
        uint16_t bound_port = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        char buf[512];
        while (std::chrono::steady_clock::now() < deadline && bound_port == 0) {
            const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
            if (n > 0) {
                captured.append(buf, static_cast<size_t>(n));
                const size_t pos = captured.find("http://127.0.0.1:");
                if (pos != std::string::npos) {
                    const size_t start = pos + std::strlen("http://127.0.0.1:");
                    size_t end = start;
                    while (end < captured.size() && captured[end] >= '0' && captured[end] <= '9') {
                        ++end;
                    }
                    if (end > start && end < captured.size()) {
                        bound_port = static_cast<uint16_t>(
                            std::stoul(captured.substr(start, end - start)));
                    }
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        check(bound_port > 0, "auto-kv dry-run q4_serve bound ephemeral port");
        check(captured.find("gpu_mem_util=0.9") != std::string::npos,
              "startup log reports gpu_mem_util");
        check(captured.find("pf_chunk_dec=512") != std::string::npos &&
                  captured.find("dec_per_pf=3") != std::string::npos &&
                  captured.find("srpt=0") != std::string::npos &&
                  captured.find("ple_cpu=1") != std::string::npos &&
                  captured.find("lpm=0") != std::string::npos &&
                  captured.find("coal_min=8192") != std::string::npos &&
                  captured.find("kv_wm=0.85") != std::string::npos,
              "startup log reports scheduler & admission knobs");
        ::kill(pid, SIGTERM);
        int st = 0;
        ::waitpid(pid, &st, 0);
        ::close(out_pipe[0]);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0,
              "auto-kv dry-run q4_serve exited cleanly on SIGTERM");
    }
#endif
}

void test_write_log_line() {
    using q4::engine::write_log_line;
    write_log_line(nullptr, "ignored");
    char buffer[32768];
    auto close_file = [](FILE* f) { std::fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    check(file != nullptr, "temporary log file");
    check(std::setvbuf(file.get(), buffer, _IOFBF, sizeof(buffer)) == 0, "fully buffered log");
    const int fd = ::fileno(file.get());
    off_t offset = 0;
    // Read via the descriptor before any seek, fclose or explicit flush by the test.
    auto read_visible = [&](size_t bytes) {
        std::string data(bytes + 1, '\0');
        const auto n = ::pread(fd, data.data(), data.size(), offset);
        check(n == static_cast<ssize_t>(bytes), "exact flushed log size");
        offset += n;
        data.resize(bytes);
        return data;
    };
    for (const auto& line : std::vector<std::string>{
             "", std::string("a\0b", 3), std::string(1023, 'x'),
             std::string(1024, 'y'), std::string(16385, 'z')}) {
        write_log_line(file.get(), line);
        check(read_visible(line.size() + 1) == line + '\n', "binary-safe log plus one newline");
    }

    constexpr int writers = 4, rounds = 32;
    constexpr size_t lengths[] = {32, 1023, 1024, 8193};
    std::vector<std::string> expected;
    size_t bytes = 0;
    for (int i = 0; i < rounds * writers; ++i) {
        auto& line = expected.emplace_back(std::to_string(i) + ":");
        line.resize(lengths[i % writers], static_cast<char>('a' + i % 26));
        bytes += line.size() + 1;
    }
    std::barrier start(writers);
    {
        std::vector<std::jthread> pool;
        for (int w = 0; w < writers; ++w) {
            pool.emplace_back([&, w] {
                for (int r = 0; r < rounds; ++r) {
                    start.arrive_and_wait();
                    write_log_line(file.get(), expected[r * writers + w]);
                }
            });
        }
    }
    std::istringstream data(read_visible(bytes));
    std::vector<std::string> actual;
    for (std::string line; std::getline(data, line);) actual.push_back(line);
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    check(actual == expected, "concurrent log records are complete and appear exactly once");
}

void test_structured_logging_and_request_metrics() {
    using namespace q4::engine;

    auto make_req = [](std::string_view method, std::string_view path,
                       std::string_view extra_headers = "", std::string_view body = "") {
        std::ostringstream ss;
        ss << method << " " << path << " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
        if (!body.empty()) {
            ss << "Content-Type: application/json\r\nContent-Length: " << body.size() << "\r\n";
        }
        ss << extra_headers << "Connection: close\r\n\r\n" << body;
        return ss.str();
    };

    auto capture_stderr = [](auto&& fn) -> std::string {
        int pipefd[2]{-1, -1};
        check(::pipe(pipefd) == 0, "pipe() for structured log stderr capture");
        std::fflush(stderr);
        const int saved = ::dup(STDERR_FILENO);
        check(saved >= 0, "dup(STDERR_FILENO)");
        check(::dup2(pipefd[1], STDERR_FILENO) >= 0, "dup2(stderr)");
        ::close(pipefd[1]);
        fn();
        std::fflush(stderr);
        check(::dup2(saved, STDERR_FILENO) >= 0, "restore stderr");
        ::close(saved);
        std::string out;
        char buf[4096];
        while (true) {
            const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
            if (n > 0) out.append(buf, static_cast<size_t>(n));
            else break;
        }
        ::close(pipefd[0]);
        return out;
    };

    auto split_lines = [](std::string_view text) -> std::vector<std::string> {
        std::vector<std::string> lines;
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t nl = text.find('\n', pos);
            std::string_view line = nl == std::string_view::npos ? text.substr(pos)
                                                                 : text.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (!line.empty()) lines.emplace_back(line);
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
        return lines;
    };

    auto verify_jsonl_python = [](const std::string& jsonl, const std::string& label) {
        q4::test::ScopedTempFile tmp("q4_jsonl");
        tmp.write_all(jsonl);
        tmp.close_fd();
        const std::string cmd =
            std::string("python3 -c \"import json,sys; lines=[l for l in open(sys.argv[1],'r',encoding='utf-8').read().splitlines() if l.strip()]; ") +
            "assert lines; [json.loads(l) for l in lines]; print(len(lines))\" '" +
            tmp.path.string() + "'";
        const CmdResult res = run_cmd(cmd);
        check(res.exit_code == 0,
              label + " failed strict python json.loads: " + res.output + "\nPAYLOAD:\n" + jsonl);
    };

    // 1) LogFormat parsing and formatting helpers.
    {
        LogFormat fmt = LogFormat::Json;
        check(parse_log_format("text", fmt) && fmt == LogFormat::Text, "parse_log_format text");
        check(parse_log_format("json", fmt) && fmt == LogFormat::Json, "parse_log_format json");
        check(!parse_log_format("yaml", fmt), "reject invalid log format yaml");
        check(!parse_log_format("JSON", fmt), "reject uppercase JSON log format");
        check(!parse_log_format("", fmt), "reject empty log format");
        check(log_format_name(LogFormat::Text) == "text", "log_format_name text");
        check(log_format_name(LogFormat::Json) == "json", "log_format_name json");
    }

    // 2) Strict JSON log escaping, single-line guarantee, invalid UTF-8 & non-finite latency.
    {
        static constexpr char kNastyPath[] =
            "/v1/a\"b\\c\nd\re\tf\bg\fh\x00i\x1fj中🚀\xff\xfe";
        const std::string nasty_path(kNastyPath, sizeof(kNastyPath) - 1);
        LogRecord rec{};
        rec.level = "warn";
        rec.event = "request";
        rec.req_id = "req-esc-\"1\"";
        rec.method = "POST";
        rec.path = nasty_path;
        rec.status = 400;
        rec.latency_ms = 12.3456;
        rec.prompt_tokens = 100;
        rec.completion_tokens = 25;
        rec.prefix_matched = 80;
        rec.finish_reason = "tool_calls";
        rec.stream = true;
        rec.tool_calls = 2;
        rec.error_type = "invalid_request_error";
        rec.message = "line1\nline2\t\"quoted\"";

        const std::string line = format_log_json(rec, "2026-12-24T17:35:00.123Z");
        check(line.find('\n') == std::string::npos && line.find('\r') == std::string::npos,
              "format_log_json is strictly single-line");
        check(is_valid_json_object(line), "format_log_json is valid JSON object: " + line);
        check(line.find(R"("ts":"2026-12-24T17:35:00.123Z")") != std::string::npos, "ts field");
        check(line.find(R"("level":"warn")") != std::string::npos, "level field");
        check(line.find(R"("event":"request")") != std::string::npos, "event field");
        check(line.find(R"("req_id":"req-esc-\"1\"")") != std::string::npos, "escaped req_id");
        check(line.find(R"(\u0000)") != std::string::npos, "escapes NUL byte");
        check(line.find(R"(\u001f)") != std::string::npos, "escapes 0x1f byte");
        check(line.find("中🚀") != std::string::npos, "preserves valid UTF-8");
        check(line.find("\\ufffd\\ufffd") != std::string::npos, "replaces invalid UTF-8 bytes");
        check(line.find(R"("latency_ms":12.346)") != std::string::npos, "latency_ms rounded");
        check(line.find(R"("prompt_tokens":100)") != std::string::npos, "prompt_tokens field");
        check(line.find(R"("completion_tokens":25)") != std::string::npos, "completion_tokens field");
        check(line.find(R"("prefix_matched":80)") != std::string::npos, "prefix_matched field");
        check(line.find(R"("finish_reason":"tool_calls")") != std::string::npos, "finish_reason");
        check(line.find(R"("stream":true)") != std::string::npos, "stream bool field");
        check(line.find(R"("tool_calls":2)") != std::string::npos, "tool_calls field");
        check(line.find(R"("error_type":"invalid_request_error")") != std::string::npos, "error_type");
        verify_jsonl_python(line + "\n", "format_log_json escaping");

        // Non-finite latency_ms omitted cleanly so JSON stays strict RFC 8259.
        LogRecord nan_rec{};
        nan_rec.event = "request";
        nan_rec.status = 200;
        nan_rec.latency_ms = std::numeric_limits<double>::quiet_NaN();
        const std::string nan_line = format_log_json(nan_rec);
        check(is_valid_json_object(nan_line) && nan_line.find("latency_ms") == std::string::npos,
              "NaN latency_ms omitted cleanly: " + nan_line);
        verify_jsonl_python(nan_line + "\n", "format_log_json NaN");
    }

    // 3) HttpServer JSON 请求日志、不泄露密钥/提示词/回复内容，以及会话与调度器监控指标 /metrics。
    {
        struct ObsMockBackend final : public IEngineBackend {
            BackendConfig cfg{};
            uint64_t seq = 1;
            ObsMockBackend() {
                cfg.dry_run = true;
                cfg.model_id = "Qwen4-35B-A3B-FP8";
                cfg.max_kv_pages = 128;
                cfg.max_resident_states = 32;
            }
            const BackendConfig& config() const noexcept override { return cfg; }
            bool is_dry_run() const noexcept override { return true; }
            bool is_ready() const noexcept override { return true; }
            BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
            BackendMetrics metrics() const override {
                BackendMetrics bm{};
                bm.budget = budget();
                bm.session_stats.used_pages = 12;
                bm.session_stats.max_pages = 128;
                bm.session_stats.used_state_slots = 4;
                bm.session_stats.max_state_slots = 32;
                bm.session_stats.prefix_hits = 17;
                bm.session_stats.prefix_tokens_matched = 4096;
                bm.session_stats.prefix_evictions = 3;
                bm.session_stats.idle_state_evictions = 5;
                bm.session_stats.idle_page_evictions = 9;
                bm.scheduler_stats.deadline_aging_promotions = 11;
                bm.scheduler_stats.total_rejected_backpressure = 4;
                return bm;
            }
            void reset_session_cache() override {}
            GenerationSummary generate(const GenerationRequest& req,
                                       const TokenCallback& on_token) override {
                GenerationSummary sum{};
                sum.request_id = seq++;
                sum.prompt_tokens = req.prompt_ids.size();
                sum.prefix_matched_tokens = 128;
                sum.prefix_match_kind = PrefixMatchKind::ExactResidentTail;
                const std::string reply = "TOP_SECRET_MODEL_OUTPUT_42";
                for (size_t i = 0; i < reply.size(); ++i) {
                    GenerationToken gt{};
                    gt.token_id = static_cast<int32_t>(reply[i]);
                    gt.text = reply.substr(i, 1);
                    gt.step_index = i;
                    gt.position = sum.prompt_tokens + i;
                    sum.output_ids.push_back(gt.token_id);
                    if (on_token && !on_token(gt)) break;
                }
                sum.text = reply;
                sum.completion_tokens = sum.output_ids.size();
                sum.finish_reason = "stop";
                return sum;
            }
        };

        auto make_byte_tok = []() -> Qwen4Tokenizer {
            auto append_u = [](std::string& s, uint32_t cp) {
                if (cp <= 0x7Fu) {
                    if (cp == '"' || cp == '\\') s.push_back('\\');
                    s.push_back(static_cast<char>(cp));
                } else {
                    s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                    s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                }
            };
            auto b2cp = [](uint32_t b) -> uint32_t {
                if ((b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) ||
                    (b >= 0xAEu && b <= 0xFFu)) {
                    return b;
                }
                uint32_t idx = 0;
                for (uint32_t k = 0; k < 256u; ++k) {
                    const bool printable = (k >= 0x21u && k <= 0x7Eu) ||
                                           (k >= 0xA1u && k <= 0xACu) ||
                                           (k >= 0xAEu && k <= 0xFFu);
                    if (!printable) {
                        if (k == b) return 256u + idx;
                        ++idx;
                    }
                }
                return 0;
            };
            std::string j = "{\"version\":\"1.0\",\"added_tokens\":[";
            j += "{\"id\":248044,\"content\":\"<|endoftext|>\",\"special\":true},";
            j += "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},";
            j += "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},";
            j += "{\"id\":248058,\"content\":\"<tool_call>\",\"special\":true},";
            j += "{\"id\":248059,\"content\":\"</tool_call>\",\"special\":true},";
            j += "{\"id\":248068,\"content\":\"<think>\",\"special\":true},";
            j += "{\"id\":248069,\"content\":\"</think>\",\"special\":true}";
            j += "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":false,\"vocab\":{";
            for (uint32_t b = 0; b < 256u; ++b) {
                if (b) j += ",";
                j += "\"";
                append_u(j, b2cp(b));
                j += "\":" + std::to_string(b);
            }
            j += "},\"merges\":[]}}";
            return Qwen4Tokenizer::from_json_string(j);
        };

        const Qwen4Tokenizer tok = make_byte_tok();
        check(tok.is_loaded(), "json log test tokenizer loaded");
        ObsMockBackend backend;
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";
        scfg.api_key = "test-only-valid-key";
        scfg.log_format = LogFormat::Json;

        HttpServer server(scfg);
        serve::wire_tokenized_handlers(server, backend, tok);
        std::string err;
        check(server.start(&err), "json logging server started: " + err);
        const uint16_t port = server.bound_port();

        // 检查 /metrics 中的 SessionStats 与 SchedulerStats 计数器。
        const std::string metrics_resp = http_exchange(
            port, make_req("GET", "/metrics", "Authorization: Bearer test-only-valid-key\r\n"));
        check(metrics_resp.find("HTTP/1.1 200 OK") != std::string::npos, "/metrics returns 200 OK");
        for (const char* expected : {
                 "# TYPE q4engine_session_prefix_hits_total counter\n"
                 "q4engine_session_prefix_hits_total 17\n",
                 "# TYPE q4engine_session_prefix_tokens_matched_total counter\n"
                 "q4engine_session_prefix_tokens_matched_total 4096\n",
                 "# TYPE q4engine_session_prefix_evictions_total counter\n"
                 "q4engine_session_prefix_evictions_total 3\n",
                 "# TYPE q4engine_session_idle_state_evictions_total counter\n"
                 "q4engine_session_idle_state_evictions_total 5\n",
                 "# TYPE q4engine_session_idle_page_evictions_total counter\n"
                 "q4engine_session_idle_page_evictions_total 9\n",
                 "# TYPE q4engine_scheduler_deadline_aging_promotions_total counter\n"
                 "q4engine_scheduler_deadline_aging_promotions_total 11\n",
                 "# TYPE q4engine_scheduler_rejected_backpressure_total counter\n"
                 "q4engine_scheduler_rejected_backpressure_total 4\n",
             }) {
            check(metrics_resp.find(expected) != std::string::npos,
                  std::string("missing request metric in /metrics: ") + expected);
        }

        // Capture JSON logs across auth failure, sync chat, streaming completion, bad JSON, escaped path.
        const std::string logs = capture_stderr([&]() {
            (void)http_exchange(port, make_req("GET", "/health"));
            (void)http_exchange(
                port,
                make_req("GET", "/v1/models", "Authorization: Bearer test-only-wrong-key\r\n"));
            const std::string auth_hdr =
                "Authorization: Bearer test-only-valid-key\r\nX-Request-Id: trace-json-chat-1\r\n";
            (void)http_exchange(
                port,
                make_req("POST", "/v1/chat/completions", auth_hdr,
                         R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"SUPER_SECRET_USER_PROMPT_777"}],"max_tokens":16,"stream":false})"));
            (void)http_exchange(
                port,
                make_req("POST", "/v1/completions",
                         "Authorization: Bearer test-only-valid-key\r\nX-Request-Id: trace-json-sse-2\r\n",
                         R"({"model":"Qwen4-35B-A3B-FP8","prompt":"ANOTHER_SECRET_PROMPT_333","max_tokens":8,"stream":true})"));
            (void)http_exchange(
                port,
                make_req("POST", "/v1/completions", "Authorization: Bearer test-only-valid-key\r\n",
                         "{broken json"));

            // Direct handle_request with hostile path containing quotes, backslash, control char.
            HttpRequest weird;
            weird.method = "GET";
            weird.path = std::string("/bad\"path\\x\x01", 12);
            weird.headers["authorization"] = "Bearer test-only-valid-key";
            (void)server.handle_request(weird);
        });

        const auto lines = split_lines(logs);
        check(lines.size() >= 6, "captured >=6 JSON log lines, got " + std::to_string(lines.size()));
        for (const auto& ln : lines) {
            check(is_valid_json_object(ln), "every stderr line is valid JSON object: " + ln);
        }
        verify_jsonl_python(logs, "HttpServer JSON logs");

        // Zero leakage checks.
        for (const char* forbidden : {
                 "test-only-valid-key",
                 "test-only-wrong-key",
                 "Authorization",
                 "Bearer ",
                 "SUPER_SECRET_USER_PROMPT_777",
                 "ANOTHER_SECRET_PROMPT_333",
                 "TOP_SECRET_MODEL_OUTPUT_42",
             }) {
            check(logs.find(forbidden) == std::string::npos,
                  std::string("JSON log leaked forbidden content '") + forbidden + "':\n" + logs);
        }

        // Field assertions.
        check(logs.find(R"("req_id":"trace-json-chat-1")") != std::string::npos &&
                  logs.find(R"("prefix_matched":128)") != std::string::npos &&
                  logs.find(R"("stream":false)") != std::string::npos &&
                  logs.find(R"("tool_calls":0)") != std::string::npos,
              "sync chat JSON log carries expected fields:\n" + logs);
        check(logs.find(R"("req_id":"trace-json-sse-2")") != std::string::npos &&
                  logs.find(R"("stream":true)") != std::string::npos &&
                  logs.find(R"("finish_reason":"stop")") != std::string::npos,
              "stream completion JSON log carries expected fields:\n" + logs);
        check(logs.find(R"("status":401)") != std::string::npos &&
                  logs.find(R"("error_type":"authentication_error")") != std::string::npos,
              "401 JSON log carries authentication_error:\n" + logs);
        check(logs.find(R"("status":400)") != std::string::npos &&
                  logs.find(R"("error_type":"invalid_request_error")") != std::string::npos,
              "400 JSON log carries invalid_request_error:\n" + logs);
        check(logs.find(R"("/bad\"path\\x\u0001")") != std::string::npos,
              "404 JSON log escapes hostile path:\n" + logs);

        server.stop();
    }

    // 4) Real q4_serve CLI flag tests + live --log-format json lifecycle & request JSONL check.
#ifdef Q4_SERVE_BIN
    {
        const CmdResult help_res = run_cmd(std::string(Q4_SERVE_BIN) + " --help");
        check(help_res.exit_code == 0 &&
                  help_res.output.find("--log-format <text|json>") != std::string::npos,
              "q4_serve --help documents --log-format <text|json>");

        const CmdResult bad_fmt = run_cmd(std::string(Q4_SERVE_BIN) + " --log-format yaml");
        check(bad_fmt.exit_code == 2 &&
                  bad_fmt.output.find("invalid --log-format") != std::string::npos,
              "q4_serve rejects invalid --log-format with exit code 2: " + bad_fmt.output);

        const CmdResult missing_val = run_cmd(std::string(Q4_SERVE_BIN) + " --log-format");
        check(missing_val.exit_code == 2 &&
                  missing_val.output.find("missing value for --log-format") != std::string::npos,
              "q4_serve rejects missing --log-format value with exit code 2");

        // Launch q4_serve --dry-run --port 0 --log-format json --api-key test-only-json-key
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe for q4_serve --log-format json");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for q4_serve --log-format json");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* argv_child[] = {
                Q4_SERVE_BIN,
                "--dry-run",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--model",
                "/nonexistent-q4-model-jsonlog",
                "--model-id", "org/test-model",
                "--dflash-model", "/nonexistent-q4-draft-jsonlog",
                "--log-format",
                "json",
                "--api-key",
                "test-only-json-key",
                nullptr,
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(argv_child));
            _exit(127);
        }
        ::close(out_pipe[1]);

        std::string child_log;
        uint16_t child_port = 0;
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (child_port == 0 && std::chrono::steady_clock::now() < wait_deadline) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 100) > 0 && (pfd.revents & POLLIN)) {
                char buf[1024];
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                child_log.append(buf, static_cast<size_t>(n));
                const size_t pos = child_log.find("\"port\":");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + 7;
                    const size_t pend = child_log.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        child_port = static_cast<uint16_t>(
                            std::stoul(child_log.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(child_port > 0,
              "q4_serve --log-format json bound ephemeral port: " + child_log);

        // 调用接口并验证 /metrics 包含全部 7 个会话与调度计数器。
        check(http_exchange(child_port, make_req("GET", "/health")).find("HTTP/1.1 200 OK") !=
                  std::string::npos,
              "json-log q4_serve /health 200");
        check(http_exchange(child_port, make_req("GET", "/v1/models")).find("HTTP/1.1 401 Unauthorized") !=
                  std::string::npos,
              "json-log q4_serve /v1/models 401");
        const auto model_info = http_exchange(
            child_port, make_req("GET", "/v1/models/org%2Ftest-model",
                                 "Authorization: Bearer test-only-json-key\r\n"));
        check(model_info.find(R"("root":"org/test-model")") != std::string::npos &&
                  model_info.find("nonexistent-q4") == std::string::npos,
              "explicit public model ID is preserved in single-model metadata");
        const std::string m_resp = http_exchange(
            child_port, make_req("GET", "/metrics", "Authorization: Bearer test-only-json-key\r\n"));
        check(m_resp.find("HTTP/1.1 200 OK") != std::string::npos, "json-log q4_serve /metrics 200");
        for (const char* name : {
                 "q4engine_session_prefix_hits_total",
                 "q4engine_session_prefix_tokens_matched_total",
                 "q4engine_session_prefix_evictions_total",
                 "q4engine_session_idle_state_evictions_total",
                 "q4engine_session_idle_page_evictions_total",
                 "q4engine_scheduler_deadline_aging_promotions_total",
                 "q4engine_scheduler_rejected_backpressure_total",
             }) {
            check(m_resp.find(name) != std::string::npos,
                  std::string("live q4_serve /metrics missing ") + name);
        }
        (void)http_exchange(
            child_port,
            make_req("POST", "/v1/completions",
                     "Authorization: Bearer test-only-json-key\r\nX-Request-Id: live-json-1\r\n",
                     R"({"prompt":"SECRET_LIVE_PROMPT_999","max_tokens":3,"stream":false})"));

        check(::kill(pid, SIGTERM) == 0, "stop q4_serve --log-format json child");
        int wstatus = 0;
        const auto exit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        bool exited = false;
        while (std::chrono::steady_clock::now() < exit_deadline) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 20) > 0 && (pfd.revents & POLLIN)) {
                char buf[1024];
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n > 0) child_log.append(buf, static_cast<size_t>(n));
            }
            if (::waitpid(pid, &wstatus, WNOHANG) == pid) {
                exited = true;
                break;
            }
        }
        if (!exited) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &wstatus, 0);
        }
        // Drain remaining output.
        for (;;) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) <= 0 || !(pfd.revents & POLLIN)) break;
            char buf[1024];
            const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
            if (n <= 0) break;
            child_log.append(buf, static_cast<size_t>(n));
        }
        ::close(out_pipe[0]);
        check(exited && WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0,
              "q4_serve --log-format json child exited cleanly");

        const auto child_lines = split_lines(child_log);
        check(child_lines.size() >= 6, "q4_serve emitted >=6 JSONL lines:\n" + child_log);
        for (const auto& ln : child_lines) {
            check(is_valid_json_object(ln), "q4_serve JSONL line valid: " + ln);
        }
        verify_jsonl_python(child_log, "q4_serve --log-format json stdout+stderr");
        check(child_log.find(R"("event":"server_listening")") != std::string::npos,
              "q4_serve JSONL includes server_listening");
        check(child_log.find(R"("dflash_model":"DFlash2")") != std::string::npos &&
                  child_log.find("nonexistent-q4") == std::string::npos,
              "JSON startup logs show draft type without model directories");
        check(child_log.find(R"("event":"server_stopped")") != std::string::npos,
              "q4_serve JSONL includes server_stopped");
        check(child_log.find(R"("req_id":"live-json-1")") != std::string::npos,
              "q4_serve JSONL includes live-json-1 request");
        check(child_log.find("test-only-json-key") == std::string::npos &&
                  child_log.find("SECRET_LIVE_PROMPT_999") == std::string::npos,
              "q4_serve JSONL NEVER leaks API key or prompt:\n" + child_log);
    }
#endif
}

void test_scheduler_metrics_and_concurrent_dry_run() {
    using namespace q4::engine;

    auto make_req = [](std::string_view method, std::string_view path,
                       std::string_view extra_headers = "", std::string_view body = "") {
        std::ostringstream ss;
        ss << method << " " << path << " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
        if (!body.empty()) {
            ss << "Content-Type: application/json\r\nContent-Length: " << body.size() << "\r\n";
        }
        ss << extra_headers << "Connection: close\r\n\r\n" << body;
        return ss.str();
    };

    auto split_lines = [](std::string_view text) -> std::vector<std::string> {
        std::vector<std::string> lines;
        size_t pos = 0;
        while (pos < text.size()) {
            const size_t nl = text.find('\n', pos);
            std::string_view line = nl == std::string_view::npos ? text.substr(pos)
                                                                 : text.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (!line.empty()) lines.emplace_back(line);
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
        return lines;
    };

    auto verify_jsonl_python = [](const std::string& jsonl, const std::string& label) {
        q4::test::ScopedTempFile tmp("q4_schedv2_jsonl");
        tmp.write_all(jsonl);
        tmp.close_fd();
        const std::string cmd =
            std::string("python3 -c \"import json,sys; lines=[l for l in open(sys.argv[1],'r',encoding='utf-8').read().splitlines() if l.strip()]; ") +
            "assert lines; [json.loads(l) for l in lines]; print(len(lines))\" '" +
            tmp.path.string() + "'";
        const CmdResult res = run_cmd(cmd);
        check(res.exit_code == 0,
              label + " failed strict python json.loads: " + res.output + "\nPAYLOAD:\n" + jsonl);
    };

    auto parse_metric_u64 = [](std::string_view body, std::string_view name, uint64_t& out) -> bool {
        const std::string needle = std::string(name) + " ";
        size_t pos = 0;
        while ((pos = body.find(needle, pos)) != std::string_view::npos) {
            if (pos == 0 || body[pos - 1] == '\n') {
                const size_t vstart = pos + needle.size();
                size_t vend = vstart;
                while (vend < body.size() && body[vend] >= '0' && body[vend] <= '9') {
                    ++vend;
                }
                if (vend > vstart && (vend == body.size() || body[vend] == '\n' || body[vend] == '\r')) {
                    out = std::stoull(std::string(body.substr(vstart, vend - vstart)));
                    return true;
                }
            }
            pos += needle.size();
        }
        return false;
    };

    // 1) 使用模拟后端验证全部 5 个调度器与准入控制 Prometheus 计数器。
    {
        struct SchedV2MockBackend final : public IEngineBackend {
            BackendConfig cfg{};
            SchedV2MockBackend() {
                cfg.dry_run = true;
                cfg.model_id = "Qwen4-35B-A3B-FP8";
                cfg.max_kv_pages = 256;
                cfg.max_resident_states = 32;
            }
            const BackendConfig& config() const noexcept override { return cfg; }
            bool is_dry_run() const noexcept override { return true; }
            bool is_ready() const noexcept override { return true; }
            BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
            BackendMetrics metrics() const override {
                BackendMetrics bm{};
                bm.budget = budget();
                bm.session_stats.max_pages = 256;
                bm.session_stats.max_state_slots = 32;
                bm.scheduler_stats.prefill_chunks_throttled_for_decode = 23;
                bm.scheduler_stats.decode_cadence_prefill_deferrals = 31;
                bm.scheduler_stats.short_prefill_fast_lane_hits = 47;
                bm.prefix_coalesce_deferrals = 13;
                bm.kv_watermark_deferrals = 19;
                return bm;
            }
            GenerationSummary generate(const GenerationRequest&, const TokenCallback&) override {
                return GenerationSummary{};
            }
            void reset_session_cache() override {}
        };

        SchedV2MockBackend backend;
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";
        HttpServer server(scfg);
        serve::wire_production_observability(server, backend);
        std::string err;
        check(server.start(&err), "scheduler mock metrics server started: " + err);
        const uint16_t port = server.bound_port();

        const std::string resp = http_exchange(port, make_req("GET", "/metrics"));
        check(resp.find("HTTP/1.1 200 OK") != std::string::npos, "scheduler mock /metrics 200 OK");
        for (const char* expected : {
                 "# HELP q4engine_scheduler_prefill_chunks_throttled_total ",
                 "# TYPE q4engine_scheduler_prefill_chunks_throttled_total counter\n"
                 "q4engine_scheduler_prefill_chunks_throttled_total 23\n",
                 "# HELP q4engine_scheduler_decode_cadence_deferrals_total ",
                 "# TYPE q4engine_scheduler_decode_cadence_deferrals_total counter\n"
                 "q4engine_scheduler_decode_cadence_deferrals_total 31\n",
                 "# HELP q4engine_scheduler_short_prefill_fast_lane_hits_total ",
                 "# TYPE q4engine_scheduler_short_prefill_fast_lane_hits_total counter\n"
                 "q4engine_scheduler_short_prefill_fast_lane_hits_total 47\n",
                 "# HELP q4engine_admission_prefix_coalesce_deferrals_total ",
                 "# TYPE q4engine_admission_prefix_coalesce_deferrals_total counter\n"
                 "q4engine_admission_prefix_coalesce_deferrals_total 13\n",
                 "# HELP q4engine_admission_kv_watermark_deferrals_total ",
                 "# TYPE q4engine_admission_kv_watermark_deferrals_total counter\n"
                 "q4engine_admission_kv_watermark_deferrals_total 19\n",
             }) {
            check(resp.find(expected) != std::string::npos,
                  std::string("missing scheduler or admission metric: ") + expected +
                      "\nBODY:\n" + resp);
        }
        server.stop();
    }

    // 2) Unit test for json_escape_log_into and server_listening JSON escaping (invalid UTF-8 -> \ufffd).
    {
        static constexpr char kBadHost[] = "127.0.0.1\"\\\n\x00\x1f中\xff\xfe";
        static constexpr char kBadCors[] = "https://app.example/\"\\🚀\x80\xc3(";
        const std::string bad_host(kBadHost, sizeof(kBadHost) - 1);
        const std::string bad_cors(kBadCors, sizeof(kBadCors) - 1);

        std::string esc_host;
        json_escape_log_into(esc_host, bad_host);
        check(esc_host.find("\\\"\\\\\\n\\u0000\\u001f中\\ufffd\\ufffd") != std::string::npos,
              "json_escape_log_into escapes control chars and replaces invalid UTF-8: " + esc_host);

        const std::string listening = serve::format_server_listening_json(
            bad_host,
            31004,
            /*dry_run=*/true,
            /*tokenizer_loaded=*/false,
            /*mtp_depth=*/3,
            /*max_batch_size=*/32,
            /*max_connections=*/128,
            /*auth_enabled=*/true,
            bad_cors,
            "2026-12-25T01:00:00.000Z");
        check(listening.find('\n') == std::string::npos && listening.find('\r') == std::string::npos,
              "server_listening JSON is strictly single-line");
        check(is_valid_json_object(listening),
              "server_listening JSON with invalid UTF-8 host/cors is valid JSON: " + listening);
        check(listening.find(R"("event":"server_listening")") != std::string::npos,
              "server_listening JSON has event field");
        check(listening.find(R"("host":"127.0.0.1\"\\\n\u0000\u001f中\ufffd\ufffd")") !=
                  std::string::npos,
              "server_listening JSON uses json_escape_log_into for host: " + listening);
        check(listening.find(R"("cors_origin":"https://app.example/\"\\🚀\ufffd\ufffd(")") !=
                  std::string::npos,
              "server_listening JSON uses json_escape_log_into for cors_origin: " + listening);
        check(listening.find(R"("auth":"bearer")") != std::string::npos,
              "server_listening JSON reports bearer auth");
        verify_jsonl_python(listening + "\n", "format_server_listening_json escaping");

        const std::string listening_disabled = serve::format_server_listening_json(
            "127.0.0.1", 31004, false, true, 0, 16, 64, false, "", "2026-12-25T01:00:00.000Z");
        check(is_valid_json_object(listening_disabled) &&
                  listening_disabled.find(R"("auth":"disabled")") != std::string::npos &&
                  listening_disabled.find(R"("cors_origin":"disabled")") != std::string::npos &&
                  listening_disabled.find(R"("mode":"cuda")") != std::string::npos &&
                  listening_disabled.find(R"("tokenizer":"qwen4-bpe")") != std::string::npos,
              "server_listening JSON disabled/cuda fields exact: " + listening_disabled);
    }

#ifdef Q4_SERVE_BIN
    // Helper to spawn q4_serve with non-blocking pipe drain so concurrent logs never stall.
    struct LiveServeProc {
        pid_t pid = -1;
        int read_fd = -1;
        std::mutex mu;
        std::condition_variable cv;
        std::string output;
        uint16_t port = 0;
        bool eof = false;
        std::thread reader;

        void start_reader() {
            reader = std::thread([this]() {
                char buf[2048];
                while (true) {
                    const ssize_t n = ::read(read_fd, buf, sizeof(buf));
                    if (n > 0) {
                        std::lock_guard<std::mutex> lk(mu);
                        output.append(buf, static_cast<size_t>(n));
                        if (port == 0) {
                            const size_t pos = output.find("\"port\":");
                            if (pos != std::string::npos) {
                                const size_t pstart = pos + 7;
                                const size_t pend = output.find_first_not_of("0123456789", pstart);
                                if (pend != std::string::npos && pend > pstart) {
                                    port = static_cast<uint16_t>(
                                        std::stoul(output.substr(pstart, pend - pstart)));
                                    cv.notify_all();
                                }
                            }
                        }
                    } else if (n == 0) {
                        std::lock_guard<std::mutex> lk(mu);
                        eof = true;
                        cv.notify_all();
                        break;
                    } else if (errno == EINTR) {
                        continue;
                    } else {
                        std::lock_guard<std::mutex> lk(mu);
                        eof = true;
                        cv.notify_all();
                        break;
                    }
                }
            });
        }

        uint16_t wait_for_port(std::chrono::milliseconds timeout) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, timeout, [this]() { return port != 0 || eof; });
            return port;
        }

        int stop_and_collect(std::string& out_logs) {
            if (pid > 0) {
                (void)::kill(pid, SIGTERM);
                int wstatus = 0;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
                bool exited = false;
                while (std::chrono::steady_clock::now() < deadline) {
                    if (::waitpid(pid, &wstatus, WNOHANG) == pid) {
                        exited = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                if (!exited) {
                    ::kill(pid, SIGKILL);
                    ::waitpid(pid, &wstatus, 0);
                }
                if (reader.joinable()) reader.join();
                if (read_fd >= 0) {
                    ::close(read_fd);
                    read_fd = -1;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    out_logs = output;
                }
                pid = -1;
                return (exited && WIFEXITED(wstatus)) ? WEXITSTATUS(wstatus) : -1;
            }
            return -1;
        }
    };

    // 3) Live q4_serve subprocess test with invalid UTF-8 --cors-origin in --log-format json.
    {
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe for invalid-utf8 cors q4_serve");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork for invalid-utf8 cors q4_serve");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* argv_child[] = {
                Q4_SERVE_BIN,
                "--dry-run",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--model",
                "/nonexistent-q4-model-badcors",
                "--cors-origin",
                "https://bad-\xff\xfe.example",
                "--log-format",
                "json",
                nullptr,
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(argv_child));
            _exit(127);
        }
        ::close(out_pipe[1]);
        LiveServeProc proc{};
        proc.pid = pid;
        proc.read_fd = out_pipe[0];
        proc.start_reader();
        const uint16_t bound_port = proc.wait_for_port(std::chrono::seconds(5));
        check(bound_port > 0,
              "invalid-utf8 cors q4_serve bound ephemeral port");
        std::string logs;
        const int rc = proc.stop_and_collect(logs);
        check(rc == 0, "invalid-utf8 cors q4_serve exited cleanly: rc=" + std::to_string(rc));
        check(logs.find(R"("event":"server_listening")") != std::string::npos &&
                  logs.find(R"("cors_origin":"https://bad-\ufffd\ufffd.example")") !=
                      std::string::npos,
              "live q4_serve server_listening replaces invalid UTF-8 cors_origin with \\ufffd:\n" +
                  logs);
        const auto lines = split_lines(logs);
        check(!lines.empty(), "invalid-utf8 cors q4_serve emitted JSONL lines");
        for (const auto& ln : lines) {
            check(is_valid_json_object(ln), "invalid-utf8 cors JSONL valid: " + ln);
        }
        verify_jsonl_python(logs, "live q4_serve invalid UTF-8 cors_origin JSONL");
    }

    // 4) 多客户端纯 CPU 模拟并发请求测试，覆盖调度器参数与 JSON 日志。
    {
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe for concurrent scheduler q4_serve");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork for concurrent scheduler q4_serve");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* argv_child[] = {
                Q4_SERVE_BIN,
                "--dry-run",
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--model",
                "/nonexistent-q4-model-schedv2",
                "--gpu-memory-utilization",
                "0.92",
                "--max-prefill-chunk-with-decode",
                "1024",
                "--decode-steps-per-prefill",
                "2",
                "--log-format",
                "json",
                nullptr,
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(argv_child));
            _exit(127);
        }
        ::close(out_pipe[1]);
        LiveServeProc proc{};
        proc.pid = pid;
        proc.read_fd = out_pipe[0];
        proc.start_reader();

        const uint16_t port = proc.wait_for_port(std::chrono::seconds(5));
        check(port > 0,
              "concurrent scheduler q4_serve bound ephemeral port");

        // Launch 8 concurrent clients (mix of sync/stream completions & chat completions,
        // varied prompt sizes including short and multi-KB prompts).
        constexpr size_t kClients = 8;
        std::vector<std::string> responses(kClients);
        std::vector<std::string> req_ids(kClients);
        std::vector<std::thread> threads;
        threads.reserve(kClients);
        const std::string long_prefix(1600, 'a');

        for (size_t i = 0; i < kClients; ++i) {
            req_ids[i] = "schedv2-client-" + std::to_string(i);
            threads.emplace_back([&, i]() {
                const bool is_chat = (i % 2 == 1);
                const bool is_stream = ((i / 2) % 2 == 1);
                const std::string prompt_payload =
                    (i >= 4 ? long_prefix : std::string("short_prompt_")) +
                    "CONCURRENT_SECRET_PAYLOAD_" + std::to_string(i);
                const std::string hdrs = "X-Request-Id: " + req_ids[i] + "\r\n";
                std::string body;
                if (is_chat) {
                    body = std::string(R"({"model":"Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":")") +
                           prompt_payload + R"("}],"max_tokens":6,"stream":)" +
                           (is_stream ? "true" : "false") + "}";
                    responses[i] = http_exchange(port, make_req("POST", "/v1/chat/completions", hdrs, body));
                } else {
                    body = std::string(R"({"model":"Qwen4-35B-A3B-FP8","prompt":")") +
                           prompt_payload + R"(","max_tokens":6,"stream":)" +
                           (is_stream ? "true" : "false") + "}";
                    responses[i] = http_exchange(port, make_req("POST", "/v1/completions", hdrs, body));
                }
            });
        }
        for (auto& t : threads) t.join();

        for (size_t i = 0; i < kClients; ++i) {
            const bool is_stream = ((i / 2) % 2 == 1);
            const auto& r = responses[i];
            check(r.find("HTTP/1.1 200 OK") != std::string::npos,
                  "concurrent client " + std::to_string(i) + " returned 200 OK: " + r);
            if (is_stream) {
                check(r.find("text/event-stream") != std::string::npos &&
                          r.find("data: {") != std::string::npos &&
                          r.find("data: [DONE]") != std::string::npos,
                      "concurrent streaming client " + std::to_string(i) + " received complete SSE");
            } else {
                check(r.find("\"choices\":[") != std::string::npos &&
                          r.find("\"usage\":{") != std::string::npos,
                      "concurrent sync client " + std::to_string(i) + " received valid response");
            }
        }

        // Scrape live dry-run /metrics and verify all 5 new metrics + auto-sized KV capacity + counters.
        const std::string metrics_resp = http_exchange(port, make_req("GET", "/metrics"));
        check(metrics_resp.find("HTTP/1.1 200 OK") != std::string::npos,
              "live concurrent scheduler /metrics 200 OK");
        for (const char* metric_name : {
                 "q4engine_scheduler_prefill_chunks_throttled_total",
                 "q4engine_scheduler_decode_cadence_deferrals_total",
                 "q4engine_scheduler_short_prefill_fast_lane_hits_total",
                 "q4engine_admission_prefix_coalesce_deferrals_total",
                 "q4engine_admission_kv_watermark_deferrals_total",
             }) {
            const std::string type_line =
                std::string("# TYPE ") + metric_name + " counter\n";
            check(metrics_resp.find(type_line) != std::string::npos,
                  std::string("live q4_serve /metrics missing TYPE counter for ") + metric_name);
            uint64_t val = 0;
            check(parse_metric_u64(metrics_resp, metric_name, val),
                  std::string("live q4_serve /metrics missing numeric value for ") + metric_name);
        }
        uint64_t kv_pages_total = 0;
        check(parse_metric_u64(metrics_resp, "q4engine_kv_pages_total", kv_pages_total) &&
                  kv_pages_total > 1000u,
              "live q4_serve --gpu-memory-utilization 0.92 auto-sized q4engine_kv_pages_total > 1000");
        uint64_t reqs_total = 0;
        check(parse_metric_u64(metrics_resp, "q4engine_requests_total", reqs_total) &&
                  reqs_total >= kClients,
              "live q4_serve q4engine_requests_total >= concurrent clients");
        uint64_t reqs_active = 999;
        check(parse_metric_u64(metrics_resp, "q4engine_requests_active", reqs_active) &&
                  reqs_active == 1u,
              "live q4_serve q4engine_requests_active == 1 (only /metrics scrape itself)");
        uint64_t sched_active = 999;
        uint64_t sched_waiting = 999;
        check(parse_metric_u64(metrics_resp, "q4engine_scheduler_active_requests", sched_active) &&
                  sched_active == 0u,
              "live q4_serve q4engine_scheduler_active_requests == 0 after burst");
        check(parse_metric_u64(metrics_resp, "q4engine_scheduler_waiting_requests", sched_waiting) &&
                  sched_waiting == 0u,
              "live q4_serve q4engine_scheduler_waiting_requests == 0 after burst");
        check(metrics_resp.find("q4engine_dry_run 1\n") != std::string::npos,
              "live q4_serve reports q4engine_dry_run 1");

        std::string child_logs;
        const int rc = proc.stop_and_collect(child_logs);
        check(rc == 0, "concurrent scheduler q4_serve exited cleanly: rc=" + std::to_string(rc));

        const auto log_lines = split_lines(child_logs);
        check(log_lines.size() >= kClients + 3,
              "concurrent scheduler q4_serve emitted >=11 JSONL lines, got " +
                  std::to_string(log_lines.size()));
        for (const auto& ln : log_lines) {
            check(is_valid_json_object(ln), "concurrent scheduler JSONL line valid: " + ln);
        }
        verify_jsonl_python(child_logs, "concurrent scheduler q4_serve JSONL");
        check(child_logs.find(R"("event":"server_listening")") != std::string::npos &&
                  child_logs.find(R"("event":"server_stopping")") != std::string::npos &&
                  child_logs.find(R"("event":"server_stopped")") != std::string::npos,
              "concurrent scheduler JSONL contains full lifecycle events");
        for (const auto& rid : req_ids) {
            check(child_logs.find(std::string(R"("req_id":")") + rid + "\"") != std::string::npos,
                  "concurrent scheduler JSONL recorded req_id " + rid);
        }
        check(child_logs.find("CONCURRENT_SECRET_PAYLOAD_") == std::string::npos,
              "concurrent scheduler JSONL NEVER leaks prompt content");
    }
#endif
}

void test_mixed_batch_cli_flags_and_metrics() {
    using namespace q4::engine;

    auto make_req = [](std::string_view method, std::string_view path) {
        std::ostringstream ss;
        ss << method << " " << path << " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        return ss.str();
    };

    auto count_occurrences = [](std::string_view haystack, std::string_view needle) -> size_t {
        size_t count = 0;
        size_t pos = 0;
        while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
            ++count;
            pos += needle.size();
        }
        return count;
    };

    auto count_sample_lines = [](std::string_view body, std::string_view metric_name) -> size_t {
        size_t count = 0;
        size_t pos = 0;
        while (pos < body.size()) {
            const size_t nl = body.find('\n', pos);
            const std::string_view line =
                (nl == std::string_view::npos) ? body.substr(pos) : body.substr(pos, nl - pos);
            if (line.size() > metric_name.size() &&
                line.compare(0, metric_name.size(), metric_name) == 0 &&
                line[metric_name.size()] == ' ') {
                ++count;
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
        return count;
    };

    auto check_mixed_batch_metrics_once = [&](const std::string& resp, const std::string& label,
                                         bool check_values) {
        check(resp.find("HTTP/1.1 200 OK") != std::string::npos, label + " /metrics 200 OK");
        const struct {
            const char* name;
            const char* type;
            const char* expected_line;
        } kMetrics[] = {
            {"q4engine_mixed_batch_steps_total", "counter",
             "q4engine_mixed_batch_steps_total 11\n"},
            {"q4engine_mixed_batch_decode_tokens_total", "counter",
             "q4engine_mixed_batch_decode_tokens_total 29\n"},
            {"q4engine_mixed_batch_prefill_tokens_total", "counter",
             "q4engine_mixed_batch_prefill_tokens_total 512\n"},
            {"q4engine_kv_pages_reclaimable_idle", "gauge",
             "q4engine_kv_pages_reclaimable_idle 17\n"},
            {"q4engine_tree_mtp_steps_total", "counter",
             "q4engine_tree_mtp_steps_total 43\n"},
            {"q4engine_tree_mtp_branch_b_wins_total", "counter",
             "q4engine_tree_mtp_branch_b_wins_total 13\n"},
            {"q4engine_spec_tool_hits_total", "counter",
             "q4engine_spec_tool_hits_total 7\n"},
            {"q4engine_mixed_mtp_steps_total", "counter",
             "q4engine_mixed_mtp_steps_total 5\n"},
        };
        for (const auto& m : kMetrics) {
            const std::string help_prefix = std::string("# HELP ") + m.name + " ";
            const std::string type_line = std::string("# TYPE ") + m.name + " " + m.type + "\n";
            check(count_occurrences(resp, help_prefix) == 1u,
                  label + " HELP appears exactly once for " + m.name);
            check(count_occurrences(resp, type_line) == 1u,
                  label + " TYPE appears exactly once for " + m.name);
            check(count_sample_lines(resp, m.name) == 1u,
                  label + " sample line appears exactly once for " + m.name);
            if (check_values) {
                check(resp.find(m.expected_line) != std::string::npos,
                      label + " expected value line missing: " + m.expected_line);
            }
        }
    };

    // 1) Verify both wire_production_observability and wire_serve_handlers emit the 4 metrics once.
    {
        struct MixedBatchMockBackend final : public IEngineBackend {
            BackendConfig cfg{};
            MixedBatchMockBackend() {
                cfg.dry_run = true;
                cfg.model_id = "Qwen4-35B-A3B-FP8";
                cfg.max_kv_pages = 256;
                cfg.max_resident_states = 32;
            }
            const BackendConfig& config() const noexcept override { return cfg; }
            bool is_dry_run() const noexcept override { return true; }
            bool is_ready() const noexcept override { return true; }
            BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
            BackendMetrics metrics() const override {
                BackendMetrics bm{};
                bm.budget = budget();
                bm.session_stats.max_pages = 256;
                bm.session_stats.max_state_slots = 32;
                bm.session_capacity.max_pages = 256;
                bm.session_capacity.reclaimable_idle_pages = 17;
                bm.mixed_batch_steps_total = 11;
                bm.mixed_batch_decode_tokens_total = 29;
                bm.mixed_batch_prefill_tokens_total = 512;
                bm.tree_mtp_steps_total = 43;
                bm.tree_mtp_branch_b_wins_total = 13;
                bm.spec_tool_hits_total = 7;
                bm.mixed_mtp_steps_total = 5;
                return bm;
            }
            GenerationSummary generate(const GenerationRequest&, const TokenCallback&) override {
                return GenerationSummary{};
            }
            void reset_session_cache() override {}
        };

        MixedBatchMockBackend backend;
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";

        {
            HttpServer server(scfg);
            wire_serve_handlers(server, backend);
            std::string err;
            check(server.start(&err), "mixed batch wire_serve_handlers server started: " + err);
            const std::string resp = http_exchange(server.bound_port(), make_req("GET", "/metrics"));
            check_mixed_batch_metrics_once(resp, "wire_serve_handlers", true);
            server.stop();
        }
        {
            HttpServer server(scfg);
            wire_serve_handlers(server, backend);
            serve::wire_production_observability(server, backend);
            std::string err;
            check(server.start(&err), "mixed batch wire_production_observability server started: " + err);
            const std::string resp = http_exchange(server.bound_port(), make_req("GET", "/metrics"));
            check_mixed_batch_metrics_once(resp, "wire_production_observability", true);
            server.stop();
        }
    }

    // 2) 验证 format_server_listening_json 包含全部混合批处理及小批量 MTP/投机解码字段。
    {
        const std::string listening = serve::format_server_listening_json(
            "127.0.0.1", 31004, true, false, 3, 32, 128, false, "*",
            "2026-12-25T02:00:00.000Z", false, 2048, 4, false, false, true, false);
        check(is_valid_json_object(listening),
              "mixed batch format_server_listening_json is valid JSON: " + listening);
        check(listening.find(R"("enable_mixed_batch":false)") != std::string::npos &&
                  listening.find(R"("max_prefill_chunk":2048)") != std::string::npos &&
                  listening.find(R"("decode_grace_steps":4)") != std::string::npos &&
                  listening.find(R"("prewarm_small_graphs":false)") != std::string::npos &&
                  listening.find(R"("enable_tree_mtp":false)") != std::string::npos &&
                  listening.find(R"("enable_mixed_mtp":true)") != std::string::npos &&
                  listening.find(R"("enable_tool_spec":false)") != std::string::npos,
              "mixed batch format_server_listening_json encodes all 7 flags: " + listening);
    }

#ifdef Q4_SERVE_BIN
    // 3) 命令行 --help 与参数校验测试：覆盖混合批处理及小批量 MTP/投机解码选项。
    {
        const auto h = run_cmd(std::string(Q4_SERVE_BIN) + " --help");
        check(h.exit_code == 0, "q4_serve --help exits 0 for mixed batch flags");
        for (const char* flag : {
                 "--enable-mixed-batch",
                 "--disable-mixed-batch",
                 "--enable-tree-mtp",
                 "--disable-tree-mtp",
                 "--enable-mixed-mtp",
                 "--disable-mixed-mtp",
                 "--enable-tool-spec",
                 "--disable-tool-spec",
                 "--max-prefill-chunk",
                 "--decode-grace-steps",
                 "--prewarm-graphs",
                 "--no-prewarm-graphs",
             }) {
            check(h.output.find(flag) != std::string::npos,
                  std::string("q4_serve --help documents ") + flag);
        }

        const auto bad_chunk0 = run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --max-prefill-chunk 0");
        check(bad_chunk0.exit_code == 2,
              "q4_serve rejects --max-prefill-chunk 0 with exit 2");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --max-prefill-chunk -1").exit_code == 2,
              "q4_serve rejects negative --max-prefill-chunk");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --decode-grace-steps abc").exit_code == 2,
              "q4_serve rejects non-integer --decode-grace-steps");
    }

    // 4) Live dry-run subprocess checks flag parsing, JSON startup log, and /metrics deduplication.
    {
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe() for mixed batch json q4_serve");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for mixed batch json q4_serve");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* args[] = {
                Q4_SERVE_BIN, "--dry-run", "--host", "127.0.0.1", "--port", "0",
                "--model", "/nonexistent-q4-model-mixed",
                "--disable-mixed-batch",
                "--enable-mixed-batch",
                "--disable-tree-mtp",
                "--enable-tree-mtp",
                "--disable-mixed-mtp",
                "--disable-tool-spec",
                "--enable-tool-spec",
                "--max-prefill-chunk", "2048",
                "--decode-grace-steps", "4",
                "--no-prewarm-graphs",
                "--log-format", "json",
                nullptr
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(args));
            ::_exit(127);
        }
        ::close(out_pipe[1]);
        std::string captured;
        uint16_t bound_port = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        char buf[1024];
        while (std::chrono::steady_clock::now() < deadline && bound_port == 0) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN)) {
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                captured.append(buf, static_cast<size_t>(n));
                const size_t pos = captured.find("\"port\":");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + 7;
                    const size_t pend = captured.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        bound_port = static_cast<uint16_t>(
                            std::stoul(captured.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(bound_port > 0,
              "mixed batch json q4_serve bound ephemeral port");
        check(captured.find(R"("enable_mixed_batch":true)") != std::string::npos &&
                  captured.find(R"("max_prefill_chunk":2048)") != std::string::npos &&
                  captured.find(R"("decode_grace_steps":4)") != std::string::npos &&
                  captured.find(R"("prewarm_small_graphs":false)") != std::string::npos &&
                  captured.find(R"("enable_tree_mtp":true)") != std::string::npos &&
                  captured.find(R"("enable_mixed_mtp":false)") != std::string::npos &&
                  captured.find(R"("enable_tool_spec":true)") != std::string::npos,
              "mixed batch json server_listening reports parsed flags:\n" + captured);
        const std::string metrics_resp = http_exchange(bound_port, make_req("GET", "/metrics"));
        check_mixed_batch_metrics_once(metrics_resp, "live q4_serve", false);
        ::kill(pid, SIGTERM);
        int st = 0;
        ::waitpid(pid, &st, 0);
        ::close(out_pipe[0]);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0,
              "mixed batch json q4_serve exited cleanly on SIGTERM");
    }

    // 5) Live dry-run subprocess with --disable-mixed-batch and --prewarm-graphs (text startup log).
    {
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe() for mixed batch text q4_serve");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for mixed batch text q4_serve");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* args[] = {
                Q4_SERVE_BIN, "--dry-run", "--host", "127.0.0.1", "--port", "0",
                "--model", "/nonexistent-q4-model-mixed-text",
                "--disable-mixed-batch",
                "--disable-tree-mtp",
                "--disable-mixed-mtp",
                "--enable-mixed-mtp",
                "--disable-tool-spec",
                "--max-prefill-chunk", "1024",
                "--decode-grace-steps", "0",
                "--prewarm-graphs",
                nullptr
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(args));
            ::_exit(127);
        }
        ::close(out_pipe[1]);
        std::string captured;
        uint16_t bound_port = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        char buf[1024];
        while (std::chrono::steady_clock::now() < deadline && bound_port == 0) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN)) {
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                captured.append(buf, static_cast<size_t>(n));
                const size_t pos = captured.find("http://127.0.0.1:");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + std::strlen("http://127.0.0.1:");
                    const size_t pend = captured.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        bound_port = static_cast<uint16_t>(
                            std::stoul(captured.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(bound_port > 0,
              "mixed batch text q4_serve bound ephemeral port");
        check(captured.find("mixed_batch=0") != std::string::npos &&
                  captured.find("tree_mtp=0") != std::string::npos &&
                  captured.find("mixed_mtp=1") != std::string::npos &&
                  captured.find("tool_spec=0") != std::string::npos &&
                  captured.find("pf_chunk=1024") != std::string::npos &&
                  captured.find("dec_grace=0") != std::string::npos &&
                  captured.find("prewarm_graphs=1") != std::string::npos,
              "mixed batch text startup log reports parsed flags:\n" + captured);
        ::kill(pid, SIGTERM);
        int st = 0;
        ::waitpid(pid, &st, 0);
        ::close(out_pipe[0]);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0,
              "mixed batch text q4_serve exited cleanly on SIGTERM");
    }
#endif
}

void test_profile_stages_and_batch64_cli() {
    using namespace q4::engine;

#ifdef Q4_BENCH_BIN
    // 1) q4_bench --help documents --profile-stages.
    {
        const auto h = run_cmd(std::string(Q4_BENCH_BIN) + " --help");
        check(h.exit_code == 0, "q4_bench --help exits 0 for --profile-stages check");
        check(h.output.find("--profile-stages") != std::string::npos,
              "q4_bench --help documents --profile-stages");
    }

    // 2) q4_bench --dry-run --mode decode --batches 1,32,64 --profile-stages --json.
    {
        const auto r = run_cmd(std::string(Q4_BENCH_BIN) +
                               " --dry-run --mode decode --batches 1,32,64 --decode-steps 4"
                               " --profile-stages --json");
        check(r.exit_code == 0,
              "q4_bench --dry-run --mode decode --batches 1,32,64 --profile-stages --json exits 0");
        check(is_valid_json_object(r.output),
              "q4_bench --profile-stages --json emits valid JSON: " + r.output);
        check(r.output.find("\"stage_profiles\":[]") != std::string::npos,
              "q4_bench --dry-run --profile-stages --json includes stage_profiles");
        check(r.output.find("\"batch_size\":1") != std::string::npos &&
                  r.output.find("\"batch_size\":32") != std::string::npos &&
                  r.output.find("\"batch_size\":64") != std::string::npos,
              "q4_bench --batches 1,32,64 includes B=1,32,64");
    }

    // 3) q4_bench --dry-run --mode decode --batches 1,32,64 --profile-stages (text mode).
    {
        const auto r = run_cmd(std::string(Q4_BENCH_BIN) +
                               " --dry-run --mode decode --batches 1,32,64 --decode-steps 4"
                               " --profile-stages");
        check(r.exit_code == 0,
              "q4_bench --dry-run --mode decode --batches 1,32,64 --profile-stages text exits 0");
        check(r.output.find("B=64") != std::string::npos,
              "q4_bench text mode includes B=64");
        check(r.output.find("Stage Profiles:") != std::string::npos,
              "q4_bench text mode notes Stage Profiles section");
    }

    // 4) Without --profile-stages, the B<=32 report omits stage profiles and unused buckets.
    {
        const auto r = run_cmd(std::string(Q4_BENCH_BIN) +
                               " --dry-run --mode decode --batches 1,32 --decode-steps 4"
                               " --model /nonexistent-q4-decode --prompt-len 73 --json");
        check(r.exit_code == 0, "q4_bench default decode B=1,32 --json exits 0");
        check(is_valid_json_object(r.output), "q4_bench default decode JSON valid");
        check(r.output.find(R"("model":"/nonexistent-q4-decode")") != std::string::npos &&
                  r.output.find(R"("prompt_len":73)") != std::string::npos,
              "decode report includes model and prompt length for comparisons");
        check(r.output.find("\"stage_profiles\"") == std::string::npos,
              "q4_bench omits stage_profiles when --profile-stages not passed");
        check(r.output.find("\"5\":") == std::string::npos &&
                  r.output.find("\"7\":") == std::string::npos,
              "q4_bench omits unused compact buckets");
        check(r.output.find("\"64\":") == std::string::npos,
              "q4_bench omits bucket 64 in cuda_graph_bucket_hits when B<=32");
    }

    // 5) q4_bench --dry-run --mode mtp-real --profile-stages --json (using non-existent model for byte fallback).
    {
        const auto r = run_cmd(std::string(Q4_BENCH_BIN) +
                               " --dry-run --mode mtp-real --model /nonexistent-q4-model-prof"
                               " --batches 1 --decode-steps 4 --profile-stages --json");
        check(r.exit_code == 0,
              "q4_bench --dry-run --mode mtp-real --profile-stages --json exits 0");
        check(is_valid_json_object(r.output),
              "q4_bench mtp-real --profile-stages --json valid JSON");
        check(r.output.find(R"("model":"/nonexistent-q4-model-prof")") != std::string::npos,
              "mtp-real identifies the target model");
        check(r.output.find("\"stage_profiles\":[]") != std::string::npos,
              "q4_bench mtp-real --dry-run --profile-stages --json includes stage_profiles");
        check(r.output.find("\"ar\":{") != std::string::npos &&
                  r.output.find("\"spec\":{") != std::string::npos &&
                  r.output.find("\"decode_output_tokens\":3,\"mean_decode_ms\":8.970") != std::string::npos,
              "mtp-real reports both phases and models three AR intervals after TTFT");

        const auto one = run_cmd(std::string(Q4_BENCH_BIN) +
                                 " --dry-run --mode dflash-real --model /nonexistent-q4-model-prof"
                                 " --dflash-model /nonexistent-draft --batches 1 --decode-steps 1 --top-k 1 --json");
        check(one.exit_code == 0 && is_valid_json_object(one.output) &&
                  one.output.find("\"requested_mode\":\"dflash-real\"") != std::string::npos &&
                  one.output.find("\"all_exact_match\":true") != std::string::npos &&
                  one.output.find("\"decode_output_tokens\":0,\"mean_decode_ms\":0.000,"
                                  "\"decode_tok_s_per_request\":0.000") != std::string::npos &&
                  one.output.find("\"decode_speedup\":0.000") != std::string::npos,
              "dflash-real first token alone has no decode time or throughput");
        // The dry-run sampler with top_k=1 always emits ID 1 (01 00 00 00).
        check(one.output.find(R"("output_ids_fnv1a64":["ad2aca7747985764"])") != std::string::npos,
              "dflash-real hashes the first emitted token even with no decode intervals");
        check(one.output.find("\"repeat_index\"") == std::string::npos &&
                  one.output.find("\"seed\"") == std::string::npos,
              "default dflash-real omits optional repeat and seed metadata");
        const std::string dry = std::string(Q4_BENCH_BIN) +
                                " --dry-run --model /nonexistent-q4-model-prof --batches 2";
        const auto fixed = run_cmd(dry + " --mode mtp-real --decode-steps 3 --top-k 1 --json");
        check(fixed.output.find("\"requested_mode\":\"mtp-real\"") != std::string::npos,
              "mtp-real distinguishes the requested mode from the shared JSON format");
        const std::string hashes = R"("output_ids_fnv1a64":["de24483a76fbb974","de24483a76fbb974"])";
        const auto ar_hash = fixed.output.find(hashes);
        const auto spec_hash = fixed.output.rfind(hashes);
        check(fixed.exit_code == 0 && is_valid_json_object(fixed.output) &&
                  fixed.output.find("\"ar\":{") < ar_hash && ar_hash < fixed.output.find("\"spec\":{") &&
                  fixed.output.find("\"spec\":{") < spec_hash && spec_hash != std::string::npos,
              "mtp-real hashes all three output IDs for each lane in both phases");
        const auto muse = run_cmd(dry + " --mode muse --prompt-preset real --dflash-model /nonexistent-draft"
                                        " --decode-steps 3 --temperature 0.7 --top-k 1 --json");
        const auto muse_hashes = [&](const std::string& section) {
            const auto start = muse.output.find(section);
            const auto pos = muse.output.find(R"("output_ids_fnv1a64":[)", start);
            if (pos >= muse.output.find('}', start)) return std::string{};
            return muse.output.substr(pos, muse.output.find(']', pos) - pos + 1);
        };
        const auto muse_ar = muse_hashes(R"("ar_decode_sweep":[)");
        check(muse.exit_code == 0 && is_valid_json_object(muse.output) &&
                  muse.output.find(R"("prompt_preset":"real")") != std::string::npos &&
                  muse_ar.size() == hashes.size() && muse_ar != hashes &&
                  muse_ar == muse_hashes(R"("sampling":"greedy")") &&
                  hashes == muse_hashes(R"("sampling":"stoch")"),
              "Muse reports matching AR and greedy hashes and separate stochastic hashes per lane");
        const auto repeated = run_cmd(dry + " --mode mtp-real --decode-steps 3 --seed 0"
                                           " --warmup 3 --repeat 2 --profile-stages --json");
        const auto first = repeated.output.find("\"repeat_index\":0");
        const auto second = repeated.output.find("\"repeat_index\":1");
        check(repeated.exit_code == 0 && is_valid_json_object(repeated.output) &&
                  repeated.output.find("\"seed\":0") != std::string::npos &&
                  repeated.output.find("\"repeat\":2") != std::string::npos &&
                  repeated.output.find("\"warmup_waves_per_plan_per_phase\":3") != std::string::npos &&
                  repeated.output.find("\"timed_waves_per_plan_per_phase\":2") != std::string::npos &&
                  first < second && second != std::string::npos &&
                  repeated.output.find("\"repeat_index\"", second + 1) == std::string::npos &&
                  repeated.output.find("\"all_exact_match\":true") != std::string::npos,
              "seeded mixed batch records two consecutive exact waves");
        const auto zero = run_cmd(dry + " --mode mtp-real --warmup 0 --decode-steps 1 --json");
        check(zero.exit_code == 0 && is_valid_json_object(zero.output) &&
                  zero.output.find("\"warmup_waves_per_plan_per_phase\":0") != std::string::npos &&
                  zero.output.find("\"timed_waves_per_plan_per_phase\":1") != std::string::npos,
              "zero warmup disables only the per-plan warmup");
        const std::string mixed = dry + " --mixed-temperature --dflash-model /nonexistent-draft";
        const auto lanes = run_cmd(mixed + " --mode dflash-real --temperature 0.7 --batches 3,8"
                                           " --decode-steps 3 --seed 42 --warmup 1 --repeat 2 --json");
        check(lanes.exit_code == 0 && is_valid_json_object(lanes.output) &&
                  lanes.output.find("\"mixed_temperature\":true") != std::string::npos &&
                  repeated.output.find("\"greedy_total_seqs\"") == std::string::npos,
              "only mixed-temperature waves report greedy lane counts");
        for (const int greedy : {2, 4}) {
            const std::string counts = "\"greedy_exact_match_seqs\":" + std::to_string(greedy) +
                                       ",\"greedy_total_seqs\":" + std::to_string(greedy);
            check(lanes.output.find(counts) < lanes.output.rfind(counts),
                  "both mixed-temperature repeats match all even lanes: " + counts);
        }
        for (const char* bad : {"--mode mtp-real --temperature 1",
                                "--mode dflash-real --temperature 0",
                                "--mode dflash-real --temperature 1 --batches 4,1"}) {
            check(run_cmd(mixed + " " + bad).exit_code == 2,
                  std::string("mixed-temperature rejects ") + bad);
        }
        for (const char* bad : {"--seed -1", "--seed 9223372036854775807",
                                "--seed 9223372036854775808", "--repeat 0", "--repeat -1",
                                "--warmup -1", "--warmup 1001", "--repeat 1001",
                                "--repeat 18446744073709551616"}) {
            check(run_cmd(dry + " --mode mtp-real " + bad).exit_code == 2,
                  std::string("mtp-real rejects invalid option ") + bad);
        }
        check(run_cmd(dry + " --mode decode --seed 0").exit_code == 2 &&
                  run_cmd(dry + " --mode decode --warmup 1").exit_code == 2 &&
                  run_cmd(dry + " --mode cold --repeat 1").exit_code == 2,
              "unrelated modes reject seed and repeat");
    }
#endif

#ifdef Q4_SERVE_BIN
    auto make_req = [](std::string_view method, std::string_view path) {
        std::ostringstream ss;
        ss << method << " " << path << " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        return ss.str();
    };
    auto parse_metric_u64 = [](std::string_view body, std::string_view name, uint64_t& out) -> bool {
        size_t pos = 0;
        while (pos < body.size()) {
            const size_t nl = body.find('\n', pos);
            const std::string_view line =
                (nl == std::string_view::npos) ? body.substr(pos) : body.substr(pos, nl - pos);
            if (line.size() > name.size() + 1 &&
                line.compare(0, name.size(), name) == 0 &&
                line[name.size()] == ' ') {
                const std::string val_str(line.substr(name.size() + 1));
                char* end = nullptr;
                errno = 0;
                const unsigned long long v = std::strtoull(val_str.c_str(), &end, 10);
                if (errno == 0 && end != val_str.c_str()) {
                    out = static_cast<uint64_t>(v);
                    return true;
                }
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 1;
        }
        return false;
    };

    // 6) q4_serve --dry-run --max-batch-size 64 auto-sizes resident states >= 66 and validates cleanly.
    {
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe() for batch64 q4_serve");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for batch64 q4_serve");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* args[] = {
                Q4_SERVE_BIN, "--dry-run", "--host", "127.0.0.1", "--port", "0",
                "--model", "/nonexistent-q4-model-b64",
                "--max-batch-size", "64",
                nullptr
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(args));
            ::_exit(127);
        }
        ::close(out_pipe[1]);
        std::string captured;
        uint16_t bound_port = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        char buf[1024];
        while (std::chrono::steady_clock::now() < deadline && bound_port == 0) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN)) {
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                captured.append(buf, static_cast<size_t>(n));
                const size_t pos = captured.find("http://127.0.0.1:");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + std::strlen("http://127.0.0.1:");
                    const size_t pend = captured.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        bound_port = static_cast<uint16_t>(
                            std::stoul(captured.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(bound_port > 0,
              "batch64 q4_serve bound ephemeral port");
        check(captured.find("max_batch_size=64") != std::string::npos,
              "batch64 q4_serve startup log reports max_batch_size=64");
        const std::string health_resp = http_exchange(bound_port, make_req("GET", "/health"));
        check(health_resp.find("200 OK") != std::string::npos &&
                  health_resp.find("\"ready\":true") != std::string::npos,
              "batch64 q4_serve /health ready=true");
        const std::string metrics_resp = http_exchange(bound_port, make_req("GET", "/metrics"));
        check(metrics_resp.find("HTTP/1.1 200 OK") != std::string::npos,
              "batch64 q4_serve /metrics 200 OK");
        uint64_t resident_states_total = 0;
        check(parse_metric_u64(metrics_resp, "q4engine_resident_states_total",
                               resident_states_total) &&
                  resident_states_total >= 66u,
              "batch64 q4_serve auto-sized q4engine_resident_states_total >= 66, got " +
                  std::to_string(resident_states_total));
        ::kill(pid, SIGTERM);
        int st = 0;
        ::waitpid(pid, &st, 0);
        ::close(out_pipe[0]);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0,
              "batch64 q4_serve exited cleanly on SIGTERM");
    }

    // 7) q4_serve --dry-run --max-batch-size 64 --max-resident-states 80 honors explicit override.
    {
        int out_pipe[2]{-1, -1};
        check(::pipe(out_pipe) == 0, "pipe() for batch64 explicit-states q4_serve");
        const pid_t pid = ::fork();
        check(pid >= 0, "fork() for batch64 explicit-states q4_serve");
        if (pid == 0) {
            ::close(out_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(out_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            const char* args[] = {
                Q4_SERVE_BIN, "--dry-run", "--host", "127.0.0.1", "--port", "0",
                "--model", "/nonexistent-q4-model-b64-exp",
                "--max-batch-size", "64",
                "--max-resident-states", "80",
                nullptr
            };
            ::execv(Q4_SERVE_BIN, const_cast<char* const*>(args));
            ::_exit(127);
        }
        ::close(out_pipe[1]);
        std::string captured;
        uint16_t bound_port = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        char buf[1024];
        while (std::chrono::steady_clock::now() < deadline && bound_port == 0) {
            pollfd pfd{};
            pfd.fd = out_pipe[0];
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 50) > 0 && (pfd.revents & POLLIN)) {
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                captured.append(buf, static_cast<size_t>(n));
                const size_t pos = captured.find("http://127.0.0.1:");
                if (pos != std::string::npos) {
                    const size_t pstart = pos + std::strlen("http://127.0.0.1:");
                    const size_t pend = captured.find_first_not_of("0123456789", pstart);
                    if (pend != std::string::npos && pend > pstart) {
                        bound_port = static_cast<uint16_t>(
                            std::stoul(captured.substr(pstart, pend - pstart)));
                    }
                }
            }
        }
        check(bound_port > 0,
              "batch64 explicit-states q4_serve bound ephemeral port");
        const std::string metrics_resp = http_exchange(bound_port, make_req("GET", "/metrics"));
        uint64_t resident_states_total = 0;
        check(parse_metric_u64(metrics_resp, "q4engine_resident_states_total",
                               resident_states_total) &&
                  resident_states_total == 80u,
              "batch64 explicit-states q4_serve honors --max-resident-states 80, got " +
                  std::to_string(resident_states_total));
        ::kill(pid, SIGTERM);
        int st = 0;
        ::waitpid(pid, &st, 0);
        ::close(out_pipe[0]);
        check(WIFEXITED(st) && WEXITSTATUS(st) == 0,
              "batch64 explicit-states q4_serve exited cleanly on SIGTERM");
    }
#endif
}

void test_http_keep_alive_and_reuse() {
    using namespace q4::engine;
    // 1. Pure helper checks for should_keep_alive_http.
    HttpServerConfig cfg{};
    cfg.enable_keep_alive = true;
    cfg.keep_alive_max_requests = 3;
    HttpRequest r11{};
    r11.version = "HTTP/1.1";
    check(should_keep_alive_http(r11, cfg, 1, false), "HTTP/1.1 without Connection: close keeps alive");
    check(should_keep_alive_http(r11, cfg, 2, false), "HTTP/1.1 below max keeps alive");
    check(!should_keep_alive_http(r11, cfg, 3, false), "HTTP/1.1 at max closes");
    check(!should_keep_alive_http(r11, cfg, 1, true), "shutting_down closes");
    r11.headers["connection"] = "Close";
    check(!should_keep_alive_http(r11, cfg, 1, false), "Connection: Close disables keep-alive");
    HttpRequest r10{};
    r10.version = "HTTP/1.0";
    check(!should_keep_alive_http(r10, cfg, 1, false), "HTTP/1.0 does not keep alive by default");
    cfg.enable_keep_alive = false;
    r11.headers.clear();
    check(!should_keep_alive_http(r11, cfg, 1, false), "enable_keep_alive=false disables keep-alive");

    // 2. format_http_response emits Connection: keep-alive + Keep-Alive when requested.
    HttpResponse kr{};
    kr.body = "{}";
    kr.keep_alive = true;
    kr.keep_alive_timeout_seconds = 5;
    kr.keep_alive_max_requests = 99;
    const std::string kwire = format_http_response(kr);
    check(kwire.find("Connection: keep-alive\r\n") != std::string::npos &&
              kwire.find("Keep-Alive: timeout=5, max=99\r\n") != std::string::npos,
          "format_http_response emits keep-alive headers");
    kr.keep_alive = false;
    check(format_http_response(kr).find("Connection: close\r\n") != std::string::npos,
          "format_http_response defaults to Connection: close");

    // 3. Live loopback socket: 3 sequential HTTP/1.1 requests over ONE single TCP fd.
    HttpServerConfig scfg{};
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0;
    scfg.enable_keep_alive = true;
    scfg.keep_alive_timeout_ms = 2000;
    scfg.keep_alive_max_requests = 5;
    HttpServer srv(scfg);
    std::string err;
    check(srv.start(&err), "keep-alive test server started: " + err);
    const uint16_t port = srv.bound_port();
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    check(fd >= 0, "keep-alive client socket created");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    check(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
          "keep-alive client connected");

    auto read_one_http = [&](std::string& rx) -> std::string {
        char buf[2048];
        for (;;) {
            const size_t hend = rx.find("\r\n\r\n");
            if (hend != std::string::npos) {
                const std::string_view head(rx.data(), hend);
                size_t cl = 0;
                const size_t cl_pos = head.find("Content-Length: ");
                if (cl_pos != std::string_view::npos) {
                    const size_t start = cl_pos + 16;
                    const size_t end = head.find("\r\n", start);
                    cl = std::stoul(std::string(head.substr(start, end - start)));
                }
                const size_t total = hend + 4 + cl;
                if (rx.size() >= total) {
                    std::string out = rx.substr(0, total);
                    rx.erase(0, total);
                    return out;
                }
            }
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return {};
            rx.append(buf, static_cast<size_t>(n));
        }
    };

    std::string rx;
    const std::string req1 = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    check(::send(fd, req1.data(), req1.size(), 0) == static_cast<ssize_t>(req1.size()), "send req1");
    const std::string resp1 = read_one_http(rx);
    check(resp1.find("200 OK") != std::string::npos &&
              resp1.find("Connection: keep-alive\r\n") != std::string::npos,
          "req1 returns 200 OK with Connection: keep-alive");

    const std::string req2 = "GET /ping HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    check(::send(fd, req2.data(), req2.size(), 0) == static_cast<ssize_t>(req2.size()), "send req2");
    const std::string resp2 = read_one_http(rx);
    check(resp2.find("200 OK") != std::string::npos &&
              resp2.find("Connection: keep-alive\r\n") != std::string::npos,
          "req2 reuses same fd and returns 200 OK with Connection: keep-alive");

    const std::string req3 =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    check(::send(fd, req3.data(), req3.size(), 0) == static_cast<ssize_t>(req3.size()), "send req3");
    const std::string resp3 = read_one_http(rx);
    check(resp3.find("200 OK") != std::string::npos &&
              resp3.find("Connection: close\r\n") != std::string::npos,
          "req3 honors Connection: close");

    char eof_buf[16];
    check(::recv(fd, eof_buf, sizeof(eof_buf), 0) == 0, "server closed fd after Connection: close");
    ::close(fd);
    srv.stop();
}

void test_kv_tier_wiring_and_metrics() {
    using namespace q4::engine;

    {
        constexpr const char* name = "Q4_KV_MODEL_REVISION";
        const char* previous = std::getenv(name);
        const std::string saved = previous ? previous : "";
        kv_tier::KvTierConfig cfg{};
        cfg.model_revision = "original";
        ::setenv(name, "", 1);
        apply_kv_model_revision_from_env(cfg);
        check(cfg.model_revision == "original", "empty KV model revision leaves config intact");
        ::setenv(name, "revision-2", 1);
        apply_kv_model_revision_from_env(cfg);
        check(cfg.model_revision == "revision-2", "KV model revision is read from the environment");
        if (previous) ::setenv(name, saved.c_str(), 1);
        else ::unsetenv(name);
    }

    // 1. Default BackendConfig::kv_tier is disabled, L3 local SSD off, L4 bandwidth = 100 MB/s.
    {
        BackendConfig defaults{};
        check(!defaults.kv_tier.enabled(), "default kv_tier is disabled");
        check(defaults.kv_tier.l2_capacity_gb == 0.0, "default l2_capacity_gb == 0.0");
        check(defaults.kv_tier.l2_staging_mb == 256u, "default l2_staging_mb == 256");
        check(defaults.kv_tier.l2_write_through, "default l2_write_through == true");
        check(!defaults.kv_tier.enable_l3_local_ssd, "default enable_l3_local_ssd == false");
        check(defaults.kv_tier.l4_endpoint.empty(), "default l4_endpoint is empty");
        check(defaults.kv_tier.l4_bandwidth_mbps == 100.0, "default l4_bandwidth_mbps == 100.0");

        DryRunBackend dry_default(defaults);
        const BackendMetrics m = dry_default.metrics();
        check(!m.kv_tier_stats.enabled, "default dry-run kv_tier_stats.enabled == false");
        check(!m.kv_tier_stats.l2.enabled, "default dry-run l2.enabled == false");
        check(m.kv_tier_stats.l2.capacity_bytes == 0u, "default dry-run l2.capacity_bytes == 0");
        check(!m.kv_tier_stats.l4.enabled, "default dry-run l4.enabled == false");
    }

    // 2. DryRunBackend propagates configured L2/L4 settings across metrics() & reset_session_cache().
    {
        BackendConfig cfg{};
        cfg.dry_run = true;
        cfg.kv_tier.l2_capacity_gb = 2.0;
        cfg.kv_tier.l2_staging_mb = 128;
        cfg.kv_tier.l2_write_through = false;
        cfg.kv_tier.l4_endpoint = "192.0.2.10:9444";
        cfg.kv_tier.l4_bandwidth_mbps = 250.0;

        DryRunBackend backend(cfg);
        const size_t expected_l2_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        const BackendMetrics m1 = backend.metrics();
        check(m1.kv_tier_stats.enabled, "configured dry-run kv_tier_stats.enabled == true");
        check(m1.kv_tier_stats.l2.enabled, "configured dry-run l2.enabled == true");
        check(m1.kv_tier_stats.l2.capacity_bytes == expected_l2_bytes,
              "configured dry-run l2.capacity_bytes matches 2 GiB");
        check(m1.kv_tier_stats.l4.enabled, "configured dry-run l4.enabled == true");
        check(!backend.config().kv_tier.enable_l3_local_ssd,
              "configured dry-run keeps enable_l3_local_ssd == false");

        backend.reset_session_cache();
        const BackendMetrics m2 = backend.metrics();
        check(m2.kv_tier_stats.enabled && m2.kv_tier_stats.l2.enabled &&
                  m2.kv_tier_stats.l2.capacity_bytes == expected_l2_bytes &&
                  m2.kv_tier_stats.l4.enabled,
              "reset_session_cache preserves kv_tier_stats config propagation");
    }

    // 3. Prometheus /metrics exposes each q4engine_kv_tier_* metric exactly once.
    {
        struct KvTierMockBackend final : public IEngineBackend {
            BackendConfig cfg{};
            KvTierMockBackend() {
                cfg.dry_run = true;
                cfg.model_id = "Qwen4-35B-A3B-FP8";
                cfg.max_kv_pages = 128;
                cfg.max_resident_states = 16;
            }
            const BackendConfig& config() const noexcept override { return cfg; }
            bool is_dry_run() const noexcept override { return true; }
            bool is_ready() const noexcept override { return true; }
            BudgetSnapshot budget() const override { return compute_budget_snapshot(cfg); }
            BackendMetrics metrics() const override {
                BackendMetrics bm{};
                bm.budget = budget();
                bm.kv_tier_stats.enabled = true;
                bm.kv_tier_stats.l2.enabled = true;
                bm.kv_tier_stats.l2.capacity_bytes = 4096;
                bm.kv_tier_stats.l2.used_bytes = 1024;
                bm.kv_tier_stats.l2.entry_count = 3;
                bm.kv_tier_stats.l2.get_hits = 7;
                bm.kv_tier_stats.l2.get_misses = 2;
                bm.kv_tier_stats.l2.evictions = 1;
                bm.kv_tier_stats.l4.enabled = true;
                bm.kv_tier_stats.l4.circuit_open = true;
                bm.kv_tier_stats.l4.get_hits = 5;
                bm.kv_tier_stats.l4.io_errors = 4;
                bm.kv_tier_stats.promote_hits = 12;
                bm.kv_tier_stats.promote_tokens = 25344;
                bm.kv_tier_stats.promote_bytes = 98304;
                bm.kv_tier_stats.promote_cost_skips = 6;
                bm.kv_tier_stats.promote_crc_errors = 1;
                bm.kv_tier_stats.pending_writes = 2;
                bm.kv_tier_stats.pending_bytes = 12288;
                bm.kv_tier_stats.tail_index_bytes = 256;
                bm.kv_tier_stats.tail_index_evictions = 7;
                bm.kv_tier_stats.write_through_completed = 9;
                bm.kv_tier_stats.write_through_dropped = 2;
                bm.kv_tier_stats.write_through_bytes = 65536;
                return bm;
            }
            GenerationSummary generate(const GenerationRequest&, const TokenCallback&) override {
                return GenerationSummary{};
            }
            void reset_session_cache() override {}
        };

        auto count_occurrences = [](std::string_view haystack, std::string_view needle) -> size_t {
            size_t count = 0;
            size_t pos = 0;
            while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
                ++count;
                pos += needle.size();
            }
            return count;
        };

        auto check_kv_metrics = [&](const std::string& resp, const std::string& label) {
            check(resp.find("HTTP/1.1 200 OK") != std::string::npos, label + " /metrics 200 OK");
            const struct {
                const char* name;
                const char* type;
                const char* line;
            } kExpected[] = {
                {"q4engine_kv_tier_enabled", "gauge", "q4engine_kv_tier_enabled 1\n"},
                {"q4engine_kv_tier_l2_capacity_bytes", "gauge", "q4engine_kv_tier_l2_capacity_bytes 4096\n"},
                {"q4engine_kv_tier_l2_used_bytes", "gauge", "q4engine_kv_tier_l2_used_bytes 1024\n"},
                {"q4engine_kv_tier_l2_entries", "gauge", "q4engine_kv_tier_l2_entries 3\n"},
                {"q4engine_kv_tier_l2_hits_total", "counter", "q4engine_kv_tier_l2_hits_total 7\n"},
                {"q4engine_kv_tier_l2_misses_total", "counter", "q4engine_kv_tier_l2_misses_total 2\n"},
                {"q4engine_kv_tier_l2_evictions_total", "counter", "q4engine_kv_tier_l2_evictions_total 1\n"},
                {"q4engine_kv_tier_l4_enabled", "gauge", "q4engine_kv_tier_l4_enabled 1\n"},
                {"q4engine_kv_tier_l4_circuit_open", "gauge", "q4engine_kv_tier_l4_circuit_open 1\n"},
                {"q4engine_kv_tier_l4_hits_total", "counter", "q4engine_kv_tier_l4_hits_total 5\n"},
                {"q4engine_kv_tier_l4_io_errors_total", "counter", "q4engine_kv_tier_l4_io_errors_total 4\n"},
                {"q4engine_kv_tier_promote_hits_total", "counter", "q4engine_kv_tier_promote_hits_total 12\n"},
                {"q4engine_kv_tier_promote_tokens_total", "counter", "q4engine_kv_tier_promote_tokens_total 25344\n"},
                {"q4engine_kv_tier_promote_bytes_total", "counter", "q4engine_kv_tier_promote_bytes_total 98304\n"},
                {"q4engine_kv_tier_promote_cost_skips_total", "counter", "q4engine_kv_tier_promote_cost_skips_total 6\n"},
                {"q4engine_kv_tier_promote_crc_errors_total", "counter", "q4engine_kv_tier_promote_crc_errors_total 1\n"},
                {"q4engine_kv_tier_pending_writes", "gauge", "q4engine_kv_tier_pending_writes 2\n"},
                {"q4engine_kv_tier_pending_bytes", "gauge", "q4engine_kv_tier_pending_bytes 12288\n"},
                {"q4engine_kv_tier_tail_index_bytes", "gauge", "q4engine_kv_tier_tail_index_bytes 256\n"},
                {"q4engine_kv_tier_tail_index_evictions_total", "counter", "q4engine_kv_tier_tail_index_evictions_total 7\n"},
                {"q4engine_kv_tier_write_through_completed_total", "counter", "q4engine_kv_tier_write_through_completed_total 9\n"},
                {"q4engine_kv_tier_write_through_dropped_total", "counter", "q4engine_kv_tier_write_through_dropped_total 2\n"},
                {"q4engine_kv_tier_write_through_bytes_total", "counter", "q4engine_kv_tier_write_through_bytes_total 65536\n"},
            };
            for (const auto& m : kExpected) {
                check(count_occurrences(resp, std::string("# HELP ") + m.name + " ") == 1u,
                      label + " HELP once for " + m.name);
                check(count_occurrences(resp, std::string("# TYPE ") + m.name + " " + m.type + "\n") == 1u,
                      label + " TYPE once for " + m.name);
                check(count_occurrences(resp, m.line) == 1u,
                      label + " exact line once: " + m.line);
            }
        };

        KvTierMockBackend backend;
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";
        const std::string req =
            "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";

        {
            HttpServer server(scfg);
            wire_serve_handlers(server, backend);
            std::string err;
            check(server.start(&err), "kv_tier wire_serve_handlers started: " + err);
            check_kv_metrics(http_exchange(server.bound_port(), req), "wire_serve_handlers");
            server.stop();
        }
        {
            HttpServer server(scfg);
            serve::wire_production_observability(server, backend);
            std::string err;
            check(server.start(&err), "kv_tier wire_production_observability started: " + err);
            check_kv_metrics(http_exchange(server.bound_port(), req), "wire_production_observability");
            server.stop();
        }
    }

#ifdef Q4_SERVE_BIN
    // 4. q4_serve CLI flags validation and --help documentation.
    {
        const auto h = run_cmd(std::string(Q4_SERVE_BIN) + " --help");
        check(h.exit_code == 0, "q4_serve --help exits 0 for kv_tier flags");
        for (const char* flag : {"--l2-kv-cache-gb", "--l2-staging-mb", "--l2-write-through",
                                 "--no-l2-write-through", "--l4-kv-endpoint",
                                 "--l4-bandwidth-mbps"}) {
            check(h.output.find(flag) != std::string::npos,
                  std::string("q4_serve --help documents ") + flag);
        }
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --l2-kv-cache-gb 1025").exit_code == 2,
              "q4_serve rejects --l2-kv-cache-gb > 1024");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --l2-staging-mb 8").exit_code == 2,
              "q4_serve rejects --l2-staging-mb < 16");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --l2-staging-mb 8192").exit_code == 2,
              "q4_serve rejects --l2-staging-mb > 4096");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --l4-kv-endpoint badendpoint").exit_code == 2,
              "q4_serve rejects --l4-kv-endpoint without colon");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --l4-bandwidth-mbps 0").exit_code == 2,
              "q4_serve rejects --l4-bandwidth-mbps == 0");
        check(run_cmd("Q4_L2_KV_CACHE_GB=2048 " + std::string(Q4_SERVE_BIN) + " --dry-run").exit_code == 2,
              "q4_serve rejects invalid Q4_L2_KV_CACHE_GB env");
    }
#endif

#ifdef Q4_CLI_BIN
    // 5. q4_cli CLI flags validation and --help documentation.
    {
        const auto h = run_cmd(std::string(Q4_CLI_BIN) + " --help");
        check(h.exit_code == 0, "q4_cli --help exits 0 for kv_tier flags");
        check(h.output.find("--l2-kv-cache-gb") != std::string::npos &&
                  h.output.find("--l4-kv-endpoint") != std::string::npos,
              "q4_cli --help documents kv_tier flags");
        check(run_cmd(std::string(Q4_CLI_BIN) + " --dry-run --l2-kv-cache-gb -1").exit_code == 2,
              "q4_cli rejects negative --l2-kv-cache-gb");
        check(run_cmd(std::string(Q4_CLI_BIN) + " --dry-run --l4-kv-endpoint no_port").exit_code == 2,
              "q4_cli rejects --l4-kv-endpoint without colon");
        check(run_cmd(std::string(Q4_CLI_BIN) + " --dry-run --l4-bandwidth-mbps 0").exit_code == 2,
              "q4_cli rejects --l4-bandwidth-mbps == 0");
    }
#endif

#ifdef Q4_BENCH_BIN
    // 6. q4_bench CLI flags validation and --help documentation.
    {
        const auto h = run_cmd(std::string(Q4_BENCH_BIN) + " --help");
        check(h.exit_code == 0, "q4_bench --help exits 0 for kv_tier flags");
        check(h.output.find("--l2-kv-cache-gb") != std::string::npos &&
                  h.output.find("--l4-kv-endpoint") != std::string::npos,
              "q4_bench --help documents kv_tier flags");
        check(run_cmd(std::string(Q4_BENCH_BIN) + " --dry-run --l2-staging-mb 4").exit_code == 2,
              "q4_bench rejects --l2-staging-mb < 16");
        check(run_cmd(std::string(Q4_BENCH_BIN) + " --dry-run --l4-bandwidth-mbps 200000").exit_code == 2,
              "q4_bench rejects --l4-bandwidth-mbps > 100000");
    }
#endif
}

void test_cors_env_kv_dtype_and_metrics_help() {
    using namespace q4::engine;

    {
        cli_common::CompactGraphHits totals{};
        check(serve::compact_graph_metrics(totals).empty(), "unused compact buckets omitted");
        check(totals.accumulate({2, 4}, {8, 5}, 5) == 6, "B5 excludes B7 hits");
        check(totals.accumulate({8, 5}, {9, 8}, 7) == 3, "B7 excludes B5 hits");
        check(totals.accumulate({9, 8}, {10, 9}, 8) == 0, "tails do not relabel B8");
        check(totals.accumulate({10, 9}, {}, 5) == 0, "counter reset cannot underflow");
        check(serve::compact_graph_metrics(totals) ==
                  "q4engine_cuda_graph_bucket_hits_total{bucket=\"5\"} 8\n"
                  "q4engine_cuda_graph_bucket_hits_total{bucket=\"7\"} 5\n",
              "compact totals include tail hits once");
        check(serve::compact_graph_metrics({0, 1}) ==
                  "q4engine_cuda_graph_bucket_hits_total{bucket=\"7\"} 1\n",
              "zero compact bucket omitted independently");
    }

    // 1) Both wire_serve_handlers and wire_production_observability emit HELP/TYPE
    //    for q4engine_cuda_graph_bucket_hits_total.
    {
        BackendConfig bcfg{};
        bcfg.dry_run = true;
        DryRunBackend backend(bcfg);
        HttpServerConfig scfg{};
        scfg.bind_address = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "Qwen4-35B-A3B-FP8";
        const std::string req =
            "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";

        auto check_graph_help = [](const std::string& resp, const char* label) {
            check(resp.find("200 OK") != std::string::npos,
                  std::string(label) + " /metrics returns 200");
            check(resp.find("# HELP q4engine_cuda_graph_bucket_hits_total") != std::string::npos &&
                      resp.find("# TYPE q4engine_cuda_graph_bucket_hits_total counter") !=
                          std::string::npos,
                  std::string(label) +
                      " /metrics includes HELP and TYPE for q4engine_cuda_graph_bucket_hits_total");
        };

        {
            HttpServer server(scfg);
            wire_serve_handlers(server, backend);
            std::string err;
            check(server.start(&err), "cors/metrics wire_serve_handlers started: " + err);
            check_graph_help(http_exchange(server.bound_port(), req), "wire_serve_handlers");
            server.stop();
        }
        {
            HttpServer server(scfg);
            serve::wire_production_observability(server, backend);
            std::string err;
            check(server.start(&err),
                  "cors/metrics wire_production_observability started: " + err);
            check_graph_help(http_exchange(server.bound_port(), req),
                             "wire_production_observability");
            server.stop();
        }
    }

#ifdef Q4_SERVE_BIN
    // 2) q4_serve --help documents Q4_CORS_ORIGIN and --kv-cache-dtype, and validates inputs.
    {
        const auto h = run_cmd(std::string(Q4_SERVE_BIN) + " --help");
        check(h.exit_code == 0, "q4_serve --help exits 0 for cors/kv-cache-dtype");
        check(h.output.find("Q4_CORS_ORIGIN") != std::string::npos &&
                  h.output.find("--kv-cache-dtype") != std::string::npos,
              "q4_serve --help documents Q4_CORS_ORIGIN and --kv-cache-dtype");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --kv-cache-dtype fp8").exit_code == 2,
              "q4_serve rejects invalid --kv-cache-dtype");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --kv-cache-dtype").exit_code == 2,
              "q4_serve rejects missing --kv-cache-dtype value");
        // popen uses /bin/sh. Pass actual CR/LF bytes, without Bash-only quoting.
        const auto invalid_cors = run_cmd(
            "Q4_CORS_ORIGIN='https://bad.example\r\nX-Evil: 1' timeout 10 " +
            std::string(Q4_SERVE_BIN) + " --dry-run --host 127.0.0.1 --port 0");
        check(invalid_cors.exit_code == 2 &&
                  invalid_cors.output.find("Q4_CORS_ORIGIN") != std::string::npos,
              "q4_serve rejects CR/LF in Q4_CORS_ORIGIN");
        // Verify --port accepts arbitrary valid ports without hardcoded restrictions (parse-only via --help).
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --port 8000 --help").exit_code == 0,
              "q4_serve accepts --port 8000");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --port 65535 --help").exit_code == 0,
              "q4_serve accepts --port 65535");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --port 65536").exit_code == 2,
              "q4_serve rejects --port 65536");
        check(run_cmd(std::string(Q4_SERVE_BIN) + " --dry-run --port 0 --help").exit_code == 0,
              "q4_serve accepts --port 0");

        // Helper: spawn q4_serve with Q4_CORS_ORIGIN set and optional CLI override, return logs.
        auto run_cors_probe = [](const char* env_val, const char* cli_origin,
                                 const char* kv_dtype) -> std::string {
            int out_pipe[2]{-1, -1};
            check(::pipe(out_pipe) == 0, "pipe for Q4_CORS_ORIGIN probe");
            const pid_t pid = ::fork();
            check(pid >= 0, "fork for Q4_CORS_ORIGIN probe");
            if (pid == 0) {
                ::close(out_pipe[0]);
                ::dup2(out_pipe[1], STDOUT_FILENO);
                ::dup2(out_pipe[1], STDERR_FILENO);
                ::close(out_pipe[1]);
                ::setenv("Q4_CORS_ORIGIN", env_val, 1);
                std::vector<const char*> args = {
                    Q4_SERVE_BIN,
                    "--dry-run",
                    "--host", "127.0.0.1",
                    "--port", "0",
                    "--model", "/nonexistent-q4-model-cors-env",
                    "--log-format", "json",
                };
                if (kv_dtype != nullptr) {
                    args.push_back("--kv-cache-dtype");
                    args.push_back(kv_dtype);
                }
                if (cli_origin != nullptr) {
                    args.push_back("--cors-origin");
                    args.push_back(cli_origin);
                }
                args.push_back(nullptr);
                ::execv(Q4_SERVE_BIN, const_cast<char* const*>(args.data()));
                _exit(127);
            }
            ::close(out_pipe[1]);
            std::string logs;
            char buf[4096];
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline) {
                struct pollfd pfd{};
                pfd.fd = out_pipe[0];
                pfd.events = POLLIN;
                const int pr = ::poll(&pfd, 1, 50);
                if (pr > 0 && (pfd.revents & (POLLIN | POLLHUP))) {
                    const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                    if (n > 0) {
                        logs.append(buf, static_cast<size_t>(n));
                        if (logs.find(R"("event":"server_listening")") != std::string::npos) {
                            break;
                        }
                    } else if (n == 0) {
                        break;
                    }
                }
            }
            (void)::kill(pid, SIGTERM);
            int wstatus = 0;
            bool exited = false;
            const auto stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < stop_deadline) {
                if (::waitpid(pid, &wstatus, WNOHANG) == pid) {
                    exited = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            if (!exited) {
                (void)::kill(pid, SIGKILL);
                (void)::waitpid(pid, &wstatus, 0);
            }
            for (;;) {
                const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n <= 0) break;
                logs.append(buf, static_cast<size_t>(n));
            }
            ::close(out_pipe[0]);
            return logs;
        };

        const std::string env_logs =
            run_cors_probe("https://env.example.com", nullptr, "nvfp4");
        check(env_logs.find(R"("event":"server_listening")") != std::string::npos &&
                  env_logs.find(R"("cors_origin":"https://env.example.com")") != std::string::npos,
              "q4_serve applies Q4_CORS_ORIGIN env fallback in server_listening JSON:\n" +
                  env_logs);

        const std::string cli_logs =
            run_cors_probe("https://env.example.com", "https://cli.example.com", nullptr);
        check(cli_logs.find(R"("event":"server_listening")") != std::string::npos &&
                  cli_logs.find(R"("cors_origin":"https://cli.example.com")") != std::string::npos,
              "q4_serve --cors-origin overrides Q4_CORS_ORIGIN:\n" + cli_logs);
    }
#endif

#ifdef Q4_CLI_BIN
    // 3) q4_cli --help documents --kv-cache-dtype and validates values.
    {
        const auto h = run_cmd(std::string(Q4_CLI_BIN) + " --help");
        check(h.exit_code == 0, "q4_cli --help exits 0 for --kv-cache-dtype");
        check(h.output.find("--kv-cache-dtype") != std::string::npos,
              "q4_cli --help documents --kv-cache-dtype");
        check(run_cmd(std::string(Q4_CLI_BIN) + " --dry-run --kv-cache-dtype fp8").exit_code == 2,
              "q4_cli rejects invalid --kv-cache-dtype");
        check(run_cmd(std::string(Q4_CLI_BIN) + " --dry-run --kv-cache-dtype").exit_code == 2,
              "q4_cli rejects missing --kv-cache-dtype value");
        const auto ok = run_cmd(std::string(Q4_CLI_BIN) +
                                " --dry-run --ids 1,2,3 --max-tokens 2 --kv-cache-dtype nvfp4 --json");
        check(ok.exit_code == 0 && is_valid_json_object(ok.output) &&
                  ok.output.find(R"("kv_cache_dtype":"nvfp4")") != std::string::npos,
              "q4_cli accepts --kv-cache-dtype nvfp4 and emits it in JSON");
    }
#endif
}

} // namespace

int main(int argc, char** argv) {
    q4::test::TestRunner runner("engine_apps_test", argc, argv);
    runner.run("test_budget_and_dry_run_backend", test_budget_and_dry_run_backend);
    runner.run("test_dry_run_prefill_cancellation", test_dry_run_prefill_cancellation);
    runner.run("test_dry_run_resident_reuse_and_callbacks",
               test_dry_run_resident_reuse_and_callbacks);
    runner.run("test_csv_and_port_guards", test_csv_and_port_guards);
    runner.run("test_serve_loopback_ephemeral", test_serve_loopback_ephemeral);
    runner.run("test_serve_tool_call_fallbacks_logging_and_max_tokens",
               test_serve_tool_call_fallbacks_logging_and_max_tokens);
    runner.run("test_serve_default_sampling_and_log", test_serve_default_sampling_and_log);
    runner.run("test_cli_serve_bench_binaries", test_cli_serve_bench_binaries);
    runner.run("test_prod_hardening_adversarial_and_observability",
               test_prod_hardening_adversarial_and_observability);
    runner.run("test_prod_openai_features_and_verifier_fixes",
               test_prod_openai_features_and_verifier_fixes);
    runner.run("test_auto_kv_and_scheduler_cli_flags", test_auto_kv_and_scheduler_cli_flags);
    runner.run("test_write_log_line", test_write_log_line);
    runner.run("test_structured_logging_and_request_metrics",
               test_structured_logging_and_request_metrics);
    runner.run("test_scheduler_metrics_and_concurrent_dry_run",
               test_scheduler_metrics_and_concurrent_dry_run);
    runner.run("test_mixed_batch_cli_flags_and_metrics", test_mixed_batch_cli_flags_and_metrics);
    runner.run("test_profile_stages_and_batch64_cli", test_profile_stages_and_batch64_cli);
    runner.run("test_http_keep_alive_and_reuse", test_http_keep_alive_and_reuse);
    runner.run("test_kv_tier_wiring_and_metrics", test_kv_tier_wiring_and_metrics);
    runner.run("test_cors_env_kv_dtype_and_metrics_help",
               test_cors_env_kv_dtype_and_metrics_help);
    const int rc = runner.finish();
    if (rc == 0) {
        std::cout << "engine_apps_test: " << g_checks << " checks executed\n";
    }
    return rc;
}
