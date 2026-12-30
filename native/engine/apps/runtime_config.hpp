#pragma once

#include "engine/core/app_backend.hpp"
#include "engine/core/http_codec.hpp"
#include "engine/core/json.hpp"

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace q4::engine::serve {

inline std::string runtime_env(const char* key) {
    const char* value = std::getenv(key);
    return value ? value : "";
}

inline json::Value parse_settings(std::string_view body) {
    json::Value patch;
    if (body.size() > 16384 || !json::parse(body, patch, nullptr, 8, true) || !patch.is_object()) {
        throw std::invalid_argument("Expected a JSON object up to 16 KiB with unique keys");
    }
    return patch;
}

struct RuntimeConfig {
    BackendConfig backend;
    SamplingParams sampling;
    LogFormat format;
    HttpRuntimeOptions http{};

    bool has_draft(ModelArchitecture arch) const {
        if (arch == ModelArchitecture::Hy41Flash) return runtime_env("Q4_HY41_DISABLE_DFLY2") != "1";
        return backend.dflash_enabled() || (arch == ModelArchitecture::Qwen4Moe && backend.mtp_depth);
    }

    bool has_dflash_block(ModelArchitecture arch) const {
        if (arch == ModelArchitecture::Hy41Flash) return has_draft(arch);
        return backend.dflash_enabled();
    }

    std::string dtype(ModelArchitecture arch) const {
        if (arch == ModelArchitecture::Qwen4Moe) return "nvfp4";
        if (!backend.kv_cache_dtype.empty()) return backend.kv_cache_dtype;
        return arch == ModelArchitecture::Hy41Flash && runtime_env("Q4_HY41_KV_FP8") == "1"
                   ? "fp8" : "bf16";
    }

    json::Value settings(ModelArchitecture arch) const {
        const auto& b = backend;
        const bool qwen = arch == ModelArchitecture::Qwen4Moe;
        auto out = json::Value::make_object();
        out.set("temperature", sampling.temperature);
        out.set("top_p", sampling.top_p);
        out.set("top_k", sampling.top_k);
        out.set("log_format", format == LogFormat::Json ? "json" : "text");
        out.set("kv_admission_watermark", b.kv_admission_watermark);
        out.set("cors_origin", http.cors_origin);
        out.set("max_body_bytes", int64_t(http.max_body_bytes));
        out.set("read_timeout_ms", int64_t(http.read_timeout_ms));
        out.set("write_timeout_ms", int64_t(http.write_timeout_ms));
        out.set("shutdown_timeout_ms", int64_t(http.shutdown_timeout_ms));
        out.set("max_prefill_chunk", int64_t(b.max_prefill_chunk));
        out.set("max_prefill_chunk_with_decode", int64_t(b.max_prefill_chunk_with_decode));
        out.set("decode_steps_per_prefill_chunk", int64_t(b.decode_steps_per_prefill_chunk));
        out.set("decode_recent_grace_steps", int64_t(b.decode_recent_grace_steps));
        out.set("short_prefill_fast_tokens", int64_t(b.short_prefill_fast_tokens));
        out.set("short_prefill_first", b.short_prefill_first);
        out.set("enable_mixed_batch", b.enable_mixed_batch);
        out.set("prewarm_small_graphs", b.prewarm_small_graphs);
        if (qwen) {
            out.set("enable_lpm_admission", b.enable_lpm_admission);
            out.set("prefix_coalesce_min_tokens", int64_t(b.prefix_coalesce_min_tokens));
            out.set("enable_tree_mtp", b.enable_tree_mtp);
            out.set("enable_mixed_mtp", b.enable_mixed_mtp);
            out.set("enable_tool_spec", b.enable_tool_spec);
            out.set("max_resident_states", int64_t(b.max_resident_states));
        }
        out.set("max_batch_size", int64_t(b.max_batch_size));
        out.set("max_kv_pages", int64_t(b.max_kv_pages));
        out.set("kv_cache_dtype", dtype(arch));
        out.set("scratch_bytes", int64_t(b.scratch_arena_bytes));
        out.set("dflash_block_size", int64_t(b.dflash_block_size));
        out.set("enable_cuda_graphs", b.enable_cuda_graphs);
        out.set("speculation_enabled", b.speculation_enabled && has_draft(arch));
        return out;
    }

    void patch(const json::Value& fields, ModelArchitecture arch) {
        auto& b = backend;
        const bool hy = arch == ModelArchitecture::Hy41Flash;
        const bool muse = arch == ModelArchitecture::MuseGlimmer;
        const bool qwen = arch == ModelArchitecture::Qwen4Moe;
        for (const auto& [key, value] : *fields.as_object()) {
            auto invalid = [&] { return std::invalid_argument("Invalid or unsupported value for " + key); };
            auto integer = [&](int64_t low, int64_t high) {
                auto p = value.as_int();
                if (!p || *p < low || *p > high) throw invalid();
                return *p;
            };
            auto number = [&] {
                auto n = value.to_double();
                if (!n || !std::isfinite(*n)) throw invalid();
                return *n;
            };
            auto flag = [&] {
                if (!value.is_bool()) throw invalid();
                return *value.as_bool();
            };
            if (key == "temperature") {
                sampling.temperature = number();
                if (sampling.temperature < 0 || sampling.temperature > 100) throw invalid();
            } else if (key == "top_p") {
                sampling.top_p = number();
                if (sampling.top_p <= 0 || sampling.top_p > 1) throw invalid();
            } else if (key == "top_k") {
                sampling.top_k = integer(-1, 1000000);
            } else if (key == "log_format") {
                if (value == "json") format = LogFormat::Json;
                else if (value == "text") format = LogFormat::Text;
                else throw invalid();
            } else if (key == "kv_admission_watermark") {
                b.kv_admission_watermark = number();
                if (b.kv_admission_watermark < 0 || b.kv_admission_watermark > 1) throw invalid();
            } else if (key == "cors_origin") {
                auto s = value.as_string();
                if (!s || s->find('\r') != std::string::npos || s->find('\n') != std::string::npos) {
                    throw invalid();
                }
                http.cors_origin = *s;
            } else if (key == "max_body_bytes") {
                http.max_body_bytes = size_t(integer(16384, int64_t{1} << 30));
            } else if (key == "read_timeout_ms") {
                http.read_timeout_ms = uint32_t(integer(0, 3600000));
            } else if (key == "write_timeout_ms") {
                http.write_timeout_ms = uint32_t(integer(0, 3600000));
            } else if (key == "shutdown_timeout_ms") {
                http.shutdown_timeout_ms = uint32_t(integer(0, 600000));
            } else if (key == "max_prefill_chunk") {
                b.max_prefill_chunk = integer(1, b.max_batched_tokens);
            } else if (key == "max_prefill_chunk_with_decode") {
                b.max_prefill_chunk_with_decode = integer(0, b.max_batched_tokens);
            } else if (key == "decode_steps_per_prefill_chunk") {
                b.decode_steps_per_prefill_chunk = integer(0, 1024);
            } else if (key == "decode_recent_grace_steps") {
                b.decode_recent_grace_steps = integer(0, 1024);
            } else if (key == "short_prefill_fast_tokens") {
                b.short_prefill_fast_tokens = integer(0, b.max_batched_tokens);
            } else if (key == "short_prefill_first") {
                b.short_prefill_first = flag();
            } else if (key == "enable_mixed_batch") {
                b.enable_mixed_batch = flag();
            } else if (key == "prewarm_small_graphs") {
                b.prewarm_small_graphs = flag();
            } else if (key == "enable_lpm_admission") {
                if (!qwen) throw invalid();
                b.enable_lpm_admission = flag();
            } else if (key == "prefix_coalesce_min_tokens") {
                if (!qwen) throw invalid();
                b.prefix_coalesce_min_tokens = integer(0, 1048576);
            } else if (key == "enable_tree_mtp") {
                if (!qwen) throw invalid();
                b.enable_tree_mtp = flag();
            } else if (key == "enable_mixed_mtp") {
                if (!qwen) throw invalid();
                b.enable_mixed_mtp = flag();
            } else if (key == "enable_tool_spec") {
                if (!qwen) throw invalid();
                b.enable_tool_spec = flag();
            } else if (key == "max_resident_states") {
                if (!qwen) throw invalid();
                b.max_resident_states = integer(2, 1024);
            } else if (key == "max_batch_size") {
                b.max_batch_size = integer(1, hy ? 32 : 64);
            } else if (key == "max_kv_pages") {
                b.max_kv_pages = integer(2, 65536);
                b.gpu_memory_utilization = 0;
                b.max_kv_pages_explicit = true;
            } else if (key == "kv_cache_dtype") {
                if (qwen && value == "nvfp4") continue;
                if (qwen || !(value == "bf16" || value == (hy ? "fp8" : "nvfp4"))) throw invalid();
                b.kv_cache_dtype = *value.as_string();
            } else if (key == "scratch_bytes") {
                b.scratch_arena_bytes = size_t(integer(0, int64_t{32} << 30));
            } else if (key == "dflash_block_size") {
                const size_t blk = size_t(integer(2, muse ? 16 : 8));
                if (!has_dflash_block(arch) && blk != b.dflash_block_size) throw invalid();
                b.dflash_block_size = blk;
            } else if (key == "enable_cuda_graphs") {
                b.enable_cuda_graphs = flag();
                if (hy && b.enable_cuda_graphs && runtime_env("Q4_HY41_DISABLE_GRAPH") == "1") throw invalid();
            } else if (key == "speculation_enabled") {
                b.speculation_enabled = flag();
                if (b.speculation_enabled && !has_draft(arch)) throw invalid();
            } else {
                throw std::invalid_argument("Unknown or restart-only setting: " + key);
            }
        }
        if (qwen && b.max_batch_size > b.max_resident_states) {
            throw std::invalid_argument("Invalid or unsupported value for max_batch_size");
        }
    }

    std::string_view mode(const RuntimeConfig& current, ModelArchitecture arch) const {
        const auto& a = current.backend;
        const auto& b = backend;
        if (a.max_batch_size != b.max_batch_size || a.max_kv_pages != b.max_kv_pages ||
            a.max_resident_states != b.max_resident_states ||
            a.scratch_arena_bytes != b.scratch_arena_bytes ||
            a.dflash_block_size != b.dflash_block_size ||
            dtype(arch) != current.dtype(arch) || a.enable_cuda_graphs != b.enable_cuda_graphs ||
            a.speculation_enabled != b.speculation_enabled) return "rebuild";
        if (a.max_prefill_chunk != b.max_prefill_chunk ||
            a.max_prefill_chunk_with_decode != b.max_prefill_chunk_with_decode ||
            a.decode_steps_per_prefill_chunk != b.decode_steps_per_prefill_chunk ||
            a.decode_recent_grace_steps != b.decode_recent_grace_steps ||
            a.short_prefill_fast_tokens != b.short_prefill_fast_tokens ||
            a.short_prefill_first != b.short_prefill_first ||
            a.enable_mixed_batch != b.enable_mixed_batch ||
            a.prewarm_small_graphs != b.prewarm_small_graphs ||
            a.enable_lpm_admission != b.enable_lpm_admission ||
            a.prefix_coalesce_min_tokens != b.prefix_coalesce_min_tokens ||
            a.enable_tree_mtp != b.enable_tree_mtp ||
            a.enable_mixed_mtp != b.enable_mixed_mtp ||
            a.enable_tool_spec != b.enable_tool_spec) return "drain";
        return "online";
    }
};

inline void require_outside_models(const std::filesystem::path& path, const BackendConfig& b) {
    namespace fs = std::filesystem;
    for (const auto& dir : {b.model_dir, b.dflash_model_dir, std::string("/var/models")}) {
        if (dir.empty()) continue;
        const auto rel = path.lexically_relative(fs::weakly_canonical(fs::absolute(dir)));
        if (!rel.empty() && *rel.begin() != "..") {
            throw std::invalid_argument("Store runtime files outside model directories");
        }
    }
}

// Persist only explicit overrides, so unrelated launch flags still take effect.
class RuntimeFile {
    std::filesystem::path path_;
    json::Value document_ = json::Value::make_object();

public:
    RuntimeFile(std::filesystem::path path, const BackendConfig& b, const ModelSpec& spec)
        : path_(std::move(path)) {
        namespace fs = std::filesystem;
        document_.set("model_id", b.model_id);
        document_.set("architecture", model_architecture_name(spec.arch));
        document_.set("settings", json::Value::make_object());
        if (path_.empty()) return;
        if (fs::is_symlink(path_)) throw std::invalid_argument("Runtime file cannot be a symlink");
        path_ = fs::weakly_canonical(fs::absolute(path_));
        require_outside_models(path_, b);
        if (!fs::exists(path_)) return;
        if (!fs::is_regular_file(path_) || fs::file_size(path_) > 16384) {
            throw std::invalid_argument("Invalid runtime file");
        }
        std::ifstream input(path_);
        std::string body{std::istreambuf_iterator<char>(input), {}};
        auto saved = parse_settings(body);
        if (saved.as_object()->size() != 3 || !saved.contains("settings") ||
            !saved.find("settings")->is_object() || !saved.contains("model_id") ||
            !saved.contains("architecture") ||
            *saved.find("model_id") != *document_.find("model_id") ||
            *saved.find("architecture") != *document_.find("architecture")) {
            throw std::invalid_argument("Invalid runtime file or model mismatch");
        }
        document_ = std::move(saved);
    }

    const json::Value& settings() const { return *document_.find("settings"); }
    bool enabled() const { return !path_.empty(); }

    void save(const json::Value& fields) {
        if (!enabled()) return;
        auto doc = document_;
        for (const auto& [key, v] : *fields.as_object()) doc.find("settings")->set(key, v);
        auto bytes = json::dump(doc) + "\n";
        if (bytes.size() > 16384) throw std::runtime_error("Runtime file is too large");
        auto tmp = path_.string() + ".XXXXXX";
        const int fd = ::mkstemp(tmp.data());
        if (fd < 0) throw std::runtime_error("Cannot create runtime file");
        const bool wrote = ::write(fd, bytes.data(), bytes.size()) == ssize_t(bytes.size()) &&
                           ::fsync(fd) == 0;
        if (::close(fd) != 0 || !wrote || ::rename(tmp.c_str(), path_.c_str()) != 0) {
            ::unlink(tmp.c_str());
            throw std::runtime_error("Cannot save runtime settings");
        }
        document_ = std::move(doc);
    }
};

class RuntimeController {
    HttpServer& server_;
    IEngineBackend& backend_;
    const ModelSpec spec_;
    RuntimeConfig current_;
    RuntimeFile file_;
    std::mutex mutex_;
    std::atomic<const char*> phase_{"idle"};
    std::atomic<int64_t> revision_{0};

    static HttpResponse reply(const json::Value& data) {
        HttpResponse response;
        response.body = json::dump(data);
        return response;
    }

    json::Value describe(const RuntimeConfig& config, const BudgetSnapshot& plan) const {
        auto data = json::Value::make_object();
        data.set("architecture", model_architecture_name(spec_.arch));
        data.set("model_id", config.backend.model_id);
        data.set("run_id", server_.run_id());
        data.set("dry_run", config.backend.dry_run);
        data.set("persistent", file_.enabled());
        data.set("revision", revision_.load());
        data.set("settings", config.settings(spec_.arch));
        data.set("estimated_vram_bytes", int64_t(plan.total_vram_bytes()));
        json::Value budget;
        if (!json::parse(format_budget_json(plan), budget)) {
            throw std::logic_error("Invalid backend memory budget");
        }
        if (plan.draft_bytes) budget.set("draft_bytes", int64_t(*plan.draft_bytes));
        if (plan.gdn_recurrent_state_bytes) {
            budget.set("gdn_recurrent_state_bytes", int64_t(*plan.gdn_recurrent_state_bytes));
        }
        data.set("budget", std::move(budget));
        data.set("speculation_available", config.has_draft(spec_.arch));
        return data;
    }

    void publish(RuntimeConfig next) {
        if (auto& watermark = next.backend.live_watermark) {
            watermark->store(next.backend.kv_admission_watermark);
        }
        server_.publish_defaults(next.sampling, next.format,
            spec_.arch == ModelArchitecture::Hy41Flash ? hy41_serving_context_limit(backend_)
                                                       : spec_.max_position_embeddings,
            &next.http);
        current_ = std::move(next);
        ++revision_;
    }

    void drained(const std::function<void()>& change) {
        phase_.store("draining");
        server_.with_drained_backend([&] {
            phase_.store("applying");
            try {
                change();
            } catch (...) {
                if (!backend_.is_ready() || std::string_view(phase_.load()) == "rollback") {
                    server_.block_backend();
                    phase_.store("failed");
                }
                throw;
            }
        });
    }

    HttpResponse execute(const HttpRequest& req) {
        using http_detail::json_error;
        if (req.method == "GET" && req.path == "/admin/config") {
            return reply(describe(current_, backend_.budget()));
        }
        if (req.method != "POST" ||
            (req.path != "/admin/config/reload" && req.path != "/admin/config/validate" &&
             req.path != "/admin/cache/reset")) {
            return json_error(404, "Not Found", "unknown admin endpoint");
        }
        // Compare under the same mutex held through apply and publish. A
        // revision can repeat after restart, so both conditions are required.
        if (req.path != "/admin/config/validate" &&
            (req.headers.contains("x-q4-run-id") || req.headers.contains("x-q4-revision"))) {
            const auto run = req.header("x-q4-run-id");
            const auto version = req.header("x-q4-revision");
            if (run.empty() || version.empty() || version.front() == '-') {
                throw std::invalid_argument("Expected X-Q4-Run-Id and a nonnegative X-Q4-Revision");
            }
            int64_t expected;
            const auto end = version.data() + version.size();
            const auto [ptr, ec] = std::from_chars(version.data(), end, expected);
            if (ec != std::errc{} || ptr != end) {
                throw std::invalid_argument("Invalid X-Q4-Revision");
            }
            if (run != server_.run_id() || expected != revision_.load()) {
                return json_error(409, "Conflict", "Configuration changed. Validate the update again");
            }
        }
        if (req.path == "/admin/cache/reset") {
            if (!req.body.empty() && !parse_settings(req.body).as_object()->empty()) {
                throw std::invalid_argument("Cache reset expects an empty object");
            }
            drained([&] { backend_.reset_session_cache(); });
            return reply(json::Value::Object{{"reset", true}});
        }
        const auto fields = parse_settings(req.body);
        if (fields.as_object()->empty()) throw std::invalid_argument("Empty configuration patch");
        RuntimeConfig next = current_;
        next.patch(fields, spec_.arch);
        const auto mode = next.mode(current_, spec_.arch);
        auto plan = backend_.budget();
        if (mode == "rebuild") {
            const auto resident = backend_.resident_budget(next.backend);
            plan = resident ? *resident : compute_budget_snapshot(next.backend, spec_);
            if (spec_.arch == ModelArchitecture::Hy41Flash &&
                next.backend.max_batch_size > 16 &&
                (next.backend.max_batch_size > next.backend.max_kv_pages ||
                 (plan.max_resident_states && plan.max_resident_states < next.backend.max_batch_size + 2))) {
                throw std::invalid_argument("Hy4.1 batch size exceeds the available KV or SWA capacity");
            }
            if (!plan.fits_96gb() || plan.max_kv_pages != next.backend.max_kv_pages) {
                throw std::invalid_argument("Configuration exceeds the 96 GiB memory budget");
            }
        }
        if (req.path == "/admin/config/validate") {
            auto data = describe(next, plan);
            data.set("mode", mode);
            return reply(data);
        }
        if (mode == "online") {
            phase_.store("applying");
            file_.save(fields);
            publish(std::move(next));
        } else {
            drained([&] {
                backend_.reconfigure(next.backend);
                try {
                    file_.save(fields);
                } catch (...) {
                    phase_.store("rollback");
                    backend_.reconfigure(current_.backend);
                    phase_.store("applying");
                    throw;
                }
                publish(std::move(next));
            });
        }
        auto data = describe(current_, backend_.budget());
        data.set("mode", mode);
        return reply(data);
    }

public:
    RuntimeController(HttpServer& server, IEngineBackend& backend, ModelSpec spec,
                      const HttpServerConfig& http, RuntimeFile file)
        : server_(server), backend_(backend), spec_(std::move(spec)),
          current_{backend.config(), http.default_sampling, http.log_format,
                   HttpRuntimeOptions{http.cors_origin, http.max_body_bytes, http.read_timeout_ms,
                                      http.write_timeout_ms, http.shutdown_drain_timeout_ms}},
          file_(std::move(file)) {
        auto& b = current_.backend;
        b.max_kv_pages = backend.budget().max_kv_pages;
        b.max_kv_pages_explicit = true;
        b.gpu_memory_utilization = 0;
        if (spec_.arch == ModelArchitecture::Hy41Flash) b.max_seq_len = spec_.max_position_embeddings;
        b.speculation_enabled = b.speculation_enabled && current_.has_draft(spec_.arch);
    }

    HttpResponse handle(const HttpRequest& req) {
        using http_detail::json_error;
        if (req.method == "GET" && req.path == "/admin/config/status") {
            return reply(json::Value::Object{{"phase", phase_.load()}, {"revision", revision_.load()},
                                             {"run_id", server_.run_id()}});
        }
        std::unique_lock guard(mutex_, std::try_to_lock);
        if (!guard) return json_error(409, "Conflict", "An update is already in progress");
        if (std::string_view(phase_.load()) == "failed" || !backend_.is_ready()) {
            return json_error(503, "Service Unavailable", "Backend unavailable. Restart required");
        }
        struct Finish {
            std::atomic<const char*>& phase;
            ~Finish() { if (std::string_view(phase.load()) != "failed") phase.store("idle"); }
        } finish{phase_};
        try {
            return execute(req);
        } catch (const std::invalid_argument& e) {
            return json_error(400, "Bad Request", e.what());
        } catch (const std::exception& e) {
            return json_error(500, "Internal Server Error", e.what());
        }
    }
};

} // namespace q4::engine::serve
