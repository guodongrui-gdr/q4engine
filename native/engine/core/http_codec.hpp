#pragma once

#include "engine/core/json.hpp"
#include "engine/core/server.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace q4::engine::http_detail {

[[nodiscard]] bool ascii_iequals(std::string_view a, std::string_view b) noexcept;
[[nodiscard]] std::string ascii_to_lower(std::string_view s);
[[nodiscard]] std::string_view trim_ws(std::string_view s) noexcept;
[[nodiscard]] std::string_view trim_ows(std::string_view s) noexcept;
[[nodiscard]] bool is_valid_header_name(std::string_view name) noexcept;
[[nodiscard]] bool has_header_token_ci(std::string_view header_val,
                                       std::string_view token) noexcept;
[[nodiscard]] bool has_header_ci(const std::vector<std::pair<std::string, std::string>>& headers,
                                 std::string_view name) noexcept;

void append_u64(std::string& dst, uint64_t v);
void append_i64(std::string& dst, int64_t v);
[[nodiscard]] int64_t unix_now() noexcept;

[[nodiscard]] std::string_view default_error_type(int code) noexcept;
[[nodiscard]] std::string_view level_for_status(int status) noexcept;
[[nodiscard]] HttpResponse json_error(int code,
                                      std::string_view status_text,
                                      std::string_view msg,
                                      std::string_view err_type = {});

[[nodiscard]] bool percent_decode(std::string_view in, std::string& out);
[[nodiscard]] bool is_valid_request_id(std::string_view v) noexcept;

// Parsed & validated HTTP/1.1 header framing result (RFC 9112).
struct HeaderScanResult {
    bool ok = false;
    int error_status = 400;
    const char* error_status_text = "Bad Request";
    std::string error_message;
    bool has_cl = false;
    size_t content_len = 0;
    bool is_chunked = false;
};

// Parse HTTP request line and headers with strict RFC 9112 validation.
// Returns status 0 on success, or 400/505 on malformed request / unsupported HTTP version.
int parse_http_headers_strict(std::string_view head,
                              HttpRequest& out,
                              std::string& error);

// Scan raw header block (excluding trailing \r\n\r\n) for framing headers & RFC 9112 rules,
// also validating the request line, HTTP version, header names, and max_body_bytes.
HeaderScanResult scan_and_validate_headers(std::string_view head,
                                           size_t max_body_bytes);

// O(N) incremental RFC 9112 Transfer-Encoding: chunked decoder.
// advance() returns:
//   1  = complete
//   0  = need more bytes
//  -1  = malformed (400)
//  -2  = payload too large (413)
//  -3  = trailer too large (431)
struct ChunkedDecoder {
    enum class State : uint8_t { SizeLine, Data, DataCrlf, Trailer, Done };

    State state = State::SizeLine;
    size_t pos = 0;
    size_t rem = 0;
    bool initialized = false;

    void reset() noexcept {
        state = State::SizeLine;
        pos = 0;
        rem = 0;
        initialized = false;
    }

    int advance(std::string_view buffer,
                size_t body_start,
                std::string& decoded,
                size_t max_body_bytes,
                size_t max_header_bytes);
};

// OpenAI API JSON request parsers & response builders (backed by engine/core/json.hpp).
bool parse_message_content(json::Value* content,
                           std::string& out,
                           std::string& err);

bool parse_message_content(json::Value* content,
                           std::string& out,
                           std::vector<ChatImageInput>& images,
                           std::vector<ChatContentPart>& parts,
                           std::string& err);

bool parse_completion_root(json::Value& root,
                           const std::string& default_model,
                           size_t max_tokens_limit,
                           CompletionRequest& req,
                           std::string& err,
                           int* out_status = nullptr);

bool parse_completion_json(std::string_view body,
                           const std::string& default_model,
                           size_t max_tokens_limit,
                           CompletionRequest& req,
                           std::string& err,
                           int* out_status = nullptr);

bool parse_chat_root(json::Value& root,
                     const std::string& default_model,
                     size_t max_tokens_limit,
                     ChatCompletionRequest& req,
                     std::string& err,
                     int* out_status = nullptr);

bool parse_chat_json(std::string_view body,
                     const std::string& default_model,
                     size_t max_tokens_limit,
                     ChatCompletionRequest& req,
                     std::string& err,
                     int* out_status = nullptr);

std::string build_model_object_json(const std::string& model_id,
                                    const std::string& model_root,
                                    int64_t created,
                                    size_t max_model_len = 1048576);

std::string build_completion_json(const std::string& model, const GenerationResult& res);
std::string build_chat_json(const std::string& model, const GenerationResult& res);

void append_completion_chunk_prefix(std::string& dst,
                                    std::string_view id,
                                    int64_t created,
                                    std::string_view model);

void append_chat_chunk_prefix(std::string& dst,
                              std::string_view id,
                              int64_t created,
                              std::string_view model);

void append_usage_chunk_into(std::string& out,
                             std::string_view id,
                             const char* object_type,
                             int64_t created,
                             std::string_view model,
                             size_t prompt_tokens,
                             size_t completion_tokens,
                             std::optional<double> decode_ms = {});

void append_chat_chunk_body(std::string& dst,
                            size_t prefix_len,
                            std::string_view content_delta,
                            std::string_view reasoning_delta,
                            std::string_view finish_reason,
                            const ToolCall* tool_call = nullptr,
                            size_t tool_call_index = 0);

} // namespace q4::engine::http_detail
