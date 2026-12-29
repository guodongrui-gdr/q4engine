#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4::engine {

class RequestProgress;

struct ToolCall {
    std::string id;
    std::string type = "function";
    std::string name;
    std::string arguments; // compact valid JSON object string, e.g. "{}"
};

struct ChatImageInput {
    std::string url;
    std::string mime_type;
    std::string detail;
    std::vector<uint8_t> raw_bytes;
};

struct ChatContentPart {
    enum class Kind : uint8_t { Text = 0, Image = 1 };
    Kind kind = Kind::Text;
    std::string text;
    size_t image_index = 0;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning_content{};
    std::string tool_call_id{};
    std::string name{};
    std::vector<ToolCall> tool_calls{};
    std::vector<ChatImageInput> images{};
    std::vector<ChatContentPart> parts{};
};

struct SamplingParams {
    double temperature = 0.0;
    double top_p = 1.0;
    int64_t top_k = -1;
    double repetition_penalty = 1.0;
    double frequency_penalty = 0.0;
    double presence_penalty = 0.0;
    std::optional<int64_t> seed;
    std::vector<std::string> stop;
};

struct CompletionRequest {
    std::string model;
    std::string prompt;
    size_t max_tokens = 128;
    bool stream = false;
    bool include_usage = true;
    SamplingParams sampling;
    std::string request_id;
    std::function<bool()> is_cancelled;
    // Populated by the tokenizer even when generation fails before returning usage.
    mutable std::optional<size_t> log_prompt_tokens{};
    std::shared_ptr<RequestProgress> progress{};
};

struct ResponseFormat {
    std::string type; // "", "text", or "json_object"
};

struct ToolDefinition {
    std::string name;
    std::string raw_json; // normalized compact {"type":"function","function":{...}}
    std::unordered_map<std::string, std::string> param_types; // inferred JSON schema type per parameter
};

struct ChatCompletionRequest {
    std::string model;
    std::vector<ChatMessage> messages;
    size_t max_tokens = 128;
    bool stream = false;
    bool include_usage = true;
    bool continuous_usage_stats = false;
    bool enable_thinking = true;
    std::string reasoning_effort; // optional: "xhigh", "high", "low", "off"
    std::vector<ToolDefinition> tools;
    std::string tool_choice = "auto"; // "auto", "none", "required", or "function"
    std::string tool_choice_function; // populated when tool_choice names a specific function
    ResponseFormat response_format;
    SamplingParams sampling;
    std::string request_id;
    std::function<bool()> is_cancelled;
    // Populated by the tokenizer even when generation fails before returning usage.
    mutable std::optional<size_t> log_prompt_tokens{};
    std::shared_ptr<RequestProgress> progress{};
    // Called for each backend token, including tokens buffered by the chat parser.
    std::function<bool()> on_generated_token{};
};

struct GenerationResult {
    std::string id;
    std::string text;
    std::string reasoning_text;
    std::vector<ToolCall> tool_calls;
    std::string finish_reason = "stop";
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    size_t prefix_matched_tokens = 0;
    int64_t created = 0;
    double ttft_ms = 0.0;
    double tpot_ms = 0.0;
    std::optional<bool> response_format_valid;
    std::optional<double> queue_wait_ms{};
    std::optional<size_t> prefill_recompute_tokens{};
    std::optional<double> tokenize_ms{};
    std::optional<double> first_step_ms{};
    std::optional<double> first_token_callback_ms{};
};

struct ChatStreamEvent {
    std::string_view content_delta{};
    std::string_view reasoning_delta{};
    const ToolCall* tool_call = nullptr;
    size_t tool_call_index = 0;
};

// Qwen4 XML tool-call parsing & argument extraction helpers.
bool parse_qwen4_tool_call_body(std::string_view body,
                                 const std::vector<ToolDefinition>& tools,
                                 ToolCall& out);
bool extract_json_object_param_pairs(std::string_view args_json,
                                     std::vector<std::pair<std::string, std::string>>& out);

} // namespace q4::engine
