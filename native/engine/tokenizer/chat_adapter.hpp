#pragma once

#include "engine/core/chat_types.hpp"
#include "engine/core/model_spec.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4::engine {

// Architecture-agnostic incremental UTF-8 streaming decoder interface.
class IDecodeStream {
public:
    virtual ~IDecodeStream() = default;

    // Feed one token ID and append newly completed valid UTF-8 bytes into out.
    virtual void step_into(int64_t token_id, std::string& out) = 0;

    // Flush any remaining incomplete trailing bytes as U+FFFD into out.
    virtual void flush_into(std::string& out) = 0;

    // Clear internal byte buffer state for reuse.
    virtual void reset() noexcept = 0;
};

// Architecture-agnostic streaming parser mapping decoded generated tokens into
// structured ChatStreamEvent callbacks (reasoning, content, tool calls).
class IChatStreamParser {
public:
    virtual ~IChatStreamParser() = default;

    using EventFn = std::function<bool(const ChatStreamEvent&)>;

    // Feed one generated token ID (non-stop token). Returns false to stop generation.
    virtual bool push_token(int32_t token_id, const EventFn& emit) = 0;

    // Flush buffered bytes or partial tags at EOS / stop token / end-of-generation.
    virtual void flush(const EventFn& emit) = 0;

    [[nodiscard]] virtual const std::string& content_text() const noexcept = 0;
    [[nodiscard]] virtual const std::string& reasoning_text() const noexcept = 0;
    [[nodiscard]] virtual const std::vector<ToolCall>& tool_calls() const noexcept = 0;
    [[nodiscard]] virtual size_t tool_parse_failures() const noexcept = 0;
    [[nodiscard]] virtual bool has_unclosed_tool_call() const noexcept = 0;
};

struct MuseGlimmerTemplateOptions {
    std::string cutoff_date = "2026-02-28";
    // Empty => use current local date YYYY-MM-DD (matches strftime_now('%Y-%m-%d')).
    // Set explicitly for deterministic prompt rendering / Jinja parity tests.
    std::string current_date{};
    bool omit_current_date = false;
    bool add_generation_prompt = true;
    std::string deferred_render_mode = "tool_name_and_description";
};

// Muse Glimmer anti-injection escaping helpers matching chat_template.jinja.
[[nodiscard]] std::string muse_glimmer_esc(std::string_view value);
[[nodiscard]] std::string muse_glimmer_esc_header(std::string_view value);
[[nodiscard]] std::string muse_glimmer_esc_attr(std::string_view value);

// Resolve Muse Glimmer reasoning_effort ("low"|"medium"|"high"|"xhigh", default "xhigh").
// When enable_thinking is false and reasoning_effort is empty/invalid, maps to "low".
[[nodiscard]] std::string_view resolve_muse_glimmer_reasoning_effort(
    std::string_view reasoning_effort,
    bool enable_thinking = true) noexcept;
[[nodiscard]] int muse_glimmer_reasoning_strength(std::string_view effort) noexcept;

// Render full Muse Glimmer chat prompt text matching
// <model_dir>/chat_template.jinja.
[[nodiscard]] std::string render_muse_glimmer_chat_prompt(
    const ChatCompletionRequest& req,
    const MuseGlimmerTemplateOptions& opts = {});

// Parse <atem:function_calls>...</atem:function_calls> (or bare <atem:invoke>...)
// into ToolCall entries with schema-guided parameter coercion and HTML-entity unescaping.
// Returns true if at least one <atem:invoke> block was parsed cleanly.
bool parse_atem_function_calls(std::string_view text,
                               const std::vector<ToolDefinition>& tools,
                               std::vector<ToolCall>& out);

struct Hy41TemplateOptions {
    bool add_generation_prompt = true;
    // Empty => automatically true when tools are present, false otherwise (matches chat_template.jinja).
    std::optional<bool> preserved_thinking = std::nullopt;
    // When true, emits "Picture N: " before each image block.
    bool add_vision_id = true;
};

// Resolve Hy4.1 reasoning_effort ("high" or "no_think", default "high").
// Maps enable_thinking == false (or "no_think"/"off"/"none") to "no_think".
[[nodiscard]] std::string_view resolve_hy41_reasoning_effort(
    std::string_view reasoning_effort,
    bool enable_thinking = true) noexcept;

// Render full Hy4.1 chat prompt text matching <model_dir>/chat_template.jinja.
// When image_token_counts is non-empty, each image expands to that many image_pad tokens.
// Throws std::invalid_argument if a system message contains images.
[[nodiscard]] std::string render_hy41_chat_prompt(
    const ChatCompletionRequest& req,
    std::span<const size_t> image_token_counts = {},
    const Hy41TemplateOptions& opts = {});

// Parse <tool_calls:opensource>...</tool_calls:opensource> (or bare <tool_call:opensource>...)
// into ToolCall entries with schema-guided parameter coercion.
// Returns true if at least one tool call was parsed cleanly with no malformed trailing tokens.
bool parse_hy41_tool_calls(std::string_view text,
                           const std::vector<ToolDefinition>& tools,
                           std::vector<ToolCall>& out);

struct GptOssTemplateOptions {
    std::string model_identity = "You are ChatGPT, a large language model trained by OpenAI.";
    std::string cutoff_date = "2024-06";
    // Empty => use current local date YYYY-MM-DD (matches strftime_now('%Y-%m-%d')).
    // Set explicitly for deterministic prompt rendering and template parity tests.
    std::string current_date{};
    bool omit_current_date = false;
    bool add_generation_prompt = true;
};

// Resolve GPT-OSS reasoning_effort ("low", "medium", or "high"; default "medium").
// Maps enable_thinking == false or "off"/"none" to "low".
[[nodiscard]] std::string_view resolve_gptoss_reasoning_effort(
    std::string_view reasoning_effort,
    bool enable_thinking = true) noexcept;

// Render full GPT-OSS Harmony chat prompt text matching <model_dir>/chat_template.jinja.
[[nodiscard]] std::string render_gptoss_chat_prompt(
    const ChatCompletionRequest& req,
    const GptOssTemplateOptions& opts = {});

// Architecture-agnostic tokenizer and chat/CLI prompt formatting adapter.
class IChatTokenizerAdapter {
public:
    virtual ~IChatTokenizerAdapter() = default;

    [[nodiscard]] virtual std::string_view adapter_name() const noexcept = 0;
    [[nodiscard]] virtual ModelArchitecture architecture() const noexcept = 0;
    [[nodiscard]] virtual bool is_loaded() const noexcept = 0;
    [[nodiscard]] virtual size_t vocab_size() const noexcept = 0;
    [[nodiscard]] virtual size_t num_merges() const noexcept = 0;
    [[nodiscard]] virtual std::vector<int32_t> stop_token_ids() const = 0;
    [[nodiscard]] virtual bool is_eos_token(int64_t id) const noexcept = 0;
    [[nodiscard]] virtual int64_t added_token_id(std::string_view token) const noexcept = 0;

    virtual void encode_into(std::string_view text,
                             std::vector<int64_t>& out,
                             bool parse_special = true) const = 0;
    virtual void decode_into(std::span<const int64_t> ids,
                             std::string& out,
                             bool skip_special = false) const = 0;
    [[nodiscard]] virtual std::unique_ptr<IDecodeStream> make_decode_stream(
        bool skip_special = false) const = 0;

    virtual void encode_cli_prompt(std::string_view system_prompt,
                                   bool has_system,
                                   std::string_view user_prompt,
                                   std::vector<int64_t>& out) const = 0;
    virtual void encode_cli_prompt(std::string_view system_prompt,
                                   bool has_system,
                                   std::string_view user_prompt,
                                   std::span<const size_t> image_token_counts,
                                   std::vector<int64_t>& out) const {
        (void)image_token_counts;
        encode_cli_prompt(system_prompt, has_system, user_prompt, out);
    }
    virtual void encode_chat_request(const ChatCompletionRequest& req,
                                     std::vector<int32_t>& out_ids,
                                     size_t max_vocab) const = 0;
    virtual void encode_chat_request(const ChatCompletionRequest& req,
                                     std::span<const size_t> image_token_counts,
                                     std::vector<int32_t>& out_ids,
                                     size_t max_vocab) const {
        (void)image_token_counts;
        encode_chat_request(req, out_ids, max_vocab);
    }

    [[nodiscard]] virtual std::string_view resolve_reasoning_effort(
        const ChatCompletionRequest& req) const noexcept {
        if (!req.enable_thinking) return "off";
        return req.reasoning_effort.empty() ? std::string_view("high")
                                            : std::string_view(req.reasoning_effort);
    }

    // Create an incremental output parser separating reasoning/content/tool calls.
    // Default implementation passes all non-special decoded text as content_delta.
    [[nodiscard]] virtual std::unique_ptr<IChatStreamParser> make_chat_stream_parser(
        const std::vector<ToolDefinition>& active_tools,
        std::string_view effective_effort,
        uint64_t call_group_id) const;

    [[nodiscard]] std::vector<int64_t> encode(std::string_view text,
                                              bool parse_special = true) const {
        std::vector<int64_t> out;
        encode_into(text, out, parse_special);
        return out;
    }

    [[nodiscard]] std::string decode(std::span<const int64_t> ids,
                                     bool skip_special = false) const {
        std::string out;
        decode_into(ids, out, skip_special);
        return out;
    }
};

struct ChatAdapterDescriptor {
    ModelArchitecture arch = ModelArchitecture::Unknown;
    std::string name;
    std::function<std::unique_ptr<IChatTokenizerAdapter>(
        const ModelSpec& spec,
        const std::filesystem::path& model_dir,
        std::string* error)> create;
};

// Thread-safe Meyer's singleton registry mapping ModelArchitecture plugins to
// their tokenizer & chat-template adapter factories.
class ChatAdapterRegistry {
public:
    static ChatAdapterRegistry& instance() noexcept;

    ChatAdapterRegistry(const ChatAdapterRegistry&) = delete;
    ChatAdapterRegistry& operator=(const ChatAdapterRegistry&) = delete;

    void register_adapter(ChatAdapterDescriptor desc);
    bool unregister_adapter(ModelArchitecture arch);
    [[nodiscard]] std::optional<ChatAdapterDescriptor> find(ModelArchitecture arch) const;
    [[nodiscard]] std::vector<std::string> registered_names() const;

private:
    ChatAdapterRegistry();

    mutable std::mutex mu_;
    std::unordered_map<ModelArchitecture, ChatAdapterDescriptor> adapters_;
};

// Create an architecture-appropriate chat tokenizer adapter for `spec` and `model_dir`.
// Dispatches through ChatAdapterRegistry and falls back to the generic BPE adapter if
// `spec.arch` is unregistered. Returns nullptr and populates `*error` on failure.
[[nodiscard]] std::unique_ptr<IChatTokenizerAdapter> create_chat_adapter(
    const ModelSpec& spec,
    const std::filesystem::path& model_dir,
    std::string* error = nullptr);

}  // namespace q4::engine
