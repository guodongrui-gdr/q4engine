#pragma once

#include "engine/core/chat_types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace q4::engine {

struct ChatFormatOptions {
    bool add_generation_prompt = true;
    // Empty defaults to "high" (or "off" when enable_thinking == false),
    // matching <model_dir>/tokenizer-compat/chat_template.jinja.
    std::string reasoning_effort{};  // "", "xhigh", "high", "low", or "off"
    bool emit_reasoning_system_prompt = true;
    std::optional<bool> enable_thinking = std::nullopt;
    bool preserve_thinking = true;
    // Optional raw JSON tool schema strings rendered into <tools>...</tools>.
    std::vector<std::string> tools_json{};
    // When true, wraps role=="tool" payloads in <tool_response>...</tool_response>.
    bool wrap_tool_responses = false;
    // For encode_chat_messages(): tokenize untrusted message data with parse_special=false.
    bool anti_injection = true;
    // When true, throws std::invalid_argument on conflicting thinking settings, unknown roles,
    // or non-JSON-object tool_call.arguments. When false, falls back leniently (matching HTTP API).
    bool strict_validation = true;
    // When true, tokenizes <tool_call> / </tool_call> example tags in the # Tools system prompt
    // block as structural special tokens while keeping tool schemas as literal text.
    bool special_tool_example_tags = false;
};

enum class ToolCallFormat : uint8_t {
    kUnknown = 0,
    kQwen4Xml = 1,  // <function=name><parameter=k>v</parameter></function>
    kJson = 2,      // {"name": ..., "arguments": ...} or {"type":"function","function":...}
};

struct ParsedToolCall {
    std::string id{};           // Call ID from JSON or synthesized "call_<index>".
    std::string name;           // Non-empty function name.
    std::string arguments;      // Guaranteed valid compact RFC 8259 JSON object string ("{...}").
    ToolCallFormat format = ToolCallFormat::kUnknown;
};

struct ToolParseOptions {
    // Optional per-function parameter JSON schema types ("string", "integer", "number",
    // "boolean", "null", "array", "object") used when coercing XML <parameter=...> values.
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> param_types{};
    // When true, an unclosed <tool_call> whose body is already a complete valid XML/JSON call
    // (only </tool_call> was truncated at max_tokens/EOS) is still recovered as a valid call.
    bool recover_complete_unclosed_call = true;
    // When true, parser starts inside <think> (matching Qwen4 generation prompt ending in <think>).
    bool initial_in_thinking = false;
    // Maximum allowed JSON nesting depth (prevents stack overflow on adversarial inputs).
    size_t max_json_depth = 64;
};

struct ParsedAssistantOutput {
    std::string content;
    std::string reasoning_content;
    std::vector<ParsedToolCall> tool_calls;
    std::vector<std::string> tool_responses;
    size_t malformed_tool_calls = 0;  // Malformed or truncated tool calls that fell back to content.
    size_t unclosed_tool_calls = 0;   // <tool_call> blocks missing a closing </tool_call>.
    bool has_unclosed_think = false;  // True if <think> remained open at EOS / max_tokens.
    bool stopped_at_eos = false;      // True if <|im_end|> or <|endoftext|> terminated parsing.
};

struct ExtractedJsonObject {
    std::string_view json{};  // Exact slice into input text on success, empty on failure.
    std::string error{};      // Empty on success, diagnostic reason on failure.

    [[nodiscard]] bool ok() const noexcept { return !json.empty() && error.empty(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }
};

enum class PretokenizerKind : uint8_t {
    Qwen4 = 0,
    O200k = 1,
    Hy41 = 2,
};

// Fast, zero-Python-overhead C++20 Byte-Level BPE tokenizer (Qwen4, O200k, and Hy4.1).
// Loads HuggingFace tokenizer.json directly (e.g. Qwen4: 248,044 base vocab, 247,587 BPE merges,
// 33 added/special tokens, EOS 248044, <|im_start|> 248045, <|im_end|> 248046;
// Muse Glimmer 1.5 / O200k: 200,000 base vocab, 439,802 merges, 2,048 special tokens).
class Qwen4Tokenizer {
public:
    class DecodeStream;

    static constexpr const char* kDefaultTokenizerJson = "";
    static constexpr int64_t kDefaultEosTokenId = 248044;
    static constexpr int64_t kDefaultImStartTokenId = 248045;
    static constexpr int64_t kDefaultImEndTokenId = 248046;
    static constexpr int64_t kDefaultToolCallStartTokenId = 248058;
    static constexpr int64_t kDefaultToolCallEndTokenId = 248059;
    static constexpr int64_t kDefaultThinkStartTokenId = 248068;
    static constexpr int64_t kDefaultThinkEndTokenId = 248069;

    Qwen4Tokenizer();
    ~Qwen4Tokenizer();
    Qwen4Tokenizer(const Qwen4Tokenizer&) = delete;
    Qwen4Tokenizer& operator=(const Qwen4Tokenizer&) = delete;
    Qwen4Tokenizer(Qwen4Tokenizer&&) noexcept;
    Qwen4Tokenizer& operator=(Qwen4Tokenizer&&) noexcept;

    // Load directly from a HuggingFace ByteLevel BPE tokenizer.json file.
    // If tokenizer_json_path is a directory, resolves <path>/tokenizer.json or
    // <path>/tokenizer-compat/tokenizer.json automatically.
    [[nodiscard]] static Qwen4Tokenizer from_file(
        const std::string& tokenizer_json_path = kDefaultTokenizerJson);

    // Load directly from an in-memory tokenizer.json UTF-8 buffer.
    [[nodiscard]] static Qwen4Tokenizer from_json_string(std::string_view json_text);

    [[nodiscard]] bool is_loaded() const noexcept;

    // Encode UTF-8 text to Qwen4 token IDs.
    // When parse_special == true, matches added/special tokens (<|im_start|>, <|im_end|>,
    // <|endoftext|>, <think>, etc.) before regex pre-tokenization (matches HF tokenizers).
    // When parse_special == false, added/special tokens are tokenized as literal text.
    [[nodiscard]] std::vector<int64_t> encode(std::string_view text,
                                              bool parse_special = true) const;

    // Encode UTF-8 text and append token IDs into a reusable output buffer.
    void encode_into(std::string_view text,
                     std::vector<int64_t>& out,
                     bool parse_special = true) const;

    // Encode UTF-8 text and append token IDs directly into a reusable int32_t output buffer.
    void encode_into(std::string_view text,
                     std::vector<int32_t>& out,
                     bool add_special = false) const;

    // Decode token IDs back to UTF-8 text. Invalid/truncated byte sequences become U+FFFD
    // following Unicode §3.9 Substitution of Maximal Subparts (exact HF tokenizers parity).
    [[nodiscard]] std::string decode(std::span<const int64_t> ids,
                                     bool skip_special_tokens = false) const;

    // Reusable-buffer decode variant: appends decoded valid UTF-8 text into out.
    void decode_into(std::span<const int64_t> ids,
                     std::string& out,
                     bool skip_special_tokens = false) const;

    // Append raw bytes for a single token ID without UTF-8 replacement.
    // Returns false if id is out of range, unknown, or skipped as special.
    [[nodiscard]] bool decode_token_bytes(int64_t id, std::string& out_bytes,
                                          bool skip_special_tokens = false) const;

    // Create an incremental UTF-8-safe streaming decoder.
    [[nodiscard]] DecodeStream make_decode_stream(bool skip_special_tokens = false) const;

    // Format chat messages matching <model_dir>/tokenizer-compat/chat_template.jinja
    // (referenced by tokenizer_config.json).
    [[nodiscard]] std::string format_chat_messages(std::span<const ChatMessage> messages,
                                                   bool add_generation_prompt = true) const;
    [[nodiscard]] std::string format_chat_messages(std::span<const ChatMessage> messages,
                                                   const ChatFormatOptions& options) const;

    // Format and tokenize chat messages with optional anti-injection protection (default true:
    // structural chat tags become special token IDs while untrusted message payloads are encoded
    // with parse_special=false so user text cannot spoof <|im_end|>, <|im_start|>, <tool_call>, etc.).
    [[nodiscard]] std::vector<int64_t> encode_chat_messages(
        std::span<const ChatMessage> messages,
        const ChatFormatOptions& options = {}) const;
    void encode_chat_messages_into(std::span<const ChatMessage> messages,
                                   std::vector<int64_t>& out,
                                   const ChatFormatOptions& options = {}) const;
    void encode_chat_messages_into(std::span<const ChatMessage> messages,
                                   std::vector<int32_t>& out,
                                   const ChatFormatOptions& options = {}) const;

    // Encode a Qwen4 ChatCompletionRequest with pre-resolved active tools directly into out_ids
    // using the single shared Qwen4 chat template implementation (zero intermediate int64 copy).
    void encode_chat_request_into(const ChatCompletionRequest& req,
                                  std::span<const ToolDefinition> active_tools,
                                  std::vector<int32_t>& out_ids,
                                  size_t max_vocab = 0) const;

    // Validate that json is a syntactically valid RFC 8259 JSON object with valid UTF-8
    // within max_depth.
    [[nodiscard]] static bool is_valid_json_object(std::string_view json,
                                                   size_t max_depth = 64) noexcept;

    // Structured-output helper: strips optional surrounding ASCII whitespace and balanced
    // markdown code fences (e.g. ```json ... ```), validates strict RFC 8259 JSON object +
    // valid UTF-8 within max_depth, and returns the exact slice into text or empty + error.
    [[nodiscard]] static ExtractedJsonObject extract_json_object(
        std::string_view text,
        size_t max_depth = 64);

    // Parse a single <tool_call>...</tool_call> body (Qwen4 XML, JSON object, OpenAI wrapper,
    // JSON array of parallel calls, or adjacent JSON objects). Appends valid calls to out_calls
    // and returns true only if the entire body is valid; returns false without partial output on error.
    [[nodiscard]] static bool parse_tool_call_body(std::string_view body,
                                                   std::vector<ParsedToolCall>& out_calls,
                                                   const ToolParseOptions& options = {});

    // Parse full or truncated (e.g. max_tokens) Qwen4 assistant output containing <think>,
    // </think>, <tool_call>, </tool_call>, <tool_response>, </tool_response>, <|im_end|>, etc.
    // Never throws or emits invalid JSON; malformed/truncated tool calls fall back cleanly to content.
    [[nodiscard]] static ParsedAssistantOutput parse_assistant_output(
        std::string_view text,
        const ToolParseOptions& options = {});

    // Token-ID-aware assistant output parser combining streaming UTF-8 DecodeStream with exact
    // special-token boundary detection and graceful truncated-tool-call fallback.
    [[nodiscard]] ParsedAssistantOutput parse_assistant_tokens(
        std::span<const int64_t> ids,
        const ToolParseOptions& options = {}) const;

    // Token table metadata.
    [[nodiscard]] PretokenizerKind pretokenizer_kind() const noexcept;
    [[nodiscard]] size_t vocab_size() const noexcept;        // Total IDs incl. added tokens (248077).
    [[nodiscard]] size_t base_vocab_size() const noexcept;   // Base BPE vocab size (248044).
    [[nodiscard]] size_t num_merges() const noexcept;        // Merge rules (247587).
    [[nodiscard]] size_t num_added_tokens() const noexcept;  // Added tokens (33).
    [[nodiscard]] int64_t bos_token_id() const noexcept;     // <|begin_of_text|> (e.g. 200000) or -1.
    [[nodiscard]] int64_t eos_token_id() const noexcept;     // 248044 (<|endoftext|>) or fallback.
    [[nodiscard]] int64_t im_start_id() const noexcept;      // 248045 (<|im_start|>).
    [[nodiscard]] int64_t im_end_id() const noexcept;        // 248046 (<|im_end|>).
    [[nodiscard]] int64_t think_start_id() const noexcept;          // 248068 (<think>) or -1.
    [[nodiscard]] int64_t think_end_id() const noexcept;            // 248069 (</think>) or -1.
    [[nodiscard]] int64_t tool_call_start_id() const noexcept;      // 248058 (<tool_call>) or -1.
    [[nodiscard]] int64_t tool_call_end_id() const noexcept;        // 248059 (</tool_call>) or -1.
    [[nodiscard]] int64_t tool_response_start_id() const noexcept;  // 248066 (<tool_response>) or -1.
    [[nodiscard]] int64_t tool_response_end_id() const noexcept;    // 248067 (</tool_response>) or -1.
    [[nodiscard]] bool is_special_token(int64_t id) const noexcept;
    [[nodiscard]] bool is_eos_token(int64_t id) const noexcept;  // eos_token_id(), im_end_id(), or <|eot|>.

    // Look up an exact added/special token string; returns -1 if absent.
    [[nodiscard]] int64_t added_token_id(std::string_view token) const noexcept;

    // Exact Unicode-aware pre-tokenization splitters (raw UTF-8 spans before ByteLevel).
    [[nodiscard]] static std::vector<std::string_view> pretokenize(std::string_view text);
    [[nodiscard]] static std::vector<std::string_view> pretokenize(std::string_view text,
                                                                   PretokenizerKind kind);

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class Qwen4Tokenizer::DecodeStream {
public:
    explicit DecodeStream(const Qwen4Tokenizer& tokenizer, bool skip_special_tokens = false);
    ~DecodeStream();
    DecodeStream(const DecodeStream&);
    DecodeStream& operator=(const DecodeStream&);
    DecodeStream(DecodeStream&&) noexcept;
    DecodeStream& operator=(DecodeStream&&) noexcept;

    // Feed one token ID and emit all newly completed valid UTF-8 characters.
    // Incomplete trailing multi-byte UTF-8 sequences are held until later tokens arrive.
    [[nodiscard]] std::string step(int64_t id);

    // Zero-allocation-friendly variant: appends newly completed valid UTF-8 bytes into out.
    void step_into(int64_t id, std::string& out);

    // Borrow this step's decoded bytes until the stream or scratch is mutated.
    // Complete UTF-8 tokens point into the vocabulary. Scratch is only used for fragments.
    [[nodiscard]] std::string_view step_view(int64_t id, std::string& scratch);

    // Flush any remaining incomplete bytes as U+FFFD replacement characters.
    [[nodiscard]] std::string flush();

    // Append any remaining incomplete bytes as U+FFFD replacement characters into out.
    void flush_into(std::string& out);

    [[nodiscard]] bool has_pending() const noexcept { return !pending_bytes_.empty(); }
    [[nodiscard]] size_t pending_size() const noexcept { return pending_bytes_.size(); }

    void reset() noexcept;

private:
    std::shared_ptr<const Impl> impl_;
    template <bool Borrow>
    std::string_view decode_step(int64_t id, std::string& out);

    bool skip_special_tokens_ = false;
    std::string pending_bytes_;
};

using BpeTokenizer = Qwen4Tokenizer;

// Convenience free-function forwarding wrapper for structured-output JSON object extraction.
[[nodiscard]] inline ExtractedJsonObject extract_json_object(
    std::string_view text,
    size_t max_depth = 64) {
    return Qwen4Tokenizer::extract_json_object(text, max_depth);
}

}  // namespace q4::engine
